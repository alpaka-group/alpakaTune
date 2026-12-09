// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/adjust/DerivedThreadSpec.hpp"
#include "alpakaTune/core/tuner/LaunchNames.hpp"
#include "alpakaTune/core/tuner/ParameterSpace.hpp"
#include "alpakaTune/tunable/Tunables.hpp"

#include <alpaka/alpaka.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

/** @file
 * Builds the kernel bundle and the launch specification of one candidate and checks their legality.
 */

namespace alpakaTune::detail
{
    /** One compile-time tunable together with the value a candidate selects for it. */
    template<FixedString T_name, typename T_Value>
    struct SelectedCompileValue
    {
        static constexpr auto name = T_name;
        using value_type = T_Value;
    };

    template<FixedString T_name, typename... T_Values>
    consteval auto findSelectedCompileIndex() -> std::size_t
    {
        static_assert((sameName<T_name, T_Values::name> || ...), "The compile-time marker was not selected.");
        constexpr auto matches = std::array{sameName<T_name, T_Values::name>...};
        for(auto index = std::size_t{}; index < matches.size(); ++index)
            if(matches[index])
                return index;
        return matches.size();
    }

    template<FixedString T_name, typename... T_Values>
    struct FindSelectedCompile
    {
        using SelectedType
            = std::tuple_element_t<findSelectedCompileIndex<T_name, T_Values...>(), std::tuple<T_Values...>>;
        using type = typename SelectedType::value_type;
    };

    /** Launch candidates must keep the dimension of the value they replace. */
    template<typename T_Candidate, typename T_Reference>
    inline constexpr bool matchesLaunchDimension = alpaka::trait::GetVec_t<std::remove_cvref_t<T_Candidate>>::dim()
                                                   == alpaka::trait::GetVec_t<std::remove_cvref_t<T_Reference>>::dim();

    /** Convert a launch candidate to the index type of the value it replaces. */
    template<typename T_Reference>
    [[nodiscard]] constexpr auto toLaunchIndexType(auto const& candidate)
    {
        using Index = typename alpaka::trait::GetVec_t<std::remove_cvref_t<T_Reference>>::value_type;
        using Candidate = std::remove_cvref_t<decltype(candidate)>;
        if constexpr(std::same_as<typename alpaka::trait::GetVec_t<Candidate>::value_type, Index>)
            return candidate;
        else if constexpr(alpaka::concepts::Vector<Candidate>)
            return alpaka::pCast<Index>(candidate);
        else
            return static_cast<Index>(candidate);
    }

    template<
        typename T_Entries,
        std::size_t T_entryIndex,
        std::size_t T_dimensionOffset,
        typename... T_CompileValues,
        typename T_Indices,
        typename T_Visitor>
    void dispatchCompileEntries(T_Indices const& indices, T_Visitor& visitor);

    template<
        typename T_Entries,
        std::size_t T_entryIndex,
        std::size_t T_dimensionOffset,
        typename T_Values,
        std::size_t T_valueIndex,
        typename... T_CompileValues,
        typename T_Indices,
        typename T_Visitor>
    void dispatchCompileScalar(T_Indices const& indices, T_Visitor& visitor)
    {
        if constexpr(T_valueIndex < T_Values::size)
        {
            if(indices[T_dimensionOffset] == T_valueIndex)
            {
                using Entry = std::tuple_element_t<T_entryIndex, T_Entries>;
                using Value = std::tuple_element_t<T_valueIndex, typename T_Values::Values>;
                dispatchCompileEntries<
                    T_Entries,
                    T_entryIndex + 1u,
                    T_dimensionOffset + 1u,
                    T_CompileValues...,
                    SelectedCompileValue<Entry::name, Value>>(indices, visitor);
                return;
            }
            dispatchCompileScalar<
                T_Entries,
                T_entryIndex,
                T_dimensionOffset,
                T_Values,
                T_valueIndex + 1u,
                T_CompileValues...>(indices, visitor);
        }
        else
        {
            throw std::out_of_range{"A compile-time tunable candidate index is out of range."};
        }
    }

    template<
        typename T_Entries,
        std::size_t T_entryIndex,
        std::size_t T_dimensionOffset,
        typename T_Values,
        std::size_t T_vectorDimension,
        std::size_t T_valueIndex,
        typename T_SelectedIndices,
        typename... T_CompileValues,
        typename T_Indices,
        typename T_Visitor>
    void dispatchCompileVector(T_Indices const& indices, T_Visitor& visitor)
    {
        constexpr auto dimensions = candidateDimensionCount<T_Values>;
        if constexpr(T_vectorDimension == dimensions)
        {
            using Entry = std::tuple_element_t<T_entryIndex, T_Entries>;
            using Prototype = std::tuple_element_t<0u, typename T_Values::Values>;
            using Value = ReconstructCompileVector_t<T_Values, Prototype, T_SelectedIndices>;
            dispatchCompileEntries<
                T_Entries,
                T_entryIndex + 1u,
                T_dimensionOffset + dimensions,
                T_CompileValues...,
                SelectedCompileValue<Entry::name, Value>>(indices, visitor);
        }
        else if constexpr(T_valueIndex < compileUniqueComponentCount<T_Values, T_vectorDimension>())
        {
            if(indices[T_dimensionOffset + T_vectorDimension] == T_valueIndex)
            {
                dispatchCompileVector<
                    T_Entries,
                    T_entryIndex,
                    T_dimensionOffset,
                    T_Values,
                    T_vectorDimension + 1u,
                    0u,
                    AppendIndexSequence_t<T_SelectedIndices, T_valueIndex>,
                    T_CompileValues...>(indices, visitor);
                return;
            }
            dispatchCompileVector<
                T_Entries,
                T_entryIndex,
                T_dimensionOffset,
                T_Values,
                T_vectorDimension,
                T_valueIndex + 1u,
                T_SelectedIndices,
                T_CompileValues...>(indices, visitor);
        }
        else
        {
            throw std::out_of_range{"A compile-time vector component index is out of range."};
        }
    }

    template<
        typename T_Entries,
        std::size_t T_entryIndex,
        std::size_t T_dimensionOffset,
        typename... T_CompileValues,
        typename T_Indices,
        typename T_Visitor>
    void dispatchCompileEntries(T_Indices const& indices, T_Visitor& visitor)
    {
        if constexpr(T_entryIndex == std::tuple_size_v<T_Entries>)
        {
            visitor.template operator()<T_CompileValues...>();
        }
        else
        {
            using Entry = std::tuple_element_t<T_entryIndex, T_Entries>;
            using Values = typename Entry::ValuesType;
            constexpr auto dimensions = candidateDimensionCount<Values>;
            if constexpr(isRVals<Values>)
                dispatchCompileEntries<
                    T_Entries,
                    T_entryIndex + 1u,
                    T_dimensionOffset + dimensions,
                    T_CompileValues...>(indices, visitor);
            else if constexpr(isCTypes<Values> && dimensions > 1u)
                dispatchCompileVector<
                    T_Entries,
                    T_entryIndex,
                    T_dimensionOffset,
                    Values,
                    0u,
                    0u,
                    std::index_sequence<>,
                    T_CompileValues...>(indices, visitor);
            else
                dispatchCompileScalar<T_Entries, T_entryIndex, T_dimensionOffset, Values, 0u, T_CompileValues...>(
                    indices,
                    visitor);
        }
    }

    /** @brief Call `visitor.template operator()<T_CompileValues...>()` with the compile-time values of a candidate.
     *
     * Every compile-time tunable of @p T_Space contributes one SelectedCompileValue, in declaration order.
     * @throws std::out_of_range if @p indices select no declared compile-time value.
     */
    template<typename T_Space, typename T_Visitor>
    void dispatchCompileValues(typename T_Space::Indices const& indices, T_Visitor&& visitor)
    {
        dispatchCompileEntries<typename T_Space::Entries, 0u, 0u>(indices, visitor);
    }

    /** Value of tunable @p T_name for a kernel argument: runtime values, or the selected compile-time value. */
    template<FixedString T_name, typename... T_CompileValues, typename T_Space>
    [[nodiscard]] auto valueFor(T_Space const& space, typename T_Space::Indices const& indices)
    {
        using Values = typename T_Space::Traits::template Entry<T_name>::ValuesType;
        if constexpr(isRVals<Values>)
        {
            return space.template runtimeValue<T_name>(indices);
        }
        else
        {
            using Selected = typename FindSelectedCompile<T_name, T_CompileValues...>::type;
            return launchValue<Selected>();
        }
    }

    /** Value of tunable @p T_name for a launch specification; compile-time values are passed by value. */
    template<FixedString T_name, typename... T_CompileValues, typename T_Space>
    [[nodiscard]] auto launchValueFor(T_Space const& space, typename T_Space::Indices const& indices)
    {
        using Values = typename T_Space::Traits::template Entry<T_name>::ValuesType;
        if constexpr(isRVals<Values>)
        {
            return valueFor<T_name, T_CompileValues...>(space, indices);
        }
        else
        {
            using Selected = typename FindSelectedCompile<T_name, T_CompileValues...>::type;
            if constexpr(isCVals<Values>)
                return Selected::value;
            else
                return launchValue<Selected>();
        }
    }

    /** @brief Select a launch candidate in the shape of the value it replaces.
     *
     * Tunables are declared without a launch spec, so their values are matched
     * to the FrameSpec or ThreadSpec passed to enqueue here: the dimension must
     * agree, and the index type is converted to the spec's index type.
     */
    template<FixedString T_name, typename... T_CompileValues, typename T_Space, typename T_Reference>
    [[nodiscard]] auto checkedLaunchValue(
        T_Space const& space,
        typename T_Space::Indices const& indices,
        T_Reference const&)
    {
        using Candidate = decltype(launchValueFor<T_name, T_CompileValues...>(space, indices));
        static_assert(
            matchesLaunchDimension<Candidate, T_Reference>,
            "Launch tunable candidates must have the same dimension as "
            "the FrameSpec or ThreadSpec passed to enqueue.");
        return toLaunchIndexType<T_Reference>(launchValueFor<T_name, T_CompileValues...>(space, indices));
    }

    template<typename T_Argument, typename... T_CompileValues, typename T_Space>
    [[nodiscard]] auto rebuildArgument(
        T_Space const& space,
        T_Argument const& argument,
        typename T_Space::Indices const& indices)
    {
        if constexpr(isMarkedTunable<T_Argument>)
            return valueFor<T_Argument::name, T_CompileValues...>(space, indices);
        else
            return argument;
    }

    /** The kernel bundle of a candidate: every tunable marker of @p prototype replaced by its selected value. */
    template<typename... T_CompileValues, typename T_Space, typename T_Bundle>
    [[nodiscard]] auto rebuildBundle(
        T_Space const& space,
        T_Bundle const& prototype,
        typename T_Space::Indices const& indices)
    {
        return alpaka::apply(
            [&space, &prototype, &indices](auto const&... arguments)
            {
                return alpaka::KernelBundle{
                    prototype.getKernelFn(),
                    rebuildArgument<std::remove_cvref_t<decltype(arguments)>, T_CompileValues...>(
                        space,
                        arguments,
                        indices)...};
            },
            prototype.getArgs());
    }

    /** @brief Invoke @p callable with the launch specification of a candidate.
     *
     * Launch tunables replace the values of @p prototypeLaunch; tuning thread
     * values of a FrameSpec launch first derives its ThreadSpec.
     */
    template<
        typename... T_CompileValues,
        typename T_Space,
        typename T_LaunchDevice,
        typename T_LaunchSpec,
        typename T_Bundle,
        typename T_Callable>
    decltype(auto) withLaunchSpec(
        T_Space const& space,
        T_LaunchDevice const& device,
        T_LaunchSpec const& prototypeLaunch,
        T_Bundle const& bundle,
        typename T_Space::Indices const& indices,
        T_Callable&& callable)
    {
        using Traits = typename T_Space::Traits;
        if constexpr(alpaka::onHost::isFrameSpec_v<std::remove_cvref_t<T_LaunchSpec>>)
        {
            auto const numFrames = [&]
            {
                if constexpr(Traits::template has<numFramesName>)
                    return checkedLaunchValue<numFramesName, T_CompileValues...>(
                        space,
                        indices,
                        prototypeLaunch.getNumFrames());
                else
                    return prototypeLaunch.getNumFrames();
            }();
            auto const frameExtent = [&]
            {
                if constexpr(Traits::template has<frameExtentName>)
                    return checkedLaunchValue<frameExtentName, T_CompileValues...>(
                        space,
                        indices,
                        prototypeLaunch.getFrameExtents());
                else
                    return prototypeLaunch.getFrameExtents();
            }();
            auto const frame
                = alpaka::onHost::FrameSpec{numFrames, frameExtent, std::remove_cvref_t<T_LaunchSpec>::getExecutor()};
            if constexpr(Traits::template has<numThreadsName> || Traits::template has<numBlocksName>)
            {
                auto const derived = deriveThreadSpec(device, frame, bundle);
                auto const blocks = [&]
                {
                    if constexpr(Traits::template has<numBlocksName>)
                        return checkedLaunchValue<numBlocksName, T_CompileValues...>(
                            space,
                            indices,
                            derived.getNumBlocks());
                    else
                        return derived.getNumBlocks();
                }();
                auto const threads = [&]
                {
                    if constexpr(Traits::template has<numThreadsName>)
                        return checkedLaunchValue<numThreadsName, T_CompileValues...>(
                            space,
                            indices,
                            derived.getNumThreads());
                    else
                        return derived.getNumThreads();
                }();
                auto const thread = alpaka::onHost::ThreadSpec{
                    blocks,
                    threads,
                    std::remove_cvref_t<decltype(derived)>::getExecutor()};
                return std::invoke(callable, thread);
            }
            else
            {
                return std::invoke(callable, frame);
            }
        }
        else if constexpr(alpaka::onHost::isThreadSpec_v<std::remove_cvref_t<T_LaunchSpec>>)
        {
            auto const blocks = [&]
            {
                if constexpr(Traits::template has<numBlocksName>)
                    return checkedLaunchValue<numBlocksName, T_CompileValues...>(
                        space,
                        indices,
                        prototypeLaunch.getNumBlocks());
                else
                    return prototypeLaunch.getNumBlocks();
            }();
            auto const threads = [&]
            {
                if constexpr(Traits::template has<numThreadsName>)
                    return checkedLaunchValue<numThreadsName, T_CompileValues...>(
                        space,
                        indices,
                        prototypeLaunch.getNumThreads());
                else
                    return prototypeLaunch.getNumThreads();
            }();
            auto const thread
                = alpaka::onHost::ThreadSpec{blocks, threads, std::remove_cvref_t<T_LaunchSpec>::getExecutor()};
            return std::invoke(callable, thread);
        }
        else
        {
            static_assert(
                alpaka::onHost::concepts::ThreadOrFrameSpec<std::remove_cvref_t<T_LaunchSpec>>,
                "alpakaTune::Tuner::enqueue requires "
                "alpaka::onHost::FrameSpec or ThreadSpec.");
        }
    }

    /** Whether @p device can execute @p bundle with @p spec: positive extents within its block, grid and
     * shared-memory limits. */
    template<typename T_LaunchDevice, typename T_Spec, typename T_Bundle>
    [[nodiscard]] auto hardwareLaunchLegal(T_LaunchDevice const& device, T_Spec const& spec, T_Bundle const& bundle)
        -> bool
    {
        if constexpr(alpaka::onHost::isFrameSpec_v<T_Spec>)
        {
            auto const extents = spec.getFrameExtents();
            auto const frames = spec.getNumFrames();
            std::size_t elements{1u};
            for(std::size_t d{}; d < ALPAKA_TYPEOF(extents)::dim(); ++d)
            {
                if(extents[d] <= 0 || frames[d] <= 0
                   || static_cast<std::size_t>(extents[d]) > std::numeric_limits<std::size_t>::max() / elements)
                    return false;
                elements *= static_cast<std::size_t>(extents[d]);
            }
            return hardwareLaunchLegal(device, deriveThreadSpec(device, spec, bundle), bundle);
        }
        else
        {
            auto const properties = device.getDeviceProperties();
            auto const threads = spec.getNumThreads();
            auto const blocks = spec.getNumBlocks();
            constexpr auto dimensions = ALPAKA_TYPEOF(threads)::dim();
            auto const threadLimits = properties.template getMaxThreadsPerBlock<dimensions>();
            auto const blockLimits = properties.template getMaxBlocksPerGrid<dimensions>();
            std::size_t threadProduct{1u}, blockProduct{1u};
            for(std::size_t d{}; d < dimensions; ++d)
            {
                if(threads[d] <= 0 || blocks[d] <= 0 || threads[d] > threadLimits[d] || blocks[d] > blockLimits[d])
                    return false;
                if(static_cast<std::size_t>(threads[d]) > properties.maxThreadsPerBlock / threadProduct
                   || static_cast<std::size_t>(blocks[d]) > properties.maxBlocksPerGrid / blockProduct)
                    return false;
                threadProduct *= static_cast<std::size_t>(threads[d]);
                blockProduct *= static_cast<std::size_t>(blocks[d]);
            }
            if constexpr(alpaka::isSeqExecutor(T_Spec::getExecutor()))
                if(threadProduct != 1u)
                    return false;
            return alpaka::onHost::getDynSharedMemBytes(spec, bundle) <= properties.sharedMemPerBlockBytes;
        }
    }

    /** @brief Legality of every candidate for one launch and kernel bundle on @p device.
     *
     * The returned constraint is bound to a ParameterSpace; it keeps copies of its inputs.
     */
    template<typename T_Space, typename T_LaunchDevice, typename T_LaunchSpec, typename T_Bundle>
    [[nodiscard]] auto makeLaunchConstraint(T_LaunchDevice device, T_LaunchSpec launch, T_Bundle bundle) ->
        typename T_Space::LaunchConstraint
    {
        return [device = std::move(device),
                launch = std::move(launch),
                prototype = std::move(bundle)](T_Space const& space, typename T_Space::Indices const& indices)
        {
            auto legal = false;
            dispatchCompileValues<T_Space>(
                indices,
                [&]<typename... T_CompileValues>()
                {
                    auto const candidateBundle = rebuildBundle<T_CompileValues...>(space, prototype, indices);
                    legal = withLaunchSpec<T_CompileValues...>(
                        space,
                        device,
                        launch,
                        candidateBundle,
                        indices,
                        [&](auto const& spec) { return hardwareLaunchLegal(device, spec, candidateBundle); });
                });
            return legal;
        };
    }
} // namespace alpakaTune::detail
