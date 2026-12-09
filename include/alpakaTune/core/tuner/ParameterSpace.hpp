// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/tuner/LaunchNames.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"
#include "alpakaTune/space/CandidateSpace.hpp"
#include "alpakaTune/space/SpaceConfig.hpp"
#include "alpakaTune/tunable/Tunables.hpp"

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace alpakaTune::detail
{
    /** The runtime value of a compile-time type candidate: a default-constructed object, or a CVec. */
    template<typename T>
    struct LaunchValue
    {
        [[nodiscard]] static constexpr auto get() -> T
        {
            return {};
        }
    };

    template<typename T, T... T_values>
    struct LaunchValue<std::integer_sequence<T, T_values...>>
    {
        [[nodiscard]] static constexpr auto get() -> alpaka::CVec<T, T_values...>
        {
            return {};
        }
    };

    template<typename T>
    [[nodiscard]] constexpr auto launchValue()
    {
        return LaunchValue<T>::get();
    }

    /** @brief The tuning dimensions of a tunable bundle and the candidates declared or generated in them.
     *
     * Maps candidate indices to the values of the tunables, applies their restrictions and dependent
     * domains, and describes the dimensions to strategies. A launch constraint, bound by the tuner, adds
     * the legality of a candidate for the launch it would be enqueued with.
     */
    template<typename T_Tunables>
    class ParameterSpace
    {
    public:
        using Traits = TunablesTraits<T_Tunables>;
        using Entries = typename Traits::EntriesType;
        static constexpr std::size_t dimensionCount = Traits::dimensionCount;
        using Indices = std::array<std::size_t, dimensionCount>;
        /** Whether a candidate can be launched with the currently bound launch; see setLaunchConstraint(). */
        using LaunchConstraint = std::function<bool(ParameterSpace const&, Indices const&)>;

        ParameterSpace(T_Tunables tunables, SpaceConfig const& config, std::uint64_t seed)
            : m_tunables(std::move(tunables))
        {
            initialiseDimensions(config, seed);
        }

        [[nodiscard]] auto tunables() const noexcept -> T_Tunables const&
        {
            return m_tunables;
        }

        /** Number of choices in each dimension; a vector tunable has one dimension per component. */
        [[nodiscard]] auto dimensionSizes() const noexcept -> std::vector<std::size_t> const&
        {
            return m_dimensionSizes;
        }

        [[nodiscard]] auto candidates() noexcept -> CandidateSpace<dimensionCount>&
        {
            return m_candidates;
        }

        [[nodiscard]] auto candidates() const noexcept -> CandidateSpace<dimensionCount> const&
        {
            return m_candidates;
        }

        /** Number of candidates: the Cartesian product, or the generated catalog so far. */
        [[nodiscard]] auto size() const -> std::size_t
        {
            return m_candidates.size();
        }

        [[nodiscard]] auto usesCandidateCatalog() const noexcept -> bool
        {
            return m_candidates.usesCandidateCatalog();
        }

        [[nodiscard]] auto indices(std::size_t candidate) const -> Indices
        {
            return m_candidates.indices(candidate);
        }

        /** @brief Invoke @p callable with the value that @p indices select for tunable @p T_name.
         *
         * Compile-time candidates are passed as their runtime value.
         */
        template<FixedString T_name, typename T_Callable>
        [[nodiscard]] auto withValue(Indices const& indices, T_Callable&& callable) const -> bool
        {
            using Entry = typename Traits::template Entry<T_name>;
            constexpr auto dimensionOffset = Traits::template dimensionOffset<T_name>;
            using Values = typename Entry::ValuesType;
            if constexpr(isRVals<Values>)
            {
                return static_cast<bool>(
                    std::invoke(std::forward<T_Callable>(callable), runtimeValue<T_name>(indices)));
            }
            else if constexpr(isCTypes<Values> && candidateDimensionCount<Values> > 1u)
            {
                return withCompileVectorValue<Values>(indices, dimensionOffset, std::forward<T_Callable>(callable));
            }
            else
            {
                return withCompileValue<Values>(indices[dimensionOffset], std::forward<T_Callable>(callable));
            }
        }

        /** Value that @p indices select for the runtime tunable @p T_name. */
        template<FixedString T_name>
        [[nodiscard]] auto runtimeValue(Indices const& indices) const
        {
            using Entry = typename Traits::template Entry<T_name>;
            constexpr auto dimensionOffset = Traits::template dimensionOffset<T_name>;
            using Values = typename Entry::ValuesType;
            static_assert(isRVals<Values>, "Only runtime tunables have a runtime value.");
            auto const& entry = std::get<Traits::template index<T_name>>(m_tunables.entries());
            if constexpr(alpaka::isVector_v<typename Values::value_type> && !isListedMdCandidates<Values>)
            {
                using Vector = typename Values::value_type;
                return Vector{
                    [&](auto dimension)
                    { return runtimeUniqueComponent(entry, dimension, indices[dimensionOffset + dimension]); }};
            }
            else
            {
                return entry.values.at(indices[dimensionOffset]);
            }
        }

        /** Whether @p indices satisfy every restriction of the tunable bundle. */
        [[nodiscard]] auto accepts(Indices const& indices) const -> bool
        {
            if constexpr(requires { m_tunables.restrictions(); })
            {
                return std::apply(
                    [this, &indices](auto const&... restrictions)
                    { return (restrictionAccepted(restrictions, indices) && ...); },
                    m_tunables.restrictions());
            }
            else
            {
                return true;
            }
        }

        /** @brief Bind the legality check of the launch that candidates are enqueued with.
         *
         * The constraint receives this space as an argument, so that it stays valid when the tuner moves.
         */
        void setLaunchConstraint(LaunchConstraint constraint)
        {
            m_launchConstraint = std::move(constraint);
        }

        /** Whether @p indices satisfy the restrictions and the bound launch constraint. */
        [[nodiscard]] auto legal(Indices const& indices) const -> bool
        {
            return accepts(indices) && (!m_launchConstraint || m_launchConstraint(*this, indices));
        }

        [[nodiscard]] auto legal(std::size_t candidate) const -> bool
        {
            return legal(indices(candidate));
        }

        /** Candidate indices mapped to [0, 1] per dimension. */
        [[nodiscard]] auto normalizedConfiguration(std::size_t candidate) const -> ParameterConfiguration
        {
            auto const selected = indices(candidate);
            auto configuration = ParameterConfiguration(dimensionCount, 0.0f);
            for(std::size_t dimension = 0u; dimension < dimensionCount; ++dimension)
            {
                auto const size = m_dimensionSizes[dimension];
                if(size > 1u)
                    configuration[dimension] = static_cast<float>(selected[dimension]) / static_cast<float>(size - 1u);
            }
            return configuration;
        }

        /** @brief The candidate of a normalized configuration.
         * @throws std::invalid_argument if the configuration names no registered candidate.
         */
        [[nodiscard]] auto candidateFor(ParameterConfiguration const& configuration) const -> std::size_t
        {
            validateParameterConfiguration(configuration, std::span{m_dimensionSizes});
            auto selected = Indices{};
            for(std::size_t dimension = 0u; dimension < dimensionCount; ++dimension)
            {
                auto const size = m_dimensionSizes[dimension];
                auto const coordinate = static_cast<long double>(configuration[dimension]);
                selected[dimension]
                    = size == 1u
                          ? 0u
                          : static_cast<std::size_t>(std::round(coordinate * static_cast<long double>(size - 1u)));
            }
            auto const candidate = m_candidates.find(selected);
            if(!candidate)
                throw std::invalid_argument{"The configuration is not a registered candidate."};
            return *candidate;
        }

        /** @brief Generate further legal candidates around @p best; see CandidateSpace::expand(). */
        void expand(std::span<std::size_t const> best)
        {
            m_candidates.expand(
                [this](Indices& indices, bool sampleGlobal)
                {
                    for(auto const& project : m_domainProjectors)
                        if(!project(*this, indices, sampleGlobal))
                            return false;
                    return true;
                },
                [this](Indices const& indices) { return legal(indices); },
                best);
        }

        /** Append one TuningDimension per dimension of the bundle to @p problem. */
        void appendDimensions(TuningProblem& problem) const
        {
            auto offset = std::size_t{};
            std::apply(
                [this, &problem, &offset](auto const&... entries)
                { (appendTuningDimensions(problem, offset, entries), ...); },
                m_tunables.entries());
        }

        /** @brief Check that every declared tunable occurs in @p prototype or replaces a launch value.
         * @throws std::invalid_argument otherwise.
         */
        template<typename T_Bundle>
        void validatePrototype(T_Bundle const& prototype) const
        {
            std::vector<std::string_view> markers;
            alpaka::apply(
                [&markers](auto const&... arguments) { (collectPrototypeMarker<decltype(arguments)>(markers), ...); },
                prototype.getArgs());
            std::apply(
                [&markers](auto const&... entries) { (validateTunableConsumed<decltype(entries)>(markers), ...); },
                m_tunables.entries());
        }

    private:
        using DomainProjector = std::function<bool(ParameterSpace const&, Indices&, bool)>;

        void initialiseDimensions(SpaceConfig const& config, std::uint64_t seed)
        {
            m_dimensionSizes.reserve(dimensionCount);
            std::apply(
                [this](auto const&... entries) { (appendEntryDimensions(entries), ...); },
                m_tunables.entries());
            m_candidates.initialise(m_dimensionSizes, Traits::generatesCandidates, Traits::enumerable, config, seed);
            initialiseDependencies();
            auto preferred = Indices{};
            auto categorical = std::array<bool, dimensionCount>{};
            bool hasPreferred{};
            std::apply(
                [&](auto const&... entries)
                {
                    (
                        [&]
                        {
                            using Entry = std::remove_cvref_t<decltype(entries)>;
                            using Values = typename Entry::ValuesType;
                            if constexpr(isAutomaticCandidates<Values>)
                            {
                                constexpr auto offset = Traits::template dimensionOffset<Entry::name>;
                                constexpr auto arity = candidateDimensionCount<Values>;
                                for(std::size_t d{}; d < arity; ++d)
                                    categorical[offset + d] = entries.values.categorical();
                                if constexpr(arity == 1u)
                                    if(auto value = entries.values.preferredIndex())
                                    {
                                        preferred[offset] = *value;
                                        hasPreferred = true;
                                    }
                            }
                        }(),
                        ...);
                },
                m_tunables.entries());
            m_candidates.setHints(preferred, hasPreferred, categorical);
        }

        template<typename T_Names, std::size_t T_parent = 0u, typename T_Function, typename... T_Args>
        auto invokeParents(Indices const& indices, T_Function&& function, T_Args const&... args) const -> bool
        {
            if constexpr(T_parent == std::tuple_size_v<T_Names>)
                return static_cast<bool>(std::invoke(std::forward<T_Function>(function), args...));
            else
            {
                using Name = std::tuple_element_t<T_parent, T_Names>;
                static_assert(Traits::template has<Name::name>, "A dependent domain refers to an undeclared parent.");
                return withValue<Name::name>(
                    indices,
                    [&](auto const& value)
                    {
                        return invokeParents<T_Names, T_parent + 1u>(
                            indices,
                            std::forward<T_Function>(function),
                            args...,
                            value);
                    });
            }
        }

        template<typename T_Entry>
        void appendDomainProjector(
            [[maybe_unused]] T_Entry const& entry,
            std::vector<std::vector<std::size_t>>& parents)
        {
            using Values = typename T_Entry::ValuesType;
            constexpr auto index = Traits::template index<T_Entry::name>;
            constexpr auto offset = Traits::template dimensionOffset<T_Entry::name>;
            constexpr auto arity = candidateDimensionCount<Values>;
            if constexpr(requires { typename Values::ParentNames; })
            {
                using Names = typename Values::ParentNames;
                [&]<std::size_t... I>(std::index_sequence<I...>)
                {
                    (parents[index].push_back(Traits::template index<std::tuple_element_t<I, Names>::name>), ...);
                }(std::make_index_sequence<std::tuple_size_v<Names>>{});
            }
            m_domainProjectors.emplace_back(
                [](ParameterSpace const& self, Indices& indices, bool sampleGlobal)
                {
                    auto const& entry = std::get<Traits::template index<T_Entry::name>>(self.m_tunables.entries());
                    if constexpr(isAutomaticCandidates<Values> && arity == 1u)
                    {
                        auto projected = entry.values.project(indices[offset], sampleGlobal);
                        if(!projected)
                            return false;
                        indices[offset] = *projected;
                    }
                    if constexpr(isAutomaticCandidates<Values>)
                    {
                        if(entry.values.alignment() > 1u)
                        {
                            auto aligned = self.template withValue<T_Entry::name>(
                                indices,
                                [&](auto const& value)
                                {
                                    auto check = [&](auto const& scalar)
                                    {
                                        using Scalar = std::remove_cvref_t<decltype(scalar)>;
                                        if constexpr(std::integral<Scalar>)
                                            return static_cast<long double>(scalar) / entry.values.alignment()
                                                   == std::floor(
                                                       static_cast<long double>(scalar) / entry.values.alignment());
                                        else
                                            return false;
                                    };
                                    if constexpr(alpaka::isVector_v<std::remove_cvref_t<decltype(value)>>)
                                    {
                                        for(std::size_t d{}; d < arity; ++d)
                                            if(!check(value[d]))
                                                return false;
                                        return true;
                                    }
                                    else
                                        return check(value);
                                });
                            if(!aligned)
                                return false;
                        }
                    }
                    if constexpr(requires { typename Values::ParentNames; })
                    {
                        static_assert(
                            arity == 1u && isRVals<Values>,
                            "Dependent domains currently require a scalar runtime child.");
                        using Names = typename Values::ParentNames;
                        return self.template invokeParents<Names>(
                            indices,
                            [&](auto const&... values)
                            {
                                auto const allowed = std::invoke(entry.values.generator, values...);
                                auto const selected = entry.values.at(indices[offset]);
                                if(allowed.indexOf(selected))
                                    return true;
                                if(allowed.size() == 0u)
                                    return false;
                                auto const replacement
                                    = entry.values.indexOf(allowed.at(indices[offset] % allowed.size()));
                                if(!replacement)
                                    return false;
                                auto const projected = entry.values.project(*replacement);
                                if(!projected || !allowed.indexOf(entry.values.at(*projected)))
                                    return false;
                                indices[offset] = *projected;
                                return true;
                            });
                    }
                    return true;
                });
        }

        /** Order the domain projectors so that every parent domain is projected before its children. */
        void initialiseDependencies()
        {
            auto parents = std::vector<std::vector<std::size_t>>(Traits::size);
            std::apply(
                [&](auto const&... entries) { (appendDomainProjector(entries, parents), ...); },
                m_tunables.entries());
            auto unsorted = std::move(m_domainProjectors);
            auto marks = std::vector<unsigned>(Traits::size);
            auto visit = [&](auto&& self, std::size_t index) -> void
            {
                if(marks[index] == 2u)
                    return;
                if(marks[index] == 1u)
                    throw std::invalid_argument{"Dependent tuning domains form a cycle."};
                marks[index] = 1u;
                for(auto parent : parents[index])
                    self(self, parent);
                marks[index] = 2u;
                m_domainProjectors.push_back(std::move(unsorted[index]));
            };
            for(std::size_t index{}; index < Traits::size; ++index)
                visit(visit, index);
        }

        /** Numeric value of one choice, or nullopt for types and other non-numeric choices. */
        template<typename T_Value>
        [[nodiscard]] static auto numericChoiceValue(T_Value const& value, std::size_t component)
            -> std::optional<float>
        {
            using Type = std::remove_cvref_t<T_Value>;
            auto convert = [](auto const& scalar) -> std::optional<float>
            {
                using Scalar = std::remove_cvref_t<decltype(scalar)>;
                if constexpr(std::is_arithmetic_v<Scalar> || std::is_enum_v<Scalar>)
                {
                    auto const converted = static_cast<float>(scalar);
                    if(std::isfinite(converted))
                        return converted;
                }
                return std::nullopt;
            };
            if constexpr(alpaka::isVector_v<Type>)
                return convert(value[component]);
            else
            {
                static_cast<void>(component);
                return convert(value);
            }
        }

        template<typename T_Entry>
        void appendTuningDimensions(TuningProblem& problem, std::size_t& offset, T_Entry const& entry) const
        {
            using Values = typename T_Entry::ValuesType;
            constexpr auto arity = candidateDimensionCount<Values>;
            auto kind = []
            {
                if constexpr(isReservedLaunchName<T_Entry::name>)
                    return TuningDimensionKind::launch;
                else if constexpr(isListedMdCandidates<Values>)
                    return TuningDimensionKind::categorical;
                else if constexpr(isRVals<Values>)
                    return TuningDimensionKind::runtime;
                else if constexpr(isCVals<Values>)
                    return TuningDimensionKind::compileTime;
                else
                    return TuningDimensionKind::categorical;
            }();
            if constexpr(isAutomaticCandidates<Values> && !isReservedLaunchName<T_Entry::name>)
                if(entry.values.categorical())
                    kind = TuningDimensionKind::categorical;
            for(std::size_t component = 0u; component < arity; ++component)
            {
                auto dimension = TuningDimension{
                    .name = std::string{T_Entry::nameView()},
                    .kind = kind,
                    .cardinality = m_dimensionSizes.at(offset + component),
                    .componentIndex = component,
                    .vectorArity = arity,
                    .concreteValues = {}};
                auto const listed = dimension.cardinality <= TuningDimension::maximumListedValues;
                if(listed)
                    dimension.concreteValues.reserve(dimension.cardinality);
                for(std::size_t candidate = 0u; candidate < (listed ? dimension.cardinality : 0u); ++candidate)
                {
                    auto indices = Indices{};
                    indices[offset + component] = candidate;
                    auto numeric = std::optional<float>{};
                    if constexpr(!isListedMdCandidates<Values>)
                        static_cast<void>(withValue<T_Entry::name>(
                            indices,
                            [&numeric, component](auto const& value)
                            {
                                numeric = numericChoiceValue(value, component);
                                return true;
                            }));
                    if(!numeric)
                    {
                        dimension.concreteValues.clear();
                        break;
                    }
                    dimension.concreteValues.push_back(*numeric);
                }
                problem.dimensions.push_back(std::move(dimension));
            }
            offset += arity;
        }

        template<typename T_Entry>
        void appendEntryDimensions(T_Entry const& entry)
        {
            using Values = typename T_Entry::ValuesType;
            if constexpr(isRVals<Values>)
            {
                if constexpr(alpaka::isVector_v<typename Values::value_type> && !isListedMdCandidates<Values>)
                    appendRuntimeVectorDimensions(entry, std::make_index_sequence<candidateDimensionCount<Values>>{});
                else
                    m_dimensionSizes.push_back(entrySize(entry));
            }
            else if constexpr(isCTypes<Values> && candidateDimensionCount<Values> > 1u)
            {
                appendCompileVectorDimensions<Values>(std::make_index_sequence<candidateDimensionCount<Values>>{});
            }
            else
            {
                m_dimensionSizes.push_back(entrySize(entry));
            }
        }

        template<typename T_Entry, std::size_t... T_dimension>
        void appendRuntimeVectorDimensions(T_Entry const& entry, std::index_sequence<T_dimension...>)
        {
            (m_dimensionSizes.push_back(runtimeUniqueComponentCount(entry, T_dimension)), ...);
        }

        template<typename T_Values, std::size_t... T_dimension>
        void appendCompileVectorDimensions(std::index_sequence<T_dimension...>)
        {
            (m_dimensionSizes.push_back(compileUniqueComponentCount<T_Values, T_dimension>()), ...);
        }

        template<typename T_Entry>
        static auto runtimeUniqueComponentCount(T_Entry const& entry, std::size_t dimension) -> std::size_t
        {
            auto count = std::size_t{};
            auto const& values = entry.values.values();
            for(std::size_t candidate = 0u; candidate < values.size(); ++candidate)
            {
                auto duplicate = false;
                for(std::size_t previous = 0u; previous < candidate; ++previous)
                    if(values.at(previous)[dimension] == values.at(candidate)[dimension])
                        duplicate = true;
                if(!duplicate)
                    ++count;
            }
            return count;
        }

        template<typename T_Entry>
        static auto runtimeUniqueComponent(T_Entry const& entry, std::size_t dimension, std::size_t uniqueIndex)
        {
            auto unique = std::size_t{};
            auto const& values = entry.values.values();
            for(std::size_t candidate = 0u; candidate < values.size(); ++candidate)
            {
                auto duplicate = false;
                for(std::size_t previous = 0u; previous < candidate; ++previous)
                    if(values.at(previous)[dimension] == values.at(candidate)[dimension])
                        duplicate = true;
                if(!duplicate)
                {
                    if(unique == uniqueIndex)
                        return values.at(candidate)[dimension];
                    ++unique;
                }
            }
            throw std::out_of_range{"A runtime vector component index is out of range."};
        }

        template<typename T_Entry>
        static auto entrySize(T_Entry const& entry) -> std::size_t
        {
            using Values = typename T_Entry::ValuesType;
            if constexpr(isRVals<Values>)
                return entry.values.size();
            else
                return Values::size;
        }

        template<typename T_Values, std::size_t T_dimension = 0u>
        [[nodiscard]] static auto compileVectorComponentAtRuntime(
            std::size_t selectedIndex,
            std::size_t requestedDimension)
            -> decltype(compileVectorComponent<std::tuple_element_t<0u, typename T_Values::Values>, 0u>())
        {
            if constexpr(T_dimension < candidateDimensionCount<T_Values>)
            {
                if(requestedDimension == T_dimension)
                    return compileUniqueComponentAtRuntime<T_Values, T_dimension>(selectedIndex);
                return compileVectorComponentAtRuntime<T_Values, T_dimension + 1u>(selectedIndex, requestedDimension);
            }
            else
            {
                throw std::out_of_range{"A compile-time vector dimension is out of range."};
            }
        }

        template<typename T_Values, std::size_t T_dimension, std::size_t T_uniqueIndex = 0u>
        [[nodiscard]] static auto compileUniqueComponentAtRuntime(std::size_t selectedIndex)
            -> decltype(compileVectorComponent<std::tuple_element_t<0u, typename T_Values::Values>, T_dimension>())
        {
            if constexpr(T_uniqueIndex < compileUniqueComponentCount<T_Values, T_dimension>())
            {
                if(selectedIndex == T_uniqueIndex)
                    return compileUniqueComponent<T_Values, T_dimension, T_uniqueIndex>();
                return compileUniqueComponentAtRuntime<T_Values, T_dimension, T_uniqueIndex + 1u>(selectedIndex);
            }
            else
            {
                throw std::out_of_range{"A compile-time vector component index is out of range."};
            }
        }

        template<typename T_Values, typename T_Callable>
        [[nodiscard]] static auto withCompileVectorValue(
            Indices const& indices,
            std::size_t dimensionOffset,
            T_Callable&& callable) -> bool
        {
            using Prototype = std::tuple_element_t<0u, typename T_Values::Values>;
            using Scalar = decltype(compileVectorComponent<Prototype, 0u>());
            constexpr auto dimensions = candidateDimensionCount<T_Values>;
            auto const value = alpaka::Vec<Scalar, dimensions>{
                [&](auto dimension)
                {
                    return compileVectorComponentAtRuntime<T_Values>(indices[dimensionOffset + dimension], dimension);
                }};
            return static_cast<bool>(std::invoke(std::forward<T_Callable>(callable), value));
        }

        template<typename T_Values, std::size_t T_valueIndex = 0u, typename T_Callable>
        [[nodiscard]] static auto withCompileValue(std::size_t selectedIndex, T_Callable&& callable) -> bool
        {
            if constexpr(T_valueIndex < T_Values::size)
            {
                if(selectedIndex == T_valueIndex)
                {
                    using Value = std::tuple_element_t<T_valueIndex, typename T_Values::Values>;
                    if constexpr(isCVals<T_Values>)
                        return static_cast<bool>(std::invoke(std::forward<T_Callable>(callable), Value::value));
                    else
                        return static_cast<bool>(
                            std::invoke(std::forward<T_Callable>(callable), launchValue<Value>()));
                }
                return withCompileValue<T_Values, T_valueIndex + 1u>(
                    selectedIndex,
                    std::forward<T_Callable>(callable));
            }
            throw std::out_of_range{"The compile-time candidate index is outside its tuning dimension."};
        }

        template<typename T_Restriction>
        [[nodiscard]] auto restrictionAccepted(T_Restriction const& restriction, Indices const& indices) const -> bool
        {
            if constexpr(requires { T_Restriction::second; })
            {
                return withValue<T_Restriction::first>(
                    indices,
                    [this, &restriction, &indices](auto const& firstValue)
                    {
                        return withValue<T_Restriction::second>(
                            indices,
                            [&restriction, &firstValue](auto const& secondValue)
                            { return restriction.accepts(firstValue, secondValue); });
                    });
            }
            else
            {
                return withValue<T_Restriction::first>(
                    indices,
                    [&restriction](auto const& value) { return restriction.accepts(value); });
            }
        }

        template<typename T_Argument>
        static void collectPrototypeMarker(std::vector<std::string_view>& markers)
        {
            using CleanArgument = std::remove_cvref_t<T_Argument>;
            if constexpr(isMarkedTunable<CleanArgument>)
                markers.push_back(CleanArgument::name.view());
        }

        template<typename T_Entry>
        static void validateTunableConsumed(std::vector<std::string_view> const& markers)
        {
            using CleanEntry = std::remove_cvref_t<T_Entry>;
            auto const consumed
                = isReservedLaunchName<CleanEntry::name>
                  || std::find(markers.begin(), markers.end(), CleanEntry::nameView()) != markers.end();
            if(!consumed)
                throw std::invalid_argument{"Every declared tunable must occur in the KernelBundle or be a "
                                            "reserved launch tunable."};
        }

        T_Tunables m_tunables;
        std::vector<std::size_t> m_dimensionSizes;
        CandidateSpace<dimensionCount> m_candidates;
        /** Projects indices into dependent and aligned domains, parents first. */
        std::vector<DomainProjector> m_domainProjectors;
        LaunchConstraint m_launchConstraint;
    };
} // namespace alpakaTune::detail
