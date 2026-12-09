// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/TuningMetric.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"
#include "alpakaTune/tunable/Tunables.hpp"

#include <alpaka/alpaka.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

/** @file
 * The identity of a tuning context: its fingerprint, workload key and bound launch types.
 */

namespace alpakaTune::detail
{
    /** Whether two launch specifications of one type carry the same values. */
    template<typename T_Spec>
    [[nodiscard]] auto sameLaunchValues(T_Spec const& lhs, T_Spec const& rhs) -> bool
    {
        if constexpr(alpaka::onHost::isFrameSpec_v<T_Spec>)
            return lhs.getNumFrames() == rhs.getNumFrames() && lhs.getFrameExtents() == rhs.getFrameExtents();
        else
            return lhs.getNumBlocks() == rhs.getNumBlocks() && lhs.getNumThreads() == rhs.getNumThreads();
    }

    /** @brief Type of a launch specification: frame or thread layout, vector
     * types (dimension, index type and compile-time extents) and executor.
     * Its runtime values are deliberately absent. */
    template<typename T_LaunchSpec>
    [[nodiscard]] auto launchDescription() -> std::string
    {
        using Spec = std::remove_cvref_t<T_LaunchSpec>;
        static_assert(
            alpaka::onHost::concepts::ThreadOrFrameSpec<Spec>,
            "alpakaTune::Tuner::enqueue requires "
            "alpaka::onHost::FrameSpec or ThreadSpec.");
        std::ostringstream description;
        if constexpr(alpaka::onHost::concepts::FrameSpec<Spec>)
            description << "FrameSpec{" << typeName<decltype(std::declval<Spec>().getNumFrames())>() << ','
                        << typeName<decltype(std::declval<Spec>().getFrameExtents())>();
        else
            description << "ThreadSpec{" << typeName<decltype(std::declval<Spec>().getNumBlocks())>() << ','
                        << typeName<decltype(std::declval<Spec>().getNumThreads())>();
        description << ", executor=" << printable(Spec::getExecutor()) << '}';
        return description.str();
    }

    template<typename T_Values, std::size_t T_index = 0u>
    void appendCValFingerprint(std::ostringstream& identity)
    {
        if constexpr(T_index < T_Values::size)
        {
            using Value = std::tuple_element_t<T_index, typename T_Values::Values>;
            if constexpr(isCVals<T_Values>)
                identity << printable(Value::value) << ',';
            else
                identity << printable(Value{}) << ',';
            appendCValFingerprint<T_Values, T_index + 1u>(identity);
        }
    }

    template<typename T_Entry>
    void appendTunableFingerprint(std::ostringstream& identity, T_Entry const& entry)
    {
        using Values = typename T_Entry::ValuesType;
        identity << entry.nameView() << '=';
        if constexpr(requires {
                         entry.values.minimum();
                         entry.values.maximum();
                         entry.values.step();
                     })
        {
            identity << "interval:" << printable(entry.values.minimum()) << ':' << printable(entry.values.maximum())
                     << ':' << printable(entry.values.step());
        }
        else if constexpr(isRVals<Values>)
        {
            for(auto const& value : entry.values.values())
                identity << printable(value) << ',';
        }
        else
        {
            appendCValFingerprint<Values>(identity);
        }
        if constexpr(isListedMdCandidates<Values>)
            identity << ":md-policy=listed";
        if constexpr(isAutomaticCandidates<Values>)
            identity << ":auto:" << entry.values.logarithmic() << ':' << entry.values.categorical() << ':'
                     << entry.values.alignment() << ":preferred="
                     << entry.values.preferredIndex().value_or(std::numeric_limits<std::size_t>::max());
        if constexpr(requires { entry.values.generator; })
            identity << ":dependent=" << typeName<decltype(entry.values.generator)>();
        identity << ';';
    }

    template<typename T_Restriction>
    void appendRestrictionFingerprint(std::ostringstream& identity, T_Restriction const&)
    {
        using Type = std::remove_cvref_t<T_Restriction>;
        identity << "restriction=" << Type::first.view();
        if constexpr(requires { Type::second; })
            identity << ':' << Type::second.view();
        identity << ':' << typeName<Type>() << '\n';
    }

    /** The tunables of @p space and the extent of its candidate set. */
    template<typename T_Space>
    void appendSpaceFingerprint(std::ostringstream& identity, T_Space const& space)
    {
        std::apply(
            [&identity](auto const&... entries) { (appendTunableFingerprint(identity, entries), ...); },
            space.tunables().entries());
        if(!space.usesCandidateCatalog())
            identity << "candidates=" << space.size() << '\n';
        else
            identity << "space-generator=1\n";
    }

    /** @brief Hash of everything that makes measurements of one tuner reusable by another.
     *
     * Launch values are not part of the identity, exactly like kernel argument
     * values: the problem size may live in either of them. See the "Tuning
     * context" documentation of makeTuner().
     */
    template<typename T_LaunchSpec, typename T_Bundle, typename T_Space, typename T_Context>
    [[nodiscard]] auto makeFingerprint(
        int schemaVersion,
        std::string const& deviceName,
        TuningMetricKind metricKind,
        std::string const& metricName,
        T_Context const& context,
        T_Space const& space) -> std::string
    {
        using BundleType = std::remove_cvref_t<T_Bundle>;
        std::ostringstream identity;
        identity << "schema=" << schemaVersion << '\n';
        identity << "kernel=" << typeName<typename BundleType::KernelFn>() << '\n';
        identity << "bundle=" << typeName<BundleType>() << '\n';
        identity << "device=" << deviceName << '\n';
        identity << "metric=" << tuningMetricKindName(metricKind) << ':' << metricName << '\n';
        identity << "executor=" << printable(std::remove_cvref_t<T_LaunchSpec>::getExecutor()) << '\n';
        identity << "launch=" << launchDescription<T_LaunchSpec>() << '\n';
        for(auto const& entry : contextNames(context))
            identity << "context=" << entry << '\n';
        appendSpaceFingerprint(identity, space);
        if constexpr(requires { space.tunables().restrictions(); })
        {
            std::apply(
                [&identity](auto const&... restrictions)
                { (appendRestrictionFingerprint(identity, restrictions), ...); },
                space.tunables().restrictions());
        }
        return hashFingerprint(identity.str());
    }

    /** Stable workload key excluding strategy, seed, budgets, and device.
     *
     * Only the hash is exposed. The spelling of the hashed text is frozen so
     * that the key of an existing history stays valid.
     */
    template<typename T_Space, typename T_Context>
    [[nodiscard]] auto workloadId(
        T_Space const& space,
        T_Context const& context,
        std::string const& kernelName,
        std::string const& launchSpecification,
        TuningMetricKind metricKind,
        std::string const& metricName) -> std::string
    {
        std::ostringstream identity;
        identity << "model-feature-schema=" << (space.usesCandidateCatalog() ? 2u : 1u) << '\n';
        identity << "kernel=" << kernelName << '\n';
        identity << "launch=" << launchSpecification << '\n';
        identity << "metric=" << tuningMetricKindName(metricKind) << ':' << metricName << '\n';
        for(auto const& entry : contextNames(context))
            identity << "context=" << entry << '\n';
        appendSpaceFingerprint(identity, space);
        return hashFingerprint(identity.str());
    }

    /** @brief The kernel, launch and argument types a tuner is bound to by its first enqueue. */
    class LaunchIdentity
    {
    public:
        /** @brief Bind the fingerprint of the first enqueue.
         * @throws std::logic_error if a later enqueue has another fingerprint.
         */
        void bind(std::string const& fingerprint, std::string kernelName, std::string launchSpecification)
        {
            if(m_fingerprint.empty())
            {
                m_fingerprint = fingerprint;
                m_kernelName = std::move(kernelName);
                m_launchSpecification = std::move(launchSpecification);
            }
            else if(m_fingerprint != fingerprint)
            {
                throw std::logic_error{"A tuner is bound to one kernel, argument and launch "
                                       "specification type."};
            }
        }

        /** @brief Bind the kernel bundle and queue types of a launch.
         *
         * @param rebindAllowed Whether other types may replace the bound ones, which a
         * terminal replay through the fast path permits.
         * @throws std::logic_error if other types are bound and rebinding is not allowed.
         */
        template<typename T_Queue, typename T_Bundle>
        void bindLaunchTypes(bool rebindAllowed)
        {
            auto signature = typeName<T_Bundle>() + "|" + typeName<T_Queue>();
            if(!m_launchTypes.empty())
            {
                if(m_launchTypes == signature)
                    return;
                if(!rebindAllowed)
                    throw std::logic_error{"A tuner is bound to one KernelBundle and queue type."};
            }
            m_launchTypes = std::move(signature);
        }

        /** @brief Records the launch values; true on the first call or a change. */
        template<typename T_Spec>
        [[nodiscard]] auto launchValuesChanged(T_Spec const& spec) -> bool
        {
            if(m_lastLaunch && sameLaunchValues(*static_cast<T_Spec const*>(m_lastLaunch.get()), spec))
                return false;
            m_lastLaunch = std::make_shared<T_Spec const>(spec);
            return true;
        }

        [[nodiscard]] auto fingerprint() const noexcept -> std::string const&
        {
            return m_fingerprint;
        }

        [[nodiscard]] auto kernelName() const noexcept -> std::string const&
        {
            return m_kernelName;
        }

        [[nodiscard]] auto launchSpecification() const noexcept -> std::string const&
        {
            return m_launchSpecification;
        }

    private:
        std::string m_fingerprint;
        std::string m_kernelName;
        std::string m_launchSpecification;
        std::string m_launchTypes;
        /** Most recent launch specification; its type is fixed by the context. */
        std::shared_ptr<void const> m_lastLaunch;
    };
} // namespace alpakaTune::detail
