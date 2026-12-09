// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/store/RuntimeHistory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace alpakaTune::detail
{
    /** @brief Translate public configuration into per-candidate history policy. */
    [[nodiscard]] inline auto runtimeHistoryOptions(TunerConfig const& config) -> RuntimeHistoryOptions
    {
        auto const warmupRuns = config.queue && !config.queue->disable ? config.queue->warmupRuns : 0u;
        return {
            warmupRuns,
            config.minimumRunsPerCandidate,
            config.runsPerCandidate,
            config.ciCheckInterval,
            config.ciZScore,
            config.ciRelativeWidth,
            config.outlierMadScale,
            config.historyWindowSize,
            // Only online exploration measures a fixed record up to runsPerCandidate; an offline replay
            // restores its records and is not bound by that limit.
            config.selection == SelectionPolicy::fixed && config.exploration == ExplorationPolicy::online};
    }

    /** @brief Measurements and scheduling state of every candidate of one tuner.
     *
     * A candidate is usable unless the application invalidated it or withheld its
     * metric, and rejected when the tuning space or the launch forbids it. Scheduled
     * candidates are admitted for measurement.
     */
    class CandidateLedger
    {
    public:
        /** Discard every record and hold @p count candidates with empty histories. */
        void reset(std::size_t count, RuntimeHistoryOptions const& options)
        {
            m_histories.assign(count, RuntimeHistory{options});
            m_scheduled.assign(count, false);
            m_rejected.assign(count, false);
            m_userInvalidated.assign(count, false);
            m_missingMetric.assign(count, false);
            m_validity.clear();
            m_validity.reserve(count);
            for(std::size_t candidate = 0u; candidate < count; ++candidate)
                m_validity.push_back(makeValidityState());
            m_loadedFromHistory.assign(count, false);
            m_scheduledCount = 0u;
            m_rejectedCount = 0u;
            m_userInvalidatedCount = 0u;
            m_missingMetricCount = 0u;
        }

        /** Add empty records for candidates generated since the last call. */
        void grow(std::size_t count, RuntimeHistoryOptions const& options)
        {
            m_histories.resize(count, RuntimeHistory{options});
            m_scheduled.resize(count, false);
            m_rejected.resize(count, false);
            m_userInvalidated.resize(count, false);
            m_missingMetric.resize(count, false);
            m_loadedFromHistory.resize(count, false);
            while(m_validity.size() < count)
                m_validity.push_back(makeValidityState());
        }

        /** Number of recorded candidates; zero before the first launch. */
        [[nodiscard]] auto size() const noexcept -> std::size_t
        {
            return m_histories.size();
        }

        [[nodiscard]] auto empty() const noexcept -> bool
        {
            return m_histories.empty();
        }

        [[nodiscard]] auto history(std::size_t candidate) -> RuntimeHistory&
        {
            return m_histories.at(candidate);
        }

        [[nodiscard]] auto history(std::size_t candidate) const -> RuntimeHistory const&
        {
            return m_histories.at(candidate);
        }

        [[nodiscard]] auto histories() noexcept -> std::vector<RuntimeHistory>&
        {
            return m_histories;
        }

        [[nodiscard]] auto histories() const noexcept -> std::vector<RuntimeHistory> const&
        {
            return m_histories;
        }

        /** Whether the application has not invalidated @p candidate. */
        [[nodiscard]] auto userValid(std::size_t candidate) const noexcept -> bool
        {
            return m_validity.empty() || m_validity.at(candidate)->valid;
        }

        /** Whether every measured launch of @p candidate received its custom metric. */
        [[nodiscard]] auto metricAvailable(std::size_t candidate) const noexcept -> bool
        {
            return m_missingMetric.empty() || !m_missingMetric.at(candidate);
        }

        [[nodiscard]] auto usable(std::size_t candidate) const noexcept -> bool
        {
            return userValid(candidate) && metricAvailable(candidate);
        }

        /** Whether @p candidate is usable, not rejected and measured. */
        [[nodiscard]] auto measured(std::size_t candidate) const -> bool
        {
            return usable(candidate) && !m_rejected.at(candidate) && !m_histories.at(candidate).empty();
        }

        /** Number of usable, legal and measured candidates. */
        [[nodiscard]] auto measuredCount() const -> std::size_t
        {
            auto count = std::size_t{};
            for(std::size_t candidate = 0u; candidate < m_histories.size(); ++candidate)
                if(!m_rejected.empty() && measured(candidate))
                    ++count;
            return count;
        }

        /** The measured candidate with the lowest metric estimate. */
        [[nodiscard]] auto best() const -> std::optional<std::size_t>
        {
            auto best = std::optional<std::size_t>{};
            auto bestEstimate = std::numeric_limits<double>::infinity();
            for(std::size_t candidate = 0u; candidate < m_histories.size(); ++candidate)
            {
                if(!measured(candidate))
                    continue;
                auto const estimate = m_histories.at(candidate).statistics().estimate();
                if(estimate < bestEstimate)
                {
                    bestEstimate = estimate;
                    best = candidate;
                }
            }
            return best;
        }

        [[nodiscard]] auto rejected(std::size_t candidate) const -> bool
        {
            return m_rejected.at(candidate);
        }

        /** Mark @p candidate as forbidden by the tuning space or the launch. */
        void reject(std::size_t candidate)
        {
            m_rejected.at(candidate) = true;
            ++m_rejectedCount;
        }

        void clearRejections()
        {
            m_rejected.assign(m_histories.size(), false);
            m_rejectedCount = 0u;
        }

        [[nodiscard]] auto scheduled(std::size_t candidate) const -> bool
        {
            return m_scheduled.at(candidate);
        }

        void schedule(std::size_t candidate)
        {
            if(!m_scheduled.at(candidate))
            {
                m_scheduled.at(candidate) = true;
                ++m_scheduledCount;
            }
        }

        void unschedule(std::size_t candidate)
        {
            if(m_scheduled.at(candidate))
            {
                m_scheduled.at(candidate) = false;
                --m_scheduledCount;
            }
        }

        void clearSchedule()
        {
            m_scheduled.assign(m_histories.size(), false);
            m_scheduledCount = 0u;
        }

        [[nodiscard]] auto loadedFromHistory(std::size_t candidate) const -> bool
        {
            return m_loadedFromHistory.at(candidate);
        }

        void markLoadedFromHistory(std::size_t candidate)
        {
            m_loadedFromHistory.at(candidate) = true;
        }

        void clearLoadedFromHistory()
        {
            m_loadedFromHistory.assign(m_histories.size(), false);
        }

        /** @brief Record that a measured launch of @p candidate received no custom metric.
         * @return Whether the candidate was usable until now.
         */
        auto markMissingMetric(std::size_t candidate) -> bool
        {
            if(m_missingMetric.at(candidate))
                return false;
            m_missingMetric.at(candidate) = true;
            ++m_missingMetricCount;
            return true;
        }

        /** The handle through which the application invalidates @p candidate. */
        [[nodiscard]] auto validity(std::size_t candidate) const -> ConfigurationValidity
        {
            return ConfigurationValidity{m_validity.at(candidate)};
        }

        /** Whether the application changed a validity decision since the last consumeInvalidations(). */
        [[nodiscard]] auto invalidationsPending() const noexcept -> bool
        {
            return m_consumedValidityGeneration != *m_validityGeneration;
        }

        /** @brief Apply the application's new invalidations.
         * @return The candidates invalidated since the last call.
         */
        auto consumeInvalidations() -> std::vector<std::size_t>
        {
            auto invalidated = std::vector<std::size_t>{};
            if(!invalidationsPending())
                return invalidated;
            m_consumedValidityGeneration = *m_validityGeneration;
            for(std::size_t candidate = 0u; candidate < m_histories.size(); ++candidate)
            {
                auto& state = *m_validity.at(candidate);
                if(state.valid || m_userInvalidated.at(candidate))
                    continue;
                state.invalidationConsumed = true;
                m_userInvalidated.at(candidate) = true;
                ++m_userInvalidatedCount;
                invalidated.push_back(candidate);
            }
            return invalidated;
        }

        /** Restore the rejections and invalidations of a saved history; one flag per candidate. */
        void restoreFlags(
            std::vector<bool> rejected,
            std::vector<bool> userInvalidated,
            std::vector<bool> missingMetric)
        {
            m_rejected = std::move(rejected);
            m_rejectedCount = static_cast<std::size_t>(std::count(m_rejected.begin(), m_rejected.end(), true));
            m_userInvalidated = std::move(userInvalidated);
            m_userInvalidatedCount
                = static_cast<std::size_t>(std::count(m_userInvalidated.begin(), m_userInvalidated.end(), true));
            m_missingMetric = std::move(missingMetric);
            m_missingMetricCount
                = static_cast<std::size_t>(std::count(m_missingMetric.begin(), m_missingMetric.end(), true));
            for(std::size_t candidate = 0u; candidate < m_userInvalidated.size(); ++candidate)
            {
                if(!m_userInvalidated.at(candidate))
                    continue;
                m_validity.at(candidate)->valid = false;
                m_validity.at(candidate)->invalidationConsumed = true;
            }
        }

        [[nodiscard]] auto rejectedFlags() const noexcept -> std::vector<bool> const&
        {
            return m_rejected;
        }

        [[nodiscard]] auto userInvalidatedFlags() const noexcept -> std::vector<bool> const&
        {
            return m_userInvalidated;
        }

        [[nodiscard]] auto missingMetricFlags() const noexcept -> std::vector<bool> const&
        {
            return m_missingMetric;
        }

        [[nodiscard]] auto scheduledCount() const noexcept -> std::size_t
        {
            return m_scheduledCount;
        }

        [[nodiscard]] auto rejectedCount() const noexcept -> std::size_t
        {
            return m_rejectedCount;
        }

        [[nodiscard]] auto userInvalidatedCount() const noexcept -> std::size_t
        {
            return m_userInvalidatedCount;
        }

        [[nodiscard]] auto missingMetricCount() const noexcept -> std::size_t
        {
            return m_missingMetricCount;
        }

    private:
        auto makeValidityState() -> std::shared_ptr<ConfigurationValidityState>
        {
            auto state = std::make_shared<ConfigurationValidityState>();
            state->generation = m_validityGeneration;
            return state;
        }

        std::vector<RuntimeHistory> m_histories;
        std::vector<bool> m_scheduled;
        std::vector<bool> m_rejected;
        std::vector<bool> m_userInvalidated;
        std::vector<bool> m_missingMetric;
        std::vector<std::shared_ptr<ConfigurationValidityState>> m_validity;
        std::vector<bool> m_loadedFromHistory;
        std::size_t m_scheduledCount{};
        std::size_t m_rejectedCount{};
        std::size_t m_userInvalidatedCount{};
        std::size_t m_missingMetricCount{};
        /** Incremented by every validity decision of the application. */
        std::shared_ptr<std::uint64_t> m_validityGeneration{std::make_shared<std::uint64_t>(0u)};
        std::uint64_t m_consumedValidityGeneration{};
    };
} // namespace alpakaTune::detail
