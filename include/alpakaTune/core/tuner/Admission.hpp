// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/tuner/AdaptiveSchedule.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"

#include <cstddef>
#include <random>
#include <stdexcept>

namespace alpakaTune::detail
{
    /** How the recommendations of one run were admitted or rejected, see TunerInfo. */
    struct AdmissionCounters
    {
        std::size_t unseenAccepted{};
        std::size_t revisitAccepted{};
        std::size_t activeDuplicateAccepted{};
        std::size_t restrictionRejected{};
        std::size_t userInvalidatedRejected{};
        std::size_t missingMetricRejected{};
        std::size_t revisitRejected{};
        std::size_t scoreRejected{};
        /** Rejected recommendations since the last accepted one. */
        std::size_t consecutiveStrategyRetries{};
        std::size_t strategyRetryLimitReached{};
        std::size_t adaptiveRetryFallback{};
    };

    /** @brief The single admission path of every candidate a strategy recommends.
     *
     * Every recommendation first passes the mandatory tuning-space constraints.
     * Adaptive revisits then pass the optional horizon gates. An enabled queue
     * handles active duplicates only after both admission stages; without one,
     * an accepted recommendation is launched directly.
     */
    class AdmissionGate
    {
    public:
        [[nodiscard]] auto counters() noexcept -> AdmissionCounters&
        {
            return m_counters;
        }

        [[nodiscard]] auto counters() const noexcept -> AdmissionCounters const&
        {
            return m_counters;
        }

        /** Whether the latest admission marked its candidate as illegal for the first time. */
        [[nodiscard]] auto discoveredIllegalCandidate() const noexcept -> bool
        {
            return m_discoveredIllegalCandidate;
        }

        /** @brief Admit @p candidate for measurement or explain its rejection.
         *
         * An admitted candidate is scheduled in the ledger; an adaptive revisit reopens its history.
         */
        template<typename T_Engine>
        [[nodiscard]] auto admit(T_Engine& engine, std::size_t candidate) -> RecommendationDisposition
        {
            auto const& config = engine.config;
            auto& ledger = engine.ledger;
            m_discoveredIllegalCandidate = false;
            if(!ledger.userValid(candidate))
            {
                ++m_counters.userInvalidatedRejected;
                return RecommendationDisposition::userInvalidated;
            }
            if(!ledger.metricAvailable(candidate))
            {
                ++m_counters.missingMetricRejected;
                return RecommendationDisposition::metricUnavailable;
            }
            if(ledger.rejected(candidate))
            {
                ++m_counters.restrictionRejected;
                return RecommendationDisposition::restrictionRejected;
            }
            if(!engine.space.legal(candidate))
            {
                ledger.reject(candidate);
                ++m_counters.restrictionRejected;
                m_discoveredIllegalCandidate = true;
                return RecommendationDisposition::restrictionRejected;
            }

            if(engine.budget && engine.budget->rejects(engine, candidate))
                return RecommendationDisposition::budgetRejected;
            auto& history = ledger.history(candidate);
            auto const revisit = !history.empty();
            if(revisit && config.selection == SelectionPolicy::fixed && history.isFinished())
            {
                ++m_counters.revisitRejected;
                return RecommendationDisposition::revisitRejected;
            }
            if(revisit && config.selection == SelectionPolicy::adaptive && !engine.budget && config.horizon)
            {
                auto& random = engine.scheduler.random();
                auto const progress = engine.progress.adaptiveProgress(config);
                auto const revisitProbability
                    = normalizedLogisticAdmission(progress, config.revisitAdmissionSteepness);
                if(m_distribution(random) >= revisitProbability)
                {
                    ++m_counters.revisitRejected;
                    return RecommendationDisposition::revisitRejected;
                }
                auto const best = ledger.best();
                if(!best)
                    throw std::logic_error{"An adaptive revisit exists without a current best candidate."};
                auto const temperature
                    = adaptiveScoreTemperature(progress, config.scoreTemperatureStart, config.scoreTemperatureEnd);
                auto const scoreProbability = relativeScoreAdmission(
                    history.statistics().estimate(),
                    ledger.history(*best).statistics().estimate(),
                    temperature);
                if(m_distribution(random) >= scoreProbability)
                {
                    ++m_counters.scoreRejected;
                    return RecommendationDisposition::scoreRejected;
                }
            }
            if(engine.scheduler.queued(candidate))
            {
                ++m_counters.activeDuplicateAccepted;
                return RecommendationDisposition::activeDuplicate;
            }
            if(revisit && config.selection == SelectionPolicy::adaptive)
            {
                history.reopen();
                ++m_counters.revisitAccepted;
            }
            else if(!revisit)
            {
                ++m_counters.unseenAccepted;
            }
            ledger.schedule(candidate);
            return RecommendationDisposition::scheduled;
        }

    private:
        AdmissionCounters m_counters;
        std::uniform_real_distribution<double> m_distribution{0.0, 1.0};
        bool m_discoveredIllegalCandidate{};
    };
} // namespace alpakaTune::detail
