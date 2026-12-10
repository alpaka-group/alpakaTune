// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/peripherals/BenefitBudget.hpp"
#include "alpakaTune/core/peripherals/CandidateQueue.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"
#include "alpakaTune/store/RuntimeHistory.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace alpakaTune::detail
{
    /** @brief Benefit-budgeted tuning: explores only while the expected savings exceed the tuning cost.
     *
     * Replaces the regular candidate selection and metric recording of a tuner
     * configured with TunerConfig::budget. After exploration, adaptive selection
     * runs periodic health checks of the incumbent; a detected drift starts a new
     * epoch in which earlier measurements serve as priors only.
     */
    class BudgetController
    {
    public:
        explicit BudgetController(BudgetConfig config) : m_budget(config)
        {
        }

        [[nodiscard]] auto budget() noexcept -> BenefitBudget&
        {
            return m_budget;
        }

        [[nodiscard]] auto budget() const noexcept -> BenefitBudget const&
        {
            return m_budget;
        }

        /** The measured candidate with the lowest median in the current epoch. */
        [[nodiscard]] auto incumbent() const noexcept -> std::optional<std::size_t>
        {
            return m_incumbent;
        }

        [[nodiscard]] auto incumbentMedian() const -> double
        {
            return m_statistics.at(*m_incumbent).median;
        }

        [[nodiscard]] auto stoppingReason() const noexcept -> std::optional<TunerCompletionReason>
        {
            return m_stoppingReason;
        }

        [[nodiscard]] auto purpose() const noexcept -> LaunchPurpose
        {
            return m_purpose;
        }

        void setPurpose(LaunchPurpose purpose) noexcept
        {
            m_purpose = purpose;
        }

        /** Whether a drift started an epoch whose challengers remain to be measured. */
        [[nodiscard]] auto epochChanged() const noexcept -> bool
        {
            return m_epochChanged;
        }

        /** Launch count at which adaptive selection checks the incumbent next. */
        [[nodiscard]] auto nextCheck() const noexcept -> std::uint64_t
        {
            return m_nextCheck;
        }

        /** @brief Revise future work without reopening completed exploration. */
        void setRemainingLaunches(std::uint64_t launches) noexcept
        {
            m_budget.remaining = launches;
            m_nextCheck = m_budget.launches;
        }

        /** Identity of the launch types the budget context is bound to; null before the first launch. */
        [[nodiscard]] auto contextTag() const noexcept -> void const*
        {
            return m_contextTag;
        }

        void bindContextTag(void const* tag) noexcept
        {
            m_contextTag = tag;
        }

        /** Host cost of the latest launch, charged once its custom metric arrives. */
        [[nodiscard]] auto pendingHostCost() const noexcept -> double
        {
            return m_pendingHostCost;
        }

        void addPendingHostCost(double seconds) noexcept
        {
            m_pendingHostCost += seconds;
        }

        /** Incumbent median when the latest launch started; infinite without an incumbent. */
        [[nodiscard]] auto pendingIncumbent() const noexcept -> double
        {
            return m_pendingIncumbent;
        }

        void stagePendingCost(double hostCost, double incumbent) noexcept
        {
            m_pendingHostCost = hostCost;
            m_pendingIncumbent = incumbent;
        }

        /** Start budgeting once the first launch bound the tuning context. */
        template<typename T_Engine>
        void start(T_Engine& engine)
        {
            ensureStorage(engine);
            m_coldStart = !engine.ledger.best().has_value();
            refreshIncumbent(engine);
            m_nextCheck = m_budget.policy.checkInterval;
            if(m_incumbent)
                m_checkReference = m_statistics[*m_incumbent];
        }

        template<typename T_Engine>
        void refreshIncumbent(T_Engine& engine)
        {
            auto const& ledger = engine.ledger;
            m_incumbent.reset();
            auto estimate = std::numeric_limits<double>::infinity();
            ensureStorage(engine);
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
                if(ledger.usable(candidate) && !ledger.rejected(candidate) && !ledger.history(candidate).empty()
                   && m_epochFresh[candidate] && m_statistics[candidate].median < estimate)
                {
                    estimate = m_statistics[candidate].median;
                    m_incumbent = candidate;
                }
            if(m_incumbent)
            {
                ensureStorage(engine);
                m_budget.establishBaseline(m_statistics[*m_incumbent].median);
                engine.progress.bestCandidate = *m_incumbent;
            }
        }

        /** Whether admission must reject @p candidate because measuring it does not pay off. */
        template<typename T_Engine>
        [[nodiscard]] auto rejects(T_Engine& engine, std::size_t candidate) -> bool
        {
            return m_incumbent && !worthwhile(engine, candidate);
        }

        /** Forget @p candidate as the next candidate launched without a queue. */
        void forgetDirectCandidate(std::size_t candidate) noexcept
        {
            if(m_directCandidate == candidate)
                m_directCandidate.reset();
        }

        /** Select the candidate of the next launch and the purpose of that launch. */
        template<typename T_Engine>
        auto next(T_Engine& engine) -> CandidateQueue::Selection
        {
            auto const& config = engine.config;
            auto& progress = engine.progress;
            auto& scheduler = engine.scheduler;
            auto* queue = scheduler.queue();
            ensureStorage(engine);
            auto active = [&] { return queue ? !queue->empty() : m_directCandidate.has_value(); };
            auto const proposalCost = m_budget.costEstimate + m_budget.policy.measurementCostHintSeconds.value_or(0.0);

            if(m_incumbent && !progress.explorationComplete && progress.executionLimitReached(config))
                finishExploration(engine, TunerCompletionReason::maximumExecutions);
            if(m_incumbent && !progress.explorationComplete && progress.retiredConfigurationLimitReached(config))
                finishExploration(engine, TunerCompletionReason::maximumRetiredConfigurations);
            if(m_incumbent && !progress.explorationComplete && m_budget.remaining == 0u)
                finishExploration(engine, TunerCompletionReason::insufficientExpectedBenefit);
            if(m_coldStart && m_bootstrapSamples < 3u && active() && !progress.explorationComplete)
                return selectActivation(engine);
            if(m_incumbent && !progress.explorationComplete && !m_budget.affordable(proposalCost))
                finishExploration(engine, TunerCompletionReason::tuningOverheadBudget);

            // Health checks run only during adaptive reuse and never reopen
            // exploration.
            if(progress.explorationComplete)
            {
                if(!m_incumbent)
                    throw std::logic_error{"No valid measured configuration is available to launch."};
                if(config.selection == SelectionPolicy::adaptive && m_budget.launches >= m_nextCheck)
                {
                    m_nextCheck = m_budget.launches + m_budget.policy.checkInterval;
                    if(m_budget.affordable(estimatedCost(engine, *m_incumbent)))
                    {
                        m_purpose = LaunchPurpose::healthCheck;
                        return {*m_incumbent, true, true, true};
                    }
                }
                if(config.selection == SelectionPolicy::adaptive && m_epochChanged)
                {
                    if(auto const challenger = bestChallenger(engine))
                    {
                        m_purpose = LaunchPurpose::experiment;
                        return {*challenger, true, true, true};
                    }
                    m_epochChanged = false;
                }
                m_purpose = LaunchPurpose::production;
                return {*m_incumbent, false, false, false};
            }
            if(active())
            {
                if(queue && !queue->full() && m_incumbent && unseenWorthwhile(engine))
                {
                    auto proposal = engine.strategy.recommend(engine);
                    if(proposal && proposal->disposition == RecommendationDisposition::scheduled)
                        static_cast<void>(queue->insert(proposal->candidate));
                }
                auto selected = selectActivation(engine);
                if(!m_incumbent || worthwhile(engine, selected.candidateIndex))
                    return selected;
                retire(engine, selected.candidateIndex);
                // Retry at most once per resident slot; no strategy work on production.
                while(active())
                {
                    selected = selectActivation(engine);
                    if(worthwhile(engine, selected.candidateIndex))
                        return selected;
                    retire(engine, selected.candidateIndex);
                }
            }
            // Resolve measured uncertainty before spending on another proposal.
            if(auto const challenger = m_incumbent ? bestChallenger(engine) : std::nullopt)
            {
                engine.ledger.history(*challenger).reopen();
                if(queue)
                    static_cast<void>(queue->insert(*challenger));
                else
                    m_directCandidate = challenger;
                engine.ledger.schedule(*challenger);
                return selectActivation(engine);
            }
            if(m_incumbent && !unseenWorthwhile(engine))
            {
                finishExploration(engine, TunerCompletionReason::insufficientExpectedBenefit);
                return next(engine);
            }
            scheduler.applySpaceFeedback(engine);
            ensureStorage(engine);
            if(progress.explorationComplete)
                return next(engine);
            for(std::size_t attempt = 0u; attempt < config.maximumConsecutiveStrategyRetries;)
            {
                auto const proposal = engine.strategy.recommend(engine);
                if(!proposal || !proposal->discoveredIllegalCandidate)
                    ++attempt;
                if(proposal && proposal->disposition == RecommendationDisposition::scheduled)
                {
                    if(queue)
                        static_cast<void>(queue->insert(proposal->candidate));
                    else
                        m_directCandidate = proposal->candidate;
                    return selectActivation(engine);
                }
                // Proposal processing itself is charged by the caller; stop when all
                // candidates have resolved rather than synthesizing a different proposal.
                if(config.selection == SelectionPolicy::fixed && scheduler.allFixedCandidatesResolved(engine))
                {
                    scheduler.finish(engine);
                    return next(engine);
                }
            }
            if(!m_incumbent)
                throw std::invalid_argument{"No valid configuration could be admitted."};
            finishExploration(engine, TunerCompletionReason::insufficientExpectedBenefit);
            return next(engine);
        }

        /** Incorporate one measured metric value of @p candidate. */
        template<typename T_Engine>
        void recordMetric(T_Engine& engine, std::size_t candidate, double value)
        {
            auto const& config = engine.config;
            ensureStorage(engine);
            auto const oldBest
                = m_incumbent ? m_statistics[*m_incumbent].median : std::numeric_limits<double>::infinity();
            auto& history = engine.ledger.history(candidate);
            if(!m_epochFresh[candidate])
            {
                auto samples = std::array{value};
                history.restoreCompleted(samples);
                m_epochFresh[candidate] = true;
            }
            else
            {
                history.reopen();
                history.beginActivation(false);
                static_cast<void>(history.record(value));
                history.retire(RuntimeCompletion::adaptiveVisit);
            }
            m_statistics[candidate] = history.statistics();
            ++m_budget.measurements;
            ++m_visitSamples[candidate];
            if(m_coldStart && m_bootstrapSamples < 3u)
                ++m_bootstrapSamples;
            if(m_purpose == LaunchPurpose::healthCheck)
                checkDrift(candidate, value, history);
            refreshIncumbent(engine);
            // The application may have invalidated this launch before submitting its metric. Without another
            // measured candidate there is no incumbent to compare with; the next enqueue consumes the
            // invalidation and removes the candidate from scheduling.
            if(!m_incumbent)
                return;
            if(m_statistics[*m_incumbent].median < oldBest)
                m_budget.unimprovedProposals = 0u;
            else if(m_purpose == LaunchPurpose::experiment && candidate != *m_incumbent)
                ++m_budget.unimprovedProposals;
            if(config.mannWhitneyEarlyStop && candidate != *m_incumbent
               && mannWhitneyUCompare(
                      history,
                      engine.ledger.history(*m_incumbent),
                      config.mannWhitneyMinimumSamples,
                      config.mannWhitneyAlpha)
                      == RuntimeComparison::slower)
                m_inferior[candidate] = true;
            auto const bootstrapFinished = m_coldStart && m_bootstrapSamples >= 3u;
            if(bootstrapFinished || m_inferior[candidate]
               || (!m_coldStart && m_visitSamples[candidate] >= sampleLimit(config)))
            {
                retire(engine, candidate);
                if(!engine.progress.explorationComplete)
                    engine.scheduler.retireConfiguration(engine, candidate, history.statistics().median);
                if(bootstrapFinished)
                {
                    m_coldStart = false;
                    m_checkReference = m_statistics[*m_incumbent];
                }
            }
            if(m_checkReference.acceptedSampleCount == 0u)
                m_checkReference = m_statistics[*m_incumbent];
            engine.persistence.stage(engine, candidate, true);
        }

    private:
        template<typename T_Engine>
        void ensureStorage(T_Engine& engine)
        {
            auto const count = engine.space.size();
            auto const oldSize = m_statistics.size();
            m_statistics.resize(count);
            m_inferior.resize(count, false);
            m_epochFresh.resize(count, true);
            m_visitSamples.resize(count, 0u);
            m_warmups.resize(count, 0u);
            for(auto candidate = oldSize; candidate < count; ++candidate)
                m_statistics[candidate] = engine.ledger.history(candidate).statistics();
        }

        [[nodiscard]] static auto sampleLimit(TunerConfig const& config) -> std::size_t
        {
            return config.selection == SelectionPolicy::fixed ? config.runsPerCandidate : config.historyWindowSize;
        }

        [[nodiscard]] static auto activationLaunches(TunerConfig const& config) -> std::uint64_t
        {
            if(config.queue && !config.queue->disable)
                return static_cast<std::uint64_t>(config.queue->maxConsecutiveRuns);
            return 1u;
        }

        template<typename T_Engine>
        [[nodiscard]] auto estimatedCost(T_Engine& engine, std::size_t candidate) const -> double
        {
            auto cost = m_budget.costEstimate;
            if(m_incumbent && !engine.ledger.history(candidate).empty())
                cost += std::max(0.0, m_statistics[candidate].median - m_statistics[*m_incumbent].median);
            return cost + m_budget.policy.measurementCostHintSeconds.value_or(0.0);
        }

        template<typename T_Engine>
        [[nodiscard]] auto candidateGain(T_Engine& engine, std::size_t candidate) const -> double
        {
            auto const& best = m_statistics[*m_incumbent];
            if(!m_epochFresh[candidate])
            {
                auto prior = m_statistics[candidate];
                prior.acceptedSampleCount = 1u;
                prior.standardDeviation = std::max(best.median, prior.median) * 0.5;
                return BenefitBudget::expectedGain(best, prior);
            }
            return engine.ledger.history(candidate).empty()
                       ? m_budget.unseenGain(best.median)
                       : BenefitBudget::expectedGain(best, m_statistics[candidate]);
        }

        template<typename T_Engine>
        [[nodiscard]] auto worthwhile(T_Engine& engine, std::size_t candidate) -> bool
        {
            ensureStorage(engine);
            if(m_inferior[candidate]
               || (!engine.ledger.history(candidate).empty()
                   && m_visitSamples[candidate] >= sampleLimit(engine.config)))
                return false;
            auto const activation = activationLaunches(engine.config);
            return m_budget.worthwhile(
                candidateGain(engine, candidate),
                estimatedCost(engine, candidate) * static_cast<double>(activation),
                activation);
        }

        /** Whether measuring one more unseen candidate pays off against the incumbent. */
        template<typename T_Engine>
        [[nodiscard]] auto unseenWorthwhile(T_Engine& engine) -> bool
        {
            auto const activation = activationLaunches(engine.config);
            return m_budget.worthwhile(
                m_budget.unseenGain(m_statistics[*m_incumbent].median),
                (m_budget.costEstimate + m_budget.policy.measurementCostHintSeconds.value_or(0.0))
                    * static_cast<double>(activation),
                activation);
        }

        /** The measured candidate other than the incumbent with the highest worthwhile expected gain. */
        template<typename T_Engine>
        [[nodiscard]] auto bestChallenger(T_Engine& engine) -> std::optional<std::size_t>
        {
            auto const& ledger = engine.ledger;
            auto challenger = std::optional<std::size_t>{};
            auto bestGain = 0.0;
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
                if(candidate != *m_incumbent && ledger.usable(candidate) && !ledger.rejected(candidate)
                   && !ledger.history(candidate).empty() && worthwhile(engine, candidate))
                {
                    auto const gain = candidateGain(engine, candidate);
                    if(gain > bestGain)
                    {
                        bestGain = gain;
                        challenger = candidate;
                    }
                }
            return challenger;
        }

        template<typename T_Engine>
        void finishExploration(T_Engine& engine, TunerCompletionReason reason)
        {
            m_stoppingReason = reason;
            m_directCandidate.reset();
            if(!engine.progress.explorationComplete)
                engine.scheduler.finishAtLimit(engine, reason);
        }

        template<typename T_Engine>
        void retire(T_Engine& engine, std::size_t candidate)
        {
            if(auto* queue = engine.scheduler.queue())
                static_cast<void>(queue->retire(candidate));
            if(m_directCandidate == candidate)
                m_directCandidate.reset();
            engine.ledger.unschedule(candidate);
        }

        /** A queued activation respects warmups and burst interleaving. */
        template<typename T_Engine>
        auto selectActivation(T_Engine& engine) -> CandidateQueue::Selection
        {
            auto* queue = engine.scheduler.queue();
            auto selected = queue ? *queue->next() : CandidateQueue::Selection{*m_directCandidate, false, true, true};
            auto const candidate = selected.candidateIndex;
            if(selected.beginActivation)
                m_warmups[candidate] = engine.config.queue->warmupRuns;
            if(m_coldStart && !m_incumbent && m_budget.remaining <= 1u)
                m_warmups[candidate] = 0u;
            if(m_warmups[candidate] > 0u)
            {
                --m_warmups[candidate];
                selected.measure = false;
                m_purpose = LaunchPurpose::warmup;
            }
            else
                m_purpose = LaunchPurpose::experiment;
            return selected;
        }

        /** Start a new epoch after two consecutive health-check samples outside the incumbent's interval. */
        void checkDrift(std::size_t candidate, double value, RuntimeHistory& history)
        {
            auto const& reference = m_checkReference;
            auto const low = reference.acceptedSampleCount >= 5u
                                 ? reference.confidenceLow
                                 : reference.median - 2.576 * BenefitBudget::uncertainty(reference);
            auto const high = reference.acceptedSampleCount >= 5u
                                  ? reference.confidenceHigh
                                  : reference.median + 2.576 * BenefitBudget::uncertainty(reference);
            m_driftSamples = value < low || value > high ? m_driftSamples + 1u : 0u;
            if(m_driftSamples >= 2u)
            {
                auto samples = std::array{m_lastDriftValue, value};
                history.restoreCompleted(samples);
                m_statistics[candidate] = history.statistics();
                std::fill(m_epochFresh.begin(), m_epochFresh.end(), false);
                m_epochFresh[candidate] = true;
                std::fill(m_inferior.begin(), m_inferior.end(), false);
                std::fill(m_visitSamples.begin(), m_visitSamples.end(), 0u);
                m_epochChanged = true;
                m_budget.unimprovedProposals = 0u;
                m_driftSamples = 0u;
                m_checkReference = m_statistics[candidate];
            }
            m_lastDriftValue = value;
        }

        BenefitBudget m_budget;
        std::optional<std::size_t> m_incumbent;
        /** Next candidate launched when the tuner has no queue. */
        std::optional<std::size_t> m_directCandidate;
        /** Per candidate: slower than the incumbent by Mann-Whitney U. */
        std::vector<bool> m_inferior;
        /** Per candidate: measurements in this visit. */
        std::vector<std::size_t> m_visitSamples;
        /** Per candidate: warm-up launches remaining in this activation. */
        std::vector<std::size_t> m_warmups;
        std::vector<RuntimeStatistics> m_statistics;
        /** Per candidate: measured in the current epoch. */
        std::vector<bool> m_epochFresh;
        std::optional<TunerCompletionReason> m_stoppingReason;
        std::uint64_t m_nextCheck{};
        std::size_t m_bootstrapSamples{};
        bool m_coldStart{};
        bool m_epochChanged{};
        double m_lastDriftValue{};
        std::size_t m_driftSamples{};
        RuntimeStatistics m_checkReference;
        LaunchPurpose m_purpose{LaunchPurpose::production};
        double m_pendingHostCost{};
        double m_pendingIncumbent{};
        void const* m_contextTag{};
    };
} // namespace alpakaTune::detail
