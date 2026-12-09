// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/peripherals/CandidateQueue.hpp"
#include "alpakaTune/core/tuner/Admission.hpp"
#include "alpakaTune/core/tuner/CandidateLedger.hpp"
#include "alpakaTune/core/tuner/ExecutionLog.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"
#include "alpakaTune/core/tuner/TuningProgress.hpp"
#include "alpakaTune/space/SpaceConfig.hpp"
#include "alpakaTune/store/RuntimeHistory.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alpakaTune::detail
{
    /** @brief Selects the candidate of every launch and decides when exploration completes.
     *
     * Exploration fills the queue of active candidates with admitted strategy
     * recommendations, or launches them directly without a queue. After
     * exploration, adaptive selection reuses the best known candidate and probes
     * known alternatives; fixed selection replays the winner.
     */
    class ExplorationScheduler
    {
    public:
        explicit ExplorationScheduler(std::uint64_t baseSeed) : m_baseSeed(baseSeed), m_random(0u)
        {
        }

        [[nodiscard]] auto random() noexcept -> std::mt19937_64&
        {
            return m_random;
        }

        /** The configured seed, or a nondeterministic one. */
        [[nodiscard]] auto baseSeed() const noexcept -> std::uint64_t
        {
            return m_baseSeed;
        }

        /** Seed of this tuning context, derived from the configured seed and the fingerprint. */
        [[nodiscard]] auto seed() const noexcept -> std::uint64_t
        {
            return m_seed;
        }

        /** The queue of active candidates; null without one or after exploration. */
        [[nodiscard]] auto queue() noexcept -> CandidateQueue*
        {
            return m_queue.get();
        }

        [[nodiscard]] auto queued(std::size_t candidate) const -> bool
        {
            return m_queue && m_queue->contains(candidate);
        }

        /** @brief Lazily bind persistence, histories, strategy, and optional queue. */
        template<typename T_Engine>
        void initialise(T_Engine& engine)
        {
            auto const& config = engine.config;
            auto& progress = engine.progress;
            auto& ledger = engine.ledger;
            if(progress.schedulingInitialised || progress.terminal)
                return;
            progress.schedulingInitialised = true;
            progress.tuningStarted = std::chrono::steady_clock::now();
            progress.startedAtUnixSeconds = TuningProgress::unixSecondsNow();
            m_seed = contextSeed(m_baseSeed, engine.identity.fingerprint());
            m_random.seed(m_seed);
            ledger.reset(engine.space.size(), runtimeHistoryOptions(config));
            auto const compactLoaded = engine.persistence.loadCompact(engine);
            auto const completeLoaded = engine.persistence.loadComplete(engine);
            auto const loaded = compactLoaded || completeLoaded;
            if(loaded
               && (config.exploration == ExplorationPolicy::online || config.selection == SelectionPolicy::adaptive))
                prepareOnlineRunWithLoadedHistory(engine);
            progress.loadedFromCache = loaded || engine.strategy.hasLoadedState();
            if(config.exploration == ExplorationPolicy::offline)
            {
                validateKnownCandidates(engine);
                if(!loaded || !ledger.best())
                    throw std::runtime_error{"Offline tuning requires a compatible history with at least one "
                                             "measured configuration."};
                progress.explorationComplete = true;
                progress.terminal = config.selection == SelectionPolicy::fixed;
                progress.bestCandidate = *ledger.best();
                progress.completionReason = TunerCompletionReason::offlineReplay;
                return;
            }
            if(engine.space.size() == 0u && engine.space.candidates().canExpand())
                expandSpace(engine);
            engine.strategy.create(engine, m_seed);
            if(config.queue && !config.queue->disable)
            {
                m_queue = std::make_unique<CandidateQueue>(
                    config.queue->noiseCancellationWindow,
                    config.queue->maxConsecutiveRuns,
                    false,
                    m_random);
                if(!engine.budget)
                    refill(engine);
                if(!engine.budget && progress.terminal && !ledger.best())
                    throw std::invalid_argument{
                        progress.completionReason == TunerCompletionReason::noValidConfiguration
                            ? "The tuning-space constraints rejected every candidate."
                            : "The strategy retry limit was reached before any candidate was accepted and "
                              "measured."};
                if(!engine.budget && !progress.terminal && m_queue->empty())
                    throw std::invalid_argument{"The tuning-space constraints rejected every candidate."};
            }
        }

        /** @brief Select an admitted candidate or a terminal winner replay. */
        template<typename T_Engine>
        [[nodiscard]] auto next(T_Engine& engine) -> CandidateQueue::Selection
        {
            auto const& progress = engine.progress;
            if(progress.explorationComplete && !progress.terminal)
                return nextKnownCandidate(engine);
            if(!m_queue)
                return nextDirectCandidate(engine);
            refill(engine);
            if(progress.explorationComplete && !progress.terminal)
                return nextKnownCandidate(engine);
            if(progress.terminal)
            {
                if(progress.bestCandidate == noCandidate)
                    throw std::logic_error{"No valid measured configuration is available to replay."};
                return CandidateQueue::Selection{progress.bestCandidate, false, false, false};
            }
            auto const selected = m_queue->next();
            if(selected)
                return *selected;
            throw std::logic_error{"The tuning scheduler has no admitted candidate."};
        }

        /** Count one launch toward the execution limit and the adaptive horizon. */
        template<typename T_Engine>
        void countExecution(T_Engine& engine)
        {
            ++engine.progress.executionCount;
            if(!engine.progress.explorationComplete && engine.config.selection == SelectionPolicy::adaptive)
                ++engine.progress.adaptiveHorizonExecutionCount;
        }

        /** Advance the probing of known alternatives after a launch that reused a known candidate. */
        template<typename T_Engine>
        void countReuse(T_Engine& engine, std::size_t candidate)
        {
            auto& progress = engine.progress;
            ++progress.reuseLaunchCount;
            if(progress.reuseLaunchCount % engine.config.adaptiveProbeInterval == 0u)
                progress.nextProbeCandidate = (candidate + 1u) % engine.space.size();
        }

        /** @brief Incorporate one timing or application-provided objective value. */
        template<typename T_Engine>
        void recordMetric(
            T_Engine& engine,
            std::size_t candidate,
            double value,
            bool beginActivation,
            bool endActivation)
        {
            auto const& config = engine.config;
            auto const& progress = engine.progress;
            auto& history = engine.ledger.history(candidate);
            if(progress.explorationComplete && config.selection == SelectionPolicy::adaptive)
            {
                history.reopen();
                history.beginActivation(false);
                static_cast<void>(history.record(value));
                history.retire(RuntimeCompletion::adaptiveVisit);
                engine.persistence.stage(engine, candidate, true);
                return;
            }
            if(beginActivation)
                history.beginActivation();
            static_cast<void>(history.record(value));
            if(config.selection == SelectionPolicy::fixed)
                retireByMannWhitneyIfWarranted(engine, candidate);
            if(config.selection == SelectionPolicy::adaptive && endActivation)
                history.retire(RuntimeCompletion::adaptiveVisit);
            auto const schedulingChanged = history.isFinished();
            auto const completedScore = history.statistics().estimate();
            if(schedulingChanged)
            {
                retireConfiguration(engine, candidate, completedScore);
                if(m_queue && !m_queue->retire(candidate))
                    throw std::logic_error{"The completed configuration was not active in the queue."};
                if(config.selection == SelectionPolicy::adaptive)
                    engine.ledger.unschedule(candidate);
            }
            if(!progress.explorationComplete && progress.executionLimitReached(config))
            {
                finishAtLimit(engine, TunerCompletionReason::maximumExecutions);
                return;
            }
            if(!progress.explorationComplete && progress.retiredConfigurationLimitReached(config))
            {
                finishAtLimit(engine, TunerCompletionReason::maximumRetiredConfigurations);
                return;
            }
            if(schedulingChanged && finishResolvedCatalog(engine))
                return;
            if(schedulingChanged && m_queue)
            {
                engine.admission.counters().consecutiveStrategyRetries = 0u;
                refill(engine);
            }
            if(progress.explorationComplete)
                return;
            if(config.selection == SelectionPolicy::fixed && !m_queue && allFixedCandidatesResolved(engine))
            {
                finish(engine);
                return;
            }
            engine.persistence.stage(engine, candidate, schedulingChanged);
        }

        /** @brief Retire @p candidate's record and let @p observedScore guide space refinement. */
        template<typename T_Engine>
        void retireConfiguration(T_Engine& engine, std::size_t candidate, double observedScore)
        {
            engine.progress.recordRetired(candidate, engine.ledger.history(candidate).statistics().estimate());
            m_refinementPending = engine.space.candidates().observe(candidate, observedScore) || m_refinementPending;
        }

        /** @brief Consume application validity decisions before selecting work. */
        template<typename T_Engine>
        void reconcileInvalidations(T_Engine& engine)
        {
            auto const invalidated = engine.ledger.consumeInvalidations();
            if(invalidated.empty())
                return;
            for(auto const candidate : invalidated)
                removeFromSchedulers(engine, candidate);
            rebuildBestAfterRemoval(engine);
            if(engine.budget)
                engine.budget->refreshIncumbent(engine);
            engine.persistence.write(engine);
        }

        /** @brief Reject a candidate whose preceding online launch has no metric. */
        template<typename T_Engine>
        void reconcileMissingMetric(T_Engine& engine, std::optional<PendingMetric> const& pending)
        {
            if(!pending)
                return;
            if(!pending->measure || !engine.ledger.userValid(pending->candidateIndex))
                return;
            if(engine.ledger.markMissingMetric(pending->candidateIndex))
            {
                removeFromSchedulers(engine, pending->candidateIndex);
                rebuildBestAfterRemoval(engine);
                if(engine.budget)
                    engine.budget->refreshIncumbent(engine);
            }
            if(!engine.budget && engine.config.selection == SelectionPolicy::fixed
               && allFixedCandidatesResolved(engine))
            {
                finish(engine);
                return;
            }
            engine.persistence.write(engine);
        }

        /** @brief Re-validates measured candidates after the launch values changed.
         *
         * The context is not restricted to launch values, so a measured candidate
         * may be illegal for the new values; it is rejected for the rest of the
         * context and the best remaining measured candidate replaces it. */
        template<typename T_Engine>
        void revalidateMeasuredCandidates(T_Engine& engine)
        {
            validateKnownCandidates(engine);
            auto& progress = engine.progress;
            if(engine.budget)
                engine.budget->refreshIncumbent(engine);
            else if(progress.bestCandidate != noCandidate && engine.ledger.rejected(progress.bestCandidate))
                progress.bestCandidate = engine.ledger.best().value_or(noCandidate);
        }

        /** @brief Start a new online run while retaining one timing history. */
        template<typename T_Engine>
        void prepareOnlineRunWithLoadedHistory(T_Engine& engine)
        {
            auto& ledger = engine.ledger;
            for(auto& history : ledger.histories())
                history.resetForNewRun();
            ledger.clearSchedule();
            ledger.clearRejections();
            ledger.clearLoadedFromHistory();
            engine.admission.counters() = AdmissionCounters{};
            engine.progress.resetForNewRun();
        }

        /** @brief Whether every legal fixed-mode candidate was admitted. */
        template<typename T_Engine>
        [[nodiscard]] auto allFixedCandidatesAdmitted(T_Engine& engine) -> bool
        {
            replenishResolvedSpace(engine);
            auto const& ledger = engine.ledger;
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
                if(!ledger.scheduled(candidate) && !ledger.rejected(candidate) && ledger.usable(candidate))
                    return false;
            return true;
        }

        /** @brief Whether every valid fixed-mode history has retired. */
        template<typename T_Engine>
        [[nodiscard]] auto allFixedCandidatesResolved(T_Engine& engine) -> bool
        {
            replenishResolvedSpace(engine);
            auto const& ledger = engine.ledger;
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
                if(!ledger.rejected(candidate) && ledger.usable(candidate) && !ledger.history(candidate).isFinished())
                    return false;
            return true;
        }

        /** Generate more candidates once a retired measurement asked for refinement. */
        template<typename T_Engine>
        void applySpaceFeedback(T_Engine& engine)
        {
            if(!m_refinementPending || engine.progress.explorationComplete
               || engine.config.exploration == ExplorationPolicy::offline)
                return;
            m_refinementPending = false;
            expandSpace(engine);
            static_cast<void>(finishResolvedCatalog(engine));
        }

        /** @brief End exploration with the best measured candidate. */
        template<typename T_Engine>
        void finish(T_Engine& engine)
        {
            auto const& ledger = engine.ledger;
            auto& progress = engine.progress;
            auto best = std::optional<std::size_t>{};
            auto bestSeconds = std::numeric_limits<double>::infinity();
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
            {
                if(ledger.rejected(candidate) || !ledger.usable(candidate))
                    continue;
                auto const statistics = ledger.history(candidate).statistics();
                if(statistics.sampleCount == 0u)
                    throw std::logic_error{"A candidate completed without a measured launch."};
                auto const seconds = statistics.estimate();
                if(seconds < bestSeconds)
                {
                    bestSeconds = seconds;
                    best = candidate;
                }
            }
            progress.bestCandidate = best.value_or(noCandidate);
            progress.explorationComplete = true;
            progress.terminal = engine.config.selection == SelectionPolicy::fixed || !best;
            clearQueue(engine);
            progress.completionReason
                = best ? spaceCompletionReason(engine) : TunerCompletionReason::noValidConfiguration;
            engine.persistence.write(engine);
        }

        /** @brief End exploration at an execution, retirement or budget limit. */
        template<typename T_Engine>
        void finishAtLimit(T_Engine& engine, TunerCompletionReason reason)
        {
            auto& progress = engine.progress;
            if(reason != TunerCompletionReason::maximumExecutions
               && reason != TunerCompletionReason::maximumRetiredConfigurations
               && reason != TunerCompletionReason::insufficientExpectedBenefit
               && reason != TunerCompletionReason::tuningOverheadBudget)
                throw std::logic_error{"Invalid completion-limit reason."};
            auto const best = engine.ledger.best();
            if(!best)
                throw std::logic_error{"The tuning completion limit was reached before "
                                       "any candidate was measured."};
            progress.bestCandidate = *best;
            progress.explorationComplete = true;
            progress.terminal = engine.config.selection == SelectionPolicy::fixed;
            progress.completionReason = reason;
            progress.executionBudgetReached = reason == TunerCompletionReason::maximumExecutions;
            clearQueue(engine);
            engine.persistence.write(engine);
        }

    private:
        /** @brief Refill vacancies, retrying rejected strategy recommendations.
         *
         * An accepted recommendation resets the retry streak. If active candidates
         * still exist, reaching the limit pauses refill until scheduler progress
         * changes the admission context. With an empty adaptive queue, a measured
         * history incumbent is reopened as a progress fallback; fixed mode instead
         * enters its terminal retry-limit state.
         */
        template<typename T_Engine>
        void refill(T_Engine& engine)
        {
            auto const& config = engine.config;
            auto& progress = engine.progress;
            auto& counters = engine.admission.counters();
            applySpaceFeedback(engine);
            if(!m_queue || progress.terminal || progress.explorationComplete)
                return;
            if(config.selection == SelectionPolicy::fixed && allFixedCandidatesResolved(engine))
            {
                finish(engine);
                return;
            }
            while(!m_queue->full())
            {
                if(config.selection == SelectionPolicy::fixed && allFixedCandidatesAdmitted(engine))
                {
                    // The proposals of this refill may have revealed the last open candidates as illegal.
                    if(m_queue->empty() && allFixedCandidatesResolved(engine))
                        finish(engine);
                    return;
                }
                if(counters.consecutiveStrategyRetries >= config.maximumConsecutiveStrategyRetries)
                {
                    if(m_queue->empty())
                    {
                        if(config.selection == SelectionPolicy::adaptive)
                        {
                            if(auto const fallback = prepareAdaptiveRetryFallback(engine))
                            {
                                if(!m_queue->insert(*fallback))
                                    throw std::logic_error{"The adaptive retry fallback could not enter the active "
                                                           "queue."};
                                return;
                            }
                        }
                        else
                        {
                            finishAtStrategyRetryLimit(engine);
                        }
                    }
                    return;
                }
                auto const recommendation = engine.strategy.recommend(engine);
                if(!recommendation)
                {
                    countStrategyRetry(engine);
                    continue;
                }
                if(recommendation->disposition == RecommendationDisposition::activeDuplicate)
                {
                    counters.consecutiveStrategyRetries = 0u;
                    return;
                }
                if(recommendation->discoveredIllegalCandidate)
                    continue;
                if(recommendation->disposition != RecommendationDisposition::scheduled)
                {
                    countStrategyRetry(engine);
                    continue;
                }
                counters.consecutiveStrategyRetries = 0u;
                if(!m_queue->insert(recommendation->candidate))
                    throw std::logic_error{"An admitted candidate could not enter the active queue."};
                return;
            }
        }

        template<typename T_Engine>
        void countStrategyRetry(T_Engine& engine)
        {
            auto& counters = engine.admission.counters();
            ++counters.consecutiveStrategyRetries;
            if(counters.consecutiveStrategyRetries == engine.config.maximumConsecutiveStrategyRetries)
                ++counters.strategyRetryLimitReached;
        }

        /** @brief Reopen the measured incumbent without ending adaptive tuning.
         *
         * This bounds synchronous strategy work when every proposal in one refill
         * attempt is rejected. The fallback remains a normal measured queue
         * activation, advances the adaptive horizon, and leaves the strategy active
         * for the next refill.
         */
        template<typename T_Engine>
        [[nodiscard]] auto prepareAdaptiveRetryFallback(T_Engine& engine) -> std::optional<std::size_t>
        {
            auto& ledger = engine.ledger;
            auto const best = ledger.best();
            if(!best)
                return std::nullopt;
            if(ledger.scheduled(*best) || ledger.rejected(*best) || !ledger.usable(*best))
                throw std::logic_error{"The adaptive retry fallback is not schedulable."};
            ledger.history(*best).reopen();
            ledger.schedule(*best);
            auto& counters = engine.admission.counters();
            counters.consecutiveStrategyRetries = 0u;
            ++counters.adaptiveRetryFallback;
            return best;
        }

        /** @brief Obtain one accepted strategy result without queue residency. */
        template<typename T_Engine>
        [[nodiscard]] auto nextDirectCandidate(T_Engine& engine) -> CandidateQueue::Selection
        {
            auto const& config = engine.config;
            auto const& progress = engine.progress;
            auto& counters = engine.admission.counters();
            while(!progress.explorationComplete)
            {
                applySpaceFeedback(engine);
                if(progress.explorationComplete)
                    break;
                if(config.selection == SelectionPolicy::fixed && allFixedCandidatesResolved(engine))
                {
                    finish(engine);
                    break;
                }
                if(counters.consecutiveStrategyRetries >= config.maximumConsecutiveStrategyRetries)
                {
                    if(config.selection == SelectionPolicy::adaptive)
                    {
                        if(auto const fallback = prepareAdaptiveRetryFallback(engine))
                            return {*fallback, true, true, true};
                    }
                    else
                    {
                        finishAtStrategyRetryLimit(engine);
                    }
                    break;
                }
                auto const recommendation = engine.strategy.recommend(engine);
                if(recommendation && recommendation->disposition == RecommendationDisposition::scheduled)
                {
                    counters.consecutiveStrategyRetries = 0u;
                    return {recommendation->candidate, true, true, true};
                }
                if(recommendation && recommendation->discoveredIllegalCandidate)
                    continue;
                countStrategyRetry(engine);
            }
            if(progress.bestCandidate == noCandidate)
                throw std::invalid_argument{"No valid measured configuration is available to launch."};
            if(!progress.terminal)
                return nextKnownCandidate(engine);
            return {progress.bestCandidate, false, false, false};
        }

        template<typename T_Engine>
        void validateKnownCandidates(T_Engine& engine)
        {
            auto& ledger = engine.ledger;
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
            {
                if(ledger.history(candidate).empty() || !ledger.usable(candidate) || ledger.rejected(candidate))
                    continue;
                if(!engine.space.legal(candidate))
                    ledger.reject(candidate);
            }
        }

        /** @brief Select the incumbent or a periodic measured known alternative. */
        template<typename T_Engine>
        [[nodiscard]] auto nextKnownCandidate(T_Engine& engine) -> CandidateQueue::Selection
        {
            auto& progress = engine.progress;
            auto const& ledger = engine.ledger;
            validateKnownCandidates(engine);
            auto const best = ledger.best();
            if(!best)
            {
                progress.terminal = true;
                progress.completionReason = TunerCompletionReason::noValidConfiguration;
                engine.persistence.write(engine);
                throw std::logic_error{"No valid measured configuration is available to launch."};
            }
            auto candidate = *best;
            auto const count = engine.space.size();
            if((progress.reuseLaunchCount + 1u) % engine.config.adaptiveProbeInterval == 0u)
            {
                for(std::size_t offset = 0u; offset < count; ++offset)
                {
                    auto const alternative = (progress.nextProbeCandidate + offset) % count;
                    if(alternative != *best && ledger.usable(alternative) && !ledger.rejected(alternative)
                       && !ledger.history(alternative).empty() && engine.space.legal(alternative))
                    {
                        candidate = alternative;
                        break;
                    }
                }
            }
            return {candidate, true, true, true};
        }

        template<typename T_Engine>
        void retireByMannWhitneyIfWarranted(T_Engine& engine, std::size_t candidate)
        {
            auto const& config = engine.config;
            if(!config.mannWhitneyEarlyStop)
                return;
            auto& history = engine.ledger.history(candidate);
            if(history.isFinished())
                return;
            auto const incumbent = engine.ledger.best();
            if(!incumbent || *incumbent == candidate)
                return;
            if(mannWhitneyUCompare(
                   history,
                   engine.ledger.history(*incumbent),
                   config.mannWhitneyMinimumSamples,
                   config.mannWhitneyAlpha)
               == RuntimeComparison::slower)
                history.retire(RuntimeCompletion::mannWhitneyU);
        }

        template<typename T_Engine>
        void finishAtStrategyRetryLimit(T_Engine& engine)
        {
            auto& progress = engine.progress;
            auto const& ledger = engine.ledger;
            if(auto const best = ledger.best())
            {
                progress.bestCandidate = *best;
                progress.completionReason = TunerCompletionReason::maximumConsecutiveStrategyRetries;
            }
            else
            {
                progress.bestCandidate = noCandidate;
                progress.completionReason = ledger.userInvalidatedCount() == 0u && ledger.missingMetricCount() == 0u
                                                ? TunerCompletionReason::maximumConsecutiveStrategyRetries
                                                : TunerCompletionReason::noValidConfiguration;
            }
            progress.explorationComplete = true;
            progress.terminal = engine.config.selection == SelectionPolicy::fixed || !ledger.best();
            clearQueue(engine);
            engine.persistence.write(engine);
        }

        template<typename T_Engine>
        void clearQueue(T_Engine& engine)
        {
            m_queue.reset();
            engine.ledger.clearSchedule();
            m_refinementPending = false;
        }

        template<typename T_Engine>
        void removeFromSchedulers(T_Engine& engine, std::size_t candidate)
        {
            if(engine.budget)
                engine.budget->forgetDirectCandidate(candidate);
            if(m_queue)
                static_cast<void>(m_queue->retire(candidate));
            if(engine.config.selection == SelectionPolicy::adaptive)
                engine.ledger.unschedule(candidate);
            engine.strategy.invalidated(engine, candidate);
        }

        template<typename T_Engine>
        void rebuildBestAfterRemoval(T_Engine& engine)
        {
            auto& progress = engine.progress;
            progress.bestImprovements.clear();
            progress.bestRetiredRuntime = std::numeric_limits<double>::infinity();
            if(auto const best = engine.ledger.best())
            {
                progress.bestRetiredRuntime = engine.ledger.history(*best).statistics().estimate();
                if(progress.terminal)
                    progress.bestCandidate = *best;
            }
            else if(progress.terminal)
            {
                progress.bestCandidate = noCandidate;
                progress.completionReason = TunerCompletionReason::noValidConfiguration;
            }
        }

        /** Generate further candidates around the four best measured ones. */
        template<typename T_Engine>
        void expandSpace(T_Engine& engine)
        {
            auto const& ledger = engine.ledger;
            auto ranked = std::vector<std::pair<double, std::size_t>>{};
            for(std::size_t id{}; id < ledger.size(); ++id)
                if(ledger.usable(id) && !ledger.history(id).empty())
                    ranked.emplace_back(ledger.history(id).statistics().estimate(), id);
            std::ranges::sort(ranked);
            auto best = std::vector<std::size_t>{};
            for(std::size_t i{}; i < std::min<std::size_t>(4u, ranked.size()); ++i)
                best.push_back(ranked[i].second);
            engine.space.expand(best);
            engine.ledger.grow(engine.space.size(), runtimeHistoryOptions(engine.config));
        }

        template<typename T_Engine>
        [[nodiscard]] auto finishResolvedCatalog(T_Engine& engine) -> bool
        {
            auto const& ledger = engine.ledger;
            auto const& candidates = engine.space.candidates();
            if(engine.progress.explorationComplete || !candidates.usesCandidateCatalog() || candidates.canExpand())
                return false;
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
                if(!ledger.rejected(candidate) && ledger.usable(candidate)
                   && (ledger.history(candidate).empty()
                       || (engine.config.selection == SelectionPolicy::fixed
                           && !ledger.history(candidate).isFinished())))
                    return false;
            finish(engine);
            return true;
        }

        template<typename T_Engine>
        void replenishResolvedSpace(T_Engine& engine)
        {
            auto const& ledger = engine.ledger;
            if(!engine.space.candidates().canExpand() || engine.progress.explorationComplete
               || engine.config.exploration == ExplorationPolicy::offline)
                return;
            for(std::size_t id{}; id < engine.space.size(); ++id)
                if(!ledger.rejected(id) && ledger.usable(id) && !ledger.history(id).isFinished())
                    return;
            expandSpace(engine);
        }

        template<typename T_Engine>
        [[nodiscard]] static auto spaceCompletionReason(T_Engine const& engine) -> TunerCompletionReason
        {
            switch(engine.space.candidates().state())
            {
            case SpaceState::candidateBudget:
                return TunerCompletionReason::candidateBudget;
            case SpaceState::plateau:
                return TunerCompletionReason::plateau;
            case SpaceState::stalled:
                return TunerCompletionReason::generationStalled;
            default:
                return TunerCompletionReason::allConfigurations;
            }
        }

        std::uint64_t m_baseSeed;
        std::uint64_t m_seed{};
        std::mt19937_64 m_random;
        std::unique_ptr<CandidateQueue> m_queue;
        /** A retired measurement asked the candidate space for refinement. */
        bool m_refinementPending{};
    };
} // namespace alpakaTune::detail
