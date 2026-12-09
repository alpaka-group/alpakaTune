// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/Persistence.hpp"
#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/TuningMetric.hpp"
#include "alpakaTune/core/tuner/Admission.hpp"
#include "alpakaTune/core/tuner/CandidateLedger.hpp"
#include "alpakaTune/core/tuner/ConfigurationCodec.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"
#include "alpakaTune/core/tuner/TuningProgress.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace alpakaTune::detail
{
    /** Schema of the complete history. The executor is part of the launch identity: histories
     * produced before that identity was persisted must not be reused by a newer tuner. */
    inline constexpr int completeHistorySchemaVersion = 13;

    [[nodiscard]] inline auto completionReasonFromName(std::string_view name) -> TunerCompletionReason
    {
        if(name == "insufficient_expected_benefit")
            return TunerCompletionReason::insufficientExpectedBenefit;
        if(name == "tuning_overhead_budget")
            return TunerCompletionReason::tuningOverheadBudget;
        if(name == "all_configurations")
            return TunerCompletionReason::allConfigurations;
        if(name == "offline_replay")
            return TunerCompletionReason::offlineReplay;
        if(name == "maximum_executions")
            return TunerCompletionReason::maximumExecutions;
        if(name == "maximum_retired_configurations")
            return TunerCompletionReason::maximumRetiredConfigurations;
        if(name == "maximum_consecutive_strategy_retries")
            return TunerCompletionReason::maximumConsecutiveStrategyRetries;
        if(name == "candidate_budget")
            return TunerCompletionReason::candidateBudget;
        if(name == "plateau")
            return TunerCompletionReason::plateau;
        if(name == "generation_stalled")
            return TunerCompletionReason::generationStalled;
        if(name == "no_valid_configuration")
            return TunerCompletionReason::noValidConfiguration;
        return TunerCompletionReason::none;
    }

    /** @brief Loads and stages the compact and the complete history of one tuning context.
     *
     * The compact history keeps one summary per measured configuration; the
     * complete history keeps every sample, the run state and its metadata. Both
     * are staged in memory after measurements and written by their stores at
     * shutdown. Without JSON support nothing is loaded or staged.
     */
    class HistoryPersistence
    {
    public:
        HistoryPersistence(
            std::shared_ptr<HistoryStore> history,
            std::shared_ptr<CompleteHistoryStore> completeHistory)
            : m_history(std::move(history))
            , m_completeHistory(std::move(completeHistory))
        {
        }

        /** @brief Restore the summaries of the compact history.
         * @return Whether a measured candidate was restored.
         */
        template<typename T_Engine>
        [[nodiscard]] auto loadCompact(T_Engine& engine) -> bool
        {
#if ALPAKA_TUNE_HAS_JSON
            auto& ledger = engine.ledger;
            auto& progress = engine.progress;
            auto const& fingerprint = engine.identity.fingerprint();
            auto staged = m_history->stagedCache(fingerprint);
            auto store = nlohmann::json{};
            auto const* cachePointer = staged.get();
            auto stagedCache = cachePointer != nullptr;
            if(cachePointer == nullptr)
            {
                if(!m_history->file || !m_history->readFile)
                    return false;
                std::lock_guard lock{m_history->mutex};
                auto const& path = *m_history->file;
                if(!std::filesystem::exists(path))
                    return false;
                std::ifstream input{path};
                if(!(input >> store) || !store.contains("contexts") || !store["contexts"].is_object())
                    throw std::runtime_error{"The alpakaTune compact history is invalid."};
                if(store.value("schema_version", 0) != historySchemaVersion)
                    throw std::runtime_error{"The alpakaTune compact history uses an incompatible schema."};
                if(!store["contexts"].contains(fingerprint))
                    return false;
                cachePointer = &store["contexts"][fingerprint];
            }
            auto const& cache = *cachePointer;
            if(!restoreSpace(engine, cache))
                return false;
            auto restored = std::vector<std::tuple<std::size_t, double, std::size_t>>{};
            try
            {
                if(!sameMetric(engine, cache.at("metric")))
                    return false;
                auto const& records = stagedCache ? cache.at("records") : cache.at("configurations");
                if(stagedCache ? !records.is_object() : !records.is_array())
                    return false;
                restored.reserve(records.size());
                for(auto const& record : records)
                {
                    auto const candidate = candidateForCompactConfiguration(engine.space, record.at("configuration"));
                    if(!candidate)
                        return false;
                    restored.emplace_back(
                        *candidate,
                        record.at("median_metric_value").template get<double>(),
                        record.at("measurement_count").template get<std::size_t>());
                }
                engine.strategy.offerLoadedState(parsedStrategyState(engine, cache));
            }
            catch(std::exception const&)
            {
                return false;
            }
            auto restoredCount = std::size_t{};
            for(auto const& [candidate, median, count] : restored)
            {
                if(ledger.loadedFromHistory(candidate))
                    continue;
                ledger.history(candidate).restoreSummary(median, count);
                ledger.markLoadedFromHistory(candidate);
                ++restoredCount;
            }
            if(restoredCount == 0u)
                return false;
            progress.retiredConfigurationCount = restoredCount;
            ledger.clearSchedule();
            if(engine.config.selection == SelectionPolicy::fixed)
                for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
                    if(!ledger.history(candidate).empty())
                        ledger.schedule(candidate);
            auto const best = ledger.best();
            if(!best)
                return false;
            progress.bestCandidate = *best;
            progress.bestRetiredRuntime = ledger.history(*best).statistics().estimate();
            return true;
#else
            static_cast<void>(engine);
            return false;
#endif
        }

        /** @brief Restore samples, run state and admission counters of the complete history.
         * @return Whether a measured candidate was restored.
         */
        template<typename T_Engine>
        [[nodiscard]] auto loadComplete(T_Engine& engine) -> bool
        {
#if ALPAKA_TUNE_HAS_JSON
            auto const& config = engine.config;
            auto& ledger = engine.ledger;
            auto& progress = engine.progress;
            auto const& fingerprint = engine.identity.fingerprint();
            auto const candidateCount = engine.space.size();
            auto staged = m_completeHistory->stagedCache(completeHistorySchemaVersion, fingerprint);
            auto store = nlohmann::json{};
            auto const* cachePointer = staged.get();
            if(cachePointer == nullptr)
            {
                if(!m_completeHistory->file || !m_completeHistory->readFile)
                    return false;
                std::lock_guard lock{m_completeHistory->mutex};
                auto const& path = *m_completeHistory->file;
                if(!std::filesystem::exists(path))
                    return false;
                std::ifstream input{path};
                if(!(input >> store) || !store.contains("contexts") || !store["contexts"].is_object())
                    throw std::runtime_error{"The alpakaTune complete history is invalid."};
                if(store.value("schema_version", 0) != completeHistorySchemaVersion)
                    throw std::runtime_error{"The alpakaTune complete history uses an incompatible "
                                             "schema; fresh histories are required."};
                if(!store["contexts"].contains(fingerprint))
                    return false;
                cachePointer = &store["contexts"][fingerprint];
            }
            auto const& cache = *cachePointer;
            if(!restoreSpace(engine, cache))
                return false;
            if(cache.value("fingerprint", "") != fingerprint)
                return false;
            if(cache.value("candidate_count", std::size_t{}) != candidateCount)
                return false;
            auto const completionReason
                = completionReasonFromName(cache.value("completion_reason", std::string{"none"}));
            auto const storedExecutionCount = cache.value("execution_count", std::size_t{});
            auto measuredCount = static_cast<std::size_t>(std::count_if(
                ledger.histories().begin(),
                ledger.histories().end(),
                [](auto const& history) { return !history.empty(); }));
            try
            {
                if(!sameMetric(engine, cache.at("metadata").at("metric")))
                    return false;
                auto const& storedHistories = cache.at("candidate_samples");
                if(!storedHistories.is_array() || storedHistories.size() != candidateCount)
                    return false;
                auto rejected = cache.at("rejected_candidates").template get<std::vector<bool>>();
                auto userInvalidated = cache.at("user_invalidated_candidates").template get<std::vector<bool>>();
                auto missingMetric = cache.at("missing_metric_candidates").template get<std::vector<bool>>();
                if(rejected.size() != candidateCount || userInvalidated.size() != candidateCount
                   || missingMetric.size() != candidateCount)
                    return false;
                for(std::size_t candidate = 0u; candidate < candidateCount; ++candidate)
                {
                    auto const samples = storedHistories.at(candidate).template get<std::vector<double>>();
                    if(rejected.at(candidate))
                    {
                        if(!samples.empty() || ledger.loadedFromHistory(candidate))
                            return false;
                        continue;
                    }
                    if(samples.empty())
                        continue;
                    if(!ledger.loadedFromHistory(candidate))
                    {
                        ledger.history(candidate).restoreCompleted(samples);
                        ++measuredCount;
                    }
                }
                if(measuredCount == 0u)
                    return false;
                ledger.restoreFlags(std::move(rejected), std::move(userInvalidated), std::move(missingMetric));
                ledger.clearSchedule();
                if(config.selection == SelectionPolicy::fixed)
                    for(std::size_t candidate = 0u; candidate < candidateCount; ++candidate)
                        if(!ledger.rejected(candidate) && ledger.usable(candidate)
                           && !ledger.history(candidate).empty())
                            ledger.schedule(candidate);

                progress.retiredConfigurationCount
                    = std::max(measuredCount, cache.value("retired_configuration_count", measuredCount));
                if(auto const admission = cache.find("admission"); admission != cache.end() && admission->is_object())
                    restoreAdmission(engine.admission.counters(), *admission);
                progress.bestImprovements.clear();
            }
            catch(std::exception const&)
            {
                return false;
            }
            auto const best = ledger.best();
            if(!best)
                return false;
            progress.bestCandidate = *best;
            progress.bestRetiredRuntime = ledger.history(*best).statistics().estimate();
            progress.executionCount = storedExecutionCount;
            progress.startedAtUnixSeconds = cache.value("started_at_unix_seconds", 0.0);
            engine.strategy.offerLoadedState(parsedStrategyState(engine, cache));
            if(config.exploration == ExplorationPolicy::offline)
            {
                progress.terminal = true;
                progress.completionReason = TunerCompletionReason::offlineReplay;
            }
            else if(config.selection == SelectionPolicy::fixed && completionReason != TunerCompletionReason::none)
            {
                progress.terminal = true;
                progress.completionReason = completionReason;
                progress.executionBudgetReached = completionReason == TunerCompletionReason::maximumExecutions;
            }
            else
            {
                progress.terminal = false;
                progress.completionReason = TunerCompletionReason::none;
            }
            return true;
#else
            static_cast<void>(engine);
            return false;
#endif
        }

        /** @brief Update the in-memory JSON snapshot after one measured launch.
         *
         * Sparse candidate arrays are updated in place. No filesystem operation is
         * performed; CompleteHistoryStore flushes the newest snapshot at shutdown.
         */
        template<typename T_Engine>
        void stage(T_Engine& engine, std::size_t candidate, bool schedulingChanged)
        {
#if ALPAKA_TUNE_HAS_JSON
            auto const& ledger = engine.ledger;
            auto const& progress = engine.progress;
            auto strategyState = std::optional<nlohmann::json>{};
            if(schedulingChanged || !m_stagedCompleteHistory || !m_stagedHistory)
                strategyState = serializedStrategyState(engine);
            if(!m_stagedCompleteHistory
               || m_stagedCompleteHistory->value("candidate_count", std::size_t{}) != engine.space.size())
            {
                m_stagedCompleteHistory
                    = std::make_shared<nlohmann::json>(serializedCompleteHistory(engine, strategyState));
            }
            else
            {
                auto& cache = *m_stagedCompleteHistory;
                auto const& history = ledger.history(candidate);
                cache["execution_count"] = progress.executionCount;
                cache["adaptive_horizon_execution_count"] = progress.adaptiveHorizonExecutionCount;
                cache["retired_configuration_count"] = progress.retiredConfigurationCount;
                if(auto const best = ledger.best())
                    cache["best_candidate_index"] = *best;
                auto samples = nlohmann::json::array();
                for(auto const seconds : history.samples())
                    samples.push_back(seconds);
                cache["candidate_samples"][candidate] = std::move(samples);
                if(history.empty())
                    cache["candidate_estimates"][candidate] = nullptr;
                else
                {
                    cache["candidate_estimates"][candidate] = history.statistics().estimate();
                    cache["candidate_configurations"][candidate] = serializedConfiguration(engine.space, candidate);
                }
                if(schedulingChanged)
                    cache["rejected_candidates"] = ledger.rejectedFlags();
                if(schedulingChanged)
                    storeStrategyState(cache, strategyState);
                cache["admission"] = serializedAdmission(engine.admission.counters());
                while(cache["best_improvements"].size() < progress.bestImprovements.size())
                    cache["best_improvements"].push_back(serializedImprovement(
                        progress,
                        progress.bestImprovements.at(cache["best_improvements"].size())));
            }
            updateCandidateSpaceCache(*m_stagedCompleteHistory, engine.space);
            m_completeHistory->stageCache(
                completeHistorySchemaVersion,
                engine.identity.fingerprint(),
                m_stagedCompleteHistory);
            stageCompactHistory(engine, candidate, schedulingChanged, strategyState);
#else
            static_cast<void>(engine);
            static_cast<void>(candidate);
            static_cast<void>(schedulingChanged);
#endif
        }

        /** @brief Stage a complete snapshot without writing the persistence file. */
        template<typename T_Engine>
        void write(T_Engine& engine)
        {
#if ALPAKA_TUNE_HAS_JSON
            auto const& fingerprint = engine.identity.fingerprint();
            auto const strategyState = serializedStrategyState(engine);
            if(!m_stagedCompleteHistory)
                m_stagedCompleteHistory = std::make_shared<nlohmann::json>();
            *m_stagedCompleteHistory = serializedCompleteHistory(engine, strategyState);
            m_completeHistory->stageCache(completeHistorySchemaVersion, fingerprint, m_stagedCompleteHistory);
            if(!m_stagedHistory)
                m_stagedHistory = std::make_shared<nlohmann::json>();
            *m_stagedHistory = serializedCompactHistory(engine, strategyState);
            updateCandidateSpaceCache(*m_stagedHistory, engine.space);
            m_history->stageCache(fingerprint, m_stagedHistory);
#else
            static_cast<void>(engine);
#endif
        }

    private:
#if ALPAKA_TUNE_HAS_JSON
        /** Restore the candidate catalog of @p cache and record its new candidates. */
        template<typename T_Engine>
        static auto restoreSpace(T_Engine& engine, nlohmann::json const& cache) -> bool
        {
            if(!restoreCandidateSpace(engine.space, cache))
                return false;
            engine.ledger.grow(engine.space.size(), runtimeHistoryOptions(engine.config));
            return true;
        }

        template<typename T_Engine>
        [[nodiscard]] static auto serializedMetric(T_Engine const& engine) -> nlohmann::json
        {
            return {{"kind", tuningMetricKindName(engine.metricKind)}, {"name", engine.metricName}};
        }

        template<typename T_Engine>
        [[nodiscard]] static auto sameMetric(T_Engine const& engine, nlohmann::json const& metric) -> bool
        {
            return metric.at("kind").template get<std::string>() == tuningMetricKindName(engine.metricKind)
                   && metric.at("name").template get<std::string>() == engine.metricName;
        }

        [[nodiscard]] static auto serializedImprovement(
            TuningProgress const& progress,
            BestImprovement const& improvement) -> nlohmann::json
        {
            return {
                {"candidate_index", improvement.candidateIndex},
                {"execution_count", improvement.executionCount},
                {"retired_configuration_count", improvement.retiredConfigurationCount},
                {"metric_value", improvement.metricValue},
                {"elapsed_seconds", improvement.elapsedSeconds},
                {"timestamp_unix_seconds", progress.startedAtUnixSeconds + improvement.elapsedSeconds}};
        }

        [[nodiscard]] static auto serializedTuningProblem(TuningProblem const& problem) -> nlohmann::json
        {
            auto result = nlohmann::json{
                {"workload_id", problem.workloadId},
                {"device",
                 {{"name", problem.device.name},
                  {"multiprocessor_count", problem.device.multiProcessorCount},
                  {"warp_size", problem.device.warpSize},
                  {"max_threads_per_block", problem.device.maxThreadsPerBlock},
                  {"max_blocks_per_grid", problem.device.maxBlocksPerGrid},
                  {"global_memory_bytes", problem.device.globalMemCapacityBytes},
                  {"shared_memory_per_block_bytes", problem.device.sharedMemPerBlockBytes}}},
                {"dimensions", nlohmann::json::array()},
            };
            for(auto const& dimension : problem.dimensions)
                result["dimensions"].push_back(
                    {{"name", dimension.name},
                     {"kind", tuningDimensionKindName(dimension.kind)},
                     {"cardinality", dimension.cardinality},
                     {"component_index", dimension.componentIndex},
                     {"vector_arity", dimension.vectorArity},
                     {"concrete_values", dimension.concreteValues}});
            return result;
        }

        /** State that a strategy of the configured name saved in @p cache, if any. */
        template<typename T_Engine>
        [[nodiscard]] static auto parsedStrategyState(T_Engine const& engine, nlohmann::json const& cache)
            -> std::optional<std::string>
        {
            auto const stored = cache.find("strategy_state");
            if(stored == cache.end() || !stored->is_object()
               || stored->value("strategy", std::string{}) != engine.config.selectedStrategyName())
                return std::nullopt;
            auto const state = stored->find("state");
            if(state == stored->end() || !state->is_string() || state->template get_ref<std::string const&>().empty())
                return std::nullopt;
            return state->template get<std::string>();
        }

        template<typename T_Engine>
        [[nodiscard]] static auto serializedStrategyState(T_Engine const& engine) -> std::optional<nlohmann::json>
        {
            auto state = engine.strategy.savedState();
            if(state.empty())
                return std::nullopt;
            return nlohmann::json{{"strategy", engine.config.selectedStrategyName()}, {"state", std::move(state)}};
        }

        static void storeStrategyState(nlohmann::json& cache, std::optional<nlohmann::json> const& strategyState)
        {
            if(strategyState)
                cache["strategy_state"] = *strategyState;
            else
                cache.erase("strategy_state");
        }

        [[nodiscard]] static auto serializedAdmission(AdmissionCounters const& counters) -> nlohmann::json
        {
            return {
                {"unseen_accepted", counters.unseenAccepted},
                {"revisit_accepted", counters.revisitAccepted},
                {"active_duplicate_accepted", counters.activeDuplicateAccepted},
                {"restriction_rejected", counters.restrictionRejected},
                {"user_invalidated_rejected", counters.userInvalidatedRejected},
                {"missing_metric_rejected", counters.missingMetricRejected},
                {"revisit_rejected", counters.revisitRejected},
                {"score_rejected", counters.scoreRejected},
                {"strategy_retry_limit_reached", counters.strategyRetryLimitReached},
                {"adaptive_retry_fallback", counters.adaptiveRetryFallback},
                {"consecutive_strategy_retries", counters.consecutiveStrategyRetries}};
        }

        static void restoreAdmission(AdmissionCounters& counters, nlohmann::json const& admission)
        {
            counters.unseenAccepted = admission.value("unseen_accepted", 0u);
            counters.revisitAccepted = admission.value("revisit_accepted", 0u);
            counters.activeDuplicateAccepted = admission.value("active_duplicate_accepted", 0u);
            counters.restrictionRejected = admission.value("restriction_rejected", 0u);
            counters.userInvalidatedRejected = admission.value("user_invalidated_rejected", 0u);
            counters.missingMetricRejected = admission.value("missing_metric_rejected", 0u);
            counters.revisitRejected = admission.value("revisit_rejected", 0u);
            counters.scoreRejected = admission.value("score_rejected", 0u);
            counters.strategyRetryLimitReached = admission.value("strategy_retry_limit_reached", 0u);
            counters.adaptiveRetryFallback = admission.value("adaptive_retry_fallback", 0u);
        }

        template<typename T_Engine>
        [[nodiscard]] static auto compactRecord(T_Engine const& engine, std::size_t candidate) -> nlohmann::json
        {
            auto const statistics = engine.ledger.history(candidate).statistics();
            return {
                {"candidate_index", candidate},
                {"configuration", serializedCompactConfiguration(engine.space, candidate)},
                {"median_metric_value", statistics.estimate()},
                {"measurement_count", statistics.sampleCount}};
        }

        template<typename T_Engine>
        [[nodiscard]] static auto serializedCompactHistory(
            T_Engine const& engine,
            std::optional<nlohmann::json> const& strategyState) -> nlohmann::json
        {
            auto const& ledger = engine.ledger;
            auto const& sampleCount = engine.config.history.sampleCount;
            auto cache = nlohmann::json{
                {"records", nlohmann::json::object()},
                {"metric", serializedMetric(engine)},
                {"sampling_seed", contextSeed(engine.scheduler.seed(), engine.identity.fingerprint())},
                {"sample_count", sampleCount ? nlohmann::json(*sampleCount) : nlohmann::json(nullptr)}};
            for(std::size_t candidate = 0u; candidate < engine.space.size(); ++candidate)
            {
                if(!ledger.usable(candidate) || ledger.history(candidate).empty())
                    continue;
                cache["records"][std::to_string(candidate)] = compactRecord(engine, candidate);
            }
            if(engine.space.usesCandidateCatalog())
                cache["candidate_space"] = serializedCandidateSpace(engine.space);
            storeStrategyState(cache, strategyState);
            return cache;
        }

        template<typename T_Engine>
        void stageCompactHistory(
            T_Engine const& engine,
            std::size_t candidate,
            bool schedulingChanged,
            std::optional<nlohmann::json> const& strategyState)
        {
            if(!m_stagedHistory)
                m_stagedHistory = std::make_shared<nlohmann::json>(serializedCompactHistory(engine, strategyState));
            else
            {
                auto& cache = *m_stagedHistory;
                cache["records"][std::to_string(candidate)] = compactRecord(engine, candidate);
                if(schedulingChanged)
                    storeStrategyState(cache, strategyState);
            }
            updateCandidateSpaceCache(*m_stagedHistory, engine.space);
            m_history->stageCache(engine.identity.fingerprint(), m_stagedHistory);
        }

        template<typename T_Engine>
        [[nodiscard]] static auto serializedCompleteHistory(
            T_Engine const& engine,
            std::optional<nlohmann::json> const& strategyState) -> nlohmann::json
        {
            auto const& config = engine.config;
            auto const& ledger = engine.ledger;
            auto const& progress = engine.progress;
            auto const& space = engine.space;
            nlohmann::json cache;
            cache["fingerprint"] = engine.identity.fingerprint();
            cache["candidate_count"] = space.size();
            if(space.usesCandidateCatalog())
                cache["candidate_space"] = serializedCandidateSpace(space);
            if(auto const best = ledger.best())
                cache["best_candidate_index"] = *best;
            else
                cache["best_candidate_index"] = nullptr;
            cache["execution_count"] = progress.executionCount;
            cache["adaptive_horizon_execution_count"] = progress.adaptiveHorizonExecutionCount;
            cache["retired_configuration_count"] = progress.retiredConfigurationCount;
            cache["execution_budget_reached"] = progress.executionBudgetReached;
            cache["completion_reason"] = completionReasonName(progress.completionReason);
            cache["started_at_unix_seconds"] = progress.startedAtUnixSeconds;
            if(progress.terminal)
                cache["completed_at_unix_seconds"] = TuningProgress::unixSecondsNow();
            cache["metadata"]
                = {{"identity_entries", contextNames(engine.binding.context())},
                   {"kernel", engine.identity.kernelName()},
                   {"device", engine.binding.name()},
                   {"launch_specification", engine.identity.launchSpecification()},
                   {"metric", serializedMetric(engine)},
                   {"exploration", std::string{explorationPolicyName(config.exploration)}},
                   {"selection", std::string{selectionPolicyName(config.selection)}},
                   {"strategy", config.selectedStrategyName()},
                   {"strategy_options", config.strategyOptions},
                   {"problem", serializedTuningProblem(engine.tuningProblem())}};
            cache["exploration_complete"] = progress.explorationComplete;
            cache["policy"]
                = {{"adaptive_probe_interval", config.adaptiveProbeInterval},
                   {"history_window_size", config.historyWindowSize},
                   {"maximum_consecutive_strategy_retries", config.maximumConsecutiveStrategyRetries}};
            if(space.usesCandidateCatalog())
                cache["policy"]["space"]
                    = {{"initial_candidates", config.space.initialCandidates},
                       {"refinement_batch_size", config.space.refinementBatchSize},
                       {"refinement_interval", config.space.refinementInterval},
                       {"maximum_candidates", config.space.maximumCandidates},
                       {"maximum_generation_attempts", config.space.maximumGenerationAttempts},
                       {"plateau_patience",
                        config.space.plateauPatience ? nlohmann::json(*config.space.plateauPatience)
                                                     : nlohmann::json(nullptr)},
                       {"minimum_relative_improvement", config.space.minimumRelativeImprovement}};
            cache["policy"]["queue"] = nullptr;
            if(config.queue)
            {
                cache["policy"]["queue"]
                    = {{"disable", config.queue->disable},
                       {"warmup_runs", config.queue->warmupRuns},
                       {"noise_cancellation_window", config.queue->noiseCancellationWindow},
                       {"max_consecutive_runs", config.queue->maxConsecutiveRuns}};
            }
            if(config.selection == SelectionPolicy::adaptive)
            {
                cache["policy"]["horizon"]
                    = config.horizon ? nlohmann::json{*config.horizon} : nlohmann::json{nullptr};
                cache["policy"]["revisit_admission_steepness"] = config.revisitAdmissionSteepness;
                cache["policy"]["score_temperature_start"] = config.scoreTemperatureStart;
                cache["policy"]["score_temperature_end"] = config.scoreTemperatureEnd;
                cache["policy"]["horizon_offset_with_active_history"] = config.horizonOffsetWithActiveHistory;
            }
            cache["admission"] = serializedAdmission(engine.admission.counters());
            storeStrategyState(cache, strategyState);
            if(config.exploration == ExplorationPolicy::online)
            {
                if(config.maximumExecutions)
                    cache["limits"]["maximum_executions"] = *config.maximumExecutions;
                else
                    cache["limits"]["maximum_executions"] = nullptr;
                if(config.maximumRetiredConfigurations)
                    cache["limits"]["maximum_retired_configurations"] = *config.maximumRetiredConfigurations;
                else
                    cache["limits"]["maximum_retired_configurations"] = nullptr;
            }
            cache["best_improvements"] = nlohmann::json::array();
            for(auto const& improvement : progress.bestImprovements)
                cache["best_improvements"].push_back(serializedImprovement(progress, improvement));
            cache["rejected_candidates"] = ledger.rejectedFlags();
            cache["user_invalidated_candidates"] = ledger.userInvalidatedFlags();
            cache["missing_metric_candidates"] = ledger.missingMetricFlags();
            cache["candidate_samples"] = nlohmann::json::array();
            cache["candidate_estimates"] = nlohmann::json::array();
            cache["candidate_configurations"] = nlohmann::json::array();
            for(std::size_t candidate = 0u; candidate < space.size(); ++candidate)
            {
                auto const& history = ledger.history(candidate);
                auto samples = nlohmann::json::array();
                for(auto const seconds : history.samples())
                    samples.push_back(seconds);
                cache["candidate_samples"].push_back(std::move(samples));
                if(history.empty())
                    cache["candidate_estimates"].push_back(nullptr);
                else
                    cache["candidate_estimates"].push_back(history.statistics().estimate());
                if(history.empty())
                    cache["candidate_configurations"].push_back(nullptr);
                else
                    cache["candidate_configurations"].push_back(serializedConfiguration(space, candidate));
            }
            return cache;
        }

        std::shared_ptr<nlohmann::json> m_stagedHistory;
        std::shared_ptr<nlohmann::json> m_stagedCompleteHistory;
#endif
        std::shared_ptr<HistoryStore> m_history;
        std::shared_ptr<CompleteHistoryStore> m_completeHistory;
    };
} // namespace alpakaTune::detail
