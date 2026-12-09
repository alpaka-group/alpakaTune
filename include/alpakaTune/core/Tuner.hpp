// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/Persistence.hpp"
#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/TuningMetric.hpp"
#include "alpakaTune/core/peripherals/CandidateQueue.hpp"
#include "alpakaTune/core/peripherals/ExecutionRuntimeSummary.hpp"
#include "alpakaTune/core/tuner/AdaptiveSchedule.hpp"
#include "alpakaTune/core/tuner/Admission.hpp"
#include "alpakaTune/core/tuner/BudgetController.hpp"
#include "alpakaTune/core/tuner/CandidateLedger.hpp"
#include "alpakaTune/core/tuner/DeviceBinding.hpp"
#include "alpakaTune/core/tuner/ExecutionLog.hpp"
#include "alpakaTune/core/tuner/ExplorationScheduler.hpp"
#include "alpakaTune/core/tuner/HistoryPersistence.hpp"
#include "alpakaTune/core/tuner/LaunchAssembly.hpp"
#include "alpakaTune/core/tuner/LaunchIdentity.hpp"
#include "alpakaTune/core/tuner/LaunchNames.hpp"
#include "alpakaTune/core/tuner/ParameterSpace.hpp"
#include "alpakaTune/core/tuner/StrategyDriver.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"
#include "alpakaTune/core/tuner/TuningEngine.hpp"
#include "alpakaTune/core/tuner/TuningProgress.hpp"
#include "alpakaTune/tunable/Tunables.hpp"
#ifdef ALPAKA_TUNE_METRICS
#    include "alpakaTune/metrics/MetricMeasurement.hpp"
#endif

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace alpakaTune
{
    namespace detail
    {
        /** Constructs tuners for makeTuner(); the constructor of Tuner is not part of the interface. */
        struct TunerFactory
        {
            template<typename T_Tuner, typename... T_Arguments>
            [[nodiscard]] static auto make(T_Arguments&&... arguments) -> T_Tuner
            {
                return T_Tuner{std::forward<T_Arguments>(arguments)...};
            }
        };
    } // namespace detail

    namespace plugin
    {
        /** @brief Customization point: how Tuner::enqueue submits through a queue.
         *
         * A queue type that measures its own launches, such as alpakaMetrics::Queue,
         * specializes this with enabled = true and
         * @code
         * static void enqueue(auto &tuner, Queue const &queue, auto const &spec,
         *                     auto const &kernelBundle);
         * @endcode
         * Tuner::enqueue then delegates to it, so applications launch through such a
         * queue exactly as through an alpaka queue. See <alpakaTune/metrics.hpp>.
         */
        template<typename T_Queue>
        struct Enqueue
        {
            static constexpr bool enabled = false;
        };
    } // namespace plugin

    /** @brief Device-bound owner of scheduling, measurement, and persistence.
     *
     * Each enqueue call performs exactly one application-requested kernel launch.
     * The tuner selects the candidate and may time it, but never decides how often
     * the surrounding application calls enqueue.
     *
     * The tuner composes internal components: the candidate space, the records of
     * every candidate, the exploration scheduler with its strategy, the optional
     * benefit budget, and the persistent histories. It forwards each launch to them
     * and launches the candidate they select.
     *
     * @attention The first enqueue binds the instance to a kernel type, kernel
     * argument types and a launch specification type (frame or thread layout,
     * dimension, index type, compile-time extents, executor); later enqueues with
     * other types throw. It never binds to values: neither the kernel arguments
     * nor the FrameSpec/ThreadSpec values restrict the tuning context, because the
     * problem size may be carried by either. When they change between enqueues,
     * all launches feed one context and the selected configuration is the one that
     * performed best across those changes, which depends on the application. To
     * tune for an exact problem size, use one tuner instance per problem size, for
     * example by passing the size as a context string to makeTuner().
     *
     * @attention A tuner is not synchronized. Calls on one tuner, including
     * enqueue and the queries, must not overlap; give each thread its own tuner
     * or serialize the calls.
     */
    template<typename T_TunablesType, typename T_Context, typename T_MetricPolicy>
    class Tuner
    {
    public:
        using Traits = detail::TunablesTraits<T_TunablesType>;
        using Entries = typename Traits::EntriesType;
        static constexpr std::size_t dimensionCount = Traits::dimensionCount;
        static constexpr int completeHistorySchemaVersion = detail::completeHistorySchemaVersion;
        static constexpr bool usesCustomMetric = detail::isCustomMetricToken<T_MetricPolicy>;
        static constexpr bool tunesFrameSpec
            = Traits::template has<detail::numFramesName> || Traits::template has<detail::frameExtentName>;
        static constexpr bool tunesThreadSpec
            = Traits::template has<detail::numBlocksName> || Traits::template has<detail::numThreadsName>;
        static_assert(
            !(tunesFrameSpec && tunesThreadSpec),
            "A tuner cannot combine FrameSpec and ThreadSpec parameters.");
        using Device = typename T_Context::DeviceType;
        static constexpr bool deviceBound = T_Context::hasDevice;

    private:
        friend struct detail::TunerFactory;

        using Space = detail::ParameterSpace<T_TunablesType>;
        using Binding = detail::DeviceBinding<T_Context, !usesCustomMetric>;
        using Engine = detail::TuningEngine<Space, Binding>;
        using Selection = detail::CandidateQueue::Selection;

        /** @brief Construct a tuner from a validated policy and identity components; see makeTuner(). */
        Tuner(
            TunerConfig config,
            std::shared_ptr<detail::HistoryStore> history,
            std::shared_ptr<detail::CompleteHistoryStore> completeHistory,
            T_TunablesType tunables,
            T_Context context,
            std::string metricName,
            T_MetricPolicy metricPolicy = {})
            : m_config(std::move(config))
            , m_metricName(std::move(metricName))
            , m_metricPolicy(std::move(metricPolicy))
            , m_binding(std::move(context))
            , m_scheduler(m_config.randomSeed ? *m_config.randomSeed : detail::nondeterministicSeed())
            , m_space(std::move(tunables), m_config.space, m_scheduler.baseSeed())
            , m_persistence(std::move(history), std::move(completeHistory))
            , m_log(m_config.executionHistoryLimit)
        {
            if(m_metricName.empty())
                throw std::invalid_argument{"A tuning metric needs a name."};
            if(m_config.budget)
            {
                if constexpr(!detail::isElapsedTimeMetric<T_MetricPolicy>)
                    throw std::invalid_argument{"Benefit budgeting requires timing or elapsedTimeMetric()."};
                m_budget.emplace(*m_config.budget);
            }
        }

    public:
        /** @brief Revise future work without reopening completed exploration. */
        void setRemainingLaunches(std::uint64_t launches)
        {
            if(!m_budget)
                throw std::logic_error{"This tuner has no application-runtime budget."};
            m_budget->setRemainingLaunches(launches);
        }

        /** @brief Runtime label of the compile-time-selected minimization metric. */
        [[nodiscard]] auto metricName() const noexcept -> std::string_view
        {
            return m_metricName;
        }

        /** @brief Compile-time-selected source of objective measurements. */
        [[nodiscard]] static constexpr auto metricKind() noexcept -> TuningMetricKind
        {
            if constexpr(usesCustomMetric)
                return TuningMetricKind::custom;
            else
                return TuningMetricKind::timing;
        }

        /** @brief Timing clock, absent when the application owns measurement. */
        [[nodiscard]] auto runtimeMeasurementSource() const noexcept -> std::optional<RuntimeMeasurementSource>
        {
            return m_binding.measurementSource();
        }

        /** Whether exploration ended. Adaptive selection continues afterward. */
        [[nodiscard]] auto isTuningComplete() const noexcept -> bool
        {
            return m_progress.explorationComplete;
        }

        /** Short form of isTuningComplete(). It never controls application lifetime. */
        [[nodiscard]] auto completed() const noexcept -> bool
        {
            return isTuningComplete();
        }

        /** @brief Explain why exploration ended.
         * @throws std::logic_error while exploration remains active.
         */
        [[nodiscard]] auto completionReason() const -> TunerCompletionReason
        {
            if(!m_progress.explorationComplete)
                throw std::logic_error{"Exploration has not completed."};
            return m_progress.completionReason;
        }

        /** @brief Whether compatible persistence initialized this tuner. */
        [[nodiscard]] auto loadedFromCache() const noexcept -> bool
        {
            return m_progress.loadedFromCache;
        }

        /** @brief Configured proposal strategy. */
        [[nodiscard]] auto strategyKind() const noexcept -> StrategyKind
        {
            return m_config.strategy;
        }

        /** @brief The strategy object of this tuner.
         *
         * Null before the first launch and during offline replay, which proposes
         * nothing. A custom strategy can be inspected through dynamic_cast.
         */
        [[nodiscard]] auto strategy() const noexcept -> ParameterStrategy const*
        {
            return m_strategy.strategy();
        }

        /** @brief Return the current measured winner's Cartesian index.
         * @throws std::logic_error before exploration completion or without a valid
         * winner.
         */
        [[nodiscard]] auto bestCandidateIndex() const -> std::size_t
        {
            if(!m_progress.explorationComplete)
                throw std::logic_error{"Exploration has not completed."};
            if(auto const best = m_ledger.best())
                return *best;
            throw std::logic_error{"The tuner has no measured winner."};
        }

        /** @brief Return the current measured winner's normalized parameter vector.
         */
        [[nodiscard]] auto bestConfiguration() const -> ParameterConfiguration
        {
            return candidateConfiguration(bestCandidateIndex());
        }

        /** @brief Map an exact Cartesian candidate to normalized parameters.
         * @throws std::out_of_range if @p candidate is outside this tuner.
         */
        [[nodiscard]] auto candidateConfiguration(std::size_t candidate) const -> ParameterConfiguration
        {
            if(candidate >= m_space.size())
                throw std::out_of_range{"The candidate index is outside this tuner."};
            return m_space.normalizedConfiguration(candidate);
        }

        /** @brief Most recent successfully submitted launches in this process, oldest first.
         *
         * At least the last TunerConfig::executionHistoryLimit launches are
         * retained; older records are dropped, so the span is not the complete
         * launch sequence of a long run. Use launchCount() for the number of
         * launches and ExecutedConfiguration::executionIndex for the number of one
         * launch.
         *
         * Record metadata is read-only; each record's validity flag remains mutable.
         * The span is invalidated by the next enqueue.
         */
        [[nodiscard]] auto history() const noexcept -> std::span<ExecutedConfiguration const>
        {
            return m_log.records();
        }

        /** @brief Number of launches this tuner submitted successfully in this process. */
        [[nodiscard]] auto launchCount() const noexcept -> std::size_t
        {
            return m_log.launchCount();
        }

        /** @brief Summarize recorded launch runtimes and the minimum's configuration.
         *
         * Uses the launches retained in history(), excluding untimed launches and
         * restored samples. Returns nullopt when none of them recorded a runtime.
         * The minimum sample need not belong to the tuner's statistical winner.
         */
        [[nodiscard]] auto executionRuntimeSummary() const -> std::optional<ExecutionRuntimeSummary>
        {
            return detail::summarizeExecutionRuntimes(history());
        }

        /** @brief Most recent configuration that was successfully submitted.
         *
         * The reference is invalidated by the next enqueue; copy the record, or
         * only its `valid` handle, to keep it longer.
         * @throws std::logic_error before the first successful enqueue.
         */
        [[nodiscard]] auto lastConfig() const -> ExecutedConfiguration const&
        {
            return m_log.last();
        }

        /** @brief Cartesian index used by the most recent successful enqueue call. */
        [[nodiscard]] auto lastCandidateIndex() const noexcept -> std::size_t
        {
            return m_log.lastCandidateIndex();
        }

        /** @brief Snapshot current coverage, policy, best, and admission counters. */
        [[nodiscard]] auto info() const -> TunerInfo
        {
            auto const& counters = m_admission.counters();
            auto const best = m_ledger.best();
            auto const adaptive = m_config.selection == SelectionPolicy::adaptive;
            auto result = TunerInfo{
                .budget = std::nullopt,
                .space = m_space.candidates().info(),
                .exploration = m_config.exploration,
                .selection = m_config.selection,
                .explorationComplete = m_progress.explorationComplete,
                .selectionLocked = m_progress.terminal && best.has_value(),
                .candidateCount = m_space.size(),
                .rejectedCandidateCount = m_ledger.rejectedCount(),
                .userInvalidatedCandidateCount = m_ledger.userInvalidatedCount(),
                .missingMetricCandidateCount = m_ledger.missingMetricCount(),
                .scheduledCandidateCount = m_ledger.scheduledCount(),
                .measuredCandidateCount = m_ledger.measuredCount(),
                .retiredConfigurationCount = m_progress.retiredConfigurationCount,
                .executionCount = m_progress.executionCount,
                .adaptiveHorizonExecutionCount = m_progress.adaptiveHorizonExecutionCount,
                .adaptiveHorizonProgress = adaptive ? m_progress.adaptiveProgress(m_config) : 0.0,
                .horizon = adaptive ? m_config.horizon : std::nullopt,
                .maximumExecutions = m_config.maximumExecutions,
                .maximumConsecutiveStrategyRetries = m_config.maximumConsecutiveStrategyRetries,
                .consecutiveStrategyRetries = counters.consecutiveStrategyRetries,
                .strategyRetryLimitReachedCount = counters.strategyRetryLimitReached,
                .adaptiveRetryFallbackCount = counters.adaptiveRetryFallback,
                .tuningComplete = isTuningComplete(),
                .completionReason = m_progress.explorationComplete
                                        ? std::optional<TunerCompletionReason>{m_progress.completionReason}
                                        : std::nullopt,
                .loadedFromCache = m_progress.loadedFromCache,
                .executionBudgetReached = m_progress.executionBudgetReached,
                .instrumentationOverheadWarning = m_instrumentationOverheadWarning,
                .metricKind = metricKind(),
                .metricName = m_metricName,
                .runtimeMeasurementSource = runtimeMeasurementSource(),
                .bestCandidateIndex = std::nullopt,
                .bestConfiguration = std::nullopt,
                .strategyStatus = m_strategy.status(),
                .unseenAcceptedCount = counters.unseenAccepted,
                .revisitAcceptedCount = counters.revisitAccepted,
                .activeDuplicateAcceptedCount = counters.activeDuplicateAccepted,
                .restrictionRejectedCount = counters.restrictionRejected,
                .userInvalidatedRejectedCount = counters.userInvalidatedRejected,
                .missingMetricRejectedCount = counters.missingMetricRejected,
                .revisitRejectedCount = counters.revisitRejected,
                .scoreRejectedCount = counters.scoreRejected};
            auto reported = best;
            if(!reported && m_progress.bestCandidate != detail::noCandidate
               && m_ledger.usable(m_progress.bestCandidate))
                reported = m_progress.bestCandidate;
            if(reported)
            {
                result.bestCandidateIndex = *reported;
                result.bestConfiguration = m_space.normalizedConfiguration(*reported);
            }
            if(m_budget)
            {
                auto const& budget = m_budget->budget();
                result.budget = BudgetInfo{
                    budget.remaining,
                    budget.measurements,
                    budget.productionLaunches,
                    budget.spent,
                    budget.ceiling(),
                    budget.expectedSavings,
                    m_budget->stoppingReason()};
            }
            return result;
        }

        /** @brief Retained rolling timing window for one Cartesian candidate. */
        [[nodiscard]] auto candidateRuntimeSamples(std::size_t candidate) const -> std::span<double const>
        {
            if(m_ledger.empty())
                throw std::logic_error{"The tuner has not launched a candidate yet."};
            return m_ledger.history(candidate).samples();
        }

        /** @brief Retained rolling metric values for one Cartesian candidate. */
        [[nodiscard]] auto candidateMetricSamples(std::size_t candidate) const -> std::span<double const>
        {
            return candidateRuntimeSamples(candidate);
        }

        /** @brief Attach one application objective to the most recent enqueue.
         *
         * Lower values are better. The value must be finite and non-negative. This
         * member exists only for tuners constructed with customMetric().
         *
         * @throws std::logic_error if no most-recent launch is awaiting a metric or
         * if that launch already received one.
         */
        void provideMetric(double value) requires(usesCustomMetric)
        {
            auto const pending = m_log.pending();
            if(!std::isfinite(value) || value < 0.0)
                throw std::invalid_argument{"A custom tuning metric must be finite and non-negative."};
            auto const budgeted = m_budget && pending.measure;
            auto const metricStart
                = budgeted ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if(pending.measure)
            {
                auto engine = makeEngine();
                recordMetric(engine, pending.candidateIndex, value, pending.beginActivation, pending.endActivation);
            }
            m_log.provideMetric(value, pending.measure);
            if(budgeted)
            {
                auto const metricCost
                    = std::chrono::duration<double>(std::chrono::steady_clock::now() - metricStart).count();
                auto& budget = m_budget->budget();
                budget.charge(
                    m_budget->pendingHostCost() + metricCost + std::max(0.0, value - m_budget->pendingIncumbent())
                    + budget.policy.measurementCostHintSeconds.value_or(0.0));
                budget.observeCost(m_budget->pendingHostCost() + metricCost);
            }
        }

        /** @brief Evaluate the configured scoring function for the latest launch.
         * The function is called only after submission eligibility has been checked.
         * Exceptions and invalid scores leave that launch awaiting a valid metric.
         */
        template<typename... T_Values>
        requires(detail::acceptsMetricInputs<T_MetricPolicy, T_Values...>)
        void provideMetrics(T_Values&&... values)
        {
            if(m_budget && m_log.pending().measure)
            {
                auto const start = std::chrono::steady_clock::now();
                auto const value = std::invoke(m_metricPolicy.function, std::forward<T_Values>(values)...);
                m_budget->addPendingHostCost(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                provideMetric(value);
            }
            else
            {
                static_cast<void>(m_log.pending());
                provideMetric(std::invoke(m_metricPolicy.function, std::forward<T_Values>(values)...));
            }
        }

        template<typename T_Queue, typename T_FrameSpec, typename T_Kernel, typename... T_Args>
        /** @brief Select and perform exactly one kernel launch.
         *
         * The application owns call count and lifetime. Depending on mode and queue
         * state, the launch may be a warm-up, measurement, adaptive revisit, or
         * terminal winner replay.
         *
         * @attention frameSpec and the kernel arguments may change between calls;
         * they do not restrict the tuning context (see Tuner). Every launch uses the
         * current values. A measured configuration that is illegal for new launch
         * values is rejected and the best remaining one is used instead.
         *
         * @warning A measured GPU launch synchronizes the queue and commonly adds
         * approximately 20--40 microseconds of instrumentation overhead. After the
         * first measured runtime below 200 microseconds, info() exposes a persistent
         * instrumentationOverheadWarning for this tuner context and the tuner emits
         * the same warning once through std::clog.
         * @note CUDA and HIP report timing-enabled device-event durations. Host and
         * SYCL CPU use an explicitly reported synchronized host-clock fallback.
         * SYCL GPUs report command-profiling timestamps. Construct the queue passed
         * here with device.makeQueue(alpaka::queueKind::nonBlocking,
         * alpaka::timing::enabled).
         */
        void enqueue(
            T_Queue const& queue,
            T_FrameSpec const& frameSpec,
            alpaka::KernelBundle<T_Kernel, T_Args...> const& prototype)
        {
            if constexpr(plugin::Enqueue<T_Queue>::enabled)
            {
                plugin::Enqueue<T_Queue>::enqueue(*this, queue, frameSpec, prototype);
                return;
            }
            if(m_budget)
            {
                static_cast<void>(enqueueBudgeted(queue, frameSpec, prototype, false));
                return;
            }
            if(m_config.replayFastPath && (m_progress.terminal || m_config.exploration == ExplorationPolicy::offline)
               && tryFastReplay(queue, frameSpec, prototype))
                return;
            static_cast<void>(enqueueObserved(queue, frameSpec, prototype));
        }

        /** @brief Select and perform one launch of a kernel and its arguments.
         *
         * Mirrors alpaka's Queue::enqueue(spec, kernel, args...) and forwards to the
         * KernelBundle overload.
         */
        template<typename T_Queue, typename T_LaunchSpec, typename T_Kernel, typename... T_Args>
        requires(!alpaka::concepts::KernelBundle<T_Kernel>)
        void enqueue(T_Queue const& queue, T_LaunchSpec const& launchSpec, T_Kernel const& kernel, T_Args&&... args)
        {
            enqueue(
                queue,
                launchSpec,
                alpaka::KernelBundle{kernel, alpaka::onHost::makeAccessibleOnAcc(std::forward<T_Args>(args))...});
        }

        template<typename T_Queue, typename T_FrameSpec, typename T_Kernel, typename... T_Args>
        /** @brief Perform one launch and return its selection/timing diagnostics.
         *
         * Measured GPU launches have the synchronization overhead documented on
         * enqueue(); applications that need the once-only short-kernel diagnostic
         * can also inspect info().instrumentationOverheadWarning.
         */
        [[nodiscard]] auto enqueueObserved(
            T_Queue const& queue,
            T_FrameSpec const& frameSpec,
            alpaka::KernelBundle<T_Kernel, T_Args...> const& prototype) -> LaunchObservation
        {
            if(m_budget)
                return enqueueBudgeted(queue, frameSpec, prototype);
            auto engine = prepareLaunch(queue, frameSpec, prototype);
            auto& progress = m_progress;
            if(progress.terminal && progress.bestCandidate == detail::noCandidate)
                throw std::logic_error{"The tuner terminated without a measured candidate to launch."};
            if constexpr(!usesCustomMetric && !std::same_as<ALPAKA_TYPEOF(queue.getTiming()), alpaka::timing::Enabled>)
            {
                if(!m_config.replayFastPath || !progress.terminal)
                    throw std::invalid_argument{"A timing-disabled queue requires replayFastPath and a terminal "
                                                "offline or online-fixed winner."};
            }
            if(!progress.explorationComplete && progress.executionLimitReached(m_config))
                m_scheduler.finishAtLimit(engine, TunerCompletionReason::maximumExecutions);
            if(!progress.explorationComplete && progress.retiredConfigurationLimitReached(m_config))
                m_scheduler.finishAtLimit(engine, TunerCompletionReason::maximumRetiredConfigurations);

            using Bundle = alpaka::KernelBundle<T_Kernel, T_Args...>;
            m_identity.template bindLaunchTypes<T_Queue, Bundle>(m_config.replayFastPath && progress.terminal);
            auto const selection = progress.terminal ? Selection{progress.bestCandidate, false, false, false}
                                                     : m_scheduler.next(engine);
            auto const reuseLaunch = progress.explorationComplete && !progress.terminal;
            auto const candidate = selection.candidateIndex;
            auto const runtimeSeconds = launch(
                engine,
                queue,
                frameSpec,
                prototype,
                selection,
                !(m_config.replayFastPath && progress.terminal));
            recordExecution(selection, runtimeSeconds);
            if(reuseLaunch)
                m_scheduler.countReuse(engine, candidate);
            if(m_config.selection == SelectionPolicy::fixed && !progress.terminal && m_scheduler.queue()
               && m_scheduler.queue()->empty() && m_scheduler.allFixedCandidatesAdmitted(engine))
                m_scheduler.finish(engine);
            return LaunchObservation{
                .candidateIndex = candidate,
                .configuration = m_space.normalizedConfiguration(candidate),
                .runtimeSeconds = runtimeSeconds,
                .metricValue = runtimeSeconds,
                .runtimeMeasurementSource = runtimeMeasurementSource(),
                .recommendationSeconds = m_strategy.recommendationSeconds(),
                .measured = runtimeSeconds.has_value(),
                .tuningComplete = isTuningComplete(),
                .loadedFromCache = progress.loadedFromCache,
                .strategyStatus = m_strategy.status()};
        }

    private:
        /** The components of this tuner for one operation; see detail::TuningEngine. */
        [[nodiscard]] auto makeEngine() -> Engine
        {
            return Engine{
                .config = m_config,
                .space = m_space,
                .ledger = m_ledger,
                .progress = m_progress,
                .admission = m_admission,
                .strategy = m_strategy,
                .scheduler = m_scheduler,
                .budget = m_budget,
                .persistence = m_persistence,
                .identity = m_identity,
                .binding = m_binding,
                .metricName = m_metricName,
                .metricKind = metricKind()};
        }

        /** @brief Bind the identity of a launch; see LaunchIdentity::bind(). */
        template<typename T_Spec, typename T_Bundle>
        void bindIdentity()
        {
            m_identity.bind(
                detail::makeFingerprint<T_Spec, T_Bundle>(
                    completeHistorySchemaVersion,
                    m_binding.name(),
                    metricKind(),
                    m_metricName,
                    m_binding.context(),
                    m_space),
                detail::typeName<typename T_Bundle::KernelFn>(),
                detail::launchDescription<T_Spec>());
        }

        /** @brief Let the candidate space judge legality against the launch and the device of @p T_Queue.
         *
         * Only a generated candidate space depends on the launch; a declared one
         * contains every legal combination.
         */
        template<typename T_Queue, typename T_Spec, typename T_Bundle>
        void bindLaunchConstraint([[maybe_unused]] T_Spec const& spec, [[maybe_unused]] T_Bundle const& bundle)
        {
            if constexpr(Traits::generatesCandidates)
            {
                m_identity.template bindLaunchTypes<T_Queue, T_Bundle>(m_config.replayFastPath && m_progress.terminal);
                m_space.setLaunchConstraint(
                    detail::makeLaunchConstraint<Space>(m_binding.template device<T_Queue>(), spec, bundle));
            }
        }

        /** @brief Bind a launch and bring scheduling up to date before a candidate is selected. */
        template<typename T_Queue, typename T_Spec, typename T_Bundle>
        auto prepareLaunch(T_Queue const& queue, T_Spec const& spec, T_Bundle const& prototype) -> Engine
        {
            m_strategy.resetRecommendationTime();
            static_cast<void>(m_binding.bind(queue));
            m_space.validatePrototype(prototype);
            bindIdentity<T_Spec, T_Bundle>();
            bindLaunchConstraint<T_Queue>(spec, prototype);
            auto engine = makeEngine();
            m_scheduler.initialise(engine);
            if(m_identity.launchValuesChanged(spec))
                m_scheduler.revalidateMeasuredCandidates(engine);
            m_scheduler.reconcileInvalidations(engine);
            reconcileMissingMetric(engine);
            return engine;
        }

        /** Reject the candidate of a measured custom metric launch that received no metric. */
        void reconcileMissingMetric([[maybe_unused]] Engine& engine)
        {
            if constexpr(usesCustomMetric)
                m_scheduler.reconcileMissingMetric(engine, m_log.takePending());
        }

        /** @brief Replay the terminal winner without timing or scheduling work.
         * @return Whether the tuner was terminal and launched its winner.
         */
        template<typename T_Queue, typename T_FrameSpec, typename T_Kernel, typename... T_Args>
        [[nodiscard]] auto tryFastReplay(
            T_Queue const& queue,
            T_FrameSpec const& frameSpec,
            alpaka::KernelBundle<T_Kernel, T_Args...> const& prototype) -> bool
        {
            auto engine = prepareLaunch(queue, frameSpec, prototype);
            if(!m_progress.terminal)
                return false;
            if(m_progress.bestCandidate == detail::noCandidate)
                throw std::logic_error{"The tuner terminated without a measured candidate to launch."};
            m_identity.template bindLaunchTypes<T_Queue, alpaka::KernelBundle<T_Kernel, T_Args...>>(true);
            auto const selection = Selection{m_progress.bestCandidate, false, false, false};
            recordExecution(selection, launch(engine, queue, frameSpec, prototype, selection, false));
            return true;
        }

        /** @brief Bind the launch types and values of a budgeted tuner. */
        template<typename T_Queue, typename T_Spec, typename T_Bundle>
        void bindBudgetContext(T_Queue const& queue, T_Spec const& spec, T_Bundle const& bundle)
        {
            static constexpr char tag{};
            auto const deviceChanged = m_binding.bind(queue);
            if(m_budget->contextTag() != nullptr)
            {
                if(m_budget->contextTag() != &tag)
                    throw std::logic_error{"A tuner is bound to one kernel, argument and launch "
                                           "specification type."};
                if(!m_identity.launchValuesChanged(spec))
                {
                    // The legality of candidates follows the device of an unbound tuner.
                    if(deviceChanged)
                        bindLaunchConstraint<T_Queue>(spec, bundle);
                    return;
                }
                bindLaunchConstraint<T_Queue>(spec, bundle);
                auto engine = makeEngine();
                m_scheduler.revalidateMeasuredCandidates(engine);
                return;
            }
            m_space.validatePrototype(bundle);
            bindIdentity<T_Spec, T_Bundle>();
            static_cast<void>(m_identity.launchValuesChanged(spec));
            bindLaunchConstraint<T_Queue>(spec, bundle);
            m_identity.template bindLaunchTypes<T_Queue, T_Bundle>(false);
            auto engine = makeEngine();
            m_scheduler.initialise(engine);
            m_budget->start(engine);
            m_budget->bindContextTag(&tag);
        }

        /** @brief Launch under a benefit budget, which decides between production, experiment and health check.
         *
         * Production launches of the incumbent skip scheduling; other launches
         * charge their host cost and their slowdown against the incumbent to the
         * budget.
         */
        template<typename T_Queue, typename T_Spec, typename T_Kernel, typename... T_Args>
        auto enqueueBudgeted(
            T_Queue const& queue,
            T_Spec const& spec,
            alpaka::KernelBundle<T_Kernel, T_Args...> const& bundle,
            bool observed = true) -> LaunchObservation
        {
            auto& controller = *m_budget;
            auto const contextBound = controller.contextTag() != nullptr;
            bindBudgetContext(queue, spec, bundle);
            auto const production = contextBound && m_progress.explorationComplete && controller.incumbent()
                                    && !controller.epochChanged()
                                    && (m_config.selection == SelectionPolicy::fixed
                                        || controller.budget().launches < controller.nextCheck())
                                    && !m_ledger.invalidationsPending() && !m_log.measurementPending();
            auto const start = production ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
            m_strategy.resetRecommendationTime();
            auto engine = makeEngine();
            m_scheduler.reconcileInvalidations(engine);
            reconcileMissingMetric(engine);
            if(!production)
                bindLaunchConstraint<T_Queue>(spec, bundle);
            auto const selected
                = production ? Selection{*controller.incumbent(), false, false, false} : controller.next(engine);
            if(production)
                controller.setPurpose(LaunchPurpose::production);
            if constexpr(!usesCustomMetric && !std::same_as<ALPAKA_TYPEOF(queue.getTiming()), alpaka::timing::Enabled>)
                if(selected.measure)
                    throw std::invalid_argument{"A measured tuning launch requires a timing-enabled queue."};
            auto const hadIncumbent = controller.incumbent().has_value();
            auto const incumbentSeconds = hadIncumbent ? controller.incumbentMedian() : 0.0;
            auto const runtimeSeconds = launch(engine, queue, spec, bundle, selected, true);
            auto& budget = controller.budget();
            budget.launched();
            if(controller.purpose() == LaunchPurpose::production)
                ++budget.productionLaunches;
            recordExecution(selected, runtimeSeconds);
            if(!production)
            {
                auto const wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                auto const hostCost = std::max(0.0, wall - runtimeSeconds.value_or(0.0));
                controller.stagePendingCost(
                    hostCost,
                    hadIncumbent ? incumbentSeconds : std::numeric_limits<double>::infinity());
                if constexpr(!usesCustomMetric)
                {
                    budget.charge(
                        hostCost
                        + (runtimeSeconds && hadIncumbent ? std::max(0.0, *runtimeSeconds - incumbentSeconds) : 0.0)
                        + (selected.measure ? budget.policy.measurementCostHintSeconds.value_or(0.0) : 0.0));
                    if(selected.measure)
                        budget.observeCost(hostCost);
                }
                else if(!selected.measure)
                    budget.charge(hostCost);
            }
            if(!observed)
                return {};
            return LaunchObservation{
                .purpose = controller.purpose(),
                .candidateIndex = selected.candidateIndex,
                .configuration = m_space.normalizedConfiguration(selected.candidateIndex),
                .runtimeSeconds = runtimeSeconds,
                .metricValue = runtimeSeconds,
                .runtimeMeasurementSource = runtimeMeasurementSource(),
                .recommendationSeconds = m_strategy.recommendationSeconds(),
                .measured = runtimeSeconds.has_value(),
                .tuningComplete = m_progress.explorationComplete,
                .loadedFromCache = m_progress.loadedFromCache,
                .strategyStatus = m_strategy.status()};
        }

        /** Record a submitted launch; a custom metric launch then awaits its metric. */
        void recordExecution(Selection const& selection, std::optional<double> runtimeSeconds)
        {
            auto const candidate = selection.candidateIndex;
            [[maybe_unused]] auto const executionIndex = m_log.record(
                candidate,
                m_space.normalizedConfiguration(candidate),
                runtimeSeconds,
                m_ledger.validity(candidate));
            if constexpr(usesCustomMetric)
                m_log.awaitMetric(
                    detail::PendingMetric{
                        .executionIndex = executionIndex,
                        .candidateIndex = candidate,
                        .measure = selection.measure,
                        .beginActivation = selection.beginActivation,
                        .endActivation = selection.endActivation});
        }

        /** @brief Launch the selected candidate with its compile-time values.
         * @return The measured runtime; absent for unmeasured and custom metric launches.
         */
        template<typename T_Queue, typename T_Spec, typename T_Bundle>
        auto launch(
            Engine& engine,
            T_Queue const& queue,
            T_Spec const& spec,
            T_Bundle const& prototype,
            Selection const& selection,
            bool trackExecution) -> std::optional<double>
        {
            auto runtimeSeconds = std::optional<double>{};
            auto const indices = m_space.indices(selection.candidateIndex);
            detail::dispatchCompileValues<Space>(
                indices,
                [&]<typename... T_CompileValues>()
                {
                    launchCandidate<T_CompileValues...>(
                        engine,
                        queue,
                        spec,
                        prototype,
                        indices,
                        selection,
                        trackExecution,
                        runtimeSeconds);
                });
            return runtimeSeconds;
        }

        template<typename... T_CompileValues, typename T_Queue, typename T_LaunchSpec, typename T_Bundle>
        void launchCandidate(
            Engine& engine,
            T_Queue const& queue,
            T_LaunchSpec const& prototypeLaunch,
            T_Bundle const& prototype,
            typename Space::Indices const& indices,
            Selection const& selection,
            bool trackExecution,
            [[maybe_unused]] std::optional<double>& runtimeSeconds)
        {
            auto const bundle = detail::rebuildBundle<T_CompileValues...>(m_space, prototype, indices);
            auto launch = [&](auto const& launchQueue)
            {
                auto const device = launchQueue.getDevice();
                detail::withLaunchSpec<T_CompileValues...>(
                    m_space,
                    device,
                    prototypeLaunch,
                    bundle,
                    indices,
                    [&](auto const& candidateSpec)
                    {
                        if constexpr(Traits::generatesCandidates)
                            if(!detail::hardwareLaunchLegal(device, candidateSpec, bundle))
                                throw std::invalid_argument{"The selected launch geometry exceeds current kernel or "
                                                            "device resources."};
                        launchQueue.enqueue(candidateSpec, bundle);
                    });
            };

            if(trackExecution)
                m_scheduler.countExecution(engine);
            if(!selection.measure)
            {
                launch(queue);
                return;
            }
            if constexpr(usesCustomMetric)
            {
                launch(queue);
            }
            else
            {
                auto const candidate = selection.candidateIndex;
#ifdef ALPAKA_TUNE_METRICS
                if(m_config.metric != Metric::runtime)
                {
                    auto const sample = m_metricsQueue.measure(m_config, queue, m_identity.kernelName(), launch);
                    runtimeSeconds = sample.seconds;
                    warnOnShortRuntime(sample.seconds);
                    recordMetric(engine, candidate, sample.score, selection.beginActivation, selection.endActivation);
                    return;
                }
#endif
                if constexpr(std::same_as<ALPAKA_TYPEOF(queue.getTiming()), alpaka::timing::Enabled>)
                    runtimeSeconds = m_binding.measure(queue, launch);
                else
                    throw std::invalid_argument{"A measured tuning launch requires a timing-enabled queue."};
                warnOnShortRuntime(*runtimeSeconds);
                recordMetric(engine, candidate, *runtimeSeconds, selection.beginActivation, selection.endActivation);
            }
        }

        /** @brief Incorporate one timing or application-provided objective value. */
        void recordMetric(
            Engine& engine,
            std::size_t candidate,
            double value,
            bool beginActivation,
            bool endActivation)
        {
            if(m_budget)
                m_budget->recordMetric(engine, candidate, value);
            else
                m_scheduler.recordMetric(engine, candidate, value, beginActivation, endActivation);
        }

        /** Warn once that a measured runtime is short enough for the instrumentation to dominate it. */
        void warnOnShortRuntime(double runtimeSeconds)
        {
            constexpr auto thresholdSeconds = 200.0e-6;
            if(m_instrumentationOverheadWarning || runtimeSeconds >= thresholdSeconds)
                return;
            m_instrumentationOverheadWarning
                = InstrumentationOverheadWarning{.observedRuntimeSeconds = runtimeSeconds};
            std::clog << "alpakaTune warning: measured runtime for " << m_identity.kernelName() << " ("
                      << runtimeSeconds * 1.0e6
                      << " us) is below 200 us; per-launch instrumentation and "
                         "synchronization commonly costs approximately 20-40 us and may "
                         "outweigh tuning gains. This warning is emitted once for this "
                         "tuner context.\n";
        }

        TunerConfig m_config;
        std::string m_metricName;
        [[no_unique_address]] T_MetricPolicy m_metricPolicy;
        Binding m_binding;
        /** Declared before the space, which draws its seed from it. */
        detail::ExplorationScheduler m_scheduler;
        Space m_space;
        detail::CandidateLedger m_ledger;
        detail::TuningProgress m_progress;
        detail::AdmissionGate m_admission;
        detail::StrategyDriver m_strategy;
        std::optional<detail::BudgetController> m_budget;
        detail::HistoryPersistence m_persistence;
        detail::LaunchIdentity m_identity;
        detail::ExecutionLog m_log;
        std::optional<InstrumentationOverheadWarning> m_instrumentationOverheadWarning;
#ifdef ALPAKA_TUNE_METRICS
        /** alpakaMetrics queue used when TunerConfig::metric is not runtime. */
        metrics::detail::MeasurementQueue m_metricsQueue;
#endif
    };

    /** @brief Construct a tuner from an explicit policy.
     *
     * @param config Tuner policy, validated before construction.
     * @param tunables Runtime, compile-time, and launch-shape candidate bundle.
     * @param contextArguments Components restricting the tuning context. Their
     * order does not affect the persistent fingerprint.
     * - the first alpaka::onHost::concepts::Device binds the tuner to that
     *   device; enqueue then rejects queues of other devices.
     * - every argument restricts the context by the alpaka facets it reports
     *   (API, device kind, executor), looked through get() for handles such as
     *   devices and queues; a queue, a backend and the bare API tag therefore
     *   restrict it alike. Strings and other values restrict it by their name.
     * - at most one customMetric() token selects an application-owned metric.
     *
     * @attention The context is never restricted by launch or kernel argument
     * values. A tuner enqueued with changing FrameSpec values or problem sizes
     * selects the configuration that performed best across all of them. To tune
     * for an exact problem size, create one tuner per size, e.g.
     * makeTuner(config, tunables, device, "n=4096").
     *
     * @warning Without a device argument the tuner is not bound to a device. It
     * accepts queues of any device of the first queue's type and validates each
     * launch against the device of the queue it is enqueued on. All devices share
     * one tuning context and persistent history, so measurements and retired
     * candidates of one device steer the others. Pass the device, or at least an
     * API, device kind or string, to keep measurements of different devices
     * apart.
     */
    template<typename T_TunablesType, typename... T_ContextArguments>
    requires detail::isTunableBundle<T_TunablesType>
    [[nodiscard]] auto makeTuner(
        TunerConfig config,
        T_TunablesType tunables,
        T_ContextArguments const&... contextArguments)
    {
        auto context = detail::TuningContext{contextArguments...};
        static_assert(
            std::tuple_size_v<decltype(context.filter(detail::isMetricArgument))> <= 1u,
            "makeTuner accepts at most one customMetric() token.");
        auto metricPolicy = context.search(detail::isMetricArgument, metric::Timing{});
        using MetricPolicy = decltype(metricPolicy);
        config.validate();
        auto metricName = std::string{"runtime_seconds"};
        if constexpr(!std::same_as<MetricPolicy, metric::Timing>)
        {
            if(config.metric != Metric::runtime)
                throw std::invalid_argument{"customMetric() and TunerConfig::metric select competing metrics."};
            metricName = metricPolicy.name;
        }
        else if(config.metric != Metric::runtime)
        {
            metricName = metricIdentity(config);
        }
        auto history = detail::historyStore(config.history.file, config.history.read, config.history.write);
        auto completeHistory = detail::completeHistoryStore(
            config.completeHistory.file,
            config.completeHistory.read,
            config.completeHistory.write);
        return detail::TunerFactory::make<Tuner<T_TunablesType, ALPAKA_TYPEOF(context), MetricPolicy>>(
            std::move(config),
            std::move(history),
            std::move(completeHistory),
            std::move(tunables),
            std::move(context),
            std::move(metricName),
            std::move(metricPolicy));
    }

    /** @brief Construct a tuner using the process default YAML configuration.
     *
     * Accepts the same context arguments as the TunerConfig overload, including
     * its warning for tuners without a device argument.
     */
    template<typename T_TunablesType, typename... T_ContextArguments>
    requires detail::isTunableBundle<T_TunablesType>
    [[nodiscard]] auto makeTuner(T_TunablesType tunables, T_ContextArguments const&... contextArguments)
    {
        return makeTuner(tunerConfig(), std::move(tunables), contextArguments...);
    }

} // namespace alpakaTune
