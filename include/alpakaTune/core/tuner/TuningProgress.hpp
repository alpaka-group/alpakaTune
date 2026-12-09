// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/tuner/AdaptiveSchedule.hpp"

#include <chrono>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace alpakaTune::detail
{
    /** Candidate index that names no candidate. */
    inline constexpr std::size_t noCandidate = std::numeric_limits<std::size_t>::max();

    /** A retired configuration that improved on every configuration retired before it. */
    struct BestImprovement
    {
        std::size_t candidateIndex{};
        std::size_t executionCount{};
        std::size_t retiredConfigurationCount{};
        double metricValue{};
        double elapsedSeconds{};
    };

    /** @brief Lifecycle of one tuning run: its exploration, how it completed and the winner it selected. */
    struct TuningProgress
    {
        /** Whether the first launch bound histories, strategy and queue. */
        bool schedulingInitialised{};
        /** Whether compatible persistence initialized the tuner. */
        bool loadedFromCache{};
        /** Whether exploration ended; adaptive selection continues afterward. */
        bool explorationComplete{};
        /** Terminal replay state, intentionally independent of adaptive horizon. */
        bool terminal{};
        bool executionBudgetReached{};
        std::size_t bestCandidate{noCandidate};
        TunerCompletionReason completionReason{TunerCompletionReason::none};
        std::size_t executionCount{};
        /** Executions in this adaptive process run; intentionally not restored. */
        std::size_t adaptiveHorizonExecutionCount{};
        std::size_t retiredConfigurationCount{};
        /** Launches of known candidates after exploration and the next probed alternative. */
        std::size_t reuseLaunchCount{};
        std::size_t nextProbeCandidate{};
        double bestRetiredRuntime{std::numeric_limits<double>::infinity()};
        std::vector<BestImprovement> bestImprovements;
        std::chrono::steady_clock::time_point tuningStarted{};
        double startedAtUnixSeconds{};

        /** Count one retired configuration with metric estimate @p metricValue and track improvements. */
        void recordRetired(std::size_t candidate, double metricValue)
        {
            ++retiredConfigurationCount;
            if(metricValue >= bestRetiredRuntime)
                return;
            bestRetiredRuntime = metricValue;
            bestImprovements.push_back(
                BestImprovement{
                    .candidateIndex = candidate,
                    .executionCount = executionCount,
                    .retiredConfigurationCount = retiredConfigurationCount,
                    .metricValue = metricValue,
                    .elapsedSeconds
                    = std::chrono::duration<double>{std::chrono::steady_clock::now() - tuningStarted}.count()});
        }

        /** Start a new run whose exploration continues a loaded history. */
        void resetForNewRun()
        {
            executionCount = 0u;
            adaptiveHorizonExecutionCount = 0u;
            retiredConfigurationCount = 0u;
            bestRetiredRuntime = std::numeric_limits<double>::infinity();
            bestImprovements.clear();
            bestCandidate = noCandidate;
            completionReason = TunerCompletionReason::none;
            terminal = false;
            explorationComplete = false;
            reuseLaunchCount = 0u;
            nextProbeCandidate = 0u;
            executionBudgetReached = false;
            startedAtUnixSeconds = unixSecondsNow();
        }

        /** @brief Clamped progress through the adaptive schedule horizon. */
        [[nodiscard]] auto adaptiveProgress(TunerConfig const& config) const -> double
        {
            if(!config.horizon)
                return 0.0;
            auto const progress
                = static_cast<double>(adaptiveHorizonExecutionCount) / static_cast<double>(*config.horizon);
            return adaptiveProgressWithActiveHistory(progress, loadedFromCache, config.horizonOffsetWithActiveHistory);
        }

        /** @brief Whether the online-fixed execution guard has been reached. */
        [[nodiscard]] auto executionLimitReached(TunerConfig const& config) const noexcept -> bool
        {
            return config.maximumExecutions && executionCount >= *config.maximumExecutions;
        }

        /** @brief Whether the fixed-mode retired-record guard has been reached. */
        [[nodiscard]] auto retiredConfigurationLimitReached(TunerConfig const& config) const noexcept -> bool
        {
            return config.maximumRetiredConfigurations
                   && retiredConfigurationCount >= *config.maximumRetiredConfigurations;
        }

        [[nodiscard]] static auto unixSecondsNow() -> double
        {
            return std::chrono::duration<double>{std::chrono::system_clock::now().time_since_epoch()}.count();
        }
    };
} // namespace alpakaTune::detail
