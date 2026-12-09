// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/core/TuningMetric.hpp"
#include "alpakaTune/core/tuner/Admission.hpp"
#include "alpakaTune/core/tuner/BudgetController.hpp"
#include "alpakaTune/core/tuner/CandidateLedger.hpp"
#include "alpakaTune/core/tuner/ExplorationScheduler.hpp"
#include "alpakaTune/core/tuner/HistoryPersistence.hpp"
#include "alpakaTune/core/tuner/LaunchIdentity.hpp"
#include "alpakaTune/core/tuner/StrategyDriver.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"
#include "alpakaTune/core/tuner/TuningProgress.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"

#include <cstddef>
#include <optional>
#include <string>

namespace alpakaTune::detail
{
    /** @brief The components of one tuner, as its scheduler, budget, strategy and persistence see them.
     *
     * Components never store references to each other: the tuner creates this
     * view for each operation and passes it to the component that needs its
     * collaborators. A moved tuner therefore stays consistent.
     *
     * @tparam T_Space The ParameterSpace of the tuner.
     * @tparam T_Binding The DeviceBinding of the tuner.
     */
    template<typename T_Space, typename T_Binding>
    struct TuningEngine
    {
        TunerConfig const& config;
        T_Space& space;
        CandidateLedger& ledger;
        TuningProgress& progress;
        AdmissionGate& admission;
        StrategyDriver& strategy;
        ExplorationScheduler& scheduler;
        /** Present when TunerConfig::budget is set. */
        std::optional<BudgetController>& budget;
        HistoryPersistence& persistence;
        LaunchIdentity const& identity;
        T_Binding const& binding;
        std::string const& metricName;
        TuningMetricKind metricKind;

        /** @brief Describe this tuner's task for a strategy and for the complete history. */
        [[nodiscard]] auto tuningProblem() const -> TuningProblem
        {
            auto const properties = binding.properties();
            auto problem = TuningProblem{
                .kernel = identity.kernelName(),
                .launchSpecification = identity.launchSpecification(),
                .context = contextNames(binding.context()),
                .workloadId = workloadId(
                    space,
                    binding.context(),
                    identity.kernelName(),
                    identity.launchSpecification(),
                    metricKind,
                    metricName),
                .device
                = {.name = std::string{properties.getName()},
                   .multiProcessorCount = static_cast<std::size_t>(properties.multiProcessorCount),
                   .warpSize = static_cast<std::size_t>(properties.warpSize),
                   .maxThreadsPerBlock = static_cast<std::size_t>(properties.maxThreadsPerBlock),
                   .maxBlocksPerGrid = static_cast<std::size_t>(properties.maxBlocksPerGrid),
                   .globalMemCapacityBytes = static_cast<std::size_t>(properties.globalMemCapacityBytes),
                   .sharedMemPerBlockBytes = static_cast<std::size_t>(properties.sharedMemPerBlockBytes)},
                .dimensions = {},
                .candidateCount = space.size(),
                .candidateCatalog = space.usesCandidateCatalog()};
            space.appendDimensions(problem);
            return problem;
        }
    };
} // namespace alpakaTune::detail
