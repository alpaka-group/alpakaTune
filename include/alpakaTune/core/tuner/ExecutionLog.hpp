// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerInfo.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"

#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alpakaTune::detail
{
    /** A launch whose custom metric the application has yet to provide. */
    struct PendingMetric
    {
        std::size_t executionIndex{};
        std::size_t candidateIndex{};
        bool measure{};
        bool beginActivation{};
        bool endActivation{};
    };

    /** @brief The launches a tuner submitted in this process and the custom metric the latest awaits. */
    class ExecutionLog
    {
    public:
        /** @param limit Number of records kept at least; all records are kept without one. */
        explicit ExecutionLog(std::optional<std::size_t> limit) : m_limit(limit)
        {
        }

        /** @brief Append the record of one submitted launch.
         * @return The number of the launch among all launches of the tuner.
         */
        auto record(
            std::size_t candidate,
            ParameterConfiguration configuration,
            std::optional<double> runtimeSeconds,
            ConfigurationValidity valid) -> std::size_t
        {
            // Dropping the older half at once keeps the records contiguous for records() at
            // amortized constant cost per launch.
            if(m_limit && m_records.size() / 2u >= *m_limit)
                m_records.erase(m_records.begin(), m_records.end() - static_cast<std::ptrdiff_t>(*m_limit));
            auto const executionIndex = m_launchCount++;
            m_records.push_back(
                ExecutedConfiguration{
                    .executionIndex = executionIndex,
                    .candidateIndex = candidate,
                    .configuration = std::move(configuration),
                    .runtimeSeconds = runtimeSeconds,
                    .metricValue = runtimeSeconds,
                    .measured = runtimeSeconds.has_value(),
                    .valid = std::move(valid)});
            return executionIndex;
        }

        /** Retained records, oldest first; invalidated by the next record(). */
        [[nodiscard]] auto records() const noexcept -> std::span<ExecutedConfiguration const>
        {
            return m_records;
        }

        /** @throws std::logic_error before the first record. */
        [[nodiscard]] auto last() const -> ExecutedConfiguration const&
        {
            if(m_records.empty())
                throw std::logic_error{"The tuner has not launched a configuration."};
            return m_records.back();
        }

        [[nodiscard]] auto lastCandidateIndex() const noexcept -> std::size_t
        {
            return m_records.empty() ? std::numeric_limits<std::size_t>::max() : m_records.back().candidateIndex;
        }

        [[nodiscard]] auto launchCount() const noexcept -> std::size_t
        {
            return m_launchCount;
        }

        /** Let the latest launch await its custom metric. */
        void awaitMetric(PendingMetric pending)
        {
            m_pendingMetric = pending;
        }

        /** Whether a measured launch awaits its custom metric. */
        [[nodiscard]] auto measurementPending() const noexcept -> bool
        {
            return m_pendingMetric && m_pendingMetric->measure;
        }

        /** @brief The launch awaiting a metric; it must be the latest launch.
         * @throws std::logic_error otherwise.
         */
        [[nodiscard]] auto pending() const -> PendingMetric const&
        {
            if(!m_pendingMetric || m_records.empty()
               || m_pendingMetric->executionIndex != m_records.back().executionIndex)
                throw std::logic_error{"The most recent enqueue is not awaiting a custom metric."};
            return *m_pendingMetric;
        }

        /** Store the metric of the latest launch and stop awaiting it. */
        void provideMetric(double value, bool measured)
        {
            auto& execution = m_records.back();
            execution.metricValue = value;
            execution.measured = measured;
            m_pendingMetric.reset();
        }

        /** Stop awaiting a metric; returns the launch that awaited one. */
        auto takePending() -> std::optional<PendingMetric>
        {
            return std::exchange(m_pendingMetric, std::nullopt);
        }

    private:
        std::optional<std::size_t> m_limit;
        std::vector<ExecutedConfiguration> m_records;
        std::size_t m_launchCount{};
        std::optional<PendingMetric> m_pendingMetric;
    };
} // namespace alpakaTune::detail
