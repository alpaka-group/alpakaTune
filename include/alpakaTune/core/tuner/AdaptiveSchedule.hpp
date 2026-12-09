// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

/** @file
 * Admission probabilities and temperatures of the adaptive selection schedule.
 */

namespace alpakaTune::detail
{
    /** @brief Normalized sigmoid used to admit adaptive revisits.
     *
     * @param progress Execution progress; clamped to [0, 1].
     * @param steepness Positive sigmoid steepness.
     * @return A probability normalized to exactly 0 at progress 0 and exactly 1
     * at progress 1.
     */
    [[nodiscard]] inline auto normalizedLogisticAdmission(double progress, double steepness) -> double
    {
        progress = std::clamp(progress, 0.0, 1.0);
        auto const sigmoid = [](double value) { return 1.0 / (1.0 + std::exp(-value)); };
        auto const lower = sigmoid(-steepness / 2.0);
        auto const upper = sigmoid(steepness / 2.0);
        return std::clamp((sigmoid(steepness * (progress - 0.5)) - lower) / (upper - lower), 0.0, 1.0);
    }

    /** @brief Exponentially interpolate the adaptive score temperature.
     * @param progress Execution progress; clamped to [0, 1].
     * @param start Temperature at progress zero.
     * @param end Temperature at and after the schedule horizon.
     */
    [[nodiscard]] inline auto adaptiveScoreTemperature(double progress, double start, double end) -> double
    {
        progress = std::clamp(progress, 0.0, 1.0);
        return start * std::pow(end / start, progress);
    }

    /** @brief Stretch one adaptive horizon over a history-aware progress range.
     *
     * A fresh tuner keeps the original [0, 1] schedule. A tuner initialized from
     * compatible measured history maps its new-run progress onto [offset, 1].
     */
    [[nodiscard]] inline auto adaptiveProgressWithActiveHistory(double progress, bool activeHistory, double offset)
        -> double
    {
        progress = std::clamp(progress, 0.0, 1.0);
        if(!activeHistory)
            return progress;
        return offset + (1.0 - offset) * progress;
    }

    /** @brief Boltzmann admission probability relative to the current best.
     *
     * The best candidate and any equally fast candidate receive probability one.
     * Slower candidates decay according to their relative slowdown, keeping the
     * gate invariant under uniform runtime scaling.
     */
    [[nodiscard]] inline auto relativeScoreAdmission(double score, double best, double temperature) -> double
    {
        if(!std::isfinite(score) || !std::isfinite(best) || score < 0.0 || best < 0.0 || !std::isfinite(temperature)
           || temperature <= 0.0)
            throw std::invalid_argument{"Adaptive admission received an invalid score."};
        auto const scale = std::max(best, std::numeric_limits<double>::min());
        auto const relativeSlowdown = std::max(0.0, score / scale - 1.0);
        return std::exp(-relativeSlowdown / temperature);
    }
} // namespace alpakaTune::detail
