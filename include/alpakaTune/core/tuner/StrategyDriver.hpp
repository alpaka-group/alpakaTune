// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TunerConfig.hpp"
#include "alpakaTune/interfaces/Strategy.hpp"
#include "alpakaTune/store/RuntimeHistory.hpp"
#include "alpakaTune/strategy/StrategyFactory.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace alpakaTune::detail
{
    /** Outcome of one strategy recommendation. */
    struct CandidateRecommendation
    {
        std::size_t candidate{};
        RecommendationDisposition disposition{};
        /** The proposal revealed a candidate that the tuning space or the launch forbids.
         *
         * Such a proposal narrows the search and is not a strategy retry: every candidate is discovered
         * as illegal at most once, so these proposals are bounded by the candidate count, and a strategy
         * crossing a long run of illegal candidates still reaches the legal ones behind it.
         */
        bool discoveredIllegalCandidate{};
    };

    /** Measured runtime of @p candidate and its comparison with the current best candidate. */
    template<typename T_Engine>
    [[nodiscard]] auto runtimeObservation(T_Engine const& engine, std::size_t candidate)
        -> std::optional<RuntimeObservation>
    {
        auto const& ledger = engine.ledger;
        if(candidate >= engine.space.size() || !ledger.usable(candidate) || ledger.empty()
           || ledger.history(candidate).empty())
            return std::nullopt;
        auto const& history = ledger.history(candidate);
        auto const statistics = history.statistics();
        auto comparison = RuntimeComparison::unavailable;
        if(auto const incumbent = ledger.best(); incumbent && *incumbent != candidate)
            comparison = mannWhitneyUCompare(
                history,
                ledger.history(*incumbent),
                engine.config.mannWhitneyMinimumSamples,
                engine.config.mannWhitneyAlpha);
        return RuntimeObservation{
            statistics.estimate(),
            statistics.sampleCount,
            statistics.acceptedSampleCount,
            history.state(),
            comparison,
            statistics.confidenceReached};
    }

    /** The view of a tuner that its strategy queries. */
    template<typename T_Engine>
    class TunerStrategyView final : public StrategyContext
    {
    public:
        explicit TunerStrategyView(T_Engine const& engine) : m_engine(engine)
        {
        }

        [[nodiscard]] auto parameterSizes() const noexcept -> std::span<std::size_t const> override
        {
            return m_engine.space.dimensionSizes();
        }

        [[nodiscard]] auto runtimeFor(ParameterConfiguration const& configuration) const
            -> std::optional<RuntimeObservation> override
        {
            try
            {
                return runtimeObservation(m_engine, m_engine.space.candidateFor(configuration));
            }
            catch(std::invalid_argument const&)
            {
                return std::nullopt;
            }
        }

        [[nodiscard]] auto hasCandidateCatalog() const noexcept -> bool override
        {
            return m_engine.space.usesCandidateCatalog();
        }

        [[nodiscard]] auto candidateCount() const noexcept -> std::size_t override
        {
            return m_engine.space.size();
        }

        [[nodiscard]] auto candidateConfiguration(std::size_t id) const -> ParameterConfiguration override
        {
            return m_engine.space.normalizedConfiguration(id);
        }

        [[nodiscard]] auto candidateAvailable(std::size_t id) const -> bool override
        {
            return candidateValid(id) && !m_engine.scheduler.queued(id)
                   && (m_engine.config.selection != SelectionPolicy::fixed
                       || !m_engine.ledger.history(id).isFinished());
        }

        [[nodiscard]] auto candidateValid(std::size_t id) const -> bool override
        {
            return id < m_engine.space.size() && !m_engine.ledger.rejected(id) && m_engine.ledger.usable(id);
        }

        [[nodiscard]] auto candidatePermitted(std::size_t id) const -> bool override
        {
            return candidateValid(id) && m_engine.space.accepts(m_engine.space.indices(id));
        }

        [[nodiscard]] auto candidateObservation(std::size_t id) const -> std::optional<RuntimeObservation> override
        {
            return runtimeObservation(m_engine, id);
        }

    private:
        T_Engine const& m_engine;
    };

    /** @brief The proposal strategy of a tuner, its saved state and the time spent on its recommendations. */
    class StrategyDriver
    {
    public:
        /** Null before the first launch and during offline replay, which proposes nothing. */
        [[nodiscard]] auto strategy() const noexcept -> ParameterStrategy const*
        {
            return m_strategy.get();
        }

        /** Diagnostic text of the strategy, absent when it reports none. */
        [[nodiscard]] auto status() const -> std::optional<std::string>
        {
            if(m_strategy)
                if(auto status = m_strategy->status(); !status.empty())
                    return status;
            return std::nullopt;
        }

        /** @brief Offer the strategy state of a loaded history.
         *
         * The compact history is offered first; the complete history is the fallback.
         */
        void offerLoadedState(std::optional<std::string> state)
        {
            if(!state)
                return;
            (m_loadedState ? m_loadedFallbackState : m_loadedState) = std::move(state);
        }

        [[nodiscard]] auto hasLoadedState() const noexcept -> bool
        {
            return m_loadedState.has_value();
        }

        /** State to save with the history; offline replay keeps the loaded state so that
         * rewriting the history does not lose it. Empty when there is none. */
        [[nodiscard]] auto savedState() const -> std::string
        {
            return m_strategy              ? m_strategy->saveState()
                   : m_loadedState         ? *m_loadedState
                   : m_loadedFallbackState ? *m_loadedFallbackState
                                           : std::string{};
        }

        /** Create the configured strategy and restore a loaded state into it. */
        template<typename T_Engine>
        void create(T_Engine& engine, std::uint64_t seed)
        {
            auto const& config = engine.config;
            auto const selectedStrategy = config.selectedStrategyName();
            m_strategy = config.strategy == StrategyKind::custom ? config.customStrategy->make(
                                                                       StrategySetup{
                                                                           .problem = engine.tuningProblem(),
                                                                           .seed = seed,
                                                                           .options = config.strategyOptions})
                                                                 : makeParameterStrategy(config.strategy, seed);
            if(!m_strategy)
                throw std::invalid_argument{
                    "The factory of strategy '" + selectedStrategy + "' returned no strategy."};
            if(engine.space.usesCandidateCatalog() && !m_strategy->supportsCandidateCatalog())
                throw std::invalid_argument{
                    "Strategy '" + selectedStrategy
                    + "' cannot search a generated candidate catalog; it must override supportsCandidateCatalog() "
                      "and recommendCandidate()."};
            if(m_loadedState && !m_strategy->restoreState(*m_loadedState) && m_loadedFallbackState)
                static_cast<void>(m_strategy->restoreState(*m_loadedFallbackState));
            m_loadedState.reset();
            m_loadedFallbackState.reset();
        }

        /** @brief Request and process exactly one strategy recommendation. */
        template<typename T_Engine>
        [[nodiscard]] auto recommend(T_Engine& engine) -> std::optional<CandidateRecommendation>
        {
            auto const& space = engine.space;
            if(engine.scheduler.queue() && !engine.budget && engine.config.selection == SelectionPolicy::fixed
               && engine.scheduler.allFixedCandidatesAdmitted(engine))
                return std::nullopt;
            auto const start = std::chrono::steady_clock::now();
            auto const strategyContext = TunerStrategyView<T_Engine>{engine};
            auto recommendation = ParameterConfiguration{};
            auto candidate = std::size_t{};
            if(space.usesCandidateCatalog())
            {
                auto const selected = m_strategy->recommendCandidate(strategyContext);
                if(!selected)
                    return std::nullopt;
                candidate = *selected;
                if(candidate >= space.size())
                    throw std::invalid_argument{"Strategy returned an unknown candidate ID."};
                recommendation = space.normalizedConfiguration(candidate);
            }
            else
            {
                recommendation = m_strategy->recommend(strategyContext);
                validateParameterConfiguration(recommendation, std::span{space.dimensionSizes()});
                candidate = space.candidateFor(recommendation);
            }
            auto const disposition = engine.admission.admit(engine, candidate);
            if(space.usesCandidateCatalog())
                m_strategy->candidateRecommendationResult(candidate, recommendation, disposition);
            else
                m_strategy->recommendationResult(recommendation, disposition);
            m_recommendationSeconds += std::chrono::duration<double>{std::chrono::steady_clock::now() - start}.count();
            return CandidateRecommendation{candidate, disposition, engine.admission.discoveredIllegalCandidate()};
        }

        /** Tell the strategy that the application invalidated @p candidate. */
        template<typename T_Engine>
        void invalidated(T_Engine& engine, std::size_t candidate)
        {
            if(!m_strategy)
                return;
            if(engine.space.usesCandidateCatalog())
                m_strategy->candidateInvalidated(candidate, engine.space.normalizedConfiguration(candidate));
            else
                m_strategy->configurationInvalidated(engine.space.normalizedConfiguration(candidate));
        }

        /** Time spent on recommendations since resetRecommendationTime(). */
        [[nodiscard]] auto recommendationSeconds() const noexcept -> double
        {
            return m_recommendationSeconds;
        }

        void resetRecommendationTime() noexcept
        {
            m_recommendationSeconds = 0.0;
        }

    private:
        std::unique_ptr<ParameterStrategy> m_strategy;
        std::optional<std::string> m_loadedState;
        std::optional<std::string> m_loadedFallbackState;
        double m_recommendationSeconds{};
    };
} // namespace alpakaTune::detail
