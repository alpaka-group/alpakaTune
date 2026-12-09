// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/Persistence.hpp"
#include "alpakaTune/core/tuner/TuningContext.hpp"
#include "alpakaTune/space/SpaceConfig.hpp"
#include "alpakaTune/tunable/Tunables.hpp"

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

/** @file
 * JSON form of the configurations and the candidate catalog of a ParameterSpace.
 */

#if ALPAKA_TUNE_HAS_JSON
namespace alpakaTune::detail
{
    /** A value as JSON: numbers and enumerations as numbers, vectors as arrays, other values as text. */
    template<typename T_Value>
    [[nodiscard]] auto serializedCompactValue(T_Value const& value) -> nlohmann::json
    {
        using Type = std::remove_cvref_t<T_Value>;
        if constexpr(alpaka::isVector_v<Type>)
        {
            auto result = nlohmann::json::array();
            for(std::size_t dimension = 0u; dimension < Type::dim(); ++dimension)
                result.push_back(serializedCompactValue(value[dimension]));
            return result;
        }
        else if constexpr(std::is_enum_v<Type>)
        {
            return static_cast<std::underlying_type_t<Type>>(value);
        }
        else if constexpr(std::is_arithmetic_v<Type>)
        {
            return value;
        }
        else
        {
            return printable(value);
        }
    }

    template<typename T_Entry, bool T_compact, typename T_Space>
    void appendSerializedEntry(
        nlohmann::json& configuration,
        T_Space const& space,
        typename T_Space::Indices const& indices)
    {
        static_cast<void>(space.template withValue<T_Entry::name>(
            indices,
            [&configuration](auto const& value)
            {
                if constexpr(T_compact)
                    configuration[std::string{T_Entry::name.view()}] = serializedCompactValue(value);
                else
                    configuration[std::string{T_Entry::name.view()}] = printable(value);
                return true;
            }));
    }

    template<bool T_compact, typename T_Space>
    [[nodiscard]] auto serializedEntries(T_Space const& space, std::size_t candidate) -> nlohmann::json
    {
        auto configuration = nlohmann::json::object();
        auto const indices = space.indices(candidate);
        std::apply(
            [&configuration, &space, &indices](auto const&... entries)
            { (appendSerializedEntry<ALPAKA_TYPEOF(entries), T_compact>(configuration, space, indices), ...); },
            space.tunables().entries());
        return configuration;
    }

    /** Object of the printable values of @p candidate, one member per tunable. */
    template<typename T_Space>
    [[nodiscard]] auto serializedConfiguration(T_Space const& space, std::size_t candidate) -> nlohmann::json
    {
        return serializedEntries<false>(space, candidate);
    }

    /** Object of the compact values of @p candidate, one member per tunable; see serializedCompactValue(). */
    template<typename T_Space>
    [[nodiscard]] auto serializedCompactConfiguration(T_Space const& space, std::size_t candidate) -> nlohmann::json
    {
        return serializedEntries<true>(space, candidate);
    }

    /** Find the indices of the stored compact value of tunable @p T_Entry. */
    template<typename T_Entry, typename T_Space>
    [[nodiscard]] auto resolveCompactEntry(
        T_Space const& space,
        nlohmann::json const& stored,
        typename T_Space::Indices& indices) -> bool
    {
        using Traits = typename T_Space::Traits;
        using Values = typename T_Entry::ValuesType;
        constexpr auto offset = Traits::template dimensionOffset<T_Entry::name>;
        constexpr auto dimensions = candidateDimensionCount<Values>;
        auto const& sizes = space.dimensionSizes();
        if constexpr(dimensions == 1u && requires { std::declval<Values>().minimum(); })
        {
            auto const& entry = std::get<Traits::template index<T_Entry::name>>(space.tunables().entries());
            auto const index = entry.values.indexOf(stored.template get<typename Values::value_type>());
            if(!index)
                return false;
            indices[offset] = *index;
            return true;
        }
        else if constexpr(dimensions == 1u)
        {
            for(std::size_t index = 0u; index < sizes.at(offset); ++index)
            {
                indices[offset] = index;
                auto matches = false;
                static_cast<void>(space.template withValue<T_Entry::name>(
                    indices,
                    [&stored, &matches](auto const& value)
                    {
                        matches = serializedCompactValue(value) == stored;
                        return true;
                    }));
                if(matches)
                    return true;
            }
            return false;
        }
        else
        {
            if(!stored.is_array() || stored.size() != dimensions)
                return false;
            for(std::size_t dimension = 0u; dimension < dimensions; ++dimension)
            {
                auto matched = false;
                for(std::size_t index = 0u; index < sizes.at(offset + dimension); ++index)
                {
                    indices[offset + dimension] = index;
                    auto componentMatches = false;
                    static_cast<void>(space.template withValue<T_Entry::name>(
                        indices,
                        [&stored, &componentMatches, dimension](auto const& value)
                        {
                            componentMatches = serializedCompactValue(value[dimension]) == stored.at(dimension);
                            return true;
                        }));
                    if(componentMatches)
                    {
                        matched = true;
                        break;
                    }
                }
                if(!matched)
                    return false;
            }
            return true;
        }
    }

    template<typename T_Entry, typename T_Space>
    [[nodiscard]] auto resolveCompactConfigurationEntry(
        T_Space const& space,
        nlohmann::json const& configuration,
        typename T_Space::Indices& indices) -> bool
    {
        auto const found = configuration.find(std::string{T_Entry::name.view()});
        return found != configuration.end() && resolveCompactEntry<T_Entry>(space, *found, indices);
    }

    /** The candidate whose compact configuration equals @p configuration, if it is registered and permitted. */
    template<typename T_Space>
    [[nodiscard]] auto candidateForCompactConfiguration(T_Space const& space, nlohmann::json const& configuration)
        -> std::optional<std::size_t>
    {
        if(!configuration.is_object() || configuration.size() != std::tuple_size_v<typename T_Space::Entries>)
            return std::nullopt;
        auto indices = typename T_Space::Indices{};
        auto valid = true;
        std::apply(
            [&](auto const&... entries)
            {
                ((valid
                  = resolveCompactConfigurationEntry<ALPAKA_TYPEOF(entries)>(space, configuration, indices) && valid),
                 ...);
            },
            space.tunables().entries());
        if(!valid || !space.accepts(indices))
            return std::nullopt;
        auto const candidate = space.candidates().find(indices);
        if(!candidate || serializedCompactConfiguration(space, *candidate) != configuration)
            return std::nullopt;
        return candidate;
    }

    /** The generated candidate catalog of @p space and the state of its generator. */
    template<typename T_Space>
    [[nodiscard]] auto serializedCandidateSpace(T_Space const& space) -> nlohmann::json
    {
        auto const& candidates = space.candidates();
        auto const info = candidates.info();
        return {
            {"declared_combination_count",
             info.declaredCombinationCount ? nlohmann::json(*info.declaredCombinationCount) : nlohmann::json(nullptr)},
            {"domain_exhausted", info.domainExhausted},
            {"distinct_measured_count", info.distinctMeasuredCandidateCount},
            {"version", 1u},
            {"catalog", candidates.catalog()},
            {"global_candidates", candidates.globalCandidates()},
            {"cursor", candidates.cursor()},
            {"revision", candidates.revision()},
            {"state", static_cast<unsigned>(candidates.state())},
            {"random_state", candidates.randomState()}};
    }

    /** Refresh the catalog saved in @p cache when it grew or changed state. */
    template<typename T_Space>
    void updateCandidateSpaceCache(nlohmann::json& cache, T_Space const& space)
    {
        if(!space.usesCandidateCatalog())
            return;
        auto& saved = cache["candidate_space"];
        if(!saved.is_object() || !saved.contains("catalog") || saved["catalog"].size() != space.size()
           || saved.value("state", std::numeric_limits<unsigned>::max())
                  != static_cast<unsigned>(space.candidates().state()))
        {
            saved = serializedCandidateSpace(space);
        }
        else
            saved["distinct_measured_count"] = space.candidates().info().distinctMeasuredCandidateCount;
    }

    /** @brief Restore the candidate catalog saved in @p cache.
     *
     * The saved catalog must extend the current one and contain only legal candidates.
     * @return Whether @p cache matches @p space; @p space is unchanged otherwise.
     */
    template<typename T_Space>
    auto restoreCandidateSpace(T_Space& space, nlohmann::json const& cache) -> bool
    {
        if(!space.usesCandidateCatalog())
            return !cache.contains("candidate_space");
        try
        {
            auto const& saved = cache.at("candidate_space");
            if(saved.at("version").get<unsigned>() != 1u)
                return false;
            auto rows = saved.at("catalog").template get<std::vector<typename T_Space::Indices>>();
            auto const& catalog = space.candidates().catalog();
            if(rows.size() < space.size())
                return false;
            if(!std::equal(catalog.begin(), catalog.end(), rows.begin()))
                return false;
            for(auto const& row : rows)
                if(!space.legal(row))
                    return false;
            auto const state = saved.at("state").get<unsigned>();
            if(state > static_cast<unsigned>(SpaceState::stalled))
                return false;
            auto restored = space.candidates();
            restored.restore(
                std::move(rows),
                saved.at("cursor").get<std::size_t>(),
                saved.at("revision").get<std::size_t>(),
                static_cast<SpaceState>(state),
                saved.at("global_candidates").get<std::vector<bool>>());
            restored.restoreRandomState(saved.at("random_state").get<std::string>());
            space.candidates() = std::move(restored);
            return true;
        }
        catch(std::exception const&)
        {
            return false;
        }
    }
} // namespace alpakaTune::detail
#endif
