// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/core/TuningMetric.hpp"

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>

/** @file
 * Context arguments of makeTuner, their identity names and the seeds and fingerprints derived from them.
 */

namespace alpakaTune::detail
{
    /** Device placeholder of a tuner whose context is not restricted to a device.
     *
     * Such a tuner takes its device from the current queue and shares one tuning
     * context and persistent history between all devices of that queue type.
     */
    struct UnboundDevice
    {
    };

    template<typename T>
    [[nodiscard]] auto typeName() -> std::string
    {
#if defined(__clang__) || defined(__GNUC__)
        std::string_view signature{__PRETTY_FUNCTION__};
        auto const begin = signature.find("T = ") + 4u;
        auto const end = signature.find_first_of(";]", begin);
        return std::string{signature.substr(begin, end - begin)};
#elif defined(_MSC_VER)
        std::string_view signature{__FUNCSIG__};
        auto const begin = signature.find("typeName<") + 9u;
        auto const end = signature.find(">", begin);
        return std::string{signature.substr(begin, end - begin)};
#else
        return typeid(T).name();
#endif
    }

    template<typename T>
    [[nodiscard]] auto printable(T const& value) -> std::string
    {
        if constexpr(std::convertible_to<T, std::string_view>)
            return std::string{std::string_view{value}};
        else if constexpr(requires { value.toString(); })
            return value.toString();
        else if constexpr(requires { value.getName(); })
            return value.getName();
        else if constexpr(requires { std::to_string(value); })
            return std::to_string(value);
        else
            return typeName<T>();
    }

    template<typename T>
    [[nodiscard]] auto identityName(T const& value) -> std::string
    {
        if constexpr(std::convertible_to<T, std::string_view>)
            return std::string{std::string_view{value}};
        else if constexpr(requires { value.getName(); })
            return std::string{value.getName()};
        else
            return printable(value);
    }

    /** @brief The context arguments of makeTuner, searchable by category.
     *
     * Predicates receive std::type_identity<Argument> so that they remain constant
     * expressions for arguments carrying runtime state.
     */
    template<typename... T_Arguments>
    struct TuningContext
    {
        std::tuple<T_Arguments...> arguments;

        constexpr explicit TuningContext(T_Arguments const&... entries) : arguments{entries...}
        {
        }

        /** Index of the first device argument, or the argument count. */
        static constexpr std::size_t deviceIndex = []
        {
            auto index = std::size_t{0u};
            auto found = false;
            ((found = found || alpaka::onHost::concepts::Device<T_Arguments>, index += found ? 0u : 1u), ...);
            return index;
        }();
        /** Whether the context is restricted to, and checked against, a device. */
        static constexpr bool hasDevice = deviceIndex < sizeof...(T_Arguments);
        using DeviceType = typename std::conditional_t<
            hasDevice,
            std::tuple_element<deviceIndex, std::tuple<T_Arguments..., UnboundDevice>>,
            std::type_identity<UnboundDevice>>::type;

        /** The first device argument; only available when hasDevice. */
        [[nodiscard]] constexpr auto getDevice() const -> DeviceType const& requires hasDevice
        {
            return std::get<deviceIndex>(arguments);
        }

        /** All arguments matching the predicate, in argument order. */
        constexpr auto filter(auto predicate) const
        {
            return std::apply(
                [&](auto const&... entries)
                {
                    return std::tuple_cat(
                        [&](auto const& entry)
                        {
                            if constexpr(predicate(std::type_identity<ALPAKA_TYPEOF(entry)>{}))
                                return std::tuple{entry};
                            else
                                return std::tuple{};
                        }(entries)...);
                },
                arguments);
        }

        /** The first argument matching the predicate, or fallback. */
        constexpr auto search(auto predicate, auto fallback) const
        {
            auto const matches = filter(predicate);
            if constexpr(std::tuple_size_v<ALPAKA_TYPEOF(matches)> == 0u)
                return fallback;
            else
                return std::get<0>(matches);
        }
    };

    template<typename... T_Arguments>
    TuningContext(T_Arguments const&...) -> TuningContext<std::decay_t<T_Arguments const>...>;

    inline constexpr auto isMetricArgument = []<typename T>(std::type_identity<T>) { return isCustomMetricToken<T>; };
    inline constexpr auto isIdentityArgument
        = []<typename T>(std::type_identity<T>) { return !isCustomMetricToken<T>; };

    /** The object an argument describes: the handle target for HasGet handles. */
    [[nodiscard]] constexpr auto const& contextTarget(auto const& argument)
    {
        if constexpr(alpaka::concepts::HasGet<decltype(argument)>)
            return *argument.get();
        else
            return argument;
    }

    /** Identity names of one context argument.
     *
     * Every alpaka facet the argument reports (API, device kind, executor)
     * contributes a name, so a queue, a device, a backend and the bare API tag
     * restrict the context alike; any other value contributes its own name.
     */
    [[nodiscard]] auto contextNames(auto const& argument) -> std::vector<std::string>
    {
        auto const& target = contextTarget(argument);
        auto names = std::vector<std::string>{};
        if constexpr(requires { alpaka::internal::getApi(target); })
            names.push_back("api=" + printable(alpaka::internal::getApi(target)));
        if constexpr(requires { alpaka::internal::getDeviceKind(target); })
            names.push_back("deviceKind=" + printable(alpaka::internal::getDeviceKind(target)));
        if constexpr(requires { alpaka::internal::getExecutor(target); })
            names.push_back("executor=" + printable(alpaka::internal::getExecutor(target)));
        if(names.empty() || requires { argument.getName(); })
            names.push_back(typeName<ALPAKA_TYPEOF(argument)>() + "=" + identityName(argument));
        return names;
    }

    /** Sorted identity names of a context, used when writing persistent data. */
    template<typename... T_Arguments>
    [[nodiscard]] auto contextNames(TuningContext<T_Arguments...> const& context) -> std::vector<std::string>
    {
        auto names = std::vector<std::string>{};
        std::apply(
            [&](auto const&... entries)
            { (std::ranges::copy(contextNames(entries), std::back_inserter(names)), ...); },
            context.filter(isIdentityArgument));
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        return names;
    }

    inline auto hashFingerprint(std::string_view text) -> std::string
    {
        std::uint64_t value = 14'695'981'039'346'656'037ull;
        for(auto const character : text)
        {
            value ^= static_cast<unsigned char>(character);
            value *= 1'099'511'628'211ull;
        }
        std::ostringstream output;
        output << std::hex << std::setw(16) << std::setfill('0') << value;
        return output.str();
    }

    /** Mix a stable context fingerprint into a configured base seed. */
    [[nodiscard]] inline auto contextSeed(std::uint64_t baseSeed, std::string_view fingerprint) noexcept
        -> std::uint64_t
    {
        auto seed = std::uint64_t{14'695'981'039'346'656'037ull} ^ baseSeed;
        for(auto const character : fingerprint)
        {
            seed ^= static_cast<unsigned char>(character);
            seed *= 1'099'511'628'211ull;
        }
        return seed;
    }

    /** Create the explicitly requested nondeterministic process-local base seed. */
    [[nodiscard]] inline auto nondeterministicSeed() -> std::uint64_t
    {
        auto source = std::random_device{};
        auto seed = std::uint64_t{source()};
        seed = (seed << 32u) ^ std::uint64_t{source()};
        return seed;
    }
} // namespace alpakaTune::detail
