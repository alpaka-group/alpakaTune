// Copyright 2026 Tim Hanel
// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "alpakaTune/tunable/Tunables.hpp"

namespace alpakaTune::detail
{
    /** Names of the tunables that replace launch-specification values instead of kernel arguments. */
    inline constexpr FixedString frameExtentName{"frameExtent"};
    inline constexpr FixedString numFramesName{"numFrames"};
    inline constexpr FixedString numThreadsName{"numThreads"};
    inline constexpr FixedString numBlocksName{"numBlocks"};

    template<FixedString T_name>
    inline constexpr bool isReservedLaunchName
        = sameName<T_name, frameExtentName> || sameName<T_name, numFramesName> || sameName<T_name, numThreadsName>
          || sameName<T_name, numBlocksName>;
} // namespace alpakaTune::detail
