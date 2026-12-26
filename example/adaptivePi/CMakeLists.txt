#
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#

alpakatune_add_example(adaptivePi src/adaptivePi.cpp)
target_include_directories(alpakaTune_adaptivePi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
