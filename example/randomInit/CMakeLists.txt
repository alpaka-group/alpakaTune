#
# Copyright 2023 Benjamin Worpitz, Jan Stephan
# SPDX-License-Identifier: MPL-2.0
#

alpakatune_add_example(randomInit src/randomInit.cpp)
target_include_directories(alpakaTune_randomInit PRIVATE src)
