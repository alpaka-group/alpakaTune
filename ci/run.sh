#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Run the tests of one job that ci/build.sh built. Jobs for CUDA and HIP only compile unless ATCI_RUN_TESTS=ON,
# which a runner with the matching GPU sets.

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
toolchain_environment

if ! tests_enabled; then
    log "Skip the tests: the ${ATCI_BACKEND} backend needs a GPU (set ATCI_RUN_TESTS=ON to run them)"
    exit 0
fi

log "Run the tests of ${ATCI_COMPILER} (${ATCI_BACKEND})"
run ctest --test-dir "${ATCI_BUILD_DIR}" --output-on-failure
