#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Build with coverage instrumentation, run the tests and report the line coverage of the public headers. The
# report is written to coverage/: summary.txt, index.html and coverage.xml (Cobertura).

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

build_directory="${ATCI_BUILD_DIR}"
: "${ATCI_COVERAGE_BUILD_JOBS:=2}"

apt_install cmake ninja-build g++ gcovr git python3

cd "${ATCI_ROOT}"
# Serial executor only: instrumented OpenMP kernels are too slow for the test timeouts.
log "Configure with coverage instrumentation"
run cmake -S . -B "${build_directory}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Debug \
    "-DCMAKE_CXX_FLAGS=--coverage -Og" \
    -DalpakaTune_BUILD_TESTING=ON -Dalpaka_DEP_OMP=OFF
run cmake --build "${build_directory}" --parallel "${ATCI_COVERAGE_BUILD_JOBS}"
run ctest --test-dir "${build_directory}" --output-on-failure

log "Report the line coverage of the public headers"
mkdir -p coverage
run gcovr --root . --filter include/alpakaTune/ \
    --txt coverage/summary.txt --html-details coverage/index.html --xml coverage/coverage.xml \
    "${build_directory}/tests"
if [[ "${ATCI_DRY_RUN}" != "ON" ]]; then
    cat coverage/summary.txt
fi
