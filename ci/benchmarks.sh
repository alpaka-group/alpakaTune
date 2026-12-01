#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Test the benchmark runner and visualizer scripts.

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

apt_install python3 python3-venv
python_environment -r "${ATCI_ROOT}/benchmarks/requirements.txt" pytest

cd "${ATCI_ROOT}"
run python3 -m pytest benchmarks
