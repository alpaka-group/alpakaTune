#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Build the documentation in every published format; warnings are errors.

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

apt_install doxygen python3 python3-venv
python_environment -r "${ATCI_ROOT}/docs/requirements.txt"

cd "${ATCI_ROOT}"
run doxygen docs/Doxyfile
for format in html singlehtml epub; do
    log "Build the ${format} documentation"
    run python3 -m sphinx -W --keep-going -d docs/_build/doctrees -b "${format}" docs/source "docs/_build/${format}"
done
