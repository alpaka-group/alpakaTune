#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Run the pre-commit hooks on all files.

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

apt_install git python3 python3-venv
python_environment pre-commit==4.3.0

# Containers may check the repository out as another user. The setting is passed through the environment, so
# the git configuration of the machine stays untouched.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="${ATCI_ROOT}"

cd "${ATCI_ROOT}"
# The branch guard is for local commits; after a push to dev this job runs on the dev branch itself.
SKIP=no-commit-to-branch run pre-commit run --all-files --show-diff-on-failure
