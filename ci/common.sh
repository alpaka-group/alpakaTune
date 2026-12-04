#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Settings and helpers shared by the CI scripts. Source this file; do not execute it.
# Nothing in here depends on the CI service that runs the job.

set -euo pipefail

ATCI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ATCI_ROOT

# One job is described by these variables. ci/matrix.py sets them for every generated job; the defaults describe a
# host build with the default compiler of the image.
: "${ATCI_COMPILER:=gcc}" # <name>[@<major version>] with the name gcc, clang, nvcc or icpx
: "${ATCI_BACKEND:=host}" # host, cuda, hip or oneapi
: "${ATCI_TBB:=OFF}" # ON also enables the TBB executor
: "${ATCI_METRICS:=OFF}" # ON builds with alpakaMetrics
: "${ATCI_PAPI:=}" # ON or OFF sets alpakaMetrics_DEP_PAPI; empty keeps its default
: "${ATCI_PERSISTENCE:=ON}" # OFF compiles saved histories and the JSON dependency out
: "${ATCI_INSTALL_TEST:=OFF}" # ON installs the build and consumes it through find_package
: "${ATCI_CLANG_TIDY:=OFF}" # ON runs the naming checks during the build
: "${ATCI_SANITIZER:=}" # asan, tsan, lsan or ubsan
: "${ATCI_CUDA_ARCH:=75}" # CMAKE_CUDA_ARCHITECTURES
: "${ATCI_HIP_ARCH:=gfx906}" # CMAKE_HIP_ARCHITECTURES
: "${ATCI_ONEAPI_TARGET:=cpu}" # cpu or intel_gpu
: "${ATCI_RUN_TESTS:=}" # ON or OFF; empty runs the tests unless the backend needs a GPU
: "${ATCI_BUILD_JOBS:=1}" # parallel compile jobs
: "${ATCI_BUILD_DIR:=${ATCI_ROOT}/build}"
: "${ATCI_DRY_RUN:=OFF}" # ON prints the commands of run() instead of executing them
: "${ATCI_SKIP_INSTALL:=OFF}" # ON installs no system packages, for machines that already have the tools
: "${ATCI_APT_MIRROR:=}" # Ubuntu mirror used instead of archive.ubuntu.com and security.ubuntu.com

ATCI_COMPILER_NAME="${ATCI_COMPILER%%@*}"
ATCI_COMPILER_VERSION=""
if [[ "${ATCI_COMPILER}" == *@* ]]; then
    ATCI_COMPILER_VERSION="${ATCI_COMPILER#*@}"
fi

log() {
    printf '\n==> %s\n' "$*"
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

# Print a command and execute it, or only print it in a dry run.
run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    if [[ "${ATCI_DRY_RUN}" != "ON" ]]; then
        "$@"
    fi
}

# Run a command as root; job containers already are root, hosted virtual machines need sudo.
as_root() {
    if [[ "$(id -u)" -eq 0 ]]; then
        "$@"
    else
        sudo "$@"
    fi
}

# Repeat a command that needs the network up to three times.
retry() {
    local attempt
    for attempt in 1 2 3; do
        if "$@"; then
            return 0
        fi
        printf 'attempt %s of 3 failed: %s\n' "${attempt}" "$*" >&2
        sleep $((attempt * 15))
    done
    return 1
}

# Point the Ubuntu package sources of the image at ATCI_APT_MIRROR. Other sources and Debian images stay as
# they are.
apt_use_mirror() {
    [[ -n "${ATCI_APT_MIRROR}" ]] || return 0
    local file
    for file in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
        if [[ -f "${file}" ]]; then
            as_root sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#${ATCI_APT_MIRROR%/}/#g" "${file}"
        fi
    done
}

apt_install_once() {
    local options=(-o Acquire::Retries=3 -o Acquire::http::Timeout=30)
    as_root apt-get "${options[@]}" update &&
        as_root env DEBIAN_FRONTEND=noninteractive apt-get "${options[@]}" install -y "$@"
}

# Install Debian packages. A failed package index download is retried together with the installation.
apt_install() {
    if [[ "${ATCI_SKIP_INSTALL}" == "ON" ]]; then
        log "Skip apt-get install $* (ATCI_SKIP_INSTALL=ON)"
        return 0
    fi
    log "apt-get install $*"
    apt_use_mirror
    retry apt_install_once "$@"
}

# Create a Python environment with the given pip arguments installed and put it first on the PATH.
python_environment() {
    local directory="${ATCI_VENV:-${ATCI_ROOT}/.ci-venv}"
    if [[ ! -x "${directory}/bin/python" ]]; then
        python3 -m venv "${directory}"
    fi
    retry "${directory}/bin/python" -m pip install --quiet "$@"
    export PATH="${directory}/bin:${PATH}"
}

# Whether the job runs its tests. CUDA and HIP need a GPU, so those jobs only compile unless a runner with a GPU
# sets ATCI_RUN_TESTS=ON.
tests_enabled() {
    case "${ATCI_RUN_TESTS}" in
        ON) return 0 ;;
        OFF) return 1 ;;
        "") [[ "${ATCI_BACKEND}" == "host" || "${ATCI_BACKEND}" == "oneapi" ]] ;;
        *) die "ATCI_RUN_TESTS must be ON, OFF or empty, not '${ATCI_RUN_TESTS}'" ;;
    esac
}

# Environment that the build and the tests need from the installed toolchain. It is derived from the job
# description alone, so every script can call it and no state passes between the scripts.
toolchain_environment() {
    case "${ATCI_COMPILER_NAME}" in
        gcc)
            if [[ -n "${ATCI_COMPILER_VERSION}" ]] && command -v "g++-${ATCI_COMPILER_VERSION}" >/dev/null; then
                export CC="gcc-${ATCI_COMPILER_VERSION}" CXX="g++-${ATCI_COMPILER_VERSION}"
            else
                export CC=gcc CXX=g++
            fi
            ;;
        clang) export CC=clang CXX=clang++ ;;
        nvcc | icpx) ;;
        *) die "unknown compiler '${ATCI_COMPILER_NAME}' in ATCI_COMPILER" ;;
    esac

    if [[ "${ATCI_BACKEND}" == "hip" ]]; then
        export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
        export CMAKE_PREFIX_PATH="${ROCM_PATH}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
        export HIP_PLATFORM=amd
        export HIP_DEVICE_LIB_PATH="${ROCM_PATH}/amdgcn/bitcode"
        export HSA_PATH="${ROCM_PATH}"
        export PATH="${ROCM_PATH}/llvm/bin:${ROCM_PATH}/bin:${PATH}"
    fi

    local directory="${ATCI_ROOT}/sanitizers"
    export ASAN_OPTIONS="${ASAN_OPTIONS:-suppressions=${directory}/asan_suppressions.txt}"
    export TSAN_OPTIONS="${TSAN_OPTIONS:-suppressions=${directory}/tsan_suppressions.txt,ignore_noninstrumented_modules=1}"
    export LSAN_OPTIONS="${LSAN_OPTIONS:-suppressions=${directory}/lsan_suppressions.txt}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-suppressions=${directory}/ubsan_suppressions.txt}"
}
