#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Install the toolchain of one job into an Ubuntu or Debian based image. The job is described by the ATCI_*
# variables documented in ci/common.sh. CUDA, ROCm and oneAPI come from the image itself.

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

install_gcc() {
    [[ -n "${ATCI_COMPILER_VERSION}" ]] || return 0
    local current=""
    if command -v g++ >/dev/null; then
        current="$(g++ -dumpversion | cut -d. -f1)"
    fi
    if [[ "${current}" != "${ATCI_COMPILER_VERSION}" ]]; then
        apt_install "gcc-${ATCI_COMPILER_VERSION}" "g++-${ATCI_COMPILER_VERSION}"
    fi
}

install_clang() {
    local version="${ATCI_COMPILER_VERSION}"
    [[ -n "${version}" ]] || die "ATCI_COMPILER=clang needs a version, for example clang@21"
    # Ubuntu 24.04 packages Clang up to 19; newer releases come from apt.llvm.org.
    if [[ "${version}" -ge 20 ]]; then
        apt_install software-properties-common wget gnupg2
        retry wget -q -O /tmp/llvm-snapshot.gpg.key https://apt.llvm.org/llvm-snapshot.gpg.key
        as_root apt-key add /tmp/llvm-snapshot.gpg.key
        as_root add-apt-repository -y "deb http://apt.llvm.org/noble/ llvm-toolchain-noble-${version} main"
    fi
    apt_install "clang-${version}" "libomp-${version}-dev"
    as_root update-alternatives --install /usr/bin/clang clang "/usr/bin/clang-${version}" 100 \
        --slave /usr/bin/clang++ clang++ "/usr/bin/clang++-${version}"
    if [[ "${ATCI_CLANG_TIDY}" == "ON" ]]; then
        apt_install "clang-tidy-${version}"
    fi
}

# Fail when the compiler that the build will use is not the one the job names.
verify_compiler() {
    toolchain_environment
    local expected="${ATCI_COMPILER_VERSION}"
    case "${ATCI_COMPILER_NAME}" in
        gcc | clang)
            run "${CXX}" --version
            if [[ -n "${expected}" && "${ATCI_BACKEND}" == "host" ]]; then
                local actual
                actual="$("${CXX}" -dumpversion | cut -d. -f1)"
                [[ "${actual}" == "${expected}" ]] ||
                    die "the job asks for ${ATCI_COMPILER}, but ${CXX} has the major version ${actual}"
            fi
            ;;
        nvcc) run nvcc --version ;;
        icpx) run icpx --version ;;
    esac
    run cmake --version
}

log "Install the toolchain for ${ATCI_COMPILER} (${ATCI_BACKEND})"
apt_install cmake build-essential ninja-build git python3

if [[ "${ATCI_METRICS}" == "ON" && "${ATCI_PAPI}" == "ON" ]]; then
    apt_install autoconf automake libtool pkg-config
fi

# The oneAPI images bring their own oneTBB.
if [[ "${ATCI_TBB}" == "ON" && "${ATCI_COMPILER_NAME}" != "icpx" ]]; then
    apt_install libtbb-dev
fi

case "${ATCI_BACKEND}" in
    host | cuda | oneapi)
        case "${ATCI_COMPILER_NAME}" in
            gcc) install_gcc ;;
            clang) install_clang ;;
        esac
        ;;
    hip)
        # The ROCm image supplies Clang; only the random number libraries are missing.
        apt_install hiprand-dev rocrand-dev
        ;;
    *) die "unknown backend '${ATCI_BACKEND}' in ATCI_BACKEND" ;;
esac

if [[ "${ATCI_SANITIZER}" == "tsan" ]]; then
    # ThreadSanitizer fails with "unexpected memory mapping" under the default address space randomization of
    # recent kernels. The setting is host wide, so the container must be privileged.
    # sysctl reports success even when /proc/sys is read-only, so the value is read back.
    as_root sysctl vm.mmap_rnd_bits=28 || true
    if [[ "$(cat /proc/sys/vm/mmap_rnd_bits)" -gt 28 ]]; then
        printf 'warning: could not lower vm.mmap_rnd_bits; ThreadSanitizer may fail to start\n' >&2
    fi
fi

verify_compiler
if [[ "${ATCI_BACKEND}" == "hip" ]]; then
    run hipconfig --platform
    run hipconfig -v
fi
