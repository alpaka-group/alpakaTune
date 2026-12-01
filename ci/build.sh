#!/usr/bin/env bash
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#
# Configure and build one job. The job is described by the ATCI_* variables documented in ci/common.sh.

# shellcheck source=ci/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
toolchain_environment

cmake_arguments=(
    -S "${ATCI_ROOT}"
    -B "${ATCI_BUILD_DIR}"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DalpakaTune_BUILD_TESTING=ON
    -DalpakaTune_BUILD_EXAMPLES=ON
    -DalpakaTune_HEADER_CHECKS=ON
    -Dalpaka_LOG=dynamic
    -Dalpaka_FAST_MATH=OFF
)

case "${ATCI_BACKEND}" in
    host)
        cmake_arguments+=(-Dalpaka_DEP_OMP=ON)
        ;;
    cuda)
        cmake_arguments+=(
            -Dalpaka_DEP_OMP=ON
            -Dalpaka_DEP_CUDA=ON
            "-DCMAKE_CUDA_ARCHITECTURES=${ATCI_CUDA_ARCH}"
        )
        ;;
    hip)
        cmake_arguments+=(
            -Dalpaka_DEP_OMP=OFF
            -DCMAKE_CXX_COMPILER=clang++
            -Dalpaka_DEP_HIP=ON
            "-DCMAKE_HIP_ARCHITECTURES=${ATCI_HIP_ARCH}"
            "-DAMDGPU_TARGETS=${ATCI_HIP_ARCH}"
        )
        ;;
    oneapi)
        cmake_arguments+=(
            -Dalpaka_DEP_OMP=OFF
            -DCMAKE_CXX_COMPILER=icpx
            -Dalpaka_DEP_ONEAPI=ON
            -Dalpaka_EXEC_CpuSerial=OFF
        )
        case "${ATCI_ONEAPI_TARGET}" in
            cpu)
                # Compiling for the CPU target only shortens the build.
                cmake_arguments+=(
                    "-DCMAKE_CXX_FLAGS=-fsycl -fsycl-targets=spir64_x86_64"
                    -Dalpaka_ONEAPI_IntelGpu=OFF
                )
                ;;
            intel_gpu)
                cmake_arguments+=(-Dalpaka_ONEAPI_Cpu=OFF -Dalpaka_ONEAPI_IntelGpu=ON)
                ;;
            *) die "ATCI_ONEAPI_TARGET must be cpu or intel_gpu, not '${ATCI_ONEAPI_TARGET}'" ;;
        esac
        ;;
    *) die "unknown backend '${ATCI_BACKEND}' in ATCI_BACKEND" ;;
esac

if [[ "${ATCI_TBB}" == "ON" ]]; then
    cmake_arguments+=(-Dalpaka_DEP_TBB=ON)
fi
if [[ "${ATCI_METRICS}" == "ON" ]]; then
    cmake_arguments+=(-DalpakaTune_DEP_METRICS=ON)
fi
if [[ -n "${ATCI_PAPI}" ]]; then
    cmake_arguments+=("-DalpakaMetrics_DEP_PAPI=${ATCI_PAPI}")
fi
if [[ "${ATCI_PERSISTENCE}" == "OFF" ]]; then
    cmake_arguments+=(-DalpakaTune_ENABLE_PERSISTENCE=OFF)
fi
if [[ "${ATCI_INSTALL_TEST}" == "ON" ]]; then
    cmake_arguments+=(-DalpakaTune_INSTALL_TEST=ON)
fi
if [[ "${ATCI_CLANG_TIDY}" == "ON" ]]; then
    cmake_arguments+=(-DalpakaTune_CLANG_TIDY=ON)
fi
case "${ATCI_SANITIZER}" in
    "") ;;
    asan | tsan | lsan | ubsan) cmake_arguments+=("-Dalpaka_${ATCI_SANITIZER^^}=ON") ;;
    *) die "ATCI_SANITIZER must be asan, tsan, lsan or ubsan, not '${ATCI_SANITIZER}'" ;;
esac

log "Configure ${ATCI_COMPILER} (${ATCI_BACKEND})"
run cmake "${cmake_arguments[@]}"

# A compile-time example catalog can use several GiB on its own, so the default is one compile job.
log "Build with ${ATCI_BUILD_JOBS} parallel jobs"
run cmake --build "${ATCI_BUILD_DIR}" --parallel "${ATCI_BUILD_JOBS}"
