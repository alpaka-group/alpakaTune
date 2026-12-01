# Continuous integration scripts

The CI jobs are shell scripts in this directory. The pipeline files of a CI service only select a container image,
set the variables of a job and call the scripts, so the same jobs run on GitHub Actions
(`.github/workflows/ci.yml`), on a GitLab runner (`.gitlab-ci.yml`) and in a local container.

| File | Purpose |
| --- | --- |
| `matrix.py` | Job generator: defines the build matrix once and writes it for GitHub Actions or GitLab. |
| `install.sh` | Installs the toolchain of one job and checks the compiler version. |
| `build.sh` | Configures and builds one job. |
| `run.sh` | Runs the tests of one job. |
| `lint.sh` | Runs the pre-commit hooks on all files. |
| `docs.sh` | Builds the documentation; warnings are errors. |
| `benchmarks.sh` | Tests the benchmark runner and visualizer scripts. |
| `coverage.sh` | Builds with coverage instrumentation and writes the report to `coverage/`. |
| `common.sh` | Variables and helpers shared by the scripts. |

## Jobs of the build matrix

A job is a container image plus variables. `ci/matrix.py list` prints every job:

```sh
ci/matrix.py list
ci/matrix.py list --filter '^clang-21'
```

| Variable | Values | Default | Meaning |
| --- | --- | --- | --- |
| `ATCI_COMPILER` | `gcc@13`, `clang@21`, `nvcc@12.9`, `icpx@2025.3` | `gcc` | Compiler and major version. |
| `ATCI_BACKEND` | `host`, `cuda`, `hip`, `oneapi` | `host` | alpaka backend of the job. |
| `ATCI_TBB` | `ON`, `OFF` | `OFF` | Enable the TBB executor. |
| `ATCI_METRICS` | `ON`, `OFF` | `OFF` | Build with alpakaMetrics. |
| `ATCI_PAPI` | `ON`, `OFF`, empty | empty | Set `alpakaMetrics_DEP_PAPI`. |
| `ATCI_PERSISTENCE` | `ON`, `OFF` | `ON` | `OFF` compiles saved histories out. |
| `ATCI_INSTALL_TEST` | `ON`, `OFF` | `OFF` | Install the build and consume it through `find_package`. |
| `ATCI_CLANG_TIDY` | `ON`, `OFF` | `OFF` | Run the naming checks during the build. |
| `ATCI_SANITIZER` | `asan`, `tsan`, `lsan`, `ubsan`, empty | empty | Build with a sanitizer. |
| `ATCI_RUN_TESTS` | `ON`, `OFF`, empty | empty | Empty runs the tests unless the backend needs a GPU. |
| `ATCI_CUDA_ARCH` | CUDA architecture | `75` | `CMAKE_CUDA_ARCHITECTURES`. |
| `ATCI_HIP_ARCH` | AMD GPU target | `gfx906` | `CMAKE_HIP_ARCHITECTURES`. |
| `ATCI_ONEAPI_TARGET` | `cpu`, `intel_gpu` | `cpu` | SYCL target of a oneAPI job. |
| `ATCI_BUILD_JOBS` | number | `1` | Parallel compile jobs. |
| `ATCI_BUILD_DIR` | path | `build` | Build directory. |
| `ATCI_SKIP_INSTALL` | `ON`, `OFF` | `OFF` | `ON` installs no system packages. |
| `ATCI_APT_MIRROR` | URL, empty | empty | Ubuntu mirror that replaces `archive.ubuntu.com` and `security.ubuntu.com`. |
| `ATCI_DRY_RUN` | `ON`, `OFF` | `OFF` | `ON` prints the build and test commands only. |

To add or change a job, edit `jobs()` in `matrix.py`. A new option needs a variable in `common.sh` and its handling
in `install.sh` or `build.sh`.

## Run a job locally

Take the image and the variables of a job from `ci/matrix.py list` and run the three scripts in a container:

```sh
docker run --rm -v "$PWD:/src" -w /src \
    -e ATCI_COMPILER=clang@21 -e ATCI_TBB=ON -e ATCI_BUILD_DIR=/tmp/build -e ATCI_BUILD_JOBS=4 \
    ubuntu:24.04 sh -c "ci/install.sh && ci/build.sh && ci/run.sh"
```

On a machine that already has the tools, skip the installation and call the scripts directly:

```sh
ATCI_SKIP_INSTALL=ON ci/docs.sh
ATCI_DRY_RUN=ON ATCI_COMPILER=gcc@13 ATCI_SANITIZER=asan ci/build.sh
```

## GitHub Actions

The job `matrix` runs `ci/matrix.py github`, and the job `ci` expands the result with `fromJSON`. The check
`ci-result` stands for the whole matrix and is the one to require in branch protection.

## GitLab

`.gitlab-ci.yml` runs the four checks, then `ci/matrix.py gitlab` writes the build matrix as a child pipeline.
The runner needs the Docker executor. Set the CI/CD variable `ATCI_MATRIX_ARGUMENTS` to pass options to the
generator, for example `--tag docker` to add a runner tag to every job or `--filter ^gcc-` to build a subset.

The ThreadSanitizer jobs lower `vm.mmap_rnd_bits`, which needs a privileged runner; without it they print a
warning and may fail to start.

Jobs for CUDA and HIP only compile by default. On a runner with the matching GPU, set `ATCI_RUN_TESTS=ON` and the
architecture (`ATCI_CUDA_ARCH` or `ATCI_HIP_ARCH`) to run their tests; for an Intel GPU set
`ATCI_ONEAPI_TARGET=intel_gpu`.
