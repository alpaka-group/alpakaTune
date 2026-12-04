# Contributing to alpakaTune

Bug reports, questions and pull requests are welcome in the
[issue tracker](https://github.com/alpaka-group/alpakaTune/issues). Pull requests target the `dev` branch.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DalpakaTune_BUILD_TESTING=ON -DalpakaTune_BUILD_EXAMPLES=ON -DalpakaTune_HEADER_CHECKS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The alpaka backends of a build are selected with alpaka's own options, for example `-Dalpaka_DEP_OMP=ON` or
`-Dalpaka_DEP_CUDA=ON`; see the
[alpaka CMake documentation](https://alpaka.readthedocs.io/en/latest/advanced/cmake.html).

| Option | Default | Purpose |
| --- | --- | --- |
| `alpakaTune_BUILD_TESTING` | `OFF` | Build the tests, including the README and documentation examples. |
| `alpakaTune_BUILD_EXAMPLES` | `OFF` | Build the programs under `example/`. |
| `alpakaTune_HEADER_CHECKS` | `OFF` | Compile every public header on its own. |
| `alpakaTune_CLANG_TIDY` | `OFF` | Check the naming rules with clang-tidy; requires Clang. |
| `alpakaTune_INSTALL_TEST` | `OFF` | Install the build and consume it through `find_package`. |
| `alpakaTune_INSTALL` | `ON` when top level | Generate install rules. |
| `alpakaTune_ENABLE_PERSISTENCE` | `ON` | Saved histories; needs nlohmann/json. |
| `alpakaTune_DEP_METRICS` | `OFF` | Counter-based metrics through alpakaMetrics (experimental). |

[tests/README.md](tests/README.md) describes the integration tests and how to run them on a GPU. Continuous
integration compiles the CUDA and HIP backends without executing them, so a change that affects device code needs
a run on real hardware.

The CI jobs are the scripts in [ci/](ci/README.md); the same scripts run a job locally in a container.

## What a change needs

- A test for every change in behaviour. A fixed defect gets a case in `tests/regressions.cpp`.
- An entry in [CHANGELOG.md](CHANGELOG.md) under "Unreleased" when users can observe the change.
- Updated documentation. The examples under `docs/examples/` are compiled and run by the tests, and the C++
  example in `README.md` must equal `docs/examples/readme/main.cpp`.
- A doc comment on every new public class and function.

## Style

Formatting and naming are checked by [pre-commit](https://pre-commit.com):

```sh
pre-commit install
pre-commit run --all-files
```

The hooks format C++ with clang-format and CMake with gersemi, and check the spelling of the project names.
Identifiers follow alpaka's naming rules: template parameters carry the `T_` prefix, types are written in
CamelCase and functions and variables in camelCase. `-DalpakaTune_CLANG_TIDY=ON` checks them.

Write "alpakaTune" for this project and "alpaka" for the library it builds on.

## Documentation

```sh
python3 -m pip install -r docs/requirements.txt
doxygen docs/Doxyfile
python3 -m sphinx -W -b html docs/source docs/_build/html
```

The build treats warnings as errors.

## License

Contributions are licensed under the [Mozilla Public License 2.0](LICENSE). New source files start with a
copyright line and `SPDX-License-Identifier: MPL-2.0`.
