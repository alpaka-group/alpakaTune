# alpakaTune

alpakaTune is a header-only C++20 library for tuning alpaka kernels.
It measures candidate launch shapes and kernel parameters, then uses those
measurements to choose configurations for later launches.
The [documentation](https://alpakatune.readthedocs.io/en/latest/) explains setup,
configuration, and the tuning workflows.

This complete example runs on every available device for each enabled executor.
It runs the same increment kernel with different launch configurations as the tuner
explores frame counts and frame extents:

```cpp
#include <alpaka/alpaka.hpp>

#include <alpakaTune/alpakaTune.hpp>

#include <cstddef>
#include <cstdint>

// A basic example kernel for demonstration: increment each buffer element.
struct Increment
{
    ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc, alpaka::concepts::IMdSpan auto values)
        const
    {
        for(auto index : alpaka::onAcc::makeIdxMap(
                acc,
                alpaka::onAcc::worker::threadsInGrid,
                alpaka::IdxRange{values.getExtents()}))
            ++values[index];
    }
};

int main()
{
    // Visit every enabled device/executor combination supported by alpaka.
    return alpaka::onHost::executeForEach(
        [](alpaka::concepts::BackendSpec auto const& backend)
        {
            auto selector = alpaka::onHost::makeDeviceSelector(alpaka::onHost::DeviceSpec{backend});
            auto executor = alpaka::getExecutor(backend);
            for(std::uint32_t index = 0u; index < selector.getDeviceCount(); ++index)
            {
                auto device = selector.makeDevice(index);
                // Use a timing-enabled queue for runtime measurements.
                auto queue = device.makeQueue(alpaka::queueKind::nonBlocking, alpaka::timing::enabled);
                // Allocate one buffer on this device and initialize it to zero.
                auto values = alpaka::onHost::alloc<std::uint32_t>(device, alpaka::Vec{1024u});
                alpaka::onHost::fill(queue, values, 0u);
                // Derive the launch specification for this device and executor.
                auto frame = alpaka::onHost::getFrameSpec(device, executor, values.getExtents());
                // Generate frame counts and extents with the same logical coverage.
                auto launchChoices = alpakaTune::makeAutomaticLaunchTuning(frame);
                // Create a tuner instance based on a default config for these launch choices
                auto tuner = alpakaTune::makeTuner(alpakaTune::TunableBundle{launchChoices}, device);
                // Select a launch shape on each call; timings guide later choices.
                for(std::size_t step = 0u; step < 100u; ++step)
                    /* Tuner::enqueue mirrors the familiar alpaka syntax.
                     * The kernel is executed once on each step.
                     * The tuner instance holds a state which tracks the tuning process. */
                    tuner.enqueue(queue, frame, alpaka::KernelBundle{Increment{}, values.getMdSpan()});
                // Finish queued work before the buffer is destroyed.
                alpaka::onHost::wait(queue);
            }
            return 0;
        },
        alpaka::onHost::allBackends(alpaka::onHost::enabledDeviceSpecs, alpaka::exec::enabledExecutors));
}
```

`makeAutomaticLaunchTuning(frame)` supplies choices for the number of frames and
the extent of each frame. Each `tuner.enqueue(...)` selects a launch configuration
and runs the kernel once. Across launches, the tuner explores these combinations
and reuses promising configurations based on measured runtimes.
alpaka maps the selected `FrameSpec` to thread blocks and threads according to
the device and executor; `makeIdxMap` covers every buffer element across these
configurations. See [alpaka kernel launching](https://alpaka.readthedocs.io/en/latest/tutorial/kernel.html#launching-the-kernel)
for the mapping.

`makeTuner(tunables, device)` loads the process-default YAML configuration.
Set `ALPAKA_TUNE_CONFIG` to choose another file; see
[configuration](https://alpakatune.readthedocs.io/en/latest/configuration.html).

Follow the [setup and run instructions](https://alpakatune.readthedocs.io/en/latest/getting_started.html#run-the-readme-example)
for this example. A dedicated test builds and runs this exact snippet.
The [documentation](https://alpakatune.readthedocs.io/en/latest/)
covers launch tuning, saved history, and custom objectives;
[examples](example/README.md) show larger applications.

## Requirements

- A C++20 compiler and CMake 3.25 or newer.
- [alpaka](https://github.com/alpaka-group/alpaka) 3.0.0. CMake fetches it unless your project already provides
  the `alpaka::alpaka` target.
- [yaml-cpp](https://github.com/jbeder/yaml-cpp) 0.8.0 for the configuration file and
  [nlohmann/json](https://github.com/nlohmann/json) 3.12.0 for saved histories. Both are fetched when no target
  exists; `-DalpakaTune_ENABLE_PERSISTENCE=OFF` drops the JSON dependency together with saved histories.

alpakaTune itself consists of headers only; yaml-cpp is a compiled library that CMake builds and links for you.

Continuous integration builds and tests alpakaTune with GCC 12 to 15, Clang 17 to 21 and Intel oneAPI 2025.1 to
2025.3 (SYCL on the CPU), with the serial, OpenMP and TBB executors. The CUDA (12.5 to 13.0) and HIP
(ROCm 6.2 to 7.1) backends are compiled there, but not executed, because the runners have no GPU.

## Use it in your project

```cmake
include(FetchContent)
FetchContent_Declare(
  alpakaTune
  GIT_REPOSITORY https://github.com/alpaka-group/alpakaTune.git
  GIT_TAG 0.1.0)
FetchContent_MakeAvailable(alpakaTune)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(my_app)
```

`find_package(alpakaTune CONFIG REQUIRED)` works the same way with an installed package; see
[getting started](https://alpakatune.readthedocs.io/en/latest/getting_started.html).

## Contributing and support

Report bugs and ask questions in the [issue tracker](https://github.com/alpaka-group/alpakaTune/issues).
[CONTRIBUTING.md](CONTRIBUTING.md) describes how to build, test and format a change.

alpakaTune is at version 0.1.0: the interface may still change between minor versions, and
[CHANGELOG.md](CHANGELOG.md) lists every such change. The counter-based metrics of the optional alpakaMetrics
integration are experimental; alpakaMetrics comes from a personal repository of the author, see
[experimental metrics](https://alpakatune.readthedocs.io/en/latest/experimental_metrics.html).

## License

alpakaTune is licensed under the [Mozilla Public License 2.0](LICENSE). Some example programs under `example/` are
adapted from alpaka and keep their original [ISC](LICENSES/ISC.txt) or [Apache-2.0](LICENSES/Apache-2.0.txt) license
headers.

## Citation

If you use alpakaTune in research, please cite it using the metadata and publication references in
[CITATION.cff](CITATION.cff).
