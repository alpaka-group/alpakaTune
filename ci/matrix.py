#!/usr/bin/env python3
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
"""Job generator of the build matrix.

The jobs are defined once, in jobs(), and written in the form that a CI service needs:

    ci/matrix.py list      one line per job
    ci/matrix.py github    JSON for `strategy.matrix` of a GitHub Actions job
    ci/matrix.py gitlab    a GitLab child pipeline (JSON, which is valid YAML)

Every job is a container image plus the ATCI_* variables that ci/install.sh, ci/build.sh and ci/run.sh read; see
ci/common.sh for their meaning. Only the Python standard library is used.
"""

import argparse
import json
import re
import sys

UBUNTU = "ubuntu:24.04"
GCC_15 = "gcc:15.1.0"
SANITIZERS = ("asan", "tsan", "lsan", "ubsan")
SCRIPTS = ("ci/install.sh", "ci/build.sh", "ci/run.sh")


def job(name, image, compiler, backend="host", privileged=False, **settings):
    """Describe one job; `settings` become ATCI_<NAME> variables."""
    env = {"ATCI_COMPILER": compiler, "ATCI_BACKEND": backend}
    for key, value in settings.items():
        env[f"ATCI_{key.upper()}"] = str(value)
    return {"name": name, "image": image, "privileged": privileged, "env": env}


def jobs():
    """The build matrix."""
    result = [
        job("gcc-12", UBUNTU, "gcc@12"),
        job("gcc-13", UBUNTU, "gcc@13"),
        # Optional metrics integration: timing without PAPI, and counters with PAPI.
        job("gcc-13-metrics", UBUNTU, "gcc@13", metrics="ON", papi="OFF"),
        job("gcc-13-metrics-papi", UBUNTU, "gcc@13", metrics="ON", papi="ON"),
        # Saved histories and the JSON dependency compiled out.
        job("gcc-13-no-persistence", UBUNTU, "gcc@13", persistence="OFF"),
        job("gcc-13-tbb", UBUNTU, "gcc@13", tbb="ON"),
        # Also install the build and consume it through find_package(alpakaTune).
        job("gcc-14-install", UBUNTU, "gcc@14", install_test="ON"),
        job("gcc-15", GCC_15, "gcc@15"),
        job("clang-17", UBUNTU, "clang@17"),
        job("clang-18", UBUNTU, "clang@18"),
        job("clang-19", UBUNTU, "clang@19"),
        job("clang-20-install", UBUNTU, "clang@20", install_test="ON"),
        job("clang-21", UBUNTU, "clang@21"),
        job("clang-21-tbb", UBUNTU, "clang@21", tbb="ON"),
        # Naming checks on the public headers, tests and examples; metrics are on so that the optional metrics
        # headers are checked as well.
        job("clang-21-tidy", UBUNTU, "clang@21", clang_tidy="ON", metrics="ON", papi="OFF"),
    ]
    for version in ("12.5.1", "12.6.3", "12.8.1", "12.9.1", "13.0.0"):
        short = version.rsplit(".", 1)[0]
        result.append(job(f"cuda-{short}", f"nvidia/cuda:{version}-devel-ubuntu24.04", f"nvcc@{short}", "cuda"))
    for clang, rocm in ((18, "6.2.4"), (18, "6.3.4"), (19, "6.4.2"), (20, "7.0"), (20, "7.1")):
        result.append(job(f"hip-{rocm}", f"rocm/dev-ubuntu-24.04:{rocm}", f"clang@{clang}", "hip"))
    oneapi_images = {
        short: f"intel/oneapi-hpckit:{full}-devel-ubuntu24.04"
        for short, full in (("2025.1", "2025.1.3-0"), ("2025.2", "2025.2.2-0"), ("2025.3", "2025.3.0-0"))
    }
    for short, image in oneapi_images.items():
        result.append(job(f"oneapi-{short}", image, f"icpx@{short}", "oneapi"))
    # The oneTBB of the oneAPI image with the latest icpx.
    result.append(job("oneapi-2025.3-tbb", oneapi_images["2025.3"], "icpx@2025.3", "oneapi", tbb="ON"))
    for name, image, compiler in (("clang-21", UBUNTU, "clang@21"), ("gcc-15", GCC_15, "gcc@15")):
        for sanitizer in SANITIZERS:
            # ThreadSanitizer needs a host-wide kernel setting, see ci/install.sh.
            result.append(
                job(f"{name}-{sanitizer}", image, compiler, privileged=sanitizer == "tsan", sanitizer=sanitizer)
            )
    names = [entry["name"] for entry in result]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise ValueError(f"duplicate job names: {sorted(duplicates)}")
    return result


def github(selected):
    """Entries of `strategy.matrix.job`; the workflow reads name, image, options and env."""
    return [
        {
            "name": entry["name"],
            "image": entry["image"],
            "options": "--privileged" if entry["privileged"] else "",
            "env": entry["env"],
        }
        for entry in selected
    ]


def gitlab(selected, tags):
    """A child pipeline with one job per entry. A privileged container is a property of the runner there."""
    pipeline = {}
    for entry in selected:
        body = {
            "image": entry["image"],
            "variables": entry["env"],
            "script": list(SCRIPTS),
            "interruptible": True,
        }
        if tags:
            body["tags"] = tags
        pipeline[entry["name"]] = body
    return pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("format", choices=("list", "github", "gitlab"))
    parser.add_argument("--filter", default="", help="only jobs whose name matches this regular expression")
    parser.add_argument("--tag", action="append", default=[], help="runner tag of the GitLab jobs; repeatable")
    arguments = parser.parse_args()

    selected = [entry for entry in jobs() if re.search(arguments.filter, entry["name"])]
    if not selected:
        sys.exit(f"no job matches --filter {arguments.filter!r}")
    if arguments.format == "list":
        width = max(len(entry["name"]) for entry in selected)
        for entry in selected:
            variables = " ".join(f"{key}={value}" for key, value in entry["env"].items())
            print(f"{entry['name']:{width}}  {entry['image']}  {variables}")
    elif arguments.format == "github":
        print(json.dumps(github(selected)))
    else:
        print(json.dumps(gitlab(selected, arguments.tag), indent=2))


if __name__ == "__main__":
    main()
