# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hardware a deploy Job runs on (``khai.core.cv.schema.deploy.HardwareProfile``): what an engine is bound to.

Read inside a CUDA context (``ops.cuda.context``): the device's name, compute capability and memory and the CUDA
version of the driver (pycuda), the NVIDIA driver version (``/proc/driver/nvidia/version``; on a Jetson, the L4T
release of ``/etc/nv_tegra_release``), the TensorRT version, the CPU architecture and whether the machine is a
Jetson (``/etc/nv_tegra_release`` exists). A MIG slice is named so by the driver.

An engine runs only where TensorRT can load it: the TensorRT version it was built with, on the same platform, and
on its GPU's compute capability, or any from Ampere on when it was built hardware compatible (``check_runs_here``).
"""
import platform
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.schema.deploy import Arch, GpuPlatform, HardwareCompatibility, HardwareProfile
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai_deploy.ops.cuda.context import MIB, CudaContext
from khai_deploy.ops.trt import runtime

DRIVER_VERSION_FILE = Path("/proc/driver/nvidia/version")
TEGRA_RELEASE_FILE = Path("/etc/nv_tegra_release")
UNKNOWN = "unknown"
AMPERE = 8  # the first compute capability major a hardware compatible (ampere_plus) engine runs on
ARCHES = {"x86_64": Arch.X86_64, "amd64": Arch.X86_64, "aarch64": Arch.AARCH64, "arm64": Arch.AARCH64}


def hardware_profile(context: CudaContext) -> dict[str, Any]:
    """The ``HardwareProfile`` of ``context``'s device, checked, as JSON data."""
    cuda = context.cuda
    jetson = TEGRA_RELEASE_FILE.is_file()
    profile = {
        "gpu": context.name,
        "compute_capability": context.compute_capability,
        "memory_mb": cuda.Device(context.device).total_memory() // MIB,
        "driver": _tegra_release() if jetson else _driver_version(),
        "cuda": _cuda_version(cuda.get_driver_version()),
        "tensorrt": runtime.version(),
        "arch": ARCHES.get(platform.machine().lower(), platform.machine()),
        "platform": GpuPlatform.JETSON if jetson else GpuPlatform.DISCRETE,
        "mig": "MIG" in context.name,
    }
    profile = {key: getattr(value, "value", value) for key, value in profile.items()}
    HardwareProfile.check(profile, "hardware profile")
    return profile


def check_runs_here(built_on: Mapping[str, Any], compatibility: str, here: Mapping[str, Any], name: str) -> None:
    """``invalid_arguments`` unless engine ``name``, built on ``built_on`` with ``compatibility``, runs on ``here``
    (both ``HardwareProfile`` data): the same TensorRT version and platform, and the same compute capability (or
    one from Ampere on, for a hardware compatible engine).
    """
    problems = []
    if built_on["tensorrt"] != here["tensorrt"]:
        problems.append(f"it was built with TensorRT {built_on['tensorrt']}, this worker has {here['tensorrt']}")
    if built_on["platform"] != here["platform"]:
        problems.append(f"it was built on a {built_on['platform']} GPU, this worker's is {here['platform']}")
    built_cc, here_cc = built_on["compute_capability"], here["compute_capability"]
    if compatibility == HardwareCompatibility.AMPERE_PLUS.value:
        if int(here_cc.split(".")[0]) < AMPERE:
            problems.append(f"it runs from Ampere (compute capability 8.0) on, this GPU is {here_cc}")
    elif built_cc != here_cc:
        problems.append(f"it was built for compute capability {built_cc} ({built_on['gpu']}), "
                        f"this GPU is {here_cc} ({here['gpu']})")
    if problems:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"engine {name} cannot run on this worker: " + "; ".join(problems))


def _driver_version() -> str:
    """The NVIDIA kernel module's version, e.g. ``615.71.09``."""
    try:
        text = DRIVER_VERSION_FILE.read_text()
    except OSError:
        return UNKNOWN
    found = re.search(r"Kernel Module(?:\s+for\s+\S+)?\s+([0-9]+(?:\.[0-9]+)+)", text)
    return found.group(1) if found else UNKNOWN


def _tegra_release() -> str:
    """The Jetson's L4T release, e.g. ``L4T R36.4.0``."""
    try:
        text = TEGRA_RELEASE_FILE.read_text()
    except OSError:
        return UNKNOWN
    found = re.search(r"R([0-9]+) \(release\), REVISION: ([0-9.]+)", text)
    return f"L4T R{found.group(1)}.{found.group(2)}" if found else UNKNOWN


def _cuda_version(version: int) -> str:
    """The driver's CUDA version as ``<major>.<minor>`` (``13000`` -> ``13.0``)."""
    return f"{version // 1000}.{version % 1000 // 10}"
