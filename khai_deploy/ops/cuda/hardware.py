# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hardware profile of a deploy worker (``khai_deploy.contracts.HardwareProfile``): the GPU a
Job's CUDA context holds, the driver and CUDA versions, the TensorRT version, the CPU architecture and
whether the worker is a Jetson. An engine runs only where its profile says it was built.
"""
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.api import CapabilityError, ErrorCode, ValidationError

from khai_deploy.contracts import GpuPlatform, HardwareProfile
from khai_deploy.engine import HardwareCompatibility
from khai_deploy.ops.cuda.context import CudaContext
from khai_deploy.ops.trt import runtime

DRIVER_QUERY = ("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
DRIVER_QUERY_TIMEOUT_S = 10.0
TEGRA_RELEASE = Path("/etc/nv_tegra_release")   # L4T's release file: present on a Jetson


def driver_version() -> str:
    """The NVIDIA driver version, asked of ``nvidia-smi`` (bounded, no shell); ``CapabilityError``
    (``not_available``) when the tool is missing, times out, fails or answers nothing.
    """
    try:
        result = subprocess.run(DRIVER_QUERY, capture_output=True, text=True, timeout=DRIVER_QUERY_TIMEOUT_S,
                                check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              f"The NVIDIA driver version cannot be read here: {error}") from None
    versions = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not versions:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              "The NVIDIA driver version cannot be read here: nvidia-smi answered "
                              f"{result.stderr.strip() or 'nothing'} (exit {result.returncode})")
    return versions[0]


def gpu_platform() -> str:
    """``jetson`` on an L4T worker (its release file is present), else ``discrete``."""
    return (GpuPlatform.JETSON if TEGRA_RELEASE.is_file() else GpuPlatform.DISCRETE).value


def profile(context: CudaContext, tensorrt: str) -> dict[str, Any]:
    """The ``HardwareProfile`` of the worker whose GPU ``context`` holds, with TensorRT version ``tensorrt``."""
    _, total_mb = context.memory_mb()
    document = {"gpu": context.name, "compute_capability": context.compute_capability, "memory_mb": int(total_mb),
                "driver": driver_version(), "cuda": context.cuda_version, "tensorrt": tensorrt,
                "arch": platform.machine(), "platform": gpu_platform()}
    return dict(HardwareProfile.check(document, "hardware profile"))


def hardware_profile(context: CudaContext) -> dict[str, Any]:
    """The current GPU profile with the loaded TensorRT version."""
    return profile(context, runtime.version())


def check_runs_here(built_on: Mapping[str, Any], compatibility: str,
                    here: Mapping[str, Any], name: str) -> None:
    """Refuse incompatible TensorRT versions, platforms, architectures or compute capabilities."""
    problems = []
    for key, label in (("tensorrt", "TensorRT"), ("platform", "GPU platform"), ("arch", "CPU architecture")):
        if built_on[key] != here[key]:
            problems.append(f"it was built for {label} {built_on[key]}, this worker has {here[key]}")
    built_cc, here_cc = built_on["compute_capability"], here["compute_capability"]
    if compatibility == HardwareCompatibility.AMPERE_PLUS.value:
        if int(here_cc.split(".")[0]) < 8:
            problems.append(f"it runs from Ampere (compute capability 8.0) on, this GPU is {here_cc}")
    elif built_cc != here_cc:
        problems.append(f"it was built for compute capability {built_cc} ({built_on['gpu']}), "
                        f"this GPU is {here_cc} ({here['gpu']})")
    if problems:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"engine {name} cannot run on this worker: " + "; ".join(problems))
