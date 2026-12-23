# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA context a deploy op runs in: the device's primary context, made current for a ``with``
block and popped when it ends, however it ends.

The primary context is the one the CUDA runtime (TensorRT's) makes current on its own, so pycuda's
buffers, streams and events and TensorRT's engines share one context. pycuda aborts the process at
exit when a context it pushed is still current, so every push here is paired with a pop.
"""
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

from khai.core.cv.api import optional_module
from khai.core.cv.api import ErrorCode
from khai.core.cv.api import CapabilityError

LOG = logging.getLogger(__name__)
MIB = 1 << 20


def driver() -> ModuleType:
    """``pycuda.driver``; ``not_available`` when pycuda is not installed or cannot load (its extension
    links the NVIDIA driver library, ``libcuda``)."""
    try:
        module = optional_module("pycuda.driver")
    except ImportError as error:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value, f"pycuda cannot load here: {error}") from None
    if module is None:
        raise CapabilityError(
            ErrorCode.NOT_AVAILABLE.value,
            "install khai-deploy[ops,cuda] to run the deploy ops with PyCUDA",
        )
    return module


@dataclass(frozen=True)
class CudaContext:
    """The current context of one device: ``cuda`` is ``pycuda.driver``, ``device`` the ordinal."""

    cuda: ModuleType
    device: int

    @property
    def name(self) -> str:
        """The device's name, e.g. ``NVIDIA A100 80GB PCIe``."""
        return self.cuda.Device(self.device).name()

    @property
    def compute_capability(self) -> str:
        """The device's compute capability, ``"<major>.<minor>"``."""
        major, minor = self.cuda.Device(self.device).compute_capability()
        return f"{major}.{minor}"

    @property
    def cuda_version(self) -> str:
        """The CUDA version the driver supports, ``"<major>.<minor>"`` (the driver reports ``1000 * major + 10 * minor``)."""
        version = self.cuda.get_driver_version()
        return f"{version // 1000}.{version % 1000 // 10}"

    def memory_mb(self) -> tuple[float, float]:
        """The device memory free and in total, in MiB, as the driver reports it now."""
        free, total = self.cuda.mem_get_info()
        return free / MIB, total / MIB

    def synchronize(self) -> None:
        """Wait for every stream of the context."""
        self.cuda.Context.synchronize()


@contextmanager
def cuda_context(device: int = 0) -> Iterator[CudaContext]:
    """Make ``device``'s primary context current for the block, and pop it when the block ends.

    ``not_available`` when pycuda is missing, the driver cannot start (no NVIDIA driver, no device
    visible) or ``device`` is not one of the visible devices.
    """
    cuda = driver()
    try:
        cuda.init()
        count = cuda.Device.count()
    except cuda.Error as error:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value, f"The CUDA driver cannot start here: {error}") from None
    if not 0 <= device < count:
        raise CapabilityError(
            ErrorCode.NOT_AVAILABLE.value, f"CUDA device {device} is not visible here ({count} device(s) visible)"
        )
    context = cuda.Device(device).retain_primary_context()
    context.push()
    try:
        yield CudaContext(cuda, device)
    finally:
        try:
            cuda.Context.synchronize()
        except cuda.Error as error:  # the block's own error, if any, is the one that matters
            LOG.warning("CUDA synchronize before the context pop failed: %s", error)
        finally:
            context.pop()
