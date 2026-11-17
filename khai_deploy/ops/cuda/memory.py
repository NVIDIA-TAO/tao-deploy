# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device memory for engine I/O: one tensor's page-locked host array and its device allocation, copied
asynchronously on a stream. Use inside a CUDA context (``ops.cuda.context``) and free before it ends.
"""
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np


class Buffer:
    """One tensor's page-locked host array (``host``) and device allocation (``device``) of the same bytes."""

    def __init__(self, cuda: ModuleType, shape: Sequence[int], dtype: Any) -> None:
        self.cuda = cuda
        self.host = cuda.pagelocked_empty(tuple(shape), np.dtype(dtype))
        self.device = cuda.mem_alloc(max(self.host.nbytes, 1))  # a zero-size tensor still needs an address

    @property
    def address(self) -> int:
        """The device address TensorRT binds the tensor to."""
        return int(self.device)

    def upload(self, stream: Any) -> None:
        """Copy the host array to the device on ``stream``."""
        self.cuda.memcpy_htod_async(self.device, self.host, stream)

    def download(self, stream: Any) -> None:
        """Copy the device bytes to the host array on ``stream`` (synchronize the stream before reading it)."""
        self.cuda.memcpy_dtoh_async(self.host, self.device, stream)

    def free(self) -> None:
        """Release the device allocation (the host array is released with the object)."""
        self.device.free()
