# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Page-locked host and device buffers for engine I/O; free inside the owning CUDA context."""

from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np


class Buffer:
    """One tensor's host array and device allocation."""

    def __init__(self, cuda: ModuleType, shape: Sequence[int], dtype: Any) -> None:
        self.cuda = cuda
        self.host = cuda.pagelocked_empty(tuple(shape), np.dtype(dtype))
        self.device = cuda.mem_alloc(max(self.host.nbytes, 1))

    @property
    def address(self) -> int:
        """The device address to bind in TensorRT."""
        return int(self.device)

    def upload(self, stream: Any) -> None:
        """Copy host to device asynchronously."""
        self.cuda.memcpy_htod_async(self.device, self.host, stream)

    def download(self, stream: Any) -> None:
        """Copy device to host asynchronously; synchronize before reading."""
        self.cuda.memcpy_dtoh_async(self.host, self.device, stream)

    def free(self) -> None:
        """Release the device allocation."""
        self.device.free()
