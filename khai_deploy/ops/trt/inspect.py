# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine I/O facts, read with the TensorRT 10.3 API (no eager TensorRT import)."""

from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import TensorType
from khai.core.cv.api import ErrorCode
from khai.core.cv.api import ValidationError

from khai_deploy.ops.trt import runtime

TENSOR_TYPES = {
    "UINT8": TensorType.UINT8, "INT32": TensorType.INT32, "INT64": TensorType.INT64,
    "BOOL": TensorType.BOOL, "HALF": TensorType.FLOAT16, "BF16": TensorType.BFLOAT16,
    "FLOAT": TensorType.FLOAT32,
}


@dataclass(frozen=True)
class EngineTensorInfo:
    """One input/output; ``-1`` marks a dynamic batch and ``profile`` holds min/opt/max."""

    name: str
    mode: str
    dtype: str
    shape: tuple[int, ...]
    profile: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None


def io_tensors(engine: Any) -> list[EngineTensorInfo]:
    """Engine tensors in order, refusing unsupported boundary types and dynamic axes."""
    trt, tensors = runtime.tensorrt(), []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = "input" if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else "output"
        kind = engine.get_tensor_dtype(name).name
        if kind not in TENSOR_TYPES:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"engine tensor {name} has the type {kind}")
        shape = tuple(engine.get_tensor_shape(name))
        profile = None
        if mode == "input" and -1 in shape:
            if any(size == -1 for size in shape[1:]):
                raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                      f"engine input {name}: only a dynamic batch is supported")
            profile = tuple(tuple(dims) for dims in engine.get_tensor_profile_shape(name, 0))
        tensors.append(EngineTensorInfo(name, mode, TENSOR_TYPES[kind].value, shape, profile))
    return tensors


def device_memory_bytes(engine: Any) -> int:
    """Execution-context memory; use the older API on TensorRT versions without v2."""
    if hasattr(engine, "device_memory_size_v2"):
        return engine.device_memory_size_v2
    return engine.device_memory_size
