# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a built engine is: its inputs and outputs (name, element type, shape, the profile of a dynamic input), its
layers by the precision of their first output and its plugin layers by plugin type, from TensorRT's engine inspector
(the engine is built with detailed profiling verbosity, ``trt.builder``).
"""
import json
from dataclasses import dataclass
from typing import Any, Optional

from khai.core.cv.schema.export import TensorType
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai_deploy.ops.trt import runtime

# The precision word of a layer's output format (``Outputs[0]["Format/Datatype"]``, e.g. "Row major linear FP16 format"
# or "Half") -> the key it is counted under; checked in order (UInt8 before Int8, BFloat16 before Float).
LAYER_PRECISIONS = (
    ("UInt8", "uint8"), ("Int8", "int8"), ("FP8", "fp8"), ("BFloat16", "bf16"), ("BF16", "bf16"), ("Half", "fp16"),
    ("FP16", "fp16"), ("Float", "fp32"), ("FP32", "fp32"), ("Int64", "int64"), ("Int32", "int32"), ("Bool", "bool"),
)
OTHER = "other"
# TensorRT's I/O data type name -> the tensor type export.json and engine.json name.
TENSOR_TYPES = {
    "UINT8": TensorType.UINT8, "INT32": TensorType.INT32, "INT64": TensorType.INT64, "BOOL": TensorType.BOOL,
    "HALF": TensorType.FLOAT16, "BF16": TensorType.BFLOAT16, "FLOAT": TensorType.FLOAT32,
}


@dataclass(frozen=True)
class EngineTensorInfo:
    """One engine input or output: name, ``"input"`` / ``"output"``, element type, shape (``-1`` on a dynamic axis)
    and, for a dynamic input, its profile's ``(min, opt, max)`` shapes.
    """

    name: str
    mode: str
    dtype: str
    shape: tuple[int, ...]
    profile: Optional[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = None


def io_tensors(engine: Any) -> list[EngineTensorInfo]:
    """The engine's inputs and outputs in its order; ``invalid_arguments`` for an element type ``engine.json``
    cannot name (an INT8 or FP8 tensor at the engine's boundary).
    """
    trt = runtime.tensorrt()
    tensors = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        mode = "input" if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else "output"
        kind = engine.get_tensor_dtype(name).name
        if kind not in TENSOR_TYPES:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"engine tensor {name} has the type {kind}")
        shape = tuple(engine.get_tensor_shape(name))
        profile = None
        if mode == "input" and -1 in shape:
            profile = tuple(tuple(dims) for dims in engine.get_tensor_profile_shape(name, 0))
        tensors.append(EngineTensorInfo(name, mode, TENSOR_TYPES[kind].value, shape, profile))
    return tensors


def layers(engine: Any) -> list[Any]:
    """TensorRT's description of each of the engine's layers, in its order: an object, or only the layer's name when the
    engine was not built with detailed profiling verbosity.
    """
    trt = runtime.tensorrt()
    text = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    return json.loads(text).get("Layers", [])


def layer_counts(engine: Any) -> dict[str, Any]:
    """``{"total": n, "by_precision": {key: n}}`` over the engine's layers, by their first output's precision
    (``other`` for a layer without one or with a precision not named in ``LAYER_PRECISIONS``), and, when the engine
    has plugin layers, ``"plugins": {plugin type: n}`` (a layer's ``PluginType``).
    """
    counts: dict[str, int] = {}
    plugins: dict[str, int] = {}
    for layer in layers(engine):
        key = _precision(layer)
        counts[key] = counts.get(key, 0) + 1
        plugin = layer.get("PluginType") if isinstance(layer, dict) else None
        if plugin:
            plugins[plugin] = plugins.get(plugin, 0) + 1
    result: dict[str, Any] = {"total": sum(counts.values()), "by_precision": dict(sorted(counts.items()))}
    if plugins:
        result["plugins"] = dict(sorted(plugins.items()))
    return result


def device_memory_bytes(engine: Any) -> int:
    """The device memory an execution context of the engine needs besides the weights (``device_memory_size_v2``,
    or the older ``device_memory_size``).
    """
    if hasattr(engine, "device_memory_size_v2"):
        return engine.device_memory_size_v2
    return engine.device_memory_size


def _precision(layer: Any) -> str:
    """The counted precision of a layer's first output."""
    if not isinstance(layer, dict) or not layer.get("Outputs"):
        return OTHER
    text = str(layer["Outputs"][0].get("Format/Datatype", ""))
    return next((key for word, key in LAYER_PRECISIONS if word.lower() in text.lower()), OTHER)
