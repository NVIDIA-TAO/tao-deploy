# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``engine.json`` (``khai.engine.v1``, ``khai.core.cv.schema.deploy.EngineMetadata``): what one engine is, what it
was built from and on, and how.

Each engine tensor is the exported graph's tensor of that name: its shape keeps the export's name for the batch axis,
its element type is the engine's (a strongly typed build keeps the graph's) and a dynamic input carries the profile it
was built for. An engine tensor the graph does not name, or a graph tensor the engine lacks, is an error.
"""
from collections.abc import Mapping, Sequence
from importlib import metadata as distributions
from typing import Any, Optional

from khai.core.cv.schema.deploy import ENGINE_SCHEMA, EngineMetadata
from khai.core.cv.schema.export import Graph
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError
from khai_deploy.ops.trt.inspect import EngineTensorInfo

PRODUCER = "khai-deploy"
LIBRARIES = ("pycuda", "numpy")  # installed libraries a build uses besides TensorRT, reported when installed
UNKNOWN_VERSION = "unknown"


def engine_io(graph: Graph, tensors: Sequence[EngineTensorInfo]) -> list[dict[str, Any]]:
    """The ``io`` of ``engine.json``: each engine tensor with the exported graph's shape (its batch axis named);
    ``op_failed`` when the engine's tensors are not the graph's.
    """
    exported = {tensor.name: tensor for tensor in (*graph.inputs, *graph.outputs)}
    built = {tensor.name for tensor in tensors}
    if built != set(exported):
        raise KhaiError(
            ErrorCode.OP_FAILED.value,
            f"graph {graph.name}: the engine's tensors {sorted(built)} are not the graph's {sorted(exported)}",
        )
    io = []
    for tensor in tensors:
        entry = {"name": tensor.name, "dtype": tensor.dtype, "shape": list(exported[tensor.name].shape),
                 "mode": tensor.mode}
        if tensor.profile is not None:
            low, opt, high = tensor.profile
            entry["profile"] = {"min": list(low), "opt": list(opt), "max": list(high)}
        io.append(entry)
    return io


def engine_metadata(
    *,
    model: str,
    engine: Mapping[str, Any],
    source: Mapping[str, str],
    precision: str,
    hardware: Mapping[str, Any],
    build: Mapping[str, Any],
    io: list[dict[str, Any]],
    layers: Mapping[str, Any],
    timing_cache: Optional[Mapping[str, Any]],
    build_seconds: float,
    producer: Mapping[str, Any],
    plugins: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """``engine.json`` as JSON data, checked against ``EngineMetadata`` (``op_failed`` if the build produced an
    inconsistent document: a bug, not a user error); ``plugins`` (the plugin libraries the engine needs, when any)
    are written only when given.
    """
    document = {
        "schema": ENGINE_SCHEMA,
        "model": model,
        "engine": dict(engine),
        "source": dict(source),
        "precision": precision,
        "hardware": dict(hardware),
        "build": dict(build),
        "io": io,
        "layers": dict(layers),
        "timing_cache": dict(timing_cache) if timing_cache else None,
        "build_seconds": round(build_seconds, 3),
        "producer": dict(producer),
    }
    if plugins:
        document["plugins"] = [dict(library) for library in plugins]
    try:
        EngineMetadata.check(document, "engine.json")
    except ValueError as error:
        raise KhaiError(ErrorCode.OP_FAILED.value, str(error)) from None
    return document


def producer(tensorrt: str) -> dict[str, Any]:
    """``engine.json``'s ``producer``: this package's version, the TensorRT that built the engine (its runtime's
    version: the base image's TensorRT is not always an installed distribution) and the installed ``LIBRARIES``.
    """
    versions = {name: _version(name) for name in LIBRARIES}
    libraries = {name: version for name, version in versions.items() if version != UNKNOWN_VERSION}
    return {"package": PRODUCER, "version": _version(PRODUCER), "libraries": {"tensorrt": tensorrt, **libraries}}


def _version(distribution: str) -> str:
    """An installed distribution's version, or ``UNKNOWN_VERSION``."""
    try:
        return distributions.version(distribution)
    except distributions.PackageNotFoundError:
        return UNKNOWN_VERSION
