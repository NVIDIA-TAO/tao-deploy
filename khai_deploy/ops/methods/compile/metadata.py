# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``engine.json`` (``khai_deploy.engine.EngineMetadata``, ``khai.engine.v1``) of one built engine:
what it was built from (by digest), on which hardware and how, its inputs and outputs with the optimization
profile of each dynamic input, its layers and what wrote it. Pure: every value is given.

The inputs and outputs are the export's (``export.json``) with the profile the build asked for; the layer
count is the loaded engine's. The layers by precision are not reported: the build keeps TensorRT's default
profiling detail, which names no layer precision.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai_deploy import __version__
from khai_deploy.engine import ENGINE_SCHEMA, EngineMetadata
from khai_deploy.ops.trt.trtexec import PROFILES, BuildOptions, Typing

PRODUCER = "khai-deploy"


@dataclass(frozen=True)
class BuiltEngine:
    """One finished build: the graph (``export.json``'s entry), the engine file, how long the build took and the
    timing cache it used (``{"sha256", "reused"}``, ``None`` without one).
    """

    graph: Mapping[str, Any]
    path: Path
    seconds: float
    timing_cache: Mapping[str, Any] | None


@dataclass(frozen=True)
class EngineFacts:
    """What is known of an engine once it is stored and loaded: its file entry (``path``, ``sha256``,
    ``size_bytes``) and its number of layers.
    """

    entry: Mapping[str, Any]
    layers: int


@dataclass(frozen=True)
class BuildRecord:
    """What every engine of one Job shares: ``export.json`` and its digest, the build options, the precision
    the engines run at and the worker's hardware profile.
    """

    export: Mapping[str, Any]
    export_sha256: str
    options: BuildOptions
    precision: str
    hardware: Mapping[str, Any]


def engine_tensors(graph: Mapping[str, Any], batch: Mapping[str, int]) -> list[dict[str, Any]]:
    """The engine's inputs and outputs: the graph's tensors, each dynamic input with the shapes of ``batch``."""
    tensors = []
    for tensor in graph["inputs"]:
        described = {"name": tensor["name"], "dtype": tensor["dtype"], "shape": tensor["shape"], "mode": "input"}
        if not isinstance(tensor["shape"][0], int):
            described["profile"] = {name: [batch[name], *tensor["shape"][1:]] for name in PROFILES}
        tensors.append(described)
    return tensors + [{"name": tensor["name"], "dtype": tensor["dtype"], "shape": tensor["shape"], "mode": "output"}
                      for tensor in graph["outputs"]]


def engine_metadata(built: BuiltEngine, facts: EngineFacts, record: BuildRecord) -> dict[str, Any]:
    """``engine.json`` of ``built``, checked against ``EngineMetadata``."""
    options, export = record.options, record.export
    document = {
        "schema": ENGINE_SCHEMA, "model": export["model"], "engine": dict(facts.entry),
        "source": {"export": record.export_sha256, "graph": built.graph["name"],
                   "onnx": built.graph["file"]["sha256"], "checkpoint": export["source"]},
        "precision": record.precision, "hardware": dict(record.hardware),
        "build": {"strongly_typed": options.typing == Typing.GRAPH, "optimization_level": options.optimization_level,
                  "hardware_compatibility": options.hardware_compatibility, "workspace_mb": options.workspace_mb},
        "io": engine_tensors(built.graph, options.batch), "layers": {"total": facts.layers},
        "timing_cache": dict(built.timing_cache) if built.timing_cache else None,
        "build_seconds": built.seconds,
        "producer": {"package": PRODUCER, "version": __version__,
                     "libraries": {"tensorrt": record.hardware["tensorrt"]}}}
    return dict(EngineMetadata.check(document, "engine metadata"))


__all__ = ["BuildRecord", "BuiltEngine", "EngineFacts", "engine_metadata", "engine_tensors"]
