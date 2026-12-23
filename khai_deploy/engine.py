# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine metadata the deploy stack writes beside each TensorRT engine (``engine.json``,
``khai.engine.v1``) and the build settings its compile methods read.

A TensorRT engine runs only where it was built: the same GPU architecture (compute capability) and TensorRT
version, unless it was built hardware compatible. ``engine.json`` records both, the export it was built from
(by digest: ``export.json``, the graph's ONNX file and the checkpoint behind the export), how it was built
(a quantized export strongly typed: the precision is the graph's, decided when it was exported) and its typed
inputs and outputs with the optimization profile of each dynamic input. ``parse_engine_metadata`` rejects any
other schema. The hardware profile (``HardwareProfile``) is this stack's: a deployment check's result carries it
(``khai_deploy.contracts``, published as ``khai.cv.hardware-profile.v1``).
"""

from typing import Annotated, Any, Literal

from khai.core.cv.api import (
    Count,
    Document,
    FileEntry,
    Identifier,
    Name,
    NonNegativeFloat,
    Positive,
    Precision,
    Producer,
    Quantization,
    Sha256,
    TensorType,
    Text,
)
from pydantic import Field, model_validator

from khai_deploy.contracts import GpuPlatform, HardwareProfile

ENGINE_SCHEMA = "khai.engine.v1"


class HardwareCompatibility(Name):
    """Where an engine may run besides the GPU architecture it was built on (TensorRT's hardware
    compatibility level).
    """

    NONE = "none"  # only the architecture it was built on
    AMPERE_PLUS = "ampere_plus"  # every GPU from Ampere on (discrete only; slower)


class ShapeProfile(Document):
    """The optimization profile of a dynamic input: its smallest, tuned-for and largest shapes."""

    min: list[Positive] = Field(min_length=1)
    opt: list[Positive] = Field(min_length=1)
    max: list[Positive] = Field(min_length=1)

    @model_validator(mode="after")
    def _ordered(self) -> "ShapeProfile":
        """The three shapes have one rank and ``min <= opt <= max`` on every axis."""
        if not len(self.min) == len(self.opt) == len(self.max):
            raise ValueError("min, opt and max have one rank")
        if any(not low <= opt <= high for low, opt, high in zip(self.min, self.opt, self.max)):
            raise ValueError("a profile needs min <= opt <= max on every axis")
        return self


class EngineTensor(Document):
    """An engine input or output: its name, element type, shape (an int per static dimension, a name per
    dynamic one, as in ``export.json``) and, for a dynamic input, the shapes the engine was built for.
    """

    name: Text
    dtype: TensorType
    shape: list[Annotated[int, Field(ge=1)] | Text] = Field(min_length=1)
    mode: Literal["input", "output"]
    profile: ShapeProfile | None = None

    @model_validator(mode="after")
    def _profiled(self) -> "EngineTensor":
        """A dynamic input has a profile of its rank that keeps its static dimensions; nothing else has
        one.
        """
        dynamic = any(isinstance(size, str) for size in self.shape)
        if (self.mode == "input" and dynamic) != (self.profile is not None):
            raise ValueError(f"{self.name}: exactly the dynamic inputs have a profile")
        if self.profile is not None:
            if len(self.profile.min) != len(self.shape):
                raise ValueError(f"{self.name}: the profile has the input's rank")
            for axis, size in enumerate(self.shape):
                fixed = {self.profile.min[axis], self.profile.opt[axis], self.profile.max[axis]}
                if isinstance(size, int) and fixed != {size}:
                    raise ValueError(f"{self.name}: the profile keeps the static axis {axis} at {size}")
        return self


class EngineSource(Document):
    """What an engine was built from, by digest: ``export.json``, the graph (its name and ONNX file) and the
    checkpoint the export came from (``export.json``'s ``source``).
    """

    export: Sha256
    graph: Identifier
    onnx: Sha256
    checkpoint: Sha256


class BuildSettings(Document):
    """How the engine was built: whether strongly typed (the graph's types decide every layer's precision: a
    quantized export; an unquantized one is built in the builder's FP32, or lowered by it to FP16), the
    builder optimization level, the hardware compatibility and the builder workspace.
    """

    strongly_typed: bool
    optimization_level: int = Field(ge=0, le=5)
    hardware_compatibility: HardwareCompatibility
    workspace_mb: Positive


class LayerCounts(Document):
    """The engine's layers in total and by the precision of their output (e.g. ``int8``, ``fp16``,
    ``fp32``, ``int64``, ``other``).
    """

    total: Count
    by_precision: dict[Text, Count] = {}  # noqa: RUF012

    @model_validator(mode="after")
    def _sums(self) -> "LayerCounts":
        """The counts by precision add up to the total."""
        if self.by_precision and sum(self.by_precision.values()) != self.total:
            raise ValueError("the layers by precision add up to the total")
        return self


class TimingCacheUse(Document):
    """The timing cache the build used: its digest after the build, and whether an earlier one was reused."""

    sha256: Sha256
    reused: bool


class EngineMetadata(Document):
    """``engine.json`` (``khai.engine.v1``): one TensorRT engine, what it was built from and on, how, its
    inputs and outputs, its layers by precision and what wrote it.
    """

    schema_: Literal[ENGINE_SCHEMA] = Field(alias="schema")
    model: Text
    engine: FileEntry
    source: EngineSource
    precision: Precision  # the export's (fp32 when unquantized); fp16 when the builder lowered an fp32 export
    hardware: HardwareProfile
    build: BuildSettings
    io: list[EngineTensor] = Field(min_length=2)
    layers: LayerCounts
    timing_cache: TimingCacheUse | None = None
    build_seconds: NonNegativeFloat
    producer: Producer

    @model_validator(mode="after")
    def _consistent(self) -> "EngineMetadata":
        """Tensor names are unique, the engine has inputs and outputs, and a Jetson engine is built for its
        own GPU only.
        """
        names = [tensor.name for tensor in self.io]
        if len(names) != len(set(names)):
            raise ValueError("engine tensor names must be unique")
        if {tensor.mode for tensor in self.io} != {"input", "output"}:
            raise ValueError("an engine has inputs and outputs")
        jetson = self.hardware.platform == GpuPlatform.JETSON.value
        if jetson and self.build.hardware_compatibility != HardwareCompatibility.NONE.value:
            raise ValueError("a Jetson engine is built for its own GPU only (hardware_compatibility none)")
        return self


def parse_engine_metadata(value: Any) -> EngineMetadata:
    """The typed ``engine.json``; ``ValueError`` for another schema (e.g. a newer one) or an invalid
    document.
    """
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema != ENGINE_SCHEMA:
        raise ValueError(f"Unsupported engine metadata schema {schema!r}; supported: {ENGINE_SCHEMA}")
    return EngineMetadata.parse(value, "engine metadata")


def engine_precision(quantization: Quantization | None) -> Precision:
    """The precision an engine built from an export runs at: the export's quantized precision, fp32 for an
    unquantized export (a strongly typed build keeps the graph's types).
    """
    return Precision(quantization.precision) if quantization else Precision.FP32


__all__ = [
    "ENGINE_SCHEMA",
    "BuildSettings",
    "EngineMetadata",
    "EngineSource",
    "EngineTensor",
    "HardwareCompatibility",
    "LayerCounts",
    "ShapeProfile",
    "TimingCacheUse",
    "engine_precision",
    "parse_engine_metadata",
]
