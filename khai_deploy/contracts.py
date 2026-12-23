# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The request and result contracts of what the deploy image runs: the engine build
(``student.compile``) and its two engine measurements (the ``measure`` methods ``trt_latency`` and
``trt_accuracy``). tao-khai holds none of them: ``gear/components.yaml`` carries the compiler's
JSON Schemas to the host (``scripts/make_components.py`` generates it), and the ops
read the classes here.

What a second reader shares stays tao-khai's: the export a model's ``export`` Job returns
(``Exported``) and the result of a ``measure`` Job (``DeploymentCheck``), both in
``khai.core.cv.schema.components``. The hardware profile stays in
``khai.core.cv.schema.deploy`` because the shared measurement target embeds it;
``engine.json`` belongs to ``khai_deploy.engine`` and is published in ``gear/schemas.yaml``.

A kind is the display text of a component (``ComponentDescriptor.kind``); tao-khai lists only its
own kinds.
"""

from typing import Annotated, Any

from khai.core.cv.api import (
    Deployment,
    DeploymentCheck,
    Document,
    Exported,
    Guard,
    Identifier,
    Kpi,
    MethodSpec,
    Name,
    Object,
    Positive,
    Precision,
    Ref,
    Role,
    Text,
    Versioned,
    json_schema,
)
from pydantic import Field, model_validator

# A mutable default below is deliberate (noqa RUF012): pydantic copies it per instance, and the
# JSON Schema carries the default, which a default factory would drop.
COMPILER = "compiler"  # the kind of ``student.compile``
DEPLOYMENT_CHECKER = "deployment-checker"
ENGINE_EVALUATOR = "engine-evaluator"  # the kind of ``student.engine-eval``

ComputeCapability = Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+$")]  # "<major>.<minor>", e.g. "8.0"


class Arch(Name):
    """The CPU architecture of a deploy worker."""

    X86_64 = "x86_64"
    AARCH64 = "aarch64"  # DGX Spark, Grace (SBSA) and Jetson


class GpuPlatform(Name):
    """What kind of GPU a deploy worker has: a discrete (or SBSA) GPU, or a Jetson's integrated one (L4T)."""

    DISCRETE = "discrete"
    JETSON = "jetson"


class HardwareProfile(Document):
    """The GPU and software a deploy worker builds or measures on: an engine runs only on the compute
    capability and TensorRT version it was built for.
    """

    gpu: Text  # the device name, e.g. "NVIDIA A100 80GB PCIe"
    compute_capability: ComputeCapability
    memory_mb: Positive
    driver: Text  # the NVIDIA driver version
    cuda: Text  # the CUDA version the driver supports
    tensorrt: Text
    arch: Arch
    platform: GpuPlatform
    mig: bool = False  # a MIG slice of the GPU

    @model_validator(mode="after")
    def _jetson_is_arm(self) -> "HardwareProfile":
        """A Jetson is an aarch64 machine."""
        if self.platform == GpuPlatform.JETSON.value and self.arch != Arch.AARCH64.value:
            raise ValueError("a Jetson is an aarch64 machine")
        return self


class CompileRequest(Versioned):
    """The ``compiler`` request: build an engine for ``deployment`` from each graph of the export (every
    graph, or those ``graphs`` names), reusing ``timing_cache`` when given.
    """

    model: Text | None = None  # None: a model-free run compiling an ``inputs.exported``
    exported: Exported
    deployment: Deployment
    graphs: list[Identifier] = []  # noqa: RUF012  (empty: every graph of export.json)
    timing_cache: Ref | None = None

    @model_validator(mode="after")
    def _unique_graphs(self) -> "CompileRequest":
        """A graph is named once."""
        if len(self.graphs) != len(set(self.graphs)):
            raise ValueError("a graph is named once")
        return self


class CompiledEngine(Document):
    """One graph's engine (``ArtifactSchema.TRT_ENGINE``) and its ``engine.json``
    (``ArtifactSchema.ENGINE_METADATA``).
    """

    graph: Identifier
    engine: Ref
    metadata: Ref


class Compiled(Versioned):
    """The ``compiler`` result: one engine per graph, the checkpoint the export came from (what measurements
    and scores of the engines name), their precision, the hardware they were built on (and run on only) and
    the timing cache after the build, for the next build to reuse.
    """

    engines: list[CompiledEngine] = Field(min_length=1)
    checkpoint: Ref
    precision: Precision
    hardware: HardwareProfile
    timing_cache: Ref | None = None
    provenance: Object

    @model_validator(mode="after")
    def _one_engine_per_graph(self) -> "Compiled":
        """Each graph has one engine."""
        graphs = [entry.graph for entry in self.engines]
        if len(graphs) != len(set(graphs)):
            raise ValueError("each graph has one engine")
        return self


def _samples_with_role(dataset: Ref | None, role: Role | None) -> None:
    """``ValueError`` unless a dataset and its role are given together or not at all."""
    if (dataset is None) != (role is None):
        raise ValueError("dataset and dataset_role are given together")


class EngineMeasureRequest(Versioned):
    """A ``deployment-checker`` request on engines: time the ``compiled`` engines (every one, or those
    ``graphs`` names) on the deployment target and judge the KPI's ``system`` ``guards``; feed samples of
    ``dataset`` (role ``dataset_role``) when given, else inputs of the engines' shapes and types.
    """

    model: Text | None = None  # None: a model-free run checking a compiled engine
    compiled: Compiled
    deployment: Deployment
    guards: list[Guard] = []  # noqa: RUF012
    graphs: list[Identifier] = []  # noqa: RUF012
    dataset: Ref | None = None
    dataset_role: Role | None = None
    method: MethodSpec | None = None

    @model_validator(mode="after")
    def _samples(self) -> "EngineMeasureRequest":
        """Samples name their role."""
        _samples_with_role(self.dataset, self.dataset_role)
        if len(self.graphs) != len(set(self.graphs)):
            raise ValueError("each graph is measured once")
        return self


class EngineEvaluateRequest(Versioned):
    """A ``student-evaluator`` request on engines: run the ``compiled`` engines on ``unlabeled_dataset``
    (role ``dataset_role`` — the host stages it without annotations), fed as ``exported``'s
    ``export.json`` says (preprocessing, postprocess steps, tokenizer sidecars), and write the
    predictions ``task`` serializes for the engine's ``evaluate_predictions`` step to score
    (``method``: ``measure.trt_accuracy``).
    """

    model: Text
    task: Text  # the task profile id the predictions carry (the export's postprocess ``carries``)
    compiled: Compiled
    exported: Exported
    unlabeled_dataset: Ref
    dataset_role: Role
    kpi: Kpi | None = None
    method: MethodSpec | None = None


class EngineEvaluation(Versioned):
    """An engine evaluation: the task's metrics (empty until ``evaluate_predictions`` scores), the
    checkpoint the engines came from, the predictions (``ArtifactSchema.PREDICTIONS``) and the
    hardware the engines ran on.
    """

    metrics: dict[str, float] = {}  # noqa: RUF012
    checkpoint: Ref
    predictions: Ref | None = None
    hardware: HardwareProfile
    provenance: Object


def compiler_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """(request, result) JSON Schemas of the ``compiler`` kind (fresh copies)."""
    return json_schema(CompileRequest), json_schema(Compiled)


def measure_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """The compiled-engine check's request and shared deployment result (fresh copies)."""
    return json_schema(EngineMeasureRequest), json_schema(DeploymentCheck)


def engine_evaluate_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """The compiled-engine evaluation's request and result (fresh copies)."""
    return json_schema(EngineEvaluateRequest), json_schema(EngineEvaluation)

# The deploy stack's operations, as the wire and the declarations name them; tao-khai's
# ``khai.core.cv.vocab.Operation`` keeps only the engine's own Jobs.
COMPILE = "compile"  # build a deployable engine from an exported model
MEASURE = "measure"  # the timing measure tao-khai's base method shares with the model stack
OPERATIONS = frozenset({COMPILE, MEASURE})
