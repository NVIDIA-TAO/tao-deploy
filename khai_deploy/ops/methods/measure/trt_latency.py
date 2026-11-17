# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time TensorRT engines on the deploy worker's GPU (``EngineMeasureRequest`` -> ``DeploymentCheck``).

The compiled engines (every one, or those the request's ``graphs`` names) are read from the Job with their
``engine.json`` and must run here (the TensorRT version, platform and compute capability they were built for:
``ops.hardware.check_runs_here``). They are loaded together, as the deployment holds them, at the deployment's
batch (``params.batch`` when the deployment sets none); each one's ``memory_mb`` is the device memory its engine,
execution context and I/O buffers took. Each engine is then timed alone with CUDA events on inputs of its shapes
and types (``ops.cuda.timing``): untimed warm-up runs, then the median and p95 of the timed runs.

``params.combine`` says which numbers are the measurement: ``sum``, every timed graph's added (one batch through
each graph in turn), or one graph's; each graph's own numbers are under ``measured.graphs``. ``holds``: every
``system`` guard of the KPI holds on the measurement. The measurement is ``target.estimated`` unless this GPU is the
deployment's device (``local``, or a GPU whose name has a part of the device's name: ``a100`` is measured on an
"NVIDIA A100 80GB PCIe").
"""
import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from khai.core.cv.kpi import SYSTEM_TASK, guards_hold
from khai.core.cv.schema.components import CompiledEngine, DeploymentCheck, EngineMeasureRequest
from khai.core.cv.schema.deploy import EngineMetadata, parse_engine_metadata
from khai.core.cv.vocab import ErrorCode, Method, Runtime
from khai.core.errors import CapabilityError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.methods.measure import MeasureMethod
from khai.op.registry import register
from khai_deploy.ops.cuda.context import CudaContext, cuda_context
from khai_deploy.ops.cuda.timing import Timing, summarize, time_runs
from khai_deploy.ops.hardware import check_runs_here, hardware_profile
from khai_deploy.ops.trt.engine import EngineRunner

LOG = logging.getLogger(__name__)
DEVICE = 0  # the Job's GPU: the first the container sees
SUM = "sum"
LOCAL_DEVICE = "local"  # the deployment runs where it is measured
# Name parts that say nothing about which GPU it is: vendor and family words, memory sizes, form factors
GENERIC_NAME_PART = re.compile(r"nvidia|jetson|tesla|geforce|quadro|rtx|agx|nx|gpu|\d+gb|pcie|sxm\d*|hbm\d*e?")
MIB = 1 << 20
MS_PER_S = 1000.0


@dataclass(frozen=True)
class _Engine:
    """One compiled engine to time: its graph, its ``engine.json`` and its bytes."""

    graph: str
    metadata: EngineMetadata
    serialized: bytes


@register(Method.TRT_LATENCY)
class TrtLatency(MeasureMethod):
    """Time TensorRT engines: median and p95 latency, throughput and device memory."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``DeploymentCheck``: the measurement (``params.combine``), each graph's, where it was taken, the
        checkpoint the engines came from and whether the KPI's ``system`` guards hold on it.

        ``invalid_arguments`` outside a Job, for an invalid request, an unknown graph or ``combine`` graph, engines
        that are not staged or do not match their ``engine.json``, an engine built for another GPU or TensorRT, or
        a batch an engine does not take; ``checksum_mismatch`` for a staged file whose digest differs;
        ``not_implemented`` for a runtime other than TensorRT or ``use_samples``; ``not_available`` without a GPU,
        pycuda or TensorRT; ``op_failed`` when TensorRT cannot run an engine.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "measure.trt_latency runs inside a Job: it reads the engines there")
        try:
            parsed = EngineMeasureRequest.parse(request, "engine measure request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        deployment = parsed.deployment
        if deployment.runtime != Runtime.TENSORRT.value:
            raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value,
                                  f"measure.trt_latency times TensorRT engines, not the {deployment.runtime} runtime")
        if self.params["use_samples"]:
            raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value,
                                  "measure.trt_latency cannot feed dataset samples yet (use_samples): it times "
                                  "inputs of the engines' shapes and types")
        entries = self._selected(parsed.compiled.engines, parsed.graphs)
        combine = self._combine([entry.graph for entry in entries])
        batch = deployment.batch or self.params["batch"]
        engines = [self._load(entry, context.artifacts) for entry in entries]
        with cuda_context(DEVICE) as device:
            here = hardware_profile(device)
            for engine in engines:
                check_runs_here(engine.metadata.hardware.to_json(), engine.metadata.build.hardware_compatibility,
                                here, engine.graph)
            graphs = self._measure(engines, device, batch)
        measured = {**self._combined(graphs, combine, batch), "combine": combine, "graphs": graphs}
        guards = [guard.to_json() for guard in parsed.guards if guard.task == SYSTEM_TASK]
        result = {
            "schema_version": SCHEMA_VERSION,
            "holds": guards_hold({SYSTEM_TASK: measured}, guards),
            "measured": measured,
            "target": {"device": deployment.device, "measured_on": here["gpu"],
                       "estimated": not measured_on_device(deployment.device, here["gpu"]),
                       "runs": self.params["timed_runs"], "batch": batch, "hardware": here},
            "method": self.name,
            "checkpoint": parsed.compiled.checkpoint.to_json(),
        }
        return dict(DeploymentCheck.check(result, "deployment check"))

    def _selected(self, engines: Sequence[CompiledEngine], graphs: Sequence[str]) -> list[CompiledEngine]:
        """The compiled engines of ``graphs`` (every one when empty), in the request's order."""
        if not graphs:
            return list(engines)
        by_graph = {entry.graph: entry for entry in engines}
        unknown = [graph for graph in graphs if graph not in by_graph]
        if unknown:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"no engine for graph {', '.join(unknown)}: the compiled graphs are "
                                  f"{', '.join(by_graph)}")
        return [by_graph[graph] for graph in graphs]

    def _combine(self, graphs: Sequence[str]) -> str:
        """``params.combine``: ``sum`` or one of the timed ``graphs``."""
        combine = self.params["combine"]
        if combine != SUM and combine not in graphs:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"measure.trt_latency.combine is {combine}: neither sum nor a timed graph "
                                  f"({', '.join(graphs)})")
        return combine

    @staticmethod
    def _load(entry: CompiledEngine, artifacts: Any) -> _Engine:
        """``entry``'s ``engine.json`` and engine bytes, from the Job's inputs; the engine is the one its
        ``engine.json`` describes.
        """
        try:
            metadata = parse_engine_metadata(artifacts.read_json(entry.metadata.to_json()))
            serialized = artifacts.path(entry.engine.to_json()).read_bytes()
        except FileNotFoundError:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"the engine of graph {entry.graph} or its engine.json is not staged for this "
                                  f"Job") from None
        except ValueError as error:
            code = ErrorCode.CHECKSUM_MISMATCH if "digest mismatch" in str(error) else ErrorCode.INVALID_ARGUMENTS
            raise ValidationError(code.value, f"graph {entry.graph}: {error}") from None
        if metadata.engine.sha256 != entry.engine.sha256 or metadata.source.graph != entry.graph:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"the engine.json of graph {entry.graph} describes another engine")
        return _Engine(entry.graph, metadata, serialized)

    def _measure(self, engines: Sequence[_Engine], device: CudaContext, batch: int) -> dict[str, dict[str, float]]:
        """Each engine's numbers at ``batch``: loaded together (the device memory each one took), then timed alone."""
        graphs: dict[str, dict[str, float]] = {}
        with ExitStack() as stack:
            runners, stream = [], device.cuda.Stream()
            for engine in engines:
                free_before = device.memory_mb()[0]
                runner = stack.enter_context(EngineRunner(engine.serialized, device, engine.graph))
                runner.prepare(batch)
                runner.feed(runner.synthetic_inputs(), stream)
                stream.synchronize()
                graphs[engine.graph] = {"memory_mb": round(max(free_before - device.memory_mb()[0], 0.0), 3),
                                        "engine_mb": round(engine.metadata.engine.size_bytes / MIB, 3)}
                runners.append(runner)
            for engine, runner in zip(engines, runners, strict=True):
                timing = summarize(time_runs(device.cuda, stream, runner.enqueue, self.params["warmup_runs"],
                                             self.params["timed_runs"]))
                graphs[engine.graph] = {**_latency(timing, batch), **graphs[engine.graph]}
                LOG.info("%s at batch %d: median %.3f ms, p95 %.3f ms, %.1f MiB", engine.graph, batch,
                         timing.median_ms, timing.p95_ms, graphs[engine.graph]["memory_mb"])
        return graphs

    @staticmethod
    def _combined(graphs: Mapping[str, Mapping[str, float]], combine: str, batch: int) -> dict[str, float]:
        """The measurement: one graph's numbers, or (``sum``) every graph's latency, memory and size added."""
        if combine != SUM:
            return dict(graphs[combine])
        total = {key: round(sum(numbers[key] for numbers in graphs.values()), 3)
                 for key in ("latency_ms", "latency_p95_ms", "memory_mb", "engine_mb")}
        return {**total, "throughput_per_s": _throughput(total["latency_ms"], batch)}


def _latency(timing: Timing, batch: int) -> dict[str, float]:
    """A timing's median and p95 and the throughput at the median."""
    return {"latency_ms": round(timing.median_ms, 4), "latency_p95_ms": round(timing.p95_ms, 4),
            "throughput_per_s": _throughput(timing.median_ms, batch)}


def _throughput(latency_ms: float, batch: int) -> float:
    """Samples per second at ``batch`` samples per ``latency_ms``."""
    return round(batch * MS_PER_S / latency_ms, 3) if latency_ms > 0 else 0.0


def _name_parts(name: str) -> list[str]:
    return [part for part in re.split(r"[^a-z0-9]+", name.lower()) if part]


def measured_on_device(device: str, gpu: str) -> bool:
    """Whether a GPU named ``gpu`` is the deployment ``device``: ``local``, or a part of the device's name (other
    than a vendor or family word, a memory size or a form factor) is a part of the GPU's name, or two adjacent
    parts of it (``rtx4090`` is a "GeForce RTX 4090").
    """
    if device.strip().lower() == LOCAL_DEVICE:
        return True
    parts = _name_parts(gpu)
    names = set(parts) | {first + second for first, second in zip(parts, parts[1:], strict=False)}
    return any(part in names for part in _name_parts(device) if not GENERIC_NAME_PART.fullmatch(part))
