# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure compiled engines with CUDA events, adapted from upstream a7d577b.

All engines stay resident while each graph is timed separately with synthetic inputs. ``sum``
adds their summaries; it is not a jointly timed pipeline or an accuracy measurement.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from itertools import pairwise
from typing import Any, ClassVar

from khai.core.cv.api import SYSTEM_TASK, guards_hold
from khai.core.cv.api import DeploymentCheck
from khai.core.cv.api import ErrorCode, Runtime
from khai.core.cv.api import CapabilityError, ValidationError
from khai.op.api import SCHEMA_VERSION
from khai.op.api import MeasureMethod
from khai.op.api import register

from khai_deploy.contracts import CompiledEngine, EngineMeasureRequest
from khai_deploy.ops.cuda.context import CudaContext, cuda_context
from khai_deploy.ops.cuda.hardware import check_runs_here, hardware_profile
from khai_deploy.ops.cuda.timing import Timing, summarize, time_runs
from khai_deploy.ops.methods.measure import params
from khai_deploy.ops.methods.measure.engines import LoadedEngine, check_origin, load_engine
from khai_deploy.ops.trt.engine import EngineRunner

LOG = logging.getLogger(__name__)
DEVICE = 0  # the first GPU visible to this Job
SUM = "sum"
GENERIC_NAME_PART = re.compile(r"nvidia|jetson|gpu")
MIB = 1 << 20
MS_PER_S = 1000.0


@register("trt_latency")
class TrtLatency(MeasureMethod):
    """Time TensorRT engines: median and p95 latency, throughput and device memory."""

    params_model = params.TrtLatency
    defaults: ClassVar[dict] = {
        "warmup_runs": 10, "timed_runs": 100, "batch": 1, "use_samples": False, "combine": SUM,
    }
    module_default: ClassVar[bool] = True

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Validate staged engines and their origin, time them and judge only system guards."""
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
                                  "measure.trt_latency cannot feed dataset samples yet (use_samples)")
        entries = self._selected(parsed.compiled.engines, parsed.graphs)
        combine = self._combine([entry.graph for entry in entries])
        batch = deployment.batch or self.params["batch"]
        engines = [load_engine(entry, context.artifacts) for entry in entries]
        for engine in engines:
            check_origin(engine, parsed.model, parsed.compiled)
        with cuda_context(DEVICE) as device:
            here = hardware_profile(device)
            for engine in engines:
                check_runs_here(engine.metadata.hardware.to_json(), engine.metadata.build.hardware_compatibility,
                                here, engine.graph)
            graphs = self._measure(engines, device, batch)
        measured = {**self._combined(graphs, combine, batch), "combine": combine, "graphs": graphs}
        estimated = (
            not measured_on_device(deployment.device, here["gpu"])
            or (deployment.precision is not None and deployment.precision != parsed.compiled.precision)
            or (combine == SUM and len(graphs) > 1)
        )
        guards = [guard.to_json() for guard in parsed.guards if guard.task == SYSTEM_TASK]
        result = {
            "schema_version": SCHEMA_VERSION,
            "holds": not estimated and guards_hold({SYSTEM_TASK: measured}, guards),
            "measured": measured,
            "target": {
                "device": deployment.device, "measured_on": here["gpu"],
                "estimated": estimated,
                "runs": self.params["timed_runs"], "batch": batch, "hardware": here,
            },
            "method": self.name,
            "checkpoint": parsed.compiled.checkpoint.to_json(),
        }
        return dict(DeploymentCheck.check(result, "deployment check"))

    @staticmethod
    def _selected(engines: Sequence[CompiledEngine], graphs: Sequence[str]) -> list[CompiledEngine]:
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
        combine = self.params["combine"]
        if combine != SUM and combine not in graphs:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"measure.trt_latency.combine is {combine}: neither sum nor a timed graph "
                                  f"({', '.join(graphs)})")
        return combine

    def _measure(self, engines: Sequence[LoadedEngine], device: CudaContext, batch: int) -> dict[str, dict[str, float]]:
        graphs: dict[str, dict[str, float]] = {}
        with ExitStack() as stack:
            runners, stream = [], device.cuda.Stream()
            for engine in engines:
                free_before = device.memory_mb()[0]
                runner = stack.enter_context(EngineRunner(engine.serialized, device, engine.graph))
                runner.prepare(batch)
                runner.feed(runner.synthetic_inputs(), stream)
                stream.synchronize()
                graphs[engine.graph] = {
                    "memory_mb": round(max(free_before - device.memory_mb()[0], 0.0), 3),
                    "engine_mb": round(engine.metadata.engine.size_bytes / MIB, 3),
                }
                runners.append(runner)
            for engine, runner in zip(engines, runners, strict=True):
                timing = summarize(time_runs(device.cuda, stream, runner.enqueue, self.params["warmup_runs"],
                                             self.params["timed_runs"]))
                graphs[engine.graph] = {**_latency(timing, batch), **graphs[engine.graph]}
                LOG.info("%s at batch %d: median %.3f ms, p95 %.3f ms, %.1f MiB",
                         engine.graph, batch, timing.median_ms, timing.p95_ms, graphs[engine.graph]["memory_mb"])
        return graphs

    @staticmethod
    def _combined(graphs: Mapping[str, Mapping[str, float]], combine: str, batch: int) -> dict[str, float]:
        if combine != SUM:
            return dict(graphs[combine])
        total = {key: round(sum(numbers[key] for numbers in graphs.values()), 3)
                 for key in ("latency_ms", "latency_p95_ms", "memory_mb", "engine_mb")}
        return {**total, "throughput_per_s": _throughput(total["latency_ms"], batch)}


def _latency(timing: Timing, batch: int) -> dict[str, float]:
    return {"latency_ms": round(timing.median_ms, 4), "latency_p95_ms": round(timing.p95_ms, 4),
            "throughput_per_s": _throughput(timing.median_ms, batch)}


def _throughput(latency_ms: float, batch: int) -> float:
    return round(batch * MS_PER_S / latency_ms, 3) if latency_ms > 0 else 0.0


def _name_parts(name: str) -> list[str]:
    return [part for part in re.split(r"[^a-z0-9]+", name.lower()) if part]


def measured_on_device(device: str, gpu: str) -> bool:
    """Require every supplied device qualifier, including memory size and board/interconnect."""
    if device.strip().lower() == "local":
        return True
    parts = _name_parts(gpu)
    names = set(parts) | {first + second for first, second in pairwise(parts)}
    requested = [part for part in _name_parts(device) if not GENERIC_NAME_PART.fullmatch(part)]
    return bool(requested) and all(
        part in names or (part == "sxm" and any(name.startswith("sxm") for name in parts))
        for part in requested
    )
