# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a TensorRT engine's GPU time goes, layer by layer (``EngineProfileRequest`` -> ``EngineProfile``).

The engine runs in a process of its own (``ops.trt.traced_runs``) under Nsight Systems (``ops.nsys``), on inputs of its
shapes and types: ``params.warmup_runs`` runs, then ``params.profiled_runs`` whose GPU work is averaged. Every kernel
and copy is counted under the layer that launched it. TensorRT's own per-layer profile is not used: it gives wrong
times to the layers of an engine with several Myelin graphs, which plugin layers split an engine into.

A layer names the ONNX nodes TensorRT fused into it. With the request's ``stages`` each node has a stage (``Stages``), a
layer has the stage of most of its nodes, and a stage's time is its layers'. A layer without a node of any stage (one
TensorRT added to move or convert a tensor, or nodes no stage takes) is ``unassigned``.

The numbers divide a run's GPU time; they are not its latency. The trace slows the launches, and an engine launched
kernel by kernel has gaps a CUDA graph has not: ``measure`` says how long a run takes.
"""
import json
import logging
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from khai.core.cv.schema.components import EngineProfile, EngineProfileRequest, StageNodes
from khai.core.cv.schema.deploy import ENGINE_PROFILE_SCHEMA, UNASSIGNED, EngineProfileDocument
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Method
from khai.core.errors import KhaiError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.registry import register
from khai_deploy.ops import nsys
from khai_deploy.ops.compiled import StagedEngine, needed_plugins, plugin_libraries, staged_engine
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.hardware import check_runs_here, hardware_profile
from khai_deploy.ops.metadata import producer
from khai_deploy.ops.methods.profile_engine.base import ProfileEngineMethod
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.plugins import PluginLibrary

LOG = logging.getLogger(__name__)
DEVICE = 0  # the Job's GPU: the first the container sees
RUNS_MODULE = "khai_deploy.ops.trt.traced_runs"
ONNX_NODE = re.compile(r"\[ONNX Layer: ([^\x1e\x1f]*)\]")  # in a layer's Metadata, one per fused node
MS_DIGITS, SHARE_DIGITS, LAUNCH_DIGITS = 6, 5, 3
SUSPICIOUS_SHARE = 0.05  # GPU time outside every layer that is worth a warning


@register(Method.NSYS)
class Nsys(ProfileEngineMethod):
    """Trace a TensorRT engine's kernels with Nsight Systems and add them up by layer and stage."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``EngineProfile``: the totals, each stage, the ``params.top_layers`` slowest layers, the whole profile,
        nsys's report and the GPU.

        ``invalid_arguments`` outside a Job, for an invalid request, an engine or plugin library not staged or not
        matching its ``engine.json``, an engine built for another GPU or TensorRT, a plugin library the engine needs
        that the compile result does not name or that cannot be loaded, or a batch the engine does not take;
        ``checksum_mismatch`` for a staged file whose digest differs; ``not_available`` without nsys, a GPU, pycuda or
        TensorRT; ``op_failed`` when TensorRT cannot run the engine, when nsys fails or does not finish within
        ``params.timeout_s``, or when its trace is not complete.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "profile_engine.nsys runs inside a Job: it reads the engine there")
        try:
            parsed = EngineProfileRequest.parse(request, "engine profile request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        compiled = parsed.compiled
        entry = next(entry for entry in compiled.engines if parsed.graph in (None, entry.graph))
        engine = staged_engine(entry, context.artifacts)
        references = [reference.to_json() for reference in compiled.plugins]
        needed_plugins([engine], references)
        libraries = plugin_libraries(references, context.artifacts)
        nsys.nsys()
        with cuda_context(DEVICE) as device:
            here = hardware_profile(device)
        check_runs_here(engine.metadata.hardware.to_json(), engine.metadata.build.hardware_compatibility, here,
                        engine.graph)
        report, answer = self._trace(engine, context.artifacts.path(entry.engine.to_json()), libraries,
                                     context.workspace)
        described = [layer if isinstance(layer, dict) else {"Name": str(layer)} for layer in answer["layers"]]
        runs = nsys.read_runs(nsys.database(report, self.params["timeout_s"]), [layer["Name"] for layer in described],
                              self.params["warmup_runs"] + self.params["profiled_runs"], self.params["profiled_runs"])
        profile = {
            "schema": ENGINE_PROFILE_SCHEMA,
            "model": parsed.model,
            "graph": engine.graph,
            "engine": engine.metadata.engine.sha256,
            "hardware": here,
            "gpu_state": answer["gpu_state"],
            **profiled(described, runs, parsed.stages, self.params["batch"], self.params["profiled_runs"]),
            "producer": producer(runtime.version()),
        }
        try:
            EngineProfileDocument.check(profile, "engine profile")
        except ValueError as error:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"the engine profile does not check out: {error}") from None
        slowest = [{key: value for key, value in layer.items() if key not in ("nodes", "kernels")} for layer in
                   sorted(profile["layers"], key=lambda layer: -layer["ms"])[:self.params["top_layers"]]]
        _log(profile, slowest)
        result = {
            "schema_version": SCHEMA_VERSION,
            "graph": engine.graph,
            "totals": profile["totals"],
            "stages": profile["stages"],
            "slowest_layers": slowest,
            "profile": context.artifacts.put_json(profile, ArtifactSchema.ENGINE_PROFILE),
            "trace": context.artifacts.put_file(report, ArtifactSchema.PROFILER_TRACE),
            "checkpoint": compiled.checkpoint.to_json(),
            "hardware": here,
            "gpu_state": answer["gpu_state"],
            "provenance": {"method": f"profile_engine.{self.name}", "tensorrt": runtime.version(),
                           "nsys": nsys.version(), "engine": engine.metadata.engine.sha256,
                           "plugins": [reference["sha256"] for reference in references],
                           "params": dict(self.params)},
        }
        return dict(EngineProfile.check(result, "engine profile result"))

    def _trace(self, engine: StagedEngine, path: Any, libraries: Sequence[PluginLibrary],
               workspace: Any) -> tuple[Any, dict[str, Any]]:
        """Run the engine under nsys: nsys's report and what the runs' process answered; its typed error is raised."""
        folder = workspace / "trace"
        folder.mkdir()
        job, answer = folder / "job.json", folder / "answer.json"
        job.write_text(json.dumps({
            "device": DEVICE, "graph": engine.graph, "engine": str(path), "answer": str(answer),
            "plugins": [{"sha256": library.sha256, "path": str(library.path)} for library in libraries],
            **{name: self.params[name] for name in ("batch", "warmup_runs", "profiled_runs")}}))
        report, written = nsys.trace([sys.executable, "-m", RUNS_MODULE, str(job)], folder, self.params["timeout_s"])
        if not answer.is_file():
            raise KhaiError(ErrorCode.OP_FAILED.value,
                            f"the profiled runs of graph {engine.graph} did not finish: {nsys.last_lines(written)}")
        given = json.loads(answer.read_text())
        if "error" in given:
            raise KhaiError(given["error"]["code"], given["error"]["message"])
        return report, given


class Stages:
    """Which stage an ONNX node, and a layer of several, belongs to."""

    def __init__(self, stages: Sequence[StageNodes]) -> None:
        self.names = [entry.stage for entry in stages]
        self._exact = {node: entry.stage for entry in stages for node in entry.nodes}
        self._patterns = [(re.compile(".*".join(map(re.escape, node.split("*"))), re.DOTALL), entry.stage)
                          for entry in stages for node in entry.nodes if "*" in node]

    def of_node(self, node: str) -> Optional[str]:
        """The stage that names ``node``, else the first with a pattern it fits."""
        if node in self._exact:
            return self._exact[node]
        return next((stage for pattern, stage in self._patterns if pattern.fullmatch(node)), None)

    def of_layer(self, nodes: Sequence[str]) -> Optional[str]:
        """The stage of most of ``nodes`` (of two with as many, the one given first); ``UNASSIGNED`` when none has one,
        None when there are no stages.
        """
        if not self.names:
            return None
        votes = Counter(stage for stage in map(self.of_node, nodes) if stage is not None)
        return max(self.names, key=lambda stage: votes[stage]) if votes else UNASSIGNED


def profiled(described: Sequence[Mapping[str, Any]], runs: nsys.Runs, stages: Sequence[StageNodes], batch: int,
             averaged: int) -> dict[str, Any]:
    """The ``totals``, ``stages`` and ``layers`` of the profile: the time of ``runs`` (``averaged`` of them) over the
    layers TensorRT described.
    """
    groups, layers = Stages(stages), []
    work = {name: (sum(kernel.ms for kernel in kernels.values()), sum(kernel.launches for kernel in kernels.values()))
            for name, kernels in runs.layers.items()}
    gpu_ms = sum(ms for ms, _ in work.values()) + runs.unattributed.ms
    by_stage = {stage: [0.0, 0, 0.0] for stage in (*groups.names, UNASSIGNED)}  # milliseconds, layers, launches
    for layer in described:
        name, nodes = layer["Name"], ONNX_NODE.findall(layer.get("Metadata") or "")
        (ms, launches), stage = work.get(name, (0.0, 0.0)), groups.of_layer(nodes)
        kernels = sorted(runs.layers.get(name, {}).items(), key=lambda item: -item[1].ms)
        facts = {"stage": stage, "type": layer.get("LayerType"), "tactic": layer.get("TacticName"),
                 "plugin": layer.get("PluginType")}
        layers.append({"name": name, **{key: value for key, value in facts.items() if value},
                       **_time(ms, gpu_ms), "launches": round(launches, LAUNCH_DIGITS), "nodes": nodes,
                       "kernels": [{"name": kernel, "ms": round(part.ms, MS_DIGITS),
                                    "launches": round(part.launches, LAUNCH_DIGITS)} for kernel, part in kernels]})
        if stage is not None:
            total = by_stage[stage]
            by_stage[stage] = [total[0] + ms, total[1] + 1, total[2] + launches]
    outside = by_stage[UNASSIGNED]
    by_stage[UNASSIGNED] = [outside[0] + runs.unattributed.ms, outside[1], outside[2] + runs.unattributed.launches]
    launches = sum(count for _, count in work.values()) + runs.unattributed.launches
    return {
        "totals": {"batch": batch, "runs": averaged, "gpu_ms": round(gpu_ms, MS_DIGITS),
                   "span_ms": round(runs.span_ms, MS_DIGITS), "launches": round(launches, LAUNCH_DIGITS),
                   "unattributed_ms": round(runs.unattributed.ms, MS_DIGITS)},
        "stages": [{"stage": stage, **_time(ms, gpu_ms), "layers": number, "launches": round(launched, LAUNCH_DIGITS)}
                   for stage, (ms, number, launched) in by_stage.items()] if groups.names else [],
        "layers": layers,
    }


def _time(ms: float, gpu_ms: float) -> dict[str, float]:
    """Milliseconds, and their share of the run's GPU time."""
    return {"ms": round(ms, MS_DIGITS), "share": round(min(ms / gpu_ms, 1.0), SHARE_DIGITS) if gpu_ms else 0.0}


def _log(profile: Mapping[str, Any], slowest: Sequence[Mapping[str, Any]]) -> None:
    """The stages and the slowest layers in the Job's log."""
    totals = profile["totals"]
    LOG.info("%s at batch %d: %.3f ms of GPU work a run, %g launches, %.3f ms from first to last", profile["graph"],
             totals["batch"], totals["gpu_ms"], totals["launches"], totals["span_ms"])
    for stage in profile["stages"]:
        LOG.info("stage %s: %.3f ms (%.1f%%), %d layers", stage["stage"], stage["ms"], 100 * stage["share"],
                 stage["layers"])
    for layer in slowest:
        LOG.info("layer %s: %.3f ms (%.1f%%)", layer["name"], layer["ms"], 100 * layer["share"])
    if totals["unattributed_ms"] > SUSPICIOUS_SHARE * totals["gpu_ms"]:
        LOG.warning("%.3f ms of %.3f ms are outside every layer of the engine: the profile is not whole",
                    totals["unattributed_ms"], totals["gpu_ms"])
