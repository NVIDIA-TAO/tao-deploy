# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a TensorRT engine per exported graph for the deployment precision and batch.

The request is a ``CompileRequest`` (``khai_deploy.contracts``): the exported model (``export.json``
and every file it lists, as the model stack's ``export`` stored them) and the deployment target. The method
settles what to build (``plan``), builds each graph with ``trtexec`` (``ops.trt.trtexec``) in the Job's
workspace, loads every engine with this worker's TensorRT, writes its ``engine.json`` (``metadata``) and
returns the ``Compiled`` result: the engines, their metadata, the worker's hardware profile and the timing
cache for the next build. Nothing of the model stack is imported: ``export.json`` is the whole interface.
"""
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from khai.core.cv.api import (
    ArtifactSchema,
    ErrorCode,
    Hook,
    KhaiError,
    ValidationError,
    file_sha256,
    read_export,
)
from khai.op.api import Update, current, register

from khai_deploy.contracts import Compiled, CompileRequest, GpuPlatform
from khai_deploy.engine import HardwareCompatibility
from khai_deploy.ops.cuda import hardware
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.methods.compile import params
from khai_deploy.ops.methods.compile.base import CompileMethod
from khai_deploy.ops.methods.compile.metadata import (
    BuildRecord,
    BuiltEngine,
    EngineFacts,
    engine_metadata,
)
from khai_deploy.ops.methods.compile.plan import DEVICE, CompilePlan, compile_plan
from khai_deploy.ops.trt import engine as engines
from khai_deploy.ops.trt import runtime, trtexec
from khai_deploy.ops.trt.trtexec import EngineBuild, EngineFiles

EXPORT_DIRECTORY = "export"            # the export's files, under their export.json paths, in the workspace
ENGINE_SUFFIX = ".engine"              # <graph>.engine
TIMING_CACHE = "timing.cache"
TOOL_LOG = "trtexec.log"


@dataclass(frozen=True)
class _Compilation:
    """One compile Job: its request, its context (artifacts and workspace) and its plan."""

    request: Mapping[str, Any]
    context: Any
    plan: CompilePlan

    @property
    def workspace(self) -> Path:
        """The Job's workspace."""
        return self.context.workspace

    @property
    def timing_cache(self) -> Path | None:
        """The timing cache file every build of the Job shares; ``None`` when the params keep none."""
        return self.workspace / TIMING_CACHE if self.plan.timing_cache else None

    def stage(self, graph: Mapping[str, Any]) -> Path:
        """Copy ``graph``'s ONNX file and external data from the Job's artifacts into the workspace under their
        ``export.json`` paths (the graph names its external data by file name, and TensorRT's parser reads
        regular files beside the graph); the ONNX file. ``invalid_settings`` when the request's files hold no
        object of a listed digest.
        """
        stored = {reference["sha256"]: reference for reference in self.request["exported"]["files"]}
        for entry in (graph["file"], *graph["external_data"]):
            if entry["sha256"] not in stored:
                raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                                      f"The export's files do not hold {entry['path']} ({entry['sha256']}), "
                                      "which export.json lists")
            target = self.workspace / EXPORT_DIRECTORY / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.context.artifacts.path(stored[entry["sha256"]]), target)
        return self.workspace / EXPORT_DIRECTORY / graph["file"]["path"]

    def stage_plugins(self) -> tuple[Path, ...]:
        """The plugin libraries the export ships, staged like the graph files: each plugin's ``sidecar`` names
        a ``sidecars`` entry whose digest must be among the request's files (``invalid_settings`` when not).
        """
        stored = {reference["sha256"]: reference for reference in self.request["exported"]["files"]}
        sidecars = {entry["path"]: entry for entry in self.plan.export["sidecars"]}
        staged = []
        for plugin in self.plan.plugins:
            entry = sidecars.get(plugin["sidecar"])
            if entry is None or entry["sha256"] not in stored:
                raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                                      f"The export's plugin {plugin['name']} names sidecar "
                                      f"{plugin['sidecar']}, which its files do not hold")
            target = self.workspace / EXPORT_DIRECTORY / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.context.artifacts.path(stored[entry["sha256"]]), target)
            staged.append(target)
        return tuple(staged)

    def seed_timing_cache(self) -> None:
        """Start the Job's timing cache from the request's, when the params keep one and the request gives one."""
        given = self.request.get("timing_cache")
        if self.timing_cache is not None and given is not None:
            shutil.copyfile(self.context.artifacts.path(given), self.timing_cache)

    def build(self, graph: Mapping[str, Any], executable: str, plugins: tuple[Path, ...]) -> BuiltEngine:
        """Build ``graph``'s engine with ``executable``; ``KhaiError`` (``op_failed``) when the tool fails or ends
        without a non-empty engine, with its last lines.
        """
        target, log = self.workspace / (graph["name"] + ENGINE_SUFFIX), self.workspace / TOOL_LOG
        cache = self.timing_cache
        reused = cache is not None and cache.is_file()
        files = EngineFiles(self.stage(graph), target, cache, plugins)
        started = time.monotonic()
        trtexec.run(trtexec.command(
            EngineBuild(executable, files, graph["inputs"], self.plan.options, graph["outputs"])), log)
        seconds = time.monotonic() - started
        if not target.is_file() or not target.stat().st_size:
            raise KhaiError(ErrorCode.OP_FAILED.value,
                            f"{trtexec.TOOL} ended without a non-empty engine for graph {graph['name']}: "
                            + " | ".join(trtexec.last_lines(log)))
        used = {"sha256": file_sha256(cache), "reused": reused} if cache is not None and cache.is_file() else None
        return BuiltEngine(graph, target, seconds, used)

    def checkpoint(self) -> Mapping[str, str]:
        """The checkpoint the export came from (the export result's provenance names it); ``invalid_settings``
        when it names none or another one than ``export.json``'s ``source``.
        """
        reference = (self.request["exported"].get("provenance") or {}).get("checkpoint")
        if not isinstance(reference, Mapping) or reference.get("sha256") != self.plan.export["source"]:
            raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                                  "The export's provenance does not name the checkpoint export.json came from "
                                  f"({self.plan.export['source']})")
        return reference


def _hardware(plan: CompilePlan) -> dict[str, Any]:
    """The hardware profile of the GPU the Job builds on; ``invalid_settings`` for a hardware compatible build
    on a Jetson (its engines run on its own GPU only).
    """
    with cuda_context(DEVICE) as context:
        profile = hardware.profile(context, runtime.version())
    compatible = plan.options.hardware_compatibility != HardwareCompatibility.NONE
    if compatible and profile["platform"] == GpuPlatform.JETSON:
        raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                              "A Jetson engine is built for its own GPU only: set compile.tensorrt "
                              "hardware_compatibility to none")
    return profile


def _layers(built: list[BuiltEngine]) -> list[int]:
    """The layer count of every built engine, each loaded with this worker's TensorRT on the Job's GPU."""
    with cuda_context(DEVICE):
        return [engines.layer_count(engine.path) for engine in built]


@register("tensorrt")
class TensorRT(CompileMethod):
    """Build a TensorRT engine for the deployment precision and batch."""

    params_model = params.TensorRT
    defaults: ClassVar[dict] = {"workspace_mb": 8192, "optimization_level": 3, "batch": {"min": 1, "opt": 8, "max": 32}, "hardware_compatibility": "none", "timing_cache": True, "strict_precision": True}
    module_default: ClassVar[bool] = True
    # the builder lowers an FP32 export to FP16 when strict_precision is off (``plan._precision``)
    converts: ClassVar[tuple] = ({"from": "fp32", "to": "fp16", "params": {"strict_precision": False}},)

    requires = (Hook.EXPORT,)
    accepts: ClassVar[dict] = {"kind": "khai/model-export@1", "formats": ["onnx"]}

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``Compiled`` result of building the request's export for its deployment: one engine and its
        ``engine.json`` per graph, the hardware they were built on and the timing cache after the builds.
        ValueError outside a Job; ``invalid_settings`` for a request the export cannot serve (``plan``);
        ``not_available`` without ``trtexec``, TensorRT or pycuda; ``op_failed`` for a failed build.
        """
        if context is None:
            raise ValueError("compile.tensorrt runs inside a Job: it reads the export and writes the engines there")
        CompileRequest.check(request, "compile request")
        metadata = request["exported"]["metadata"]
        export = read_export(context.artifacts.read_json(metadata))
        job = _Compilation(request, context,
                           compile_plan(request, self.params, export, formats=self.accepts["formats"]))
        checkpoint, executable = job.checkpoint(), trtexec.find()
        record = BuildRecord(job.plan.export, metadata["sha256"], job.plan.options, job.plan.precision,
                             _hardware(job.plan))
        job.seed_timing_cache()
        plugins = job.stage_plugins()
        built = []
        for index, graph in enumerate(job.plan.graphs):
            current().tick(Update(trtexec.PHASE, step=index, of=len(job.plan.graphs), message=graph["name"]))
            built.append(job.build(graph, executable, plugins))
        log = context.artifacts.put_file(job.workspace / TOOL_LOG, ArtifactSchema.OPERATION_LOG)
        compiled = {"schema_version": 1, "engines": self._stored(job, built, record), "checkpoint": dict(checkpoint),
                    "precision": record.precision, "hardware": dict(record.hardware),
                    "timing_cache": self._stored_cache(job),
                    "provenance": {"export": metadata, "tool": trtexec.TOOL, "log": log}}
        return dict(Compiled.check(compiled, "compile result"))

    @staticmethod
    def _stored(job: _Compilation, built: list[BuiltEngine], record: BuildRecord) -> list[dict[str, Any]]:
        """Store every engine and its ``engine.json`` in the Job; the result's ``engines`` entries."""
        artifacts, stored = job.context.artifacts, []
        for engine, layers in zip(built, _layers(built), strict=True):
            reference = artifacts.put_file(engine.path, ArtifactSchema.TRT_ENGINE)
            entry = {"path": engine.path.name, "sha256": reference["sha256"], "size_bytes": engine.path.stat().st_size}
            document = engine_metadata(engine, EngineFacts(entry, layers), record)
            stored.append({"graph": engine.graph["name"], "engine": reference,
                           "metadata": artifacts.put_json(document, ArtifactSchema.ENGINE_METADATA)})
        return stored

    @staticmethod
    def _stored_cache(job: _Compilation) -> dict[str, str] | None:
        """The Job's timing cache stored for the next build; ``None`` when none was kept or written."""
        cache = job.timing_cache
        if cache is None or not cache.is_file():
            return None
        return job.context.artifacts.put_file(cache, ArtifactSchema.TIMING_CACHE)
