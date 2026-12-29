# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a TensorRT engine from each graph of an export, for the deployment target (``CompileRequest`` ->
``Compiled``).

The export is checked and laid out in the Job's workspace (``khai.op.exported``); every graph is built
(``ops.trt.builder``) on the Job's GPU in the params' ``build_mode``: ``fp16`` (TensorRT may run any layer in FP16, so
an unquantized export becomes an FP16 engine) or ``strongly_typed`` (the export's types are the engine's). A deployment
that asks for FP32 is built strongly typed, and so is everything on a TensorRT without the other mode (11 and later):
``engine.json`` says how an engine was built. The request's plugin libraries are
checked (no plugin registered twice) and loaded before the first build (``ops.trt.plugins``), and every engine's
``engine.json`` (``ops.metadata``) records them; the result names them as the request gave them. The timing cache is
carried from one graph's build to the next and, when kept, written after the last one for a later build to reuse.

Before any build, the request is checked against what an engine can be: TensorRT only (``not_implemented`` for
another runtime); the deployment precision is the engine's (``invalid_arguments`` with ``strict_precision``, a
warning without); the deployment batch is one the engine takes (in the batch range of a dynamic batch axis, the
export's batch otherwise).
"""
import hashlib
import logging
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any, Optional

from khai.core.cv.schema.components import Compiled, CompileRequest
from khai.core.cv.schema.deploy import BuildMode, GpuPlatform, HardwareCompatibility, engine_precision
from khai.core.cv.schema.export import ExportMetadata, Graph
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Hook, Method, Precision, Runtime
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.exported import StagedExport, batch_axis, select_graphs, stage_export
from khai.op.registry import register
from khai_deploy.ops.compiled import plugin_libraries
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.hardware import hardware_profile
from khai_deploy.ops.metadata import engine_io, engine_metadata, producer
from khai_deploy.ops.methods.compile.base import CompileMethod
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.builder import BuildOptions, BuiltEngine, build_engine, builds_fp16
from khai_deploy.ops.trt.inspect import io_tensors, layer_counts
from khai_deploy.ops.trt.plugins import load_plugin_libraries

LOG = logging.getLogger(__name__)
DEVICE = 0  # the Job's GPU: the first the container sees
ENGINE_SUFFIX = ".engine"


@register(Method.TENSORRT)
class TensorRT(CompileMethod):
    """Build a TensorRT engine for the deployment precision and batch."""

    requires = (Hook.EXPORT,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``Compiled`` result: one engine and ``engine.json`` per graph of the request's export, stored in the
        Job, with the checkpoint the export came from, its precision, the GPU it was built on and the timing cache.

        ``invalid_arguments`` outside a Job, for an invalid request, an export that does not check out
        (``khai.op.exported``), a deployment precision or batch the engine cannot have, a plugin library that is not
        staged, cannot be loaded, registers no plugin or one another library registers (``ops.trt.plugins``), or a
        graph TensorRT refuses;
        ``not_implemented`` for a runtime other than TensorRT; ``not_available`` without a GPU, pycuda or TensorRT;
        ``op_failed`` when a build fails.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "compile.tensorrt runs inside a Job: it reads the export and writes engines there")
        try:
            parsed = CompileRequest.parse(request, "compile request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        deployment = parsed.deployment
        if deployment.runtime != Runtime.TENSORRT.value:
            raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value,
                                  f"compile.tensorrt builds TensorRT engines, not the {deployment.runtime} runtime")
        staged = stage_export(request["exported"], context.artifacts, context.workspace)
        mode = self._mode(staged.metadata, deployment.precision)
        precision = self._precision(staged.metadata, deployment.precision, mode)
        graphs = select_graphs(staged.metadata, parsed.graphs)
        for graph in graphs:
            self._check_batch(staged.metadata, graph, deployment.batch)
        cache = self._earlier_cache(request.get("timing_cache"), context)
        libraries = plugin_libraries(request.get("plugins") or [], context.artifacts)
        engines, built_seconds = [], 0.0
        with cuda_context(DEVICE) as device:
            hardware = hardware_profile(device)
            self._check_platform(hardware)
            plugins = load_plugin_libraries(libraries)
            for graph in graphs:
                built = build_engine(staged.graph_file(graph), self._options(cache, mode, staged.metadata))
                engines.append(self._store(graph, built, staged, precision, mode, hardware, plugins,
                                           request["model"], context))
                cache = built.timing_cache or cache
                built_seconds += built.seconds
        kept = self.params["timing_cache"] and cache is not None
        result = {
            "schema_version": SCHEMA_VERSION,
            "engines": engines,
            "checkpoint": staged.checkpoint,
            "precision": precision,
            "hardware": hardware,
            "timing_cache": context.artifacts.put_stream(BytesIO(cache), ArtifactSchema.TIMING_CACHE) if kept else None,
            "plugins": [dict(reference) for reference in request.get("plugins") or []],
            "provenance": {"method": f"compile.{self.name}", "tensorrt": runtime.version(), "export": staged.digest,
                           "graphs": [graph.name for graph in graphs], "build_seconds": round(built_seconds, 3),
                           "params": dict(self.params)},
        }
        return dict(Compiled.check(result, "compile result"))

    def _mode(self, metadata: ExportMetadata, wanted: Optional[str]) -> BuildMode:
        """The params' build mode, or strongly typed where FP16 is not possible: for an FP32 deployment, and with a
        TensorRT that has no other mode.
        """
        mode, quantization = BuildMode(self.params["build_mode"]), metadata.quantization
        if mode == BuildMode.STRONGLY_TYPED:
            return mode
        if wanted == Precision.FP32.value:
            LOG.info("the deployment asks for fp32: building strongly typed, not in fp16")
            return BuildMode.STRONGLY_TYPED
        if not builds_fp16():
            LOG.warning("TensorRT %s only builds strongly typed engines: building at the export's precision, not with "
                        "build_mode fp16", runtime.version())
            return BuildMode.STRONGLY_TYPED
        if quantization and any(layer.precision == Precision.FP32.value for layer in quantization.layers):
            LOG.warning("the export keeps layers in fp32, which build_mode fp16 may run in fp16: build with "
                        "build_mode=strongly_typed to keep them")
        return mode

    def _precision(self, metadata: ExportMetadata, wanted: Optional[str], mode: BuildMode) -> str:
        """The engine's precision (``engine_precision``); a different deployment precision fails the build with
        ``strict_precision`` and is logged without.
        """
        precision = engine_precision(metadata.quantization, mode).value
        if wanted is not None and wanted != precision:
            message = (f"The deployment asks for {wanted} but the engine of this export is {precision}, built with "
                       f"build_mode {mode.value} (export at {wanted} instead)")
            if self.params["strict_precision"]:
                raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, message)
            LOG.warning("%s; building at %s (strict_precision is off)", message, precision)
        return precision

    def _check_batch(self, metadata: ExportMetadata, graph: Graph, batch: Optional[int]) -> None:
        """The deployment batch is one ``graph``'s engine takes: within the batch range of a dynamic batch axis,
        the export's batch size otherwise; ``invalid_arguments`` when not.
        """
        dynamic = batch_axis(graph)
        if batch is None:
            return
        low, high = self.params["batch"]["min"], self.params["batch"]["max"]
        if dynamic and not low <= batch <= high:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"The deployment batch {batch} is outside the engine's batch range {low}..{high} "
                                  f"(compile.tensorrt.batch)")
        if not dynamic and metadata.batch_size != batch:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"graph {graph.name} is exported for batch {metadata.batch_size}, "
                                  f"not the deployment batch {batch}")

    def _earlier_cache(self, reference: Optional[Mapping[str, str]], context: Any) -> Optional[bytes]:
        """The request's timing cache when the params keep one, else None."""
        if reference is None or not self.params["timing_cache"]:
            return None
        try:
            return context.artifacts.path(reference).read_bytes()
        except FileNotFoundError:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "The timing cache is not staged for this Job") from None
        except ValueError as error:
            raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"timing cache: {error}") from None

    def _check_platform(self, hardware: Mapping[str, Any]) -> None:
        """A Jetson builds for its own GPU only: ``invalid_arguments`` for another hardware compatibility."""
        level = self.params["hardware_compatibility"]
        if hardware["platform"] == GpuPlatform.JETSON.value and level != HardwareCompatibility.NONE.value:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"A Jetson builds engines for its own GPU only, not hardware compatibility {level}")

    def _options(self, cache: Optional[bytes], mode: BuildMode, metadata: ExportMetadata) -> BuildOptions:
        """The build options from the params, reusing ``cache``."""
        batch, quantization = self.params["batch"], metadata.quantization
        return BuildOptions(workspace_mb=self.params["workspace_mb"],
                            optimization_level=self.params["optimization_level"],
                            hardware_compatibility=self.params["hardware_compatibility"],
                            batch=(batch["min"], batch["opt"], batch["max"]),
                            timing_cache=cache, keep_timing_cache=self.params["timing_cache"],
                            max_aux_streams=self.params.get("max_aux_streams"), mode=mode,
                            quantized=Precision(quantization.precision) if quantization and quantization.explicit
                            else None)

    def _store(self, graph: Graph, built: BuiltEngine, staged: StagedExport, precision: str, mode: BuildMode,
               hardware: Mapping[str, Any], plugins: Sequence[Mapping[str, Any]], model: str,
               context: Any) -> dict[str, Any]:
        """Write ``graph``'s engine and its ``engine.json`` into the Job; the ``CompiledEngine`` naming both."""
        engine_ref = context.artifacts.put_stream(BytesIO(built.serialized), ArtifactSchema.TRT_ENGINE)
        engine = runtime.tensorrt().Runtime(runtime.logger()).deserialize_cuda_engine(built.serialized)
        if engine is None:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"TensorRT cannot load the engine it built for {graph.name}")
        try:
            tensors, layers = io_tensors(engine), layer_counts(engine)
        finally:
            del engine
        cache = None
        if built.timing_cache is not None:
            cache = {"sha256": hashlib.sha256(built.timing_cache).hexdigest(), "reused": built.cache_reused}
        build = {"strongly_typed": mode == BuildMode.STRONGLY_TYPED,
                 "optimization_level": self.params["optimization_level"],
                 "hardware_compatibility": self.params["hardware_compatibility"],
                 "workspace_mb": self.params["workspace_mb"]}
        if self.params.get("max_aux_streams") is not None:
            build["max_aux_streams"] = self.params["max_aux_streams"]
        document = engine_metadata(
            model=model,
            engine={"path": graph.name + ENGINE_SUFFIX, "sha256": engine_ref["sha256"],
                    "size_bytes": len(built.serialized)},
            source={"export": staged.digest, "graph": graph.name, "onnx": graph.file.sha256,
                    "checkpoint": staged.metadata.source},
            precision=precision,
            hardware=hardware,
            build=build,
            io=engine_io(graph, tensors), layers=layers, timing_cache=cache, build_seconds=built.seconds,
            producer=producer(runtime.version()), plugins=plugins,
        )
        metadata_ref = context.artifacts.put_json(document, ArtifactSchema.ENGINE_METADATA)
        LOG.info("engine %s: %s, %d layers %s%s", graph.name, precision, layers["total"], layers["by_precision"],
                 f", plugin layers {layers['plugins']}" if layers.get("plugins") else "")
        return {"graph": graph.name, "engine": engine_ref, "metadata": metadata_ref}
