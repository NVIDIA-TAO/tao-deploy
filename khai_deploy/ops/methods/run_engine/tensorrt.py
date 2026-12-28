# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a compiled TensorRT engine on samples of input tensors and keep every output as it came out
(``EngineRunRequest`` -> ``EngineOutputs``).

The engine of the request's graph is read from the Job with its ``engine.json`` (``ops.compiled``) and must run here
(``ops.hardware.check_runs_here``); the plugin libraries the compile result names are loaded first
(``ops.trt.plugins``). Each sample gives every engine input, by name, as an ``.npy`` file that is fed as it is: no
cast, no preprocessing. Its element type is the engine's, its shape the engine's, with any batch the engine takes
(within the profile of a dynamic batch axis); all of a sample's inputs have the same batch. Every sample is checked
before the GPU is used.

``params.warmup_runs`` untimed runs on the first sample come first; then each sample runs once and each of its
outputs is written as an ``.npy`` of the engine's element type and shape (``model-output-tensor``). The manifest
(``khai.engine-outputs.v1``, ``model-engine-outputs``) names them by sample and output, in the request's order.
"""
import logging
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np

from khai.core.cv.schema.components import EngineOutputs, EngineRunRequest, TensorSample
from khai.core.cv.schema.deploy import ENGINE_OUTPUTS_SCHEMA, EngineOutputsManifest, EngineTensor
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Method
from khai.core.errors import KhaiError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.registry import register
from khai_deploy.ops.compiled import StagedEngine, needed_plugins, plugin_libraries, staged_engine
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.hardware import check_runs_here, hardware_profile
from khai_deploy.ops.metadata import producer
from khai_deploy.ops.methods.run_engine.base import RunEngineMethod
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.engine import EngineRunner
from khai_deploy.ops.trt.plugins import load_plugin_libraries

LOG = logging.getLogger(__name__)
DEVICE = 0  # the Job's GPU: the first the container sees


@register(Method.TENSORRT)
class TensorRT(RunEngineMethod):
    """Run a TensorRT engine on each sample and keep its outputs as they come out."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``EngineOutputs``: the graph, the manifest of every sample's outputs, the number of samples, the
        checkpoint the engine came from and the GPU it ran on.

        ``invalid_arguments`` outside a Job, for an invalid request, an engine or plugin library not staged or not
        matching its ``engine.json``, an engine built for another GPU or TensorRT, a plugin library the engine needs
        that the compile result does not name or that cannot be loaded, or a sample whose input tensors are not
        staged, not ``.npy`` files, or not the engine's inputs (names, element types, shapes, batch);
        ``checksum_mismatch`` for a staged file whose digest differs; ``not_available`` without a GPU, pycuda or
        TensorRT; ``op_failed`` when TensorRT cannot run the engine.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "run_engine.tensorrt runs inside a Job: it reads the engine and samples there")
        try:
            parsed = EngineRunRequest.parse(request, "engine run request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        compiled = parsed.compiled
        entry = next(entry for entry in compiled.engines if parsed.graph in (None, entry.graph))
        engine = staged_engine(entry, context.artifacts)
        references = [reference.to_json() for reference in compiled.plugins]
        needed_plugins([engine], references)
        libraries = plugin_libraries(references, context.artifacts)
        inputs = [tensor for tensor in engine.metadata.io if tensor.mode == "input"]
        samples = [_SampleFiles(sample, inputs, engine.graph, context.artifacts) for sample in parsed.samples]
        with cuda_context(DEVICE) as device:
            here = hardware_profile(device)
            check_runs_here(engine.metadata.hardware.to_json(), engine.metadata.build.hardware_compatibility, here,
                            engine.graph)
            load_plugin_libraries(libraries)
            outputs = self._run(engine, samples, device, context.artifacts)
        manifest = {
            "schema": ENGINE_OUTPUTS_SCHEMA,
            "model": parsed.model,
            "graph": engine.graph,
            "engine": engine.metadata.engine.sha256,
            "hardware": here,
            "samples": outputs,
            "producer": producer(runtime.version()),
        }
        try:
            EngineOutputsManifest.check(manifest, "engine outputs")
        except ValueError as error:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"the engine outputs do not check out: {error}") from None
        result = {
            "schema_version": SCHEMA_VERSION,
            "graph": engine.graph,
            "outputs": context.artifacts.put_json(manifest, ArtifactSchema.ENGINE_OUTPUTS),
            "samples": len(outputs),
            "checkpoint": compiled.checkpoint.to_json(),
            "hardware": here,
            "provenance": {"method": f"run_engine.{self.name}", "tensorrt": runtime.version(),
                           "engine": engine.metadata.engine.sha256,
                           "plugins": [reference["sha256"] for reference in references],
                           "params": dict(self.params)},
        }
        return dict(EngineOutputs.check(result, "engine run result"))

    def _run(self, engine: StagedEngine, samples: Sequence["_SampleFiles"], device: Any,
             artifacts: Any) -> list[dict[str, Any]]:
        """Warm up on the first sample, then run each sample once; each sample's outputs, written as ``.npy``."""
        outputs = []
        with EngineRunner(engine.serialized, device, engine.graph) as runner:
            stream = device.cuda.Stream()
            first = samples[0].load()
            runner.prepare(samples[0].batch)
            runner.feed(first, stream)
            for _ in range(self.params["warmup_runs"]):
                runner.enqueue(stream)
            stream.synchronize()
            for sample in samples:
                if runner.batch != sample.batch:
                    runner.prepare(sample.batch)
                values = runner.run(sample.load(), stream)
                outputs.append({"id": sample.id,
                                "outputs": [_kept(name, value, artifacts) for name, value in values.items()]})
                LOG.info("sample %s: %s", sample.id,
                         ", ".join(f"{name} {value.dtype}{list(value.shape)}" for name, value in values.items()))
        return outputs


class _SampleFiles:
    """One sample's input tensors in the Job, checked against the engine's inputs without loading them."""

    def __init__(self, sample: TensorSample, inputs: Sequence[EngineTensor], graph: str, artifacts: Any) -> None:
        self.id = sample.id
        names = {tensor.name for tensor in inputs}
        given = set(sample.inputs)
        if given != names:
            missing, extra = sorted(names - given), sorted(given - names)
            problems = ([f"no {', '.join(missing)}"] if missing else []) + \
                ([f"{', '.join(extra)} the engine does not take"] if extra else [])
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"sample {self.id}: the engine of graph {graph} takes {', '.join(sorted(names))}: "
                                  + "; ".join(problems))
        self.paths, batches = {}, set()
        for tensor in inputs:
            path = self.paths[tensor.name] = self._path(sample.inputs[tensor.name].to_json(), tensor.name, artifacts)
            batches.add(self._check(tensor, path))
        if len(batches) > 1:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"sample {self.id}: its inputs have different batches {sorted(batches)}")
        self.batch = batches.pop()

    def load(self) -> dict[str, np.ndarray]:
        """The sample's input tensors, by input name."""
        return {name: np.load(path, allow_pickle=False) for name, path in self.paths.items()}

    def _path(self, reference: Mapping[str, str], name: str, artifacts: Any) -> Any:
        try:
            return artifacts.path(reference)
        except FileNotFoundError:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"sample {self.id}: input {name} is not staged for this Job") from None
        except ValueError as error:
            raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value,
                                  f"sample {self.id}: input {name}: {error}") from None

    def _check(self, tensor: EngineTensor, path: Any) -> int:
        """The batch of ``path``'s tensor (its first axis), after checking it is ``tensor``'s element type and
        shape; ``invalid_arguments`` when not.
        """
        try:
            header = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"sample {self.id}: input {tensor.name} is not an .npy tensor: {error}") from None
        dtype, shape = str(header.dtype), list(header.shape)
        del header
        wanted = [size if isinstance(size, int) else None for size in tensor.shape]
        fits = dtype == tensor.dtype and len(shape) == len(wanted) and all(
            size == expected for size, expected in zip(shape, wanted) if expected is not None)
        if fits and tensor.profile is not None:
            fits = all(low <= size <= high for size, low, high in zip(shape, tensor.profile.min, tensor.profile.max))
        if not fits:
            low, high = (tensor.profile.min, tensor.profile.max) if tensor.profile else (tensor.shape, tensor.shape)
            engine_shape = [size if isinstance(size, int) else f"{least}..{most}"
                            for size, least, most in zip(tensor.shape, low, high)]
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"sample {self.id}: input {tensor.name} is {dtype}{shape}, the engine takes "
                                  f"{tensor.dtype}{engine_shape}")
        return shape[0] if shape else 1


def _kept(name: str, value: np.ndarray, artifacts: Any) -> dict[str, Any]:
    """``value`` written as an ``.npy`` (``model-output-tensor``); its manifest entry."""
    buffer = BytesIO()
    np.save(buffer, value, allow_pickle=False)
    buffer.seek(0)
    return {"name": name, "dtype": str(value.dtype), "shape": list(value.shape),
            "file": artifacts.put_stream(buffer, ArtifactSchema.OUTPUT_TENSOR)}
