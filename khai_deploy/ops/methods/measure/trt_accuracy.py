# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""measure.trt_accuracy: run TensorRT engines on a dataset role's images and write
``khai/predictions@1`` (``EngineEvaluateRequest`` → ``EngineEvaluation``, both in
``khai_deploy.contracts``).

The Job is the infer half of an ``engine_eval`` step: it never sees annotations (the host stages
``unlabeled_dataset`` stripped of labels); the step's ``evaluate_predictions`` Job scores the file
with the staged scorer bundle, so ``metrics`` comes back empty here. Feeding, decode and field
names all come from the export: ``preprocess`` is applied per image (PIL + numpy, lazy-loaded),
``postprocess`` via ``khai.op.postprocess`` — ``postprocess_missing`` when an export carries none.
"""
import io
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from khai.core.cv.api import (
    IMAGES_DIR,
    ArtifactSchema,
    CapabilityError,
    ErrorCode,
    ExportMetadata,
    ValidationError,
    load,
)
from khai.op.api import (
    SCHEMA_VERSION,
    MeasureMethod,
    apply_postprocess,
    dataset_rows,
    register,
    tasks,
)

from khai_deploy.contracts import EngineEvaluateRequest, EngineEvaluation
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.cuda.hardware import check_runs_here, hardware_profile
from khai_deploy.ops.methods.measure import params
from khai_deploy.ops.methods.measure.engines import check_origin, load_engine
from khai_deploy.ops.trt.engine import EngineRunner

LOG = logging.getLogger(__name__)
DEVICE = 0  # the first GPU visible to this Job
_RESAMPLE = {"nearest": "NEAREST", "bilinear": "BILINEAR", "bicubic": "BICUBIC", "area": "BOX"}


@register("trt_accuracy")
class TrtAccuracy(MeasureMethod):
    """Run TensorRT engines on a dataset role's images and write the predictions file."""

    params_model = params.TrtAccuracy
    defaults: ClassVar[dict] = {"batch": 32}

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Infer every postprocess-carrying graph on the role's rows and write the predictions
        the step's ``evaluate_predictions`` Job scores.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "measure.trt_accuracy runs inside a Job: it reads the engines and the "
                                  "dataset there")
        try:
            parsed = EngineEvaluateRequest.parse(request, "engine evaluate request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        artifacts = context.artifacts
        export = ExportMetadata.parse(
            artifacts.read_json(parsed.exported.metadata.to_json()), "export.json"
        )
        # engine accuracy feeds dataset images: only a postprocess graph taking an image input
        # can consume a row — a text-only graph (a multi-tower export's second encoder) is out of
        # the engine evaluation, while a graph mixing text with its image input still refuses in
        # ``_image_steps`` (the deploy image tokenizes nothing).
        graphs = {
            graph.name: graph
            for graph in export.graphs
            if graph.postprocess and any(step.kind == "image" for step in graph.preprocess)
        }
        if not graphs:
            raise ValidationError(
                ErrorCode.POSTPROCESS_MISSING.value,
                f"{parsed.model}'s export carries no postprocess on an image-input graph: "
                "re-export it with the model stack's current exporter before engine accuracy",
            )
        engines = {entry.graph: entry for entry in parsed.compiled.engines}
        unbuilt = sorted(set(graphs) - set(engines))
        if unbuilt:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"no engine for graphs {unbuilt}: the compiled graphs are {sorted(engines)}",
            )
        task = tasks.get(parsed.task)
        bundle, rows, _ = dataset_rows(
            artifacts, parsed.unlabeled_dataset.to_json(), str(parsed.dataset_role)
        )
        ordered = list(rows.values())
        image = load("PIL.Image")
        predictions: list[dict[str, Any]] = [{} for _ in ordered]
        with cuda_context(DEVICE) as device:
            here = hardware_profile(device)
            stream = device.cuda.Stream()
            for name, graph in graphs.items():
                loaded = load_engine(engines[name], artifacts)
                check_origin(loaded, parsed.model, parsed.compiled)
                check_runs_here(loaded.metadata.hardware.to_json(),
                                loaded.metadata.build.hardware_compatibility, here, name)
                runner = EngineRunner(loaded.serialized, device, name)
                try:
                    self._infer(graph, runner, ordered, bundle, artifacts, image,
                                stream, predictions)
                finally:
                    runner.close()
        fields = [
            {**task.describe(row), **task.serialize(fields)}
            for row, fields in zip(ordered, predictions, strict=True)
        ]
        reference = artifacts.put_stream(
            io.BytesIO(("\n".join(json.dumps(line) for line in fields) + "\n").encode()),
            ArtifactSchema.PREDICTIONS,
        )
        result = {
            "schema_version": SCHEMA_VERSION,
            "metrics": {},
            "checkpoint": parsed.compiled.checkpoint.to_json(),
            "predictions": reference,
            "hardware": here,
            "provenance": {"graphs": sorted(graphs), "dataset_role": str(parsed.dataset_role)},
        }
        return dict(EngineEvaluation.check(result, "engine evaluation"))

    def _infer(
        self, graph: Any, runner: EngineRunner, rows: Sequence[Mapping[str, Any]],
        bundle: Mapping[str, Any], artifacts: Any, image: Any, stream: Any,
        predictions: list[dict[str, Any]],
    ) -> None:
        """Feed ``rows`` through ``runner`` in batches of the engine's size and merge each row's
        decoded postprocess fields into ``predictions`` (dataset order).
        """
        steps = _image_steps(graph)
        limits, unit = runner.batch_range(), self.params["batch"]
        if limits is None:
            unit = runner.inputs[0].shape[0] if runner.inputs else unit  # a static engine's batch
        else:
            unit = min(unit, limits[1])
        for start in range(0, len(rows), unit):
            chunk = list(rows[start:start + unit])
            size = (
                len(chunk)
                if limits and limits[0] <= len(chunk) <= limits[1]
                else unit
            )
            fed = chunk + [chunk[-1]] * (size - len(chunk))
            runner.prepare(size)
            inputs = {
                name: _batch(step, [bundle["files"][f"{IMAGES_DIR}/{row['file_name']}"] for row in fed],
                             artifacts, image, runner.buffers[name].host.dtype)
                for name, step in steps.items()
            }
            outputs = runner.run(inputs, stream)
            for offset, row in enumerate(chunk):
                source = _source_size(
                    artifacts.path(bundle["files"][f"{IMAGES_DIR}/{row['file_name']}"]), image
                )
                decoded = apply_postprocess(
                    [entry.model_dump(mode="json") for entry in graph.postprocess],
                    {name: values[offset] for name, values in outputs.items()},
                    source,
                )
                predictions[start + offset].update(decoded)


def _image_steps(graph: Any) -> dict[str, Any]:
    """The graph's image preprocess steps by input name; ``not_implemented`` for a text input the
    deploy image cannot tokenize and ``invalid_arguments`` for an input no step feeds.
    """
    steps = {}
    for step in graph.preprocess:
        if step.kind == "image":
            steps[step.input] = step
        else:
            raise CapabilityError(
                ErrorCode.NOT_IMPLEMENTED.value,
                f"graph {graph.name}: a text input needs a tokenizer the deploy image does not carry",
            )
    unaccounted = [tensor.name for tensor in graph.inputs if tensor.name not in steps]
    if unaccounted:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"graph {graph.name}: inputs {unaccounted} have no preprocess step",
        )
    return steps


def _batch(step: Any, files: Sequence[Mapping[str, Any]], artifacts: Any, image: Any,
           dtype: Any) -> np.ndarray:
    """One input's batch: every row's file decoded, resized, laid out and normalized as ``step``
    says, at the engine tensor's dtype.
    """
    samples = [_input_array(step, artifacts.path(file), image) for file in files]
    return np.stack(samples).astype(dtype, copy=False)


def _input_array(step: Any, path: Path, image: Any) -> np.ndarray:
    """The image at ``path`` as the graph input ``step`` declares: color, resize (letterbox for
    ``keep_aspect``), layout and normalize — ``in_graph`` normalization stays in the tensor's
    dtype, else ``(pixel * scale - mean) / std``.
    """
    picture = image.open(path)
    picture = picture.convert("L" if step.color == "GRAY" else "RGB")
    resample = getattr(image.Resampling, _RESAMPLE[str(step.resize)])
    width, height = step.width, step.height
    if step.keep_aspect:
        scale = min(width / picture.width, height / picture.height)
        resized = picture.resize(
            (max(1, round(picture.width * scale)), max(1, round(picture.height * scale))), resample
        )
        canvas = image.new(picture.mode, (width, height))
        canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
        picture = canvas
    else:
        picture = picture.resize((width, height), resample)
    values = np.asarray(picture)
    if values.ndim == 2:
        values = values[..., None]
    if step.color == "BGR":
        values = values[..., ::-1]
    normalize = step.normalize
    if not normalize.in_graph:
        channels = values.shape[-1]
        mean = np.broadcast_to(np.asarray(normalize.mean, dtype=np.float64), (channels,))
        std = np.broadcast_to(np.asarray(normalize.std, dtype=np.float64), (channels,))
        values = (values.astype(np.float64) * normalize.scale - mean) / std
    if step.layout == "NCHW":
        values = values.transpose(2, 0, 1)
    return values


def _source_size(path: Path, image: Any) -> tuple[int, int]:
    """The source image's ``(height, width)`` — what ``resize_to_source`` resizes back to."""
    with image.open(path) as picture:
        return picture.height, picture.width
