# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``measure.trt_accuracy`` on fakes: the dataset's rows and images feed each postprocess-carrying
graph, the export's steps decode the outputs and the Job writes ``khai/predictions@1`` — no GPU
(``EngineRunner`` and ``cuda_context`` are doubles); an export without postprocess is
``postprocess_missing``.
"""
import hashlib
import io
import json
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from khai.core.cv.api import ErrorCode
from khai.core.cv.catalog.reader import task_digest
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.errors import ValidationError
from khai.op import tasks
from khai.op.tasks.installed import _INSTALLED
from khai_deploy.ops.methods.measure import trt_accuracy
from khai_deploy.ops.trt.inspect import EngineTensorInfo
from PIL import Image

TASK = "test.retrieval.v1"
PROFILE = {
    "id": TASK,
    "category": "embedding",
    "title": "Test retrieval",
    "description": "A retrieval fixture task for the engine evaluation.",
    "annotation": {
        "data_format": "test.retrieval",
        "description": "image_id and the gallery image",
        "prediction": '{"embedding": float vector}',
        "row_schema": {
            "type": "object",
            "required": ["file_name"],
            "properties": {
                "sample_id": {"type": "string"},
                "image_id": {"type": "string"},
                "file_name": {"type": "string"},
                "target": {"type": "array"},  # the annotations an unlabeled_dataset never carries
            },
        },
    },
    "metrics": [{"id": "retrieval_map", "description": "mAP", "direction": "maximize",
                 "unit": "fraction", "aggregation": "mean", "bounds": [0, 1]}],
    "protocol": "test-retrieval.v1",
}
HARDWARE = {"gpu": "Fake GPU", "compute_capability": "9.0", "memory_mb": 8192,
            "driver": "560", "cuda": "12.6", "tensorrt": "10.3", "arch": "x86_64",
            "platform": "discrete", "mig": False}
ENGINE = b"fake-engine"
GRAPH = "vision"


class _Store:
    """The JobArtifacts this method reads and writes: sha256-addressed files under a tmp dir."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, schema: str) -> dict:
        sha256 = hashlib.sha256(data).hexdigest()
        (self.root / sha256).write_bytes(data)
        return {"uri": (self.root / sha256).as_uri(), "sha256": sha256, "schema": schema}

    def put_json(self, document, schema: str) -> dict:
        return self.put_bytes(json.dumps(document).encode(), schema)

    def put_stream(self, stream, schema: str) -> dict:
        return self.put_bytes(stream.read(), schema)

    def read_json(self, reference):
        return json.loads(self.path(reference).read_text())

    def path(self, reference) -> Path:
        return self.root / reference["sha256"]

    def verify_tree(self, value) -> None:
        pass


def _ref(sha256: str, schema: str = "json.v1", root: Path = Path("/x")) -> dict:
    return {"uri": (root / sha256).as_uri(), "sha256": sha256, "schema": schema}


class _Runner:
    """The engine: a static-batch runner whose output is the batch's per-sample pixel mean."""

    def __init__(self, serialized, device, name):
        self.name = name
        self.inputs = [EngineTensorInfo("images", "input", "fp32", (2, 3, 4, 4), None)]
        self.outputs = [EngineTensorInfo("embedding", "output", "fp32", (2, 8), None)]
        self.buffers = {}

    def batch_range(self):
        return None

    def prepare(self, batch):
        self.buffers = {
            "images": types.SimpleNamespace(host=np.zeros((batch, 3, 4, 4), np.float32)),
            "embedding": types.SimpleNamespace(host=np.zeros((batch, 8), np.float32)),
        }

    def run(self, inputs, stream):
        means = inputs["images"].mean(axis=(1, 2, 3))
        return {"embedding": np.repeat(means[:, None], 8, axis=1)}

    def close(self):
        pass


def _export(with_postprocess: bool = True) -> dict:
    postprocess = (
        [{"output": "embedding", "carries": TASK, "decode": "in_graph"}]
        if with_postprocess else []
    )
    return {
        "schema": "khai.export.v1",
        "model": "toy-model",
        "format": "onnx",
        "opset_version": 19,
        "source": "0" * 64,
        "producer": {"package": "khai_pytorch", "version": "0"},
        "graphs": [{
            "name": GRAPH,
            "file": {"path": "vision.onnx", "sha256": "1" * 64, "size_bytes": 1},
            "inputs": [{"name": "images", "dtype": "float32", "shape": [2, 3, 4, 4]}],
            "outputs": [{"name": "embedding", "dtype": "float32", "shape": [2, 8]}],
            "preprocess": [{
                "kind": "image", "input": "images", "height": 4, "width": 4,
                "resize": "bilinear", "color": "RGB", "layout": "NCHW",
                "normalize": {"in_graph": False, "scale": 1.0, "mean": [0.0], "std": [1.0]},
            }],
            "postprocess": postprocess,
        }],
        "validation": {"onnx_checker": True},
    }


def _dataset(store: _Store) -> dict:
    png = io.BytesIO()
    Image.new("RGB", (4, 4), (32, 64, 96)).save(png, "PNG")
    image = store.put_bytes(png.getvalue(), "dataset-file")
    manifest = store.put_bytes(
        (json.dumps({"sample_id": "s0", "file_name": "a.png"}) + "\n").encode(), "dataset-file"
    )
    return store.put_json(
        {"schema": "khai.dataset.v1", "role": "proxy", "format": "test.retrieval",
         "manifest": "annotations.jsonl",
         "files": {"annotations.jsonl": manifest, "images/a.png": image}},
        "khai.dataset.v1",
    )


def _request(dataset: dict, export: dict) -> dict:
    return {
        "schema_version": 1,
        "model": "toy-model",
        "task": TASK,
        "compiled": {
            "schema_version": 1,
            "engines": [{"graph": GRAPH, "engine": _ref("a" * 64, "model-trt-engine"),
                         "metadata": _ref("b" * 64, "model-engine-metadata")}],
            "checkpoint": _ref("c" * 64, "model-checkpoint"),
            "precision": "fp32",
            "hardware": HARDWARE,
            "provenance": {},
        },
        "exported": {"schema_version": 1, "metadata": export,
                     "files": [_ref("d" * 64)], "provenance": {}},
        "unlabeled_dataset": dataset,
        "dataset_role": "proxy",
        "method": {"name": "trt_accuracy"},
    }


@pytest.fixture
def _installed():
    tasks.install(PROFILE, task_digest(TaskProfile.parse(PROFILE)))
    try:
        yield
    finally:
        _INSTALLED.pop(TASK, None)


@pytest.fixture
def _gpu():
    """CUDA and the runner faked: the Job's infer path runs on CPU."""
    device = types.SimpleNamespace(
        cuda=types.SimpleNamespace(Stream=lambda: types.SimpleNamespace(handle=0, synchronize=lambda: None)),
    )
    fake_context = mock.MagicMock()
    fake_context.__enter__ = lambda self: device
    fake_context.__exit__ = lambda *args: None
    loaded = types.SimpleNamespace(
        graph=GRAPH, serialized=ENGINE,
        metadata=types.SimpleNamespace(
            hardware=types.SimpleNamespace(to_json=lambda: HARDWARE),
            build=types.SimpleNamespace(hardware_compatibility=None),
        ),
    )
    with mock.patch.object(trt_accuracy, "cuda_context", return_value=fake_context), \
            mock.patch.object(trt_accuracy, "hardware_profile", return_value=HARDWARE), \
            mock.patch.object(trt_accuracy, "check_runs_here", return_value=None), \
            mock.patch.object(trt_accuracy, "load_engine", return_value=loaded), \
            mock.patch.object(trt_accuracy, "check_origin", return_value=None), \
            mock.patch.object(trt_accuracy, "EngineRunner", _Runner):
        yield


@pytest.mark.usefixtures("_installed", "_gpu")
def test_trt_accuracy_writes_the_predictions_the_postprocess_decodes(tmp_path):
    store = _Store(tmp_path / "objects")
    dataset = _dataset(store)
    export_ref = store.put_json(_export(), "model-export-metadata")
    result = trt_accuracy.TrtAccuracy(dict(trt_accuracy.TrtAccuracy.defaults)).run(
        _request(dataset, export_ref), types.SimpleNamespace(artifacts=store)
    )
    reference = result["predictions"]
    lines = [json.loads(line) for line in store.path(reference).read_text().splitlines()]
    # one row, padded to the static batch of 2 and cut back; embedding = the image's channel means
    assert lines == [{
        "sample_id": "s0", "file_name": "a.png",
        "embedding": [float(np.mean([32, 64, 96]))] * 8,
    }]
    assert result["metrics"] == {}
    assert result["hardware"]["gpu"] == "Fake GPU"


@pytest.mark.usefixtures("_installed", "_gpu")
def test_a_text_only_postprocess_graph_is_out_of_the_engine_evaluation(tmp_path):
    """A multi-tower export's text graph carries postprocess but takes no image input — dataset
    rows are images — so the engine evaluation infers the image graphs only."""
    store = _Store(tmp_path / "objects")
    dataset = _dataset(store)
    export = _export()
    export["graphs"].append({
        "name": "text",
        "file": {"path": "text.onnx", "sha256": "2" * 64, "size_bytes": 1},
        "inputs": [{"name": "input_ids", "dtype": "int64", "shape": [2, 8]},
                   {"name": "attention_mask", "dtype": "int64", "shape": [2, 8]}],
        "outputs": [{"name": "text_embedding", "dtype": "float32", "shape": [2, 8]}],
        "preprocess": [{"kind": "text", "input_ids": "input_ids",
                        "attention_mask": "attention_mask", "tokenizer": "model_processor",
                        "max_length": 8, "padding": "max_length", "truncation": True}],
        "postprocess": [{"output": {"embedding": "text_embedding"}, "carries": TASK,
                         "decode": "in_graph"}],
    })
    export["sidecars"] = [
        {"path": "model_processor/tokenizer.model", "sha256": "3" * 64, "size_bytes": 1},
    ]
    request = _request(dataset, store.put_json(export, "model-export-metadata"))
    request["compiled"]["engines"].append(
        {"graph": "text", "engine": _ref("e" * 64, "model-trt-engine"),
         "metadata": _ref("f" * 64, "model-engine-metadata")}
    )
    result = trt_accuracy.TrtAccuracy(dict(trt_accuracy.TrtAccuracy.defaults)).run(
        request, types.SimpleNamespace(artifacts=store)
    )
    lines = [
        json.loads(line)
        for line in store.path(result["predictions"]).read_text().splitlines()
    ]
    assert lines == [{
        "sample_id": "s0", "file_name": "a.png",
        "embedding": [float(np.mean([32, 64, 96]))] * 8,
    }]
    assert result["provenance"]["graphs"] == [GRAPH]


@pytest.mark.usefixtures("_installed", "_gpu")
def test_an_export_without_postprocess_is_refused(tmp_path):
    store = _Store(tmp_path / "objects")
    dataset = _dataset(store)
    export_ref = store.put_json(_export(with_postprocess=False), "model-export-metadata")
    with pytest.raises(ValidationError) as raised:
        trt_accuracy.TrtAccuracy(dict(trt_accuracy.TrtAccuracy.defaults)).run(
            _request(dataset, export_ref), types.SimpleNamespace(artifacts=store)
        )
    assert raised.value.code == ErrorCode.POSTPROCESS_MISSING.value
