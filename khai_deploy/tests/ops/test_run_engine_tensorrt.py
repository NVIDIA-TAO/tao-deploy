# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run_engine.tensorrt``: EngineRunRequest -> EngineOutputs.

Without a GPU: the request is refused typed before the GPU is used (outside a Job, an invalid request, an engine not
staged, a plugin library the engine needs that the compile result does not name, a sample whose input tensors are
not staged, not ``.npy`` files, not the engine's inputs, element types or shapes, a batch outside the profile, or
inputs of different batches). On the GPU (``make image-test``): a ``student.run-engine`` Job, run the way ``khai-op
run`` runs it under ``KHAI_STACK=deploy``, runs a compiled engine on samples of several batches and keeps outputs
that compute what NumPy does; an engine with a plugin layer runs with its plugin library loaded first.
"""
import hashlib
import io
import json
import shutil

import numpy as np
import pytest
from khai.core.cv.container import RESULT_FILE, Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import EngineOutputs
from khai.core.cv.schema.deploy import parse_engine_outputs
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import registry
from khai.op.jobs.jobs import JobArtifacts, JobContext

SOURCE = "5" * 64  # conftest's: the checkpoint the test exports come from
A100 = {"gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81920, "driver": "615.71.09",
        "cuda": "13.2", "tensorrt": "10.16.0.72", "arch": "x86_64", "platform": "discrete"}
COMPILE = {**method_params(Module.COMPILE, "tensorrt"), "workspace_mb": 256, "batch": {"min": 1, "opt": 4, "max": 8}}
PARAMS = {**method_params(Module.RUN_ENGINE, "tensorrt"), "warmup_runs": 1}
DEPLOYMENT = {"device": "local", "runtime": "trt"}
ENGINE_BYTES = b"not an engine"
PLUGIN_LIBRARY = {"uri": "file://" + "2" * 64, "sha256": "2" * 64, "schema": "trt-plugin-library"}


def _ref(sha, schema):
    return {"uri": f"file://{sha}", "sha256": sha, "schema": schema}


def _put(folder, content, schema):
    sha = hashlib.sha256(content).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / sha).write_bytes(content)
    return _ref(sha, schema)


def _npy(value):
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


def _engine_json(plugins=()):
    """A stereo engine's ``engine.json``: ``left`` and ``right`` float32 [batch, 3, 4, 4] (batch 1..8) ->
    ``disparity`` float32 [batch, 1, 4, 4]."""
    profile = {"min": [1, 3, 4, 4], "opt": [4, 3, 4, 4], "max": [8, 3, 4, 4]}
    image = {"dtype": "float32", "shape": ["batch", 3, 4, 4], "mode": "input", "profile": profile}
    return {
        "schema": "khai.engine.v1", "model": "stereo",
        "engine": {"path": "stereo.engine", "sha256": hashlib.sha256(ENGINE_BYTES).hexdigest(),
                   "size_bytes": len(ENGINE_BYTES)},
        "source": {"export": "6" * 64, "graph": "stereo", "onnx": "7" * 64, "checkpoint": SOURCE},
        "precision": "fp32", "hardware": A100,
        "build": {"strongly_typed": True, "optimization_level": 3, "hardware_compatibility": "none",
                  "workspace_mb": 256},
        "io": [{"name": "left", **image}, {"name": "right", **image},
               {"name": "disparity", "dtype": "float32", "shape": ["batch", 1, 4, 4], "mode": "output"}],
        "layers": {"total": 3, "by_precision": {"fp32": 3}}, "plugins": list(plugins), "build_seconds": 1.0,
        "producer": {"package": "khai-deploy", "version": "0"},
    }


@pytest.fixture
def stereo(tmp_path):
    """``(context, sample(id, **arrays or refs), request(samples, **fields))`` with a fake stereo engine staged."""
    inputs = tmp_path / "inputs"
    context = JobContext(JobArtifacts(inputs, tmp_path / "outputs"), tmp_path / "workspace")
    context.workspace.mkdir()
    engine = _put(inputs, ENGINE_BYTES, "model-trt-engine")
    metadata = _put(inputs, json.dumps(_engine_json()).encode(), "model-engine-metadata")
    compiled = {"schema_version": 1, "engines": [{"graph": "stereo", "engine": engine, "metadata": metadata}],
                "checkpoint": _ref(SOURCE, "model-checkpoint"), "precision": "fp32", "hardware": A100,
                "provenance": {}}

    def sample(sample_id, **values):
        image = np.zeros((2, 3, 4, 4), np.float32)
        tensors = {"left": image, "right": image, **values}
        return {"id": sample_id, "inputs": {name: value if isinstance(value, dict) else
                                            _put(inputs, _npy(value), "model-input-tensor")
                                            for name, value in tensors.items() if value is not None}}

    def request(samples, **fields):
        return {"schema_version": 1, "model": "stereo", "compiled": compiled, "samples": samples, **fields}

    return context, sample, request


def _method(**params):
    return registry.get(Module.RUN_ENGINE, "tensorrt")({**PARAMS, **params})


def _refused(code, match, request, context):
    with pytest.raises(KhaiError, match=match) as raised:
        _method().run(request, context)
    assert raised.value.code == code


def test_run_engine_runs_only_inside_a_job(stereo):
    _, sample, request = stereo
    _refused("invalid_arguments", "inside a Job", request([sample("a")]), None)


def test_an_invalid_request_and_an_engine_not_staged_are_refused(stereo, tmp_path):
    context, sample, request = stereo
    _refused("invalid_arguments", "engine run request", request([]), context)
    _refused("invalid_arguments", "no engine for graph mono", request([sample("a")], graph="mono"), context)
    other = JobContext(JobArtifacts(tmp_path / "other", tmp_path / "other_out"), tmp_path / "other_ws")
    _refused("invalid_arguments", "graph stereo or its engine.json is not staged", request([sample("a")]), other)


def test_a_plugin_library_the_engine_needs_must_be_named_by_the_compile_result(stereo, tmp_path):
    context, sample, request = stereo
    library = {"sha256": "2" * 64, "plugins": [{"name": "FFSNormalizedGWC", "version": "1"}]}
    metadata = _put(tmp_path / "inputs", json.dumps(_engine_json([library])).encode(), "model-engine-metadata")
    asked = request([sample("a")])
    asked["compiled"] = {**asked["compiled"], "engines": [{**asked["compiled"]["engines"][0], "metadata": metadata}]}
    _refused("invalid_arguments", r"needs plugin library 222222222222, which the compile result does not name",
             asked, context)
    _refused("invalid_arguments", "plugin library 222222222222 is not staged",
             {**asked, "compiled": {**asked["compiled"], "plugins": [PLUGIN_LIBRARY]}}, context)


@pytest.mark.parametrize("values, match", [
    ({"right": None}, "takes left, right: no right"),
    ({"depth": np.zeros((2, 3, 4, 4), np.float32)}, "depth the engine does not take"),
    ({"left": np.zeros((2, 3, 4, 4), np.float16)}, r"input left is float16\[2, 3, 4, 4\], the engine takes "
                                                    r"float32\['1..8', 3, 4, 4\]"),
    ({"left": np.zeros((2, 3, 4, 5), np.float32)}, r"input left is float32\[2, 3, 4, 5\]"),
    ({"left": np.zeros((16, 3, 4, 4), np.float32), "right": np.zeros((16, 3, 4, 4), np.float32)},
     r"input left is float32\[16, 3, 4, 4\]"),
    ({"left": np.zeros((3, 3, 4, 4), np.float32)}, r"its inputs have different batches \[2, 3\]"),
])
def test_a_sample_that_is_not_the_engines_inputs_is_refused_before_the_gpu(stereo, values, match):
    context, sample, request = stereo
    _refused("invalid_arguments", f"sample b: .*{match}", request([sample("a"), sample("b", **values)]), context)


def test_an_input_not_staged_or_not_an_npy_file_is_refused(stereo, tmp_path):
    context, sample, request = stereo
    missing = _ref("8" * 64, "model-input-tensor")
    _refused("invalid_arguments", "sample a: input left is not staged", request([sample("a", left=missing)]), context)
    text = _put(tmp_path / "inputs", b"left image bytes", "model-input-tensor")
    _refused("invalid_arguments", "sample a: input left is not an .npy tensor", request([sample("a", left=text)]),
             context)


# --- On the GPU --------------------------------------------------------------------------------------------------


def _compiled(export, folder, jobs, plugins=()):
    """``export`` compiled by ``compile.tensorrt`` in a Job of its own: ``(Compiled, the folder of its objects)``."""
    context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
    context.workspace.mkdir(parents=True)
    references = [jobs.put(folder / "inputs", content, "trt-plugin-library") for content in plugins]
    exported = export.stage(folder / "inputs")
    request = {"schema_version": 1, "model": "tiny", "exported": exported, "deployment": DEPLOYMENT,
               "plugins": references}
    return registry.get(Module.COMPILE, "tensorrt")(COMPILE).run(request, context), context.artifacts.root


def _stage_compiled(result, objects, inputs):
    """Copy every object of ``result`` (engines, engine.json, plugin libraries) into a Job's ``inputs``."""
    inputs.mkdir(parents=True, exist_ok=True)
    for reference in [*(ref for entry in result["engines"] for ref in (entry["engine"], entry["metadata"])),
                      *result["plugins"]]:
        source = objects / reference["sha256"]
        if source.exists():
            shutil.copy(source, inputs / reference["sha256"])


@pytest.mark.gpu
def test_a_run_engine_job_keeps_each_samples_outputs_as_they_come_out(graphs, jobs, expected, tmp_path):
    result, objects = _compiled(jobs.tiny_export(graphs), tmp_path / "compile", jobs)
    rng = np.random.default_rng(7)
    images = {"two": rng.integers(0, 256, (2, 3, 4, 4), dtype=np.uint8),
              "three": rng.integers(0, 256, (3, 3, 4, 4), dtype=np.uint8),
              "again": rng.integers(0, 256, (2, 3, 4, 4), dtype=np.uint8)}
    methods = {"run_engine": {"name": "tensorrt", "params": PARAMS}}

    def request(inputs):
        _stage_compiled(result, objects, inputs)
        samples = [{"id": name, "inputs": {"image": jobs.put(inputs, _npy(image), "model-input-tensor")}}
                   for name, image in images.items()]
        return {"schema_version": 1, "model": "tiny", "compiled": result, "graph": "image", "samples": samples}

    paths, code = jobs.run_job(tmp_path / "khai", "run_1", "run_engine", "student.run-engine", methods, request)
    answer = json.loads((paths.outputs / RESULT_FILE).read_text())
    assert code == Exit.SUCCEEDED, answer
    outputs = EngineOutputs.parse(json.loads((paths.outputs / answer["report"]).read_text()))
    assert (outputs.graph, outputs.samples, outputs.checkpoint.sha256) == ("image", 3, SOURCE)
    objects_out = paths.outputs / "objects"
    manifest = parse_engine_outputs(json.loads((objects_out / outputs.outputs.sha256).read_text()))
    assert manifest.engine == result["engines"][0]["engine"]["sha256"] and manifest.graph == "image"
    assert [sample.id for sample in manifest.samples] == ["two", "three", "again"]
    for sample in manifest.samples:
        (tensor,) = sample.outputs
        kept = np.load(objects_out / tensor.file.sha256, allow_pickle=False)
        image = images[sample.id]
        assert (tensor.name, tensor.dtype, tensor.shape) == ("embedding", "float16", [len(image), 8])
        assert kept.dtype == np.float16 and kept.shape == (len(image), 8)
        reference = (image.reshape(len(image), -1).astype(np.float32) / 255) @ expected["image_weights"].astype(
            np.float32)
        np.testing.assert_allclose(kept.astype(np.float32), reference, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
def test_an_engine_with_a_plugin_layer_runs_with_its_plugin_library(graphs, jobs, plugin_library, tmp_path):
    result, objects = _compiled(jobs.plugin_export(graphs), tmp_path / "compile", jobs,
                                plugins=[plugin_library.read_bytes()])
    folder = tmp_path / "run"
    context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
    context.workspace.mkdir(parents=True)
    _stage_compiled(result, objects, folder / "inputs")
    shutil.copy(plugin_library, folder / "inputs" / result["plugins"][0]["sha256"])
    x = np.random.default_rng(8).standard_normal((4, 16)).astype(np.float16)
    samples = [{"id": "x", "inputs": {"x": jobs.put(folder / "inputs", _npy(x), "model-input-tensor")}}]
    answer = _method(warmup_runs=0).run(
        {"schema_version": 1, "model": "tiny", "compiled": result, "samples": samples}, context)
    assert answer["provenance"]["plugins"] == [result["plugins"][0]["sha256"]]
    manifest = parse_engine_outputs(context.artifacts.read_json(answer["outputs"]))
    kept = np.load(context.artifacts.path(manifest.samples[0].outputs[0].file.to_json()), allow_pickle=False)
    np.testing.assert_allclose(kept, 2 * x, rtol=1e-3)
