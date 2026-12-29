# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``compile.tensorrt``: CompileRequest -> Compiled.

Without a GPU: the request is refused typed before any build (outside a Job, an invalid request, another runtime, a
deployment precision unlike the engine's, a deployment batch the engine cannot take), and the build mode is the
params', or strongly typed for an FP32 deployment and a TensorRT without the FP16 mode. On the GPU (``make
image-test``): a compile Job run the way ``khai-op run`` runs it, under ``KHAI_STACK=deploy``, builds an engine and
an ``engine.json`` per graph of a tiny export, carries the timing cache from one graph to the next and keeps it; a
later build reuses it; an export at another precision builds at the export's when ``strict_precision`` is off; a
graph with a plugin node builds with its plugin library (engine.json and the result name it, the plugin layer is
counted and runs) and the auxiliary streams asked for; a plugin library whose plugin another library of the set or
of an earlier build registers is refused. A plugin library not staged is refused before the GPU.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from khai.core.cv.container import RESULT_FILE, Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import Compiled
from khai.core.cv.schema.deploy import parse_engine_metadata
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import registry
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai_deploy.ops.methods.compile import tensorrt

SOURCE = "5" * 64  # conftest's: the checkpoint the test exports come from
PARAMS = {**method_params(Module.COMPILE, "tensorrt"), "workspace_mb": 256, "batch": {"min": 1, "opt": 4, "max": 8}}
DEPLOYMENT = {"device": "a100", "runtime": "trt"}
INT8 = {"precision": "int8", "method": "ptq", "tool": "modelopt", "tool_version": "0.41", "explicit": True,
        "calibration": {"dataset": "6" * 64, "role": "calibration", "samples": 8, "algorithm": "max"},
        "checkpoint": SOURCE}


def _fake(jobs, quantization=None, batch_size=-1, batch="batch"):
    """An export whose graph bytes are not ONNX: enough for every check made before a build."""
    shape = [batch, 16]
    tensor = jobs.tensor
    graph = ("main", "main.onnx", (), [tensor("x", "float32", shape)], [tensor("y", "float32", [batch, 8])])
    return jobs.Export({"main.onnx": b"not built"}, [graph], quantization or jobs.FP16, batch_size)


def _request(exported, **fields):
    return {"schema_version": 1, "model": "tiny", "exported": exported, "deployment": DEPLOYMENT, **fields}


def _method(**params):
    return registry.get(Module.COMPILE, "tensorrt")({**PARAMS, **params})


@pytest.fixture
def job(tmp_path, jobs):
    """``(stage, context, jobs)``: stage an Export into the Job's inputs; the Job's context; Job support."""
    context = JobContext(JobArtifacts(tmp_path / "inputs", tmp_path / "outputs"), tmp_path / "workspace")
    context.workspace.mkdir()
    return (lambda export: export.stage(tmp_path / "inputs")), context, jobs


def test_compile_tensorrt_runs_only_inside_a_job():
    with pytest.raises(KhaiError, match="inside a Job") as raised:
        _method().run(_request({}), None)
    assert raised.value.code == "invalid_arguments"


def test_an_invalid_request_and_another_runtime_are_refused(job):
    stage, context, jobs = job
    exported = stage(_fake(jobs))
    with pytest.raises(KhaiError, match="compile request") as raised:
        _method().run({**_request(exported), "graphs": ["main", "main"]}, context)
    assert raised.value.code == "invalid_arguments"
    with pytest.raises(KhaiError, match="not the ort runtime") as raised:
        _method().run(_request(exported, deployment={**DEPLOYMENT, "runtime": "ort"}), context)
    assert raised.value.code == "not_implemented"


def test_a_deployment_precision_unlike_the_exports_fails_with_strict_precision(job):
    stage, context, jobs = job
    exported = stage(_fake(jobs, quantization=INT8))
    with pytest.raises(KhaiError, match="asks for fp16 but the engine of this export is int8") as raised:
        _method().run(_request(exported, deployment={**DEPLOYMENT, "precision": "fp16"}), context)
    assert raised.value.code == "invalid_arguments"


@pytest.mark.parametrize("params, wanted, fp16_builds, mode", [
    ({}, None, True, "fp16"),
    ({}, "fp16", True, "fp16"),
    ({}, "fp32", True, "strongly_typed"),
    ({}, None, False, "strongly_typed"),
    ({"build_mode": "strongly_typed"}, None, True, "strongly_typed"),
])
def test_the_build_is_fp16_unless_the_params_the_deployment_or_tensorrt_want_strong_types(monkeypatch, params, wanted,
                                                                                         fp16_builds, mode):
    monkeypatch.setattr(tensorrt, "builds_fp16", lambda: fp16_builds)
    monkeypatch.setattr(tensorrt.runtime, "version", lambda: "11.5")
    metadata = SimpleNamespace(quantization=None)
    method = _method(**params)
    assert method._mode(metadata, wanted) == mode
    precision = "fp16" if mode == "fp16" else "fp32"
    assert method._precision(metadata, wanted, method._mode(metadata, wanted)) == precision


def test_an_fp16_build_warns_about_layers_the_export_keeps_in_fp32(monkeypatch, caplog):
    monkeypatch.setattr(tensorrt, "builds_fp16", lambda: True)
    kept = SimpleNamespace(quantization=SimpleNamespace(precision="fp16", layers=[SimpleNamespace(precision="fp32")]))
    assert _method()._mode(kept, None) == "fp16"
    assert "build_mode=strongly_typed" in caplog.text


@pytest.mark.parametrize("export, batch, message", [
    ({}, 16, "outside the engine's batch range 1..8"),
    ({"batch_size": 4, "batch": 4}, 2, "exported for batch 4, not the deployment batch 2"),
])
def test_a_deployment_batch_the_engine_cannot_take_is_refused(job, export, batch, message):
    stage, context, jobs = job
    exported = stage(_fake(jobs, **export))
    with pytest.raises(KhaiError, match=message) as raised:
        _method().run(_request(exported, deployment={**DEPLOYMENT, "batch": batch}), context)
    assert raised.value.code == "invalid_arguments"


def test_a_plugin_library_not_staged_is_refused_before_the_gpu(job):
    stage, context, jobs = job
    exported = stage(_fake(jobs))
    library = {"uri": "file://" + "7" * 64, "sha256": "7" * 64, "schema": "trt-plugin-library"}
    with pytest.raises(KhaiError, match="plugin library 777777777777 is not staged") as raised:
        _method().run(_request(exported, plugins=[library]), context)
    assert raised.value.code == "invalid_arguments"


def test_an_unknown_graph_is_refused_before_any_build(job):
    stage, context, jobs = job
    with pytest.raises(KhaiError, match="no graph vision") as raised:
        _method().run(_request(stage(_fake(jobs)), graphs=["vision"]), context)
    assert raised.value.code == "invalid_arguments"


# --- On the GPU --------------------------------------------------------------------------------------------------


def compile_job(jobs, root, export, **request):
    """Run a compile Job of ``export`` (``student.compile``); its paths and exit code."""
    methods = {"compile": {"name": "tensorrt", "params": PARAMS}}
    return jobs.run_job(root, "compile_1", "compile", "student.compile", methods,
                        lambda inputs: _request(export.stage(inputs), **request))


def _object(paths, reference):
    return paths.outputs / "objects" / reference["sha256"]


@pytest.mark.gpu
def test_a_compile_job_builds_an_engine_and_engine_json_per_graph(graphs, jobs, engine_run, expected, tmp_path):
    export = jobs.tiny_export(graphs)
    paths, code = compile_job(jobs, tmp_path / "khai", export)
    result = json.loads((paths.outputs / RESULT_FILE).read_text())
    assert code == Exit.SUCCEEDED, result
    compiled = Compiled.parse(json.loads((paths.outputs / result["report"]).read_text()))
    assert [entry.graph for entry in compiled.engines] == ["image", "matmul"]
    assert (compiled.precision, compiled.checkpoint.sha256) == ("fp16", SOURCE)
    assert compiled.hardware.tensorrt and compiled.timing_cache is not None
    reused = []
    for entry, graph in zip(compiled.engines, export.document["graphs"]):
        document = parse_engine_metadata(json.loads(_object(paths, entry.metadata.to_json()).read_text()))
        assert document.engine.sha256 == entry.engine.sha256 and document.engine.path == f"{entry.graph}.engine"
        assert (document.source.graph, document.source.onnx) == (graph["name"], graph["file"]["sha256"])
        assert document.source.checkpoint == SOURCE and document.precision == "fp16"
        assert document.build.strongly_typed is not tensorrt.builds_fp16()
        assert document.io[0].profile.to_json() == {"min": [1, *graph["inputs"][0]["shape"][1:]],
                                                    "opt": [4, *graph["inputs"][0]["shape"][1:]],
                                                    "max": [8, *graph["inputs"][0]["shape"][1:]]}
        reused.append(document.timing_cache.reused)
    assert reused == [False, True]  # the second graph's build reuses the first's timing cache
    image = np.random.default_rng(4).integers(0, 256, (2, 3, 4, 4), dtype=np.uint8)
    serialized = _object(paths, compiled.engines[0].engine.to_json()).read_bytes()
    embedding = engine_run(serialized, {"image": image})["embedding"].astype(np.float32)
    reference = (image.reshape(2, -1).astype(np.float32) / 255) @ expected["image_weights"].astype(np.float32)
    np.testing.assert_allclose(embedding, reference, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
def test_a_later_build_reuses_the_kept_timing_cache_and_strict_precision_off_builds_the_exports(graphs, jobs,
                                                                                                 tmp_path):
    builds = iter(range(3))

    def build(method, **fields):
        """One compile in a Job of its own (fresh inputs, outputs and workspace); its result and artifacts."""
        folder = tmp_path / f"job_{next(builds)}"
        context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
        context.workspace.mkdir(parents=True)
        cache = fields.pop("cache", None)
        if cache is not None:
            (folder / "inputs").mkdir(parents=True)
            (folder / "inputs" / cache["sha256"]).write_bytes(cache["bytes"])
            fields["timing_cache"] = {key: cache[key] for key in ("uri", "sha256", "schema")}
        exported = jobs.tiny_export(graphs).stage(folder / "inputs")
        return method.run(_request(exported, graphs=["matmul"], **fields), context), context.artifacts

    first, artifacts = build(_method())
    cache = {**first["timing_cache"], "bytes": artifacts.path(first["timing_cache"]).read_bytes()}
    again, artifacts = build(_method(strict_precision=False), cache=cache,
                             deployment={**DEPLOYMENT, "precision": "int8"})
    assert artifacts.read_json(again["engines"][0]["metadata"])["timing_cache"]["reused"]
    assert again["precision"] == "fp16"
    unkept, artifacts = build(_method(timing_cache=False))
    assert unkept["timing_cache"] is None
    assert artifacts.read_json(unkept["engines"][0]["metadata"])["timing_cache"] is None


@pytest.mark.gpu
def test_a_graph_with_a_plugin_node_builds_with_its_library_and_the_aux_streams_asked(graphs, jobs, engine_run,
                                                                                      plugin_library, tmp_path):
    export, content = jobs.plugin_export(graphs), plugin_library.read_bytes()
    libraries = {"library": content, "copy": content + b"\0another build"}  # same plugin, another digest
    runs = iter(range(4))

    def build(method, *names):
        """One compile in a Job of its own, with the plugin libraries ``names``; its result, artifacts and refs."""
        folder = tmp_path / f"job_{next(runs)}"
        context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
        context.workspace.mkdir(parents=True)
        references = [jobs.put(folder / "inputs", libraries[name], "trt-plugin-library") for name in names]
        exported = export.stage(folder / "inputs")
        return method.run(_request(exported, plugins=references), context), context.artifacts, references

    with pytest.raises(KhaiError, match=r"KhaiScale v1 \(already registered by plugin library") as raised:
        build(_method(), "library", "copy")  # refused before either is loaded
    assert raised.value.code == "invalid_arguments"

    result, artifacts, (library,) = build(_method(max_aux_streams=0), "library")
    compiled = Compiled.parse(result)
    assert [reference.to_json() for reference in compiled.plugins] == [library]
    document = parse_engine_metadata(artifacts.read_json(result["engines"][0]["metadata"]))
    assert [(entry.sha256, [plugin.name for plugin in entry.plugins]) for entry in document.plugins] == \
        [(library["sha256"], ["KhaiScale"])]
    assert document.layers.plugins == {"KhaiScale": 1} and document.build.max_aux_streams == 0
    x = np.random.default_rng(5).standard_normal((3, 16)).astype(np.float16)
    serialized = artifacts.path(result["engines"][0]["engine"]).read_bytes()
    np.testing.assert_allclose(engine_run(serialized, {"x": x})["y"], 2 * x, rtol=1e-3)

    unlimited, artifacts, _ = build(_method(), "library")  # loaded already: reused
    assert artifacts.read_json(unlimited["engines"][0]["metadata"])["build"].get("max_aux_streams") is None
    with pytest.raises(KhaiError, match=r"already registered by plugin library [0-9a-f]{12}, loaded earlier"):
        build(_method(), "copy")
