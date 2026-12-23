# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``compile.tensorrt`` as a Job: from a staged export (``export.json`` and its files) and a deployment to the
``Compiled`` result: one engine and its ``engine.json`` per graph, the hardware profile, the timing cache.
The tool, pycuda and TensorRT are stand-ins (``conftest``): what runs here is the method's own file
handling, command and contracts. A real build needs the deploy image and a GPU."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.resolved import NO_VALUES
from khai_deploy.contracts import Compiled
from khai_deploy.engine import parse_engine_metadata
from khai_deploy.ops.methods.compile.tensorrt import TensorRT

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "trtexec" / "golden.json").read_text())
FILES = {"model.onnx": b"onnx graph", "model.onnx.data": b"onnx weights", "checkpoint": b"checkpoint"}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _reference(data, schema):
    return {"uri": f"cache://{schema}", "sha256": _sha(data), "schema": schema}


def _export():
    """The golden fixture's recorded ``export.json`` with the digests of the staged files."""
    document = json.loads(json.dumps(GOLDEN["cases"][0]["export"]))
    graph = document["graphs"][0]
    graph["file"] = {"path": "model.onnx", "sha256": _sha(FILES["model.onnx"]), "size_bytes": len(FILES["model.onnx"])}
    data = FILES["model.onnx.data"]
    graph["external_data"] = [{"path": "model.onnx.data", "sha256": _sha(data), "size_bytes": len(data)}]
    document["source"] = _sha(FILES["checkpoint"])
    return document


@pytest.fixture
def job(tmp_path):
    """A compile Job's context and request: the export staged in its inputs by digest, as the host stages it."""
    inputs, outputs, workspace = tmp_path / "inputs", tmp_path / "outputs", tmp_path / "workspace"
    for folder in (inputs, outputs, workspace):
        folder.mkdir()
    metadata = json.dumps(_export()).encode()
    for data in (metadata, *FILES.values()):
        (inputs / _sha(data)).write_bytes(data)
    exported = {"schema_version": 1, "metadata": _reference(metadata, "model-export-metadata"),
                "files": [_reference(FILES["model.onnx"], "model-onnx"), _reference(FILES["model.onnx.data"], "model-onnx-data")],
                "provenance": {"checkpoint": _reference(FILES["checkpoint"], "model-checkpoint")}}
    request = {"schema_version": 1, "model": "siglip2-pas", "exported": exported,
               "deployment": {"device": "a100", "runtime": "trt", "precision": "fp32", "batch": 8}}
    context = JobContext(JobArtifacts(inputs, outputs), workspace, NO_VALUES)
    return SimpleNamespace(request=request, context=context, inputs=inputs, workspace=workspace)


def _compile(job, **params):
    return TensorRT({**TensorRT.defaults, **params}).run(job.request, job.context)


def test_a_compile_job_returns_the_engine_and_its_metadata(job, fake_trtexec, fake_gpu):
    result = _compile(job)
    Compiled.check(result, "compile result")
    artifacts, (entry,) = job.context.artifacts, result["engines"]
    assert entry["graph"] == "model"
    assert (entry["engine"]["schema"], entry["metadata"]["schema"]) == ("model-trt-engine", "model-engine-metadata")
    assert artifacts.path(entry["engine"]).read_bytes() == b"engine of onnx graph"
    assert result["checkpoint"] == job.request["exported"]["provenance"]["checkpoint"]
    assert result["precision"] == "fp32"
    assert result["hardware"] == {
        "gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81182, "driver": "580.95.05",
        "cuda": "13.0", "tensorrt": "10.16.0.72", "arch": "x86_64", "platform": "discrete"}
    assert artifacts.path(result["timing_cache"]).read_bytes() == b"timing;"
    assert result["provenance"]["export"] == job.request["exported"]["metadata"]
    assert "PASSED TensorRT.trtexec" in artifacts.path(result["provenance"]["log"]).read_text()
    assert fake_gpu.driver.calls == ["push", "pop", "push", "pop"]   # the profile, then the engines; none left


def test_the_tool_gets_the_command_of_the_staged_export(job, fake_trtexec, fake_gpu):
    _compile(job)
    export = job.workspace / "export"
    assert fake_trtexec.runs() == [[
        str(fake_trtexec.path), f"--onnx={export / 'model.onnx'}", f"--saveEngine={job.workspace / 'model.engine'}",
        "--skipInference", "--device=0", "--memPoolSize=workspace:8192",
        "--minShapes=image:1x3x256x256,input_ids:1x64,attention_mask:1x64",
        "--optShapes=image:8x3x256x256,input_ids:8x64,attention_mask:8x64",
        "--maxShapes=image:32x3x256x256,input_ids:32x64,attention_mask:32x64",
        f"--timingCacheFile={job.workspace / 'timing.cache'}"]]
    # the graph and its external data sit side by side under their export.json names, as regular files
    assert (export / "model.onnx.data").read_bytes() == FILES["model.onnx.data"]
    assert not (export / "model.onnx").is_symlink()


def test_engine_json_says_what_was_built_from_what_and_where(job, fake_trtexec, fake_gpu):
    result = _compile(job)
    entry = result["engines"][0]
    document = job.context.artifacts.read_json(entry["metadata"])
    parsed = parse_engine_metadata(document)
    engine = job.context.artifacts.path(entry["engine"])
    assert document["engine"] == {"path": "model.engine", "sha256": entry["engine"]["sha256"],
                                  "size_bytes": engine.stat().st_size}
    assert document["source"] == {"export": job.request["exported"]["metadata"]["sha256"], "graph": "model",
                                  "onnx": _sha(FILES["model.onnx"]), "checkpoint": _sha(FILES["checkpoint"])}
    assert document["build"] == {"strongly_typed": False, "optimization_level": 3, "hardware_compatibility": "none",
                                 "workspace_mb": 8192}
    assert document["io"][0] == {"name": "image", "dtype": "float32", "shape": ["batch", 3, 256, 256], "mode": "input",
                                 "profile": {"min": [1, 3, 256, 256], "opt": [8, 3, 256, 256], "max": [32, 3, 256, 256]}}
    assert [tensor["name"] for tensor in document["io"] if tensor["mode"] == "output"] == [
        "image_embedding", "text_embedding", "logit_scale", "logit_bias"]
    assert document["layers"] == {"total": 424}
    assert document["timing_cache"] == {"sha256": _sha(b"timing;"), "reused": False}
    assert (parsed.precision, parsed.hardware.tensorrt, parsed.producer.package) == ("fp32", "10.16.0.72", "khai-deploy")
    assert parsed.build_seconds >= 0


def test_the_requests_timing_cache_is_reused_and_updated(job, fake_trtexec, fake_gpu):
    earlier = b"earlier;"
    (job.inputs / _sha(earlier)).write_bytes(earlier)
    job.request["timing_cache"] = _reference(earlier, "trt-timing-cache")
    result = _compile(job)
    assert job.context.artifacts.path(result["timing_cache"]).read_bytes() == b"earlier;timing;"
    document = job.context.artifacts.read_json(result["engines"][0]["metadata"])
    assert document["timing_cache"] == {"sha256": _sha(b"earlier;timing;"), "reused": True}


def test_without_a_timing_cache_none_is_passed_or_returned(job, fake_trtexec, fake_gpu):
    result = _compile(job, timing_cache=False)
    assert result["timing_cache"] is None
    assert not [argument for argument in fake_trtexec.runs()[0] if argument.startswith("--timingCacheFile")]
    assert job.context.artifacts.read_json(result["engines"][0]["metadata"])["timing_cache"] is None


def test_a_lowered_build_reports_the_engines_precision(job, fake_trtexec, fake_gpu):
    job.request["deployment"]["precision"] = "fp16"
    result = _compile(job, strict_precision=False)
    assert result["precision"] == "fp16"
    assert "--fp16" in fake_trtexec.runs()[0]
    document = job.context.artifacts.read_json(result["engines"][0]["metadata"])
    assert (document["precision"], document["build"]["strongly_typed"]) == ("fp16", False)


def test_a_request_the_export_cannot_serve_is_refused_before_any_build(job, fake_trtexec, fake_gpu):
    job.request["deployment"]["precision"] = "int8"
    with pytest.raises(ValidationError, match="asks for int8 and the export is fp32") as raised:
        _compile(job)
    assert raised.value.code == "invalid_settings"
    assert fake_trtexec.runs() == []


def test_a_missing_tool_is_not_available(job, fake_gpu, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(CapabilityError, match="needs trtexec on PATH") as raised:
        _compile(job)
    assert raised.value.code == "not_available"


def test_a_failed_build_quotes_the_tools_last_lines(job, fake_trtexec, fake_gpu, monkeypatch):
    monkeypatch.setenv("FAKE_TRTEXEC_MODE", "fail")
    with pytest.raises(KhaiError, match="exit code 3: .*Engine could not be created from network") as raised:
        _compile(job)
    assert raised.value.code == "op_failed"


def test_a_build_that_ends_without_an_engine_fails(job, fake_trtexec, fake_gpu, monkeypatch):
    monkeypatch.setenv("FAKE_TRTEXEC_MODE", "empty")
    with pytest.raises(KhaiError, match="ended without a non-empty engine for graph model") as raised:
        _compile(job)
    assert raised.value.code == "op_failed"


def test_an_engine_this_tensorrt_cannot_load_fails_with_its_errors(job, fake_trtexec, fake_gpu, monkeypatch):
    monkeypatch.setattr(fake_gpu.tensorrt, "LAYERS", None)
    with pytest.raises(KhaiError, match=r"cannot load the engine it built \(model.engine\): .*magicTagRead") as raised:
        _compile(job)
    assert raised.value.code == "op_failed"
    assert fake_gpu.driver.calls[-1] == "pop"


def test_a_file_export_json_lists_must_be_among_the_requests_files(job, fake_trtexec, fake_gpu):
    job.request["exported"]["files"].pop()
    with pytest.raises(ValidationError, match="do not hold model.onnx.data") as raised:
        _compile(job)
    assert raised.value.code == "invalid_settings"


def test_the_exports_provenance_must_name_its_checkpoint(job, fake_trtexec, fake_gpu):
    job.request["exported"]["provenance"] = {}
    with pytest.raises(ValidationError, match="does not name the checkpoint") as raised:
        _compile(job)
    assert raised.value.code == "invalid_settings"


def test_a_hardware_compatible_build_on_a_jetson_is_refused(job, fake_trtexec, fake_gpu, monkeypatch, tmp_path):
    release = tmp_path / "nv_tegra_release"
    release.write_text("# R36 (release)")
    monkeypatch.setattr("khai_deploy.ops.cuda.hardware.TEGRA_RELEASE", release)
    monkeypatch.setattr("khai_deploy.ops.cuda.hardware.platform.machine", lambda: "aarch64")
    with pytest.raises(ValidationError, match="A Jetson engine is built for its own GPU only"):
        _compile(job, hardware_compatibility="ampere_plus")
    assert fake_trtexec.runs() == []
    assert _compile(job)["hardware"]["platform"] == "jetson"


def test_outside_a_job_the_method_refuses():
    with pytest.raises(ValueError, match="runs inside a Job"):
        TensorRT(dict(TensorRT.defaults)).run({}, None)
