# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real trtexec -> compiled artifacts -> CUDA-event measurements, in the deploy image only."""

import shutil
from copy import deepcopy
from types import SimpleNamespace

import pytest
from khai.core.cv.loading import optional_module
from khai.core.cv.schema.components import DeploymentCheck
from khai.core.cv.schema.export import ExportMetadata
from khai.core.errors import CapabilityError, KhaiError
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.resolved import NO_VALUES
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.methods.compile.tensorrt import TensorRT
from khai_deploy.ops.methods.measure.trt_latency import TrtLatency
from khai_deploy.ops.trt import runtime

DEPLOYMENT = {"device": "local", "runtime": "trt", "precision": "fp32"}


def _export(file, checkpoint):
    return {
        "schema": "khai.export.v1", "model": "tiny", "format": "onnx", "opset_version": 17,
        "dimensions": {"batch": {"min": 1, "opt": 8, "max": 32}}, "source": checkpoint["sha256"],
        "producer": {"package": "gpu-test", "version": "1"},
        "graphs": [
            {"name": name, "file": {**file, "path": f"{name}.onnx"},
             "inputs": [{"name": "x", "dtype": "float32", "shape": ["batch", 4], "role": "other"}],
             "outputs": [{"name": "y", "dtype": "float32", "shape": ["batch", 4], "role": "other"}]}
            for name in ("first", "second")
        ],
        "validation": {"onnx_checker": True},
    }


def test_the_gpu_fixture_export_satisfies_the_published_contract():
    ExportMetadata.check(_export(
        {"path": "model.onnx", "sha256": "a" * 64, "size_bytes": 1},
        {"sha256": "b" * 64},
    ))


def _context(folder):
    inputs, outputs, workspace = (folder / name for name in ("inputs", "outputs", "workspace"))
    for path in (inputs, outputs, workspace):
        path.mkdir(parents=True, exist_ok=True)
    return JobContext(JobArtifacts(inputs, outputs), workspace, NO_VALUES)


@pytest.fixture
def compiled(tmp_path):
    if shutil.which("trtexec") is None:
        pytest.skip("real GPU test requires trtexec in the deploy image")
    onnx = optional_module("onnx")
    if onnx is None:
        pytest.skip("real GPU test requires onnx to construct its test export")
    try:
        with cuda_context():
            runtime.version()
    except CapabilityError as error:
        if error.code != "not_available":
            raise
        pytest.skip(error.message)
    context = _context(tmp_path / "compile")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Constant", [], ["one"],
                               value=onnx.helper.make_tensor("value", onnx.TensorProto.FLOAT, [1], [1.0])),
         onnx.helper.make_node("Add", ["x", "one"], ["y"])],
        "tiny", [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 4])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, ["batch", 4])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 9  # TensorRT 10.3 as well as newer images
    onnx.checker.check_model(model)
    path = tmp_path / "model.onnx"
    path.write_bytes(model.SerializeToString())
    file = context.artifacts.put_file(path, "model-onnx")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"synthetic GPU fixture checkpoint")
    source = context.artifacts.put_file(checkpoint, "model-checkpoint")
    metadata = context.artifacts.put_json(
        _export({"path": path.name, "sha256": file["sha256"], "size_bytes": path.stat().st_size}, source),
        "model-export-metadata",
    )
    request = {
        "schema_version": 1, "model": "tiny", "deployment": DEPLOYMENT,
        "exported": {"schema_version": 1, "metadata": metadata, "files": [file],
                     "provenance": {"checkpoint": source}},
    }
    params = {**TensorRT.defaults, "workspace_mb": 256, "batch": {"min": 1, "opt": 2, "max": 4}}
    return SimpleNamespace(result=TensorRT(params).run(request, context), artifacts=context.artifacts)


def _measure(compiled, folder, *, params=None, **fields):
    context = _context(folder)
    for entry in compiled.result["engines"]:
        for ref in (entry["engine"], entry["metadata"]):
            shutil.copyfile(compiled.artifacts.path(ref), folder / "inputs" / ref["sha256"])
    request = {"schema_version": 1, "model": "tiny", "compiled": compiled.result,
               "deployment": DEPLOYMENT, "guards": [], **fields}
    measured = TrtLatency({**TrtLatency.defaults, "warmup_runs": 2, "timed_runs": 10, **(params or {})})
    return measured.run(request, context)


@pytest.mark.gpu
def test_real_engines_are_timed_and_only_system_guards_are_judged(compiled, tmp_path):
    result = _measure(
        compiled, tmp_path / "measure", deployment={**DEPLOYMENT, "batch": 2},
        guards=[{"task": "system", "metric": "latency_ms", "max": 1000},
                {"task": "accuracy", "metric": "top1", "min": 1.0}],
    )
    DeploymentCheck.check(result)
    assert not result["holds"] and result["checkpoint"] == compiled.result["checkpoint"]
    assert result["target"]["batch"] == 2 and result["target"]["estimated"]
    graphs = result["measured"]["graphs"]
    assert set(graphs) == {"first", "second"}
    assert result["measured"]["latency_ms"] == pytest.approx(
        sum(graph["latency_ms"] for graph in graphs.values()), abs=1e-3,
    )
    for graph in graphs.values():
        assert 0 < graph["latency_ms"] <= graph["latency_p95_ms"] and graph["engine_mb"] > 0


@pytest.mark.gpu
def test_real_graph_selection_combination_and_a_failing_guard(compiled, tmp_path):
    result = _measure(compiled, tmp_path / "one", params={"combine": "first"})
    assert result["holds"] and not result["target"]["estimated"]
    assert result["measured"]["latency_ms"] == result["measured"]["graphs"]["first"]["latency_ms"]
    result = _measure(compiled, tmp_path / "some", graphs=["second"],
                      guards=[{"task": "system", "metric": "latency_ms", "max": 1e-9}])
    assert set(result["measured"]["graphs"]) == {"second"} and not result["holds"]


@pytest.mark.gpu
def test_real_engines_refuse_an_unsupported_batch_and_foreign_tensorrt(compiled, tmp_path):
    with pytest.raises(KhaiError, match="runs batches 1..4, not 8") as error:
        _measure(compiled, tmp_path / "batch", deployment={**DEPLOYMENT, "batch": 8})
    assert error.value.code == "invalid_arguments"
    changed = deepcopy(compiled.result)
    changed["hardware"]["tensorrt"] = "0.0.0"
    for entry in changed["engines"]:
        document = compiled.artifacts.read_json(entry["metadata"])
        document["hardware"]["tensorrt"] = "0.0.0"
        entry["metadata"] = compiled.artifacts.put_json(document, "model-engine-metadata")
    with pytest.raises(KhaiError, match="cannot run.*TensorRT 0.0.0") as error:
        _measure(SimpleNamespace(result=changed, artifacts=compiled.artifacts), tmp_path / "version")
    assert error.value.code == "invalid_arguments"
