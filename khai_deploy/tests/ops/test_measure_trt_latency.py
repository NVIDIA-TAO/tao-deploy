# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the upstream latency port; mocked timings are not GPU qualification."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from khai.core.cv.defaults import load
from khai.core.cv.schema import ComponentDescriptor, ComponentSchemas
from khai.core.cv.schema.components import DeploymentCheck
from khai.core.cv.validation import json_schema
from khai.core.errors import KhaiError
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.engine.runner import Runner
from khai.harness.cv.runner.steps.build import _stop
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.op.jobs import JobArtifacts
from khai_deploy.engine import EngineMetadata
from khai_deploy.ops.cuda.hardware import check_runs_here
from khai_deploy.ops.cuda.timing import summarize
from khai_deploy.ops.methods.measure import trt_latency as latency

HARDWARE = {
    "gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81920,
    "driver": "615.71.09", "cuda": "13.2", "tensorrt": "10.16.0.72",
    "arch": "x86_64", "platform": "discrete",
}
DEPLOYMENT = {"device": "local", "runtime": "trt"}
NUMBERS = {
    "vision": {"latency_ms": 10.0, "latency_p95_ms": 11.0, "throughput_per_s": 100.0,
               "memory_mb": 900.0, "engine_mb": 800.0},
    "text": {"latency_ms": 6.0, "latency_p95_ms": 7.0, "throughput_per_s": 166.667,
             "memory_mb": 1400.0, "engine_mb": 1300.0},
}


def ref(sha, schema):
    return {"uri": f"cache://{schema}", "sha256": sha, "schema": schema}


def method(**params):
    return latency.TrtLatency({**latency.TrtLatency.defaults, "warmup_runs": 2, "timed_runs": 10, **params})


@pytest.fixture
def staged(tmp_path):
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    checkpoint_file = tmp_path / "source.pth"
    checkpoint_file.write_bytes(b"source weights")
    checkpoint = artifacts.put_file(checkpoint_file, "model-checkpoint")
    engines, metadata = [], []
    for index, graph in enumerate(NUMBERS):
        path = tmp_path / f"{graph}.engine"
        path.write_bytes(f"engine {graph}".encode())
        engine = artifacts.put_file(path, "model-trt-engine")
        document = {
            "schema": "khai.engine.v1", "model": "tiny",
            "engine": {"path": f"{graph}.engine", "sha256": engine["sha256"],
                       "size_bytes": len(f"engine {graph}".encode())},
            "source": {"export": "a" * 64, "graph": graph, "onnx": str(index) * 64, "checkpoint": checkpoint["sha256"]},
            "precision": "fp16", "hardware": deepcopy(HARDWARE),
            "build": {"strongly_typed": True, "optimization_level": 3,
                      "hardware_compatibility": "none", "workspace_mb": 256},
            "io": [
                {"name": "in", "dtype": "float32", "shape": [1, 3], "mode": "input"},
                {"name": "out", "dtype": "float32", "shape": [1, 3], "mode": "output"},
            ],
            "layers": {"total": 1}, "build_seconds": 1.0,
            "producer": {"package": "test", "version": "1"},
        }
        EngineMetadata.check(document)
        metadata.append(document)
        engines.append({"graph": graph, "engine": engine,
                        "metadata": artifacts.put_json(document, "model-engine-metadata")})
    compiled = {
        "schema_version": 1, "engines": engines, "checkpoint": checkpoint,
        "precision": "fp16", "hardware": deepcopy(HARDWARE), "provenance": {},
    }
    request = {
        "schema_version": 1, "model": "tiny", "compiled": compiled, "deployment": DEPLOYMENT,
        "guards": [{"task": "system", "metric": "latency_ms", "max": 20.0}],
    }
    return SimpleNamespace(artifacts=artifacts, request=request, metadata=metadata)


def refused(code, message, measured, request, context):
    with pytest.raises(KhaiError, match=message) as error:
        measured.run(request, context)
    assert error.value.code == code


def test_only_compiled_engines_inside_a_job_are_accepted(staged):
    refused("invalid_arguments", "inside a Job", method(), staged.request, None)
    checkpoint = {k: v for k, v in staged.request.items() if k != "compiled"}
    checkpoint["checkpoint"] = staged.request["compiled"]["checkpoint"]
    refused("invalid_arguments", "engine measure request", method(), checkpoint, staged)
    refused("invalid_arguments", "engine measure request", method(),
            {**staged.request, "graphs": ["vision", "vision"]}, staged)


def test_unsupported_runtime_and_sample_feeding_fail_honestly(staged):
    refused("not_implemented", "not the ort runtime", method(),
            {**staged.request, "deployment": {**DEPLOYMENT, "runtime": "ort"}}, staged)
    refused("not_implemented", "use_samples", method(use_samples=True), staged.request, staged)


def test_graph_selection_and_combination_are_checked_before_cuda(staged):
    refused("invalid_arguments", "no engine for graph audio", method(),
            {**staged.request, "graphs": ["audio"]}, staged)
    refused("invalid_arguments", "combine is text: neither sum nor a timed graph", method(combine="text"),
            {**staged.request, "graphs": ["vision"]}, staged)


@pytest.mark.parametrize("field,value", [
    ("model", "other"), ("checkpoint", "f" * 64), ("precision", "fp32"), ("hardware", "different"),
])
def test_measurement_cannot_claim_another_compiled_origin(staged, monkeypatch, field, value):
    def must_not_start(*args):
        pytest.fail("invalid artifact identity must fail before CUDA starts")
    monkeypatch.setattr(latency, "cuda_context", must_not_start)
    request = deepcopy(staged.request)
    if field == "model":
        request["model"] = value
    elif field == "checkpoint":
        request["compiled"]["checkpoint"]["sha256"] = value
    elif field == "hardware":
        request["compiled"]["hardware"]["gpu"] = value
    else:
        request["compiled"][field] = value
    refused("invalid_arguments", "does not match the compiled", method(), request, staged)


def test_a_model_free_request_matches_any_engine_model(staged, monkeypatch):
    """``model: None`` (a model-free run checking a compiled engine) skips the model comparison;
    the checkpoint, precision and hardware still gate the engine's origin."""
    monkeypatch.setattr(latency, "cuda_context", lambda device: nullcontext(object()))
    monkeypatch.setattr(latency, "hardware_profile", lambda context: deepcopy(HARDWARE))
    monkeypatch.setattr(latency.TrtLatency, "_measure",
                        lambda self, engines, device, batch: {engine.graph: NUMBERS[engine.graph] for engine in engines})
    check = method(combine="vision").run({**staged.request, "model": None}, staged)
    DeploymentCheck.check(check)
    assert check["checkpoint"] == staged.request["compiled"]["checkpoint"]


def test_engine_metadata_and_bytes_are_verified_before_cuda(staged):
    request = deepcopy(staged.request)
    entry = request["compiled"]["engines"][0]
    document = {**staged.metadata[0], "source": {**staged.metadata[0]["source"], "graph": "wrong"}}
    entry["metadata"] = staged.artifacts.put_json(document, "model-engine-metadata")
    refused("invalid_arguments", "describes another engine", method(), request, staged)
    entry["metadata"] = ref("f" * 64, "model-engine-metadata")
    refused("invalid_arguments", "not staged", method(), request, staged)
    path = staged.artifacts.path(staged.request["compiled"]["engines"][0]["engine"])
    path.write_bytes(b"tampered")
    refused("checksum_mismatch", "digest mismatch", method(), staged.request, staged)


def test_full_result_preserves_origin_target_and_system_guard_judgment(staged, monkeypatch):
    monkeypatch.setattr(latency, "cuda_context", lambda device: nullcontext(object()))
    monkeypatch.setattr(latency, "hardware_profile", lambda context: deepcopy(HARDWARE))
    monkeypatch.setattr(latency.TrtLatency, "_measure",
                        lambda self, engines, device, batch: {engine.graph: NUMBERS[engine.graph] for engine in engines})
    check = method().run(staged.request, staged)
    DeploymentCheck.check(check)
    assert check["checkpoint"] == staged.request["compiled"]["checkpoint"]
    assert not check["holds"] and check["method"] == "trt_latency"
    assert check["target"]["hardware"] == HARDWARE and check["target"]["estimated"]
    assert check["measured"]["latency_ms"] == 16.0
    assert check["measured"]["throughput_per_s"] == 62.5
    selected = method(combine="vision").run(staged.request, staged)
    assert selected["holds"] and not selected["target"]["estimated"]
    assert selected["measured"]["latency_ms"] == NUMBERS["vision"]["latency_ms"]
    limited = method().run({**staged.request, "graphs": ["text"],
                            "guards": [{"task": "system", "metric": "latency_ms", "max": 1.0}]}, staged)
    assert not limited["holds"] and set(limited["measured"]["graphs"]) == {"text"}


@pytest.mark.parametrize("target", [
    {"device": "H100"}, {"device": "local", "precision": "int8"},
    {"device": "A100-SXM4-80GB"}, {"device": "A100-PCIE-40GB"},
])
def test_wrong_target_measurements_cannot_satisfy_deployment_stop(staged, monkeypatch, target):
    monkeypatch.setattr(latency, "cuda_context", lambda device: nullcontext(object()))
    monkeypatch.setattr(latency, "hardware_profile", lambda context: deepcopy(HARDWARE))
    monkeypatch.setattr(latency.TrtLatency, "_measure", lambda *args: {"vision": NUMBERS["vision"]})
    result = method(combine="vision").run(
        {**staged.request, "deployment": {**DEPLOYMENT, **target}}, staged,
    )
    assert result["measured"]["latency_ms"] < 20
    assert result["target"]["estimated"] and not result["holds"]


@pytest.mark.parametrize("device,gpu,expected", [
    ("local", "NVIDIA L40S", True), ("a100", "NVIDIA A100 80GB PCIe", True),
    ("A100-SXM", "NVIDIA A100-SXM4-80GB", True), ("jetson-agx-orin", "Orin (nvgpu)", False),
    ("jetson-agx-orin", "NVIDIA Jetson Orin NX", False),
    ("jetson-agx-orin", "NVIDIA Jetson AGX Orin", True),
    ("rtx4090", "NVIDIA GeForce RTX 4090", True), ("a10", "NVIDIA A100 80GB PCIe", False),
    ("a100-80gb", "NVIDIA H100 80GB HBM3", False), ("jetson-agx-orin", "NVIDIA A100", False),
    ("A100-SXM4-80GB", "NVIDIA A100-PCIE-40GB", False),
    ("A100-PCIE-80GB", "NVIDIA A100 80GB PCIe", True),
])
def test_target_identity_uses_specific_name_tokens(device, gpu, expected):
    assert latency.measured_on_device(device, gpu) is expected


@pytest.mark.parametrize("field,value", [
    ("tensorrt", "9.0"), ("platform", "jetson"), ("arch", "aarch64"), ("compute_capability", "9.0"),
])
def test_hardware_compatibility_is_enforced(field, value):
    with pytest.raises(KhaiError, match="cannot run"):
        check_runs_here(HARDWARE, "none", {**HARDWARE, field: value}, "vision")
    check_runs_here(HARDWARE, "ampere_plus", {**HARDWARE, "compute_capability": "9.0"}, "vision")


def test_timing_summary_refuses_invalid_data():
    timing = summarize([1.0, 2.0, 3.0])
    assert timing.runs == 3 and timing.median_ms == 2.0 and timing.mean_ms == 2.0
    for values in ([], [-1.0], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            summarize(values)


@pytest.mark.parametrize(("device", "precision", "combine", "status"), [
    ("H100", "fp16", "vision", "succeeded"),
    ("local", "int8", "vision", "succeeded"),
    ("local", "fp16", "sum", "succeeded"),
    ("local", "fp16", "vision", "stopped"),
])
def test_deployment_step_stops_only_for_an_observed_matching_target(
    staged, monkeypatch, tmp_path, device, precision, combine, status,
):
    monkeypatch.setattr(latency, "cuda_context", lambda device: nullcontext(object()))
    monkeypatch.setattr(latency, "hardware_profile", lambda context: deepcopy(HARDWARE))
    monkeypatch.setattr(latency.TrtLatency, "_measure", lambda *args: NUMBERS)
    measured = method(combine=combine)
    declaration = yaml.safe_load((Path(__file__).parents[2] / "gear" / "steps.yaml").read_text())
    guarded = next(entry for entry in declaration["check_deployment"]["build"] if "stop_if" in entry)
    name = guarded["component"]
    request = {**staged.request, "deployment": {**DEPLOYMENT, "device": device, "precision": precision}}
    registry = ComponentRegistry()
    registry.register(SimpleNamespace(
        descriptor=ComponentDescriptor(id=name, version="1", kind="test"),
        invoke_with_context=lambda request, context: measured.run(request, staged),
    ), ComponentSchemas({"type": "object"}, json_schema(DeploymentCheck)))
    continued = []
    registry.register(SimpleNamespace(
        descriptor=ComponentDescriptor(id="continue", version="1", kind="test"),
        invoke_with_context=lambda request, context: continued.append(True) or {},
    ), ComponentSchemas({"type": "object"}, {"type": "object"}))
    stops = [condition for item in guarded["stop_if"] for condition in _stop(item, None)]
    graph = {"schema_version": 1, "steps": [
        {"id": "measure", "component": name, "version": "1", "input": request, "stop_if": stops},
        {"id": "after", "component": "continue", "version": "1", "input": {}},
    ]}
    with Runner(registry, WorkspaceProviders(tmp_path / "runner", defaults=load())) as runner:
        run = runner.run(graph)
    assert run["status"] == status, run
    assert (run["reason"] == "deployment_met") == (status == "stopped")
    assert bool(continued) == (status == "succeeded")
