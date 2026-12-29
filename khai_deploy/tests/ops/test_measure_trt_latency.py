# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``measure.trt_latency``: EngineMeasureRequest -> DeploymentCheck.

Without a GPU: the request is refused typed before any engine is loaded (outside a Job, an invalid request, another
runtime, ``use_samples``, an unknown graph or ``combine`` graph, engines not staged or not matching their digest);
which GPU names are the deployment's device; how the graphs' numbers combine. On the GPU (``make image-test``): a
compile Job then a ``student.check-deployment`` Job, run the way ``khai-op run`` runs them under
``KHAI_STACK=deploy``, time the tiny engines and judge the KPI's ``system`` guards; ``combine`` reports one graph;
``graphs`` times some; the deployment batch or ``params.batch`` is timed; an engine built for another TensorRT, or a
batch it does not take, is refused; an engine with a plugin layer is timed with its plugin library loaded first, and
refused when the compile result does not name the library.
"""
import hashlib
import json
import shutil

import pytest
from khai.core.cv.container import RESULT_FILE, Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import DeploymentCheck
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import registry
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai_deploy.ops.methods.measure.trt_latency import TrtLatency, measured_on_device

SOURCE = "5" * 64  # conftest's: the checkpoint the test exports come from
A100 = {"gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81920, "driver": "615.71.09",
        "cuda": "13.2", "tensorrt": "10.16.0.72", "arch": "x86_64", "platform": "discrete"}
COMPILE = {**method_params(Module.COMPILE, "tensorrt"), "workspace_mb": 256, "batch": {"min": 1, "opt": 4, "max": 8}}
PARAMS = {**method_params(Module.MEASURE, "trt_latency"), "warmup_runs": 2, "timed_runs": 10}
DEPLOYMENT = {"device": "local", "runtime": "trt"}
LATENCY_GUARD = {"task": "system", "metric": "latency_ms", "max": 1000.0}


def _ref(sha, schema):
    return {"uri": f"file://{sha}", "sha256": sha, "schema": schema}


def _compiled(graphs=("vision", "text")):
    """A ``Compiled`` result naming engines that are not staged."""
    engines = [{"graph": graph, "engine": _ref(f"{index + 1}" * 64, "model-trt-engine"),
                "metadata": _ref(f"{index + 3}" * 64, "model-engine-metadata")} for index, graph in enumerate(graphs)]
    return {"schema_version": 1, "engines": engines, "checkpoint": _ref(SOURCE, "model-checkpoint"),
            "precision": "fp16", "hardware": A100, "provenance": {}}


def _request(compiled, **fields):
    return {"schema_version": 1, "model": "tiny", "compiled": compiled, "deployment": DEPLOYMENT,
            "guards": [LATENCY_GUARD], **fields}


def _method(**params):
    return registry.get(Module.MEASURE, "trt_latency")({**PARAMS, **params})


def _context(folder):
    context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
    (folder / "inputs").mkdir(parents=True, exist_ok=True)
    context.workspace.mkdir(parents=True, exist_ok=True)
    return context


def _refused(code, match, method, request, context):
    with pytest.raises(KhaiError, match=match) as raised:
        method.run(request, context)
    assert raised.value.code == code


def test_measure_trt_latency_runs_only_inside_a_job():
    _refused("invalid_arguments", "inside a Job", _method(), _request(_compiled()), None)


def test_an_invalid_request_another_runtime_and_use_samples_are_refused(tmp_path):
    context = _context(tmp_path)
    _refused("invalid_arguments", "engine measure request", _method(), {**_request(_compiled()), "compiled": {}},
             context)
    _refused("not_implemented", "not the ort runtime", _method(),
             _request(_compiled(), deployment={**DEPLOYMENT, "runtime": "ort"}), context)
    _refused("not_implemented", "use_samples", _method(use_samples=True), _request(_compiled()), context)


def test_an_unknown_graph_or_combine_graph_is_refused(tmp_path):
    context = _context(tmp_path)
    _refused("invalid_arguments", "no engine for graph audio", _method(), _request(_compiled(), graphs=["audio"]),
             context)
    _refused("invalid_arguments", "combine is text: neither sum nor a timed graph", _method(combine="text"),
             _request(_compiled(), graphs=["vision"]), context)


def test_engines_not_staged_or_with_another_digest_are_refused(tmp_path):
    context = _context(tmp_path)
    _refused("invalid_arguments", "graph vision or its engine.json is not staged", _method(), _request(_compiled()),
             context)
    (tmp_path / "inputs" / ("3" * 64)).write_text("{}")  # vision's engine.json, not of its digest
    _refused("checksum_mismatch", "graph vision: Artifact digest mismatch", _method(), _request(_compiled()), context)


@pytest.mark.parametrize("device, gpu, measured", [
    ("local", "NVIDIA L40S", True),
    ("a100", "NVIDIA A100 80GB PCIe", True),
    ("A100-SXM", "NVIDIA A100-SXM4-80GB", True),
    ("jetson-agx-orin", "Orin (nvgpu)", True),
    ("rtx4090", "NVIDIA GeForce RTX 4090", True),
    ("a10", "NVIDIA A100 80GB PCIe", False),
    ("a100-80gb", "NVIDIA H100 80GB HBM3", False),
    ("jetson-agx-orin", "NVIDIA A100 80GB PCIe", False),
    ("rtx-4090", "NVIDIA GeForce RTX 3090", False),
])
def test_a_gpu_is_the_deployment_device_when_a_specific_part_of_its_name_matches(device, gpu, measured):
    assert measured_on_device(device, gpu) is measured


def test_sum_adds_every_graphs_numbers_and_a_graph_name_reports_that_graphs():
    graphs = {"vision": {"latency_ms": 10.0, "latency_p95_ms": 11.0, "latency_p99_ms": 12.0,
                         "throughput_per_s": 800.0, "memory_mb": 900.0,
                         "engine_mb": 800.0, "cuda_graph": True},
              "text": {"latency_ms": 6.0, "latency_p95_ms": 7.0, "latency_p99_ms": 7.5,
                       "throughput_per_s": 1333.3, "memory_mb": 1400.0,
                       "engine_mb": 1300.0, "cuda_graph": False}}
    assert TrtLatency._combined(graphs, "sum", 8) == {"latency_ms": 16.0, "latency_p95_ms": 18.0,
                                                      "latency_p99_ms": 19.5, "memory_mb": 2300.0,
                                                      "engine_mb": 2100.0, "throughput_per_s": 500.0,
                                                      "cuda_graph": False}
    assert TrtLatency._combined(graphs, "text", 8) == graphs["text"]


# --- On the GPU --------------------------------------------------------------------------------------------------


@pytest.fixture
def compiled(graphs, jobs, tmp_path):
    """The tiny export's engines, built by ``compile.tensorrt``: ``(Compiled, the folder of its objects)``."""
    context = _context(tmp_path / "compile")
    exported = jobs.tiny_export(graphs).stage(tmp_path / "compile" / "inputs")
    request = {"schema_version": 1, "model": "tiny", "exported": exported, "deployment": DEPLOYMENT}
    result = registry.get(Module.COMPILE, "tensorrt")(COMPILE).run(request, context)
    return result, context.artifacts.root


def _staged(compiled, folder):
    """A measure Job's context with ``compiled``'s objects staged into its inputs."""
    result, objects = compiled
    context = _context(folder)
    for entry in result["engines"]:
        for reference in (entry["engine"], entry["metadata"]):
            shutil.copy(objects / reference["sha256"], folder / "inputs" / reference["sha256"])
    return context


@pytest.mark.gpu
def test_a_check_deployment_job_times_the_engines_and_judges_the_system_guards(compiled, jobs, tmp_path):
    result, objects = compiled
    methods = {"measure": {"name": "trt_latency", "params": PARAMS}}

    def request(inputs):
        for entry in result["engines"]:
            for reference in (entry["engine"], entry["metadata"]):
                shutil.copy(objects / reference["sha256"], inputs / reference["sha256"])
        return _request(result, deployment={**DEPLOYMENT, "batch": 4},
                        guards=[LATENCY_GUARD, {"task": "accuracy", "metric": "top1", "min": 0.9}])

    paths, code = jobs.run_job(tmp_path / "khai", "check_1", "measure", "student.check-deployment", methods, request)
    answer = json.loads((paths.outputs / RESULT_FILE).read_text())
    assert code == Exit.SUCCEEDED, answer
    check = json.loads((paths.outputs / answer["report"]).read_text())
    DeploymentCheck.check(check)
    assert check["holds"] is True  # the latency guard holds; the accuracy guard is not a system guard
    assert (check["method"], check["checkpoint"]["sha256"]) == ("trt_latency", SOURCE)
    target, measured = check["target"], check["measured"]
    assert (target["device"], target["estimated"], target["runs"], target["batch"]) == ("local", False, 10, 4)
    assert target["measured_on"] == target["hardware"]["gpu"]
    state = target["gpu_state"]
    assert 0 < state["clock_lowest_mhz"] <= state["clock_mhz"] <= state["clock_limit_mhz"]
    assert ("clocks_locked" if target["hardware"]["platform"] == "jetson" else "power_limit_w") in state
    assert measured["combine"] == "sum" and set(measured["graphs"]) == {"image", "matmul"}
    for key in ("latency_ms", "latency_p95_ms", "latency_p99_ms", "engine_mb"):
        assert measured[key] == pytest.approx(sum(graph[key] for graph in measured["graphs"].values()), abs=1e-2)
    for graph in measured["graphs"].values():
        assert 0 < graph["latency_ms"] <= graph["latency_p95_ms"] <= graph["latency_p99_ms"] and graph["engine_mb"] > 0
        # throughput is computed at the unrounded median: the tiny engines' rounded latency is off by up to 1%
        assert graph["memory_mb"] >= 0 and graph["throughput_per_s"] == pytest.approx(4000 / graph["latency_ms"],
                                                                                         rel=1e-2)
    assert measured["throughput_per_s"] == pytest.approx(4000 / measured["latency_ms"], rel=1e-2)
    assert measured["cuda_graph"] is True and all(graph["cuda_graph"] for graph in measured["graphs"].values())


@pytest.mark.gpu
def test_combine_reports_one_graph_and_graphs_times_only_those(compiled, tmp_path):
    check = _method(combine="image").run(_request(compiled[0]), _staged(compiled, tmp_path / "one"))
    assert check["measured"]["latency_ms"] == check["measured"]["graphs"]["image"]["latency_ms"]
    assert set(check["measured"]["graphs"]) == {"image", "matmul"} and check["target"]["batch"] == PARAMS["batch"]
    check = _method(batch=2, cuda_graph=False).run(_request(compiled[0], graphs=["matmul"],
                                          guards=[{"task": "system", "metric": "latency_ms", "max": 1e-6}]),
                                 _staged(compiled, tmp_path / "some"))
    assert set(check["measured"]["graphs"]) == {"matmul"} and check["target"]["batch"] == 2
    assert check["measured"]["cuda_graph"] is False
    assert check["holds"] is False


@pytest.mark.gpu
def test_a_batch_an_engine_does_not_take_and_an_engine_for_another_tensorrt_are_refused(compiled, tmp_path):
    _refused("invalid_arguments", "runs batches 1..8, not 16", _method(),
             _request(compiled[0], deployment={**DEPLOYMENT, "batch": 16}), _staged(compiled, tmp_path / "batch"))
    result, objects = compiled
    context = _staged(compiled, tmp_path / "tensorrt")
    entry = result["engines"][0]
    document = json.loads((objects / entry["metadata"]["sha256"]).read_text())
    document["hardware"]["tensorrt"] = "9.0.0"
    content = json.dumps(document).encode()
    sha = hashlib.sha256(content).hexdigest()
    (tmp_path / "tensorrt" / "inputs" / sha).write_bytes(content)
    engines = [{**entry, "metadata": _ref(sha, "model-engine-metadata")}, *result["engines"][1:]]
    _refused("invalid_arguments", "engine image cannot run on this worker: it was built with TensorRT 9.0.0",
             _method(), _request({**result, "engines": engines}), context)


@pytest.mark.gpu
def test_an_engine_with_a_plugin_layer_is_timed_with_its_plugin_library(graphs, jobs, plugin_library, tmp_path):
    context = _context(tmp_path / "compile")
    library = jobs.put(tmp_path / "compile" / "inputs", plugin_library.read_bytes(), "trt-plugin-library")
    exported = jobs.plugin_export(graphs).stage(tmp_path / "compile" / "inputs")
    request = {"schema_version": 1, "model": "tiny", "exported": exported, "deployment": DEPLOYMENT,
               "plugins": [library]}
    result = registry.get(Module.COMPILE, "tensorrt")(COMPILE).run(request, context)
    objects = context.artifacts.root
    staged = _staged((result, objects), tmp_path / "measure")
    shutil.copy(plugin_library, tmp_path / "measure" / "inputs" / library["sha256"])
    check = _method().run(_request(result), staged)
    assert check["measured"]["graphs"]["scale"]["latency_ms"] > 0
    without = {**result, "plugins": []}
    _refused("invalid_arguments", r"the engine of graph scale needs plugin library [0-9a-f]{12}, which the compile "
             "result does not name", _method(), _request(without), _staged((result, objects), tmp_path / "without"))
