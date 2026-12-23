# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a compile request builds (``ops.methods.compile.plan``): the graphs it selects, the precision the
engines run at and how TensorRT reaches it, and the refusals — each ``invalid_settings`` with its reason —
before any build starts. The export is the golden fixture's recorded ``export.json``."""
import json
from copy import deepcopy
from pathlib import Path

import pytest
from khai.core.cv.schema.export import read_export
from khai.core.errors import ValidationError
from khai_deploy.ops.methods.compile.plan import (
    DEVICE,
    check_batch,
    compile_plan,
    engine_typing,
    selected_graphs,
)
from khai_deploy.ops.methods.compile.tensorrt import TensorRT
from khai_deploy.ops.trt.trtexec import Typing

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "trtexec" / "golden.json").read_text())
EXPORT = GOLDEN["cases"][0]["export"]          # a combined graph with a dynamic batch, unquantized
STATIC = GOLDEN["cases"][3]["export"]          # the same graph at a static batch of 8
PARAMS = dict(TensorRT.defaults)
FP16 = {"precision": "fp16", "method": "ptq_fp16", "tool": "torch", "tool_version": "2.8.0", "explicit": False,
        "checkpoint": EXPORT["source"]}


def _request(**deployment):
    return {"schema_version": 1, "model": "siglip2-pas", "graphs": [],
            "deployment": {"device": "a100", "runtime": "trt", **deployment}}


def _plan(request, params=PARAMS, export=EXPORT):
    return compile_plan(request, params, read_export(export))


def _refused(match, *arguments, **keywords):
    with pytest.raises(ValidationError, match=match) as raised:
        _plan(*arguments, **keywords)
    assert raised.value.code == "invalid_settings"


def test_the_plan_takes_its_options_from_the_params_and_the_export():
    plan = _plan(_request(precision="fp32", batch=8))
    options = plan.options
    assert (options.device, options.workspace_mb, options.batch) == (DEVICE, 8192, {"min": 1, "opt": 8, "max": 32})
    assert (options.typing, options.optimization_level, options.hardware_compatibility) == (Typing.FLOAT32, 3, "none")
    assert (plan.precision, plan.timing_cache) == ("fp32", True)
    assert [graph["name"] for graph in plan.graphs] == ["model"]
    assert plan.export["graphs"][0]["external_data"][0]["path"] == "model.onnx.data"


def test_a_deployment_without_a_precision_takes_the_exports():
    assert _plan(_request()).precision == "fp32"
    assert _plan(_request(), export={**EXPORT, "quantization": FP16}).precision == "fp16"


@pytest.mark.parametrize("exported, wanted, typing", [
    ("fp32", "fp32", Typing.FLOAT32),
    ("fp32", "fp16", Typing.LOWERED_FP16),
    ("fp16", "fp16", Typing.GRAPH),
    ("int8", "int8", Typing.GRAPH),
    ("fp8", "fp8", Typing.GRAPH),
])
def test_how_tensorrt_reaches_the_engines_precision(exported, wanted, typing):
    assert engine_typing(exported, wanted) == typing


@pytest.mark.parametrize("exported, wanted", [("fp32", "int8"), ("fp16", "fp32"), ("int8", "fp16"), ("fp32", "fp8")])
def test_a_precision_tensorrt_cannot_reach_from_the_export_is_refused(exported, wanted):
    with pytest.raises(ValidationError, match=f"cannot build a {wanted} engine from a {exported} export") as raised:
        engine_typing(exported, wanted)
    assert raised.value.code == "invalid_settings"


def test_a_strict_precision_refuses_a_deployment_unlike_the_export():
    _refused("asks for fp16 and the export is fp32", _request(precision="fp16"))
    lowered = _plan(_request(precision="fp16"), {**PARAMS, "strict_precision": False})
    assert (lowered.precision, lowered.options.typing) == ("fp16", Typing.LOWERED_FP16)


def test_each_declared_conversion_is_what_the_builder_does_with_its_params():
    """The planner applies ``converts`` without running the builder: each entry must hold."""
    assert TensorRT.contract()["converts"] == [{"from": "fp32", "to": "fp16", "params": {"strict_precision": False}}]
    for conversion in TensorRT.converts:
        _refused(f"asks for {conversion['to']}", _request(precision=conversion["to"]))   # off without its params
        plan = _plan(_request(precision=conversion["to"]), {**PARAMS, **conversion["params"]})
        assert plan.precision == conversion["to"]


def test_a_quantized_export_at_the_deployments_precision_is_built_strongly_typed():
    plan = _plan(_request(precision="fp16"), export={**EXPORT, "quantization": FP16})
    assert (plan.precision, plan.options.typing) == ("fp16", Typing.GRAPH)


def test_another_runtime_is_refused():
    _refused("builds for runtime trt, not ort", {**_request(), "deployment": {"device": "cpu", "runtime": "ort"}})


def test_the_request_selects_graphs_by_name():
    two = deepcopy(EXPORT)
    text = deepcopy(two["graphs"][0])
    text.update(name="text", file={**text["file"], "path": "text.onnx"}, external_data=[])
    two["graphs"].append(text)
    document = read_export(two).model_dump(mode="json", by_alias=True)
    assert [graph["name"] for graph in selected_graphs(document, ())] == ["model", "text"]
    assert [graph["name"] for graph in selected_graphs(document, ("text",))] == ["text"]
    _refused("has no graph vision", {**_request(), "graphs": ["vision"]})


def test_the_deployments_batch_must_be_one_the_engine_takes():
    _refused(r"batch 64 is outside the engine's batch range 1\.\.32", _request(batch=64))
    assert _plan(_request(batch=32)).options.batch["max"] == 32
    _refused("batch 4 disagrees with the static batch 8", _request(batch=4), export=STATIC)
    assert _plan(_request(batch=8), export=STATIC).graphs[0]["inputs"][0]["shape"][0] == 8


def test_an_export_format_the_method_does_not_accept_is_refused():
    export = read_export(EXPORT).model_dump(mode="json", by_alias=True)
    with pytest.raises(ValidationError, match="builds from an onnx export, not engine") as raised:
        _plan(_request(), export={**export, "format": "engine"})
    assert raised.value.code == "export_format_not_accepted"


def test_the_profile_comes_from_the_exports_dimensions():
    export = read_export(EXPORT).model_dump(mode="json", by_alias=True)
    export["dimensions"]["batch"] = {"min": 2, "opt": 4, "max": 16}
    assert _plan(_request(), export=export).options.batch == {"min": 2, "opt": 4, "max": 16}


def test_constraints_and_plugins_ride_the_plan():
    export = read_export(EXPORT).model_dump(mode="json", by_alias=True)
    export["sidecars"] += [{"path": "plugins/custom.so", "sha256": "aa" * 32, "size_bytes": 4}]
    export["plugins"] = [{"name": "custom", "version": "1.0", "sidecar": "plugins/custom.so"}]
    export["constraints"] = [{"match": {"layers": ["*encoder*"], "tensors": ["image"]}, "precision": "fp16"}]
    plan = _plan(_request(), export=export)
    assert plan.plugins == tuple(export["plugins"])
    assert plan.options.constraints == tuple(export["constraints"])


def test_a_graph_with_another_dynamic_dimension_is_refused_whatever_the_batch():
    graph = {"name": "model", "inputs": [{"name": "image", "shape": ["batch", 3, "height", 256]}]}
    with pytest.raises(ValidationError, match="Only the batch dimension may be dynamic"):
        check_batch(graph, {"min": 1, "opt": 1, "max": 1}, None)
