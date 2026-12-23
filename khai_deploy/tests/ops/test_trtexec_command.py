# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``trtexec`` arguments of a build equal the ones the model stack's SigLIP2 pack built before the
engine build moved here: ``fixtures/trtexec/golden.json`` records them for a recorded ``export.json`` and
that pack's settings (captured from its ``engine_command`` before it was removed). Settings this stack has
no parameter for (per-layer precisions, verbose logging) are the only arguments not carried over."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
from khai.core.cv.schema.export import read_export
from khai.core.errors import ValidationError
from khai_deploy.ops.methods.compile.plan import compile_plan
from khai_deploy.ops.methods.compile.tensorrt import TensorRT
from khai_deploy.ops.trt.trtexec import (
    BuildOptions,
    EngineBuild,
    EngineFiles,
    Typing,
    command,
    constraint_arguments,
    shape_arguments,
)

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "trtexec" / "golden.json").read_text())
CASES = {case["name"]: case for case in GOLDEN["cases"]}
CARRIED = ("dynamic_batch_pack_defaults", "dynamic_batch_fp16_timing_cache", "dynamic_batch_one_size", "static_batch")
NOT_CARRIED = "layer_precisions_and_verbose"
DROPPED = ("--precisionConstraints=", "--layerPrecisions=", "--verbose")   # no parameter here
TYPINGS = {"fp32": Typing.FLOAT32, "fp16": Typing.LOWERED_FP16}


def _batch(section):
    """The pack's batch settings as a batch range: its profile sizes, or its one forced batch size."""
    if section["batch_size"] > 0:
        return {name: section["batch_size"] for name in ("min", "opt", "max")}
    return {name: section["tensorrt"][f"{name}_batch_size"] for name in ("min", "opt", "max")}


def _files(section):
    cache = section["timing_cache"]
    return EngineFiles(Path(section["onnx_file"]), Path(section["trt_engine"]), Path(cache) if cache else None)


def _build(case):
    """The build of a golden case: the pack's settings said in this stack's terms."""
    section = case["config"]
    options = BuildOptions(section["gpu_id"], section["tensorrt"]["workspace_size"], _batch(section),
                           TYPINGS[section["tensorrt"]["data_type"]], 3, "none")
    return EngineBuild(case["executable"], _files(section), case["export"]["graphs"][0]["inputs"], options)


def _params(case):
    """The method's params that say a golden case's settings (its other params at their defaults)."""
    section = case["config"]
    return {**TensorRT.defaults, "workspace_mb": section["tensorrt"]["workspace_size"], "batch": _batch(section),
            "timing_cache": section["timing_cache"] is not None, "strict_precision": False}


def _request(case):
    deployment = {"device": "a100", "runtime": "trt", "precision": case["config"]["tensorrt"]["data_type"]}
    return {"schema_version": 1, "model": case["export"]["model"], "deployment": deployment, "graphs": []}


@pytest.mark.parametrize("name", CARRIED)
def test_the_command_equals_the_one_the_model_stack_built(name):
    assert command(_build(CASES[name])) == CASES[name]["argv"]


@pytest.mark.parametrize("name", CARRIED)
def test_the_methods_plan_of_a_request_builds_the_same_command(name):
    """From the request, the method's params and ``export.json``: the plan's options give the recorded
    ``argv_plan`` command — the golden one with the batch profile read from the export's ``dimensions``
    (the pack named a GPU; a Job builds on the first one its container sees)."""
    case = CASES[name]
    plan = compile_plan(_request(case), _params(case), read_export(case["export"]))
    options = replace(plan.options, device=case["config"]["gpu_id"])
    build = EngineBuild(case["executable"], _files(case["config"]), plan.graphs[0]["inputs"], options)
    assert command(build) == case["argv_plan"]


def test_only_the_settings_without_a_parameter_are_not_carried_over():
    case = CASES[NOT_CARRIED]
    kept = [argument for argument in case["argv"] if not argument.startswith(DROPPED)]
    assert kept != case["argv"]
    assert command(_build(case)) == kept


def test_every_golden_case_is_covered():
    assert set(CASES) == {*CARRIED, NOT_CARRIED}


def _with_options(**changes):
    build = _build(CASES["dynamic_batch_pack_defaults"])
    return replace(build, options=replace(build.options, **changes))


def test_a_quantized_export_is_built_strongly_typed():
    golden = CASES["dynamic_batch_pack_defaults"]["argv"]
    assert command(_with_options(typing=Typing.GRAPH)) == [*golden, "--stronglyTyped"]


def test_the_optimization_level_and_hardware_compatibility_are_passed_when_not_the_tools_own():
    golden = CASES["dynamic_batch_pack_defaults"]["argv"]
    assert command(_with_options(optimization_level=3, hardware_compatibility="none")) == golden
    assert command(_with_options(optimization_level=5, hardware_compatibility="ampere_plus")) == [
        *golden, "--builderOptimizationLevel=5", "--hardwareCompatibilityLevel=ampere+"]


def test_a_dynamic_dimension_other_than_the_batch_is_refused():
    inputs = [{"name": "image", "shape": ["batch", 3, "height", 256]}]
    with pytest.raises(ValidationError, match="Only the batch dimension may be dynamic: input image") as raised:
        shape_arguments(inputs, {"min": 1, "opt": 1, "max": 1})
    assert raised.value.code == "invalid_settings"


def test_static_inputs_take_no_profile():
    assert shape_arguments([{"name": "image", "shape": [8, 3, 256, 256]}], {"min": 1, "opt": 1, "max": 1}) == []


def test_constraints_and_plugins_become_build_arguments(tmp_path):
    inputs = [{"name": "image", "shape": ["batch", 3, 256, 256]},
              {"name": "input_ids", "shape": ["batch", 64]}]
    outputs = [{"name": "features", "shape": ["batch", 8]}]
    constraints = [{"match": {"layers": ["*encoder*"], "tensors": ["image", "features"]}, "precision": "fp16"}]
    files = EngineFiles(Path("model.onnx"), Path("model.engine"), None, (tmp_path / "custom.so",))
    options = BuildOptions(0, 4096, {"min": 1, "opt": 8, "max": 32}, Typing.FLOAT32, 3, "none", constraints)
    build = EngineBuild("trtexec", files, inputs, options, outputs)
    argv = command(build)
    assert f"--plugins={tmp_path}/custom.so" in argv
    assert "--precisionConstraints=obey" in argv
    assert "--layerPrecisions=*encoder*:fp16" in argv
    assert "--inputIOFormats=image:fp16" in argv
    assert "--outputIOFormats=features:fp16" in argv


def test_a_constraint_naming_no_graph_tensor_is_refused():
    constraints = [{"match": {"tensors": ["middle"]}, "precision": "fp16"}]
    with pytest.raises(ValidationError, match="names tensor middle") as raised:
        constraint_arguments(constraints, [{"name": "image", "shape": [8, 3]}], [])
    assert raised.value.code == "invalid_settings"
