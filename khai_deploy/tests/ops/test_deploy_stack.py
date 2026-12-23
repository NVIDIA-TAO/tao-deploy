# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy stack's plug-in: its entry point, what describe reports under KHAI_STACK=deploy, and the
typed refusal of an operation it does not run."""
import os
from unittest import mock

import pytest
from khai.core.cv.vocab import MEASURE_MODULE, ErrorCode
from khai.core.cv.workflows.engine import ENGINE_ENTRY
from khai.core.errors import KhaiError
from khai.op import container, plugins, registry


@pytest.fixture(autouse=True)
def reset_plugins():
    plugins.reset()
    yield
    plugins.reset()


def test_the_deploy_stack_is_an_installed_entry_point():
    assert "deploy" in {plugin.name for plugin in plugins.active()}


def test_describe_under_khAI_stack_deploy_lists_just_its_operations_and_no_models():
    with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "deploy"}):
        plugins.reset()
        document = container.describe()
    # compile and measure are the stack's; the rest are the engine's own operations every image runs
    engine = {step["operation"] for step in ENGINE_ENTRY["steps"].values()}
    assert set(document["operations"]) == {"compile", "measure"} | engine
    assert document["capabilities"]["stacks"] == {"deploy": {"compile": ["tensorrt"], "measure": ["trt_accuracy", "trt_latency"]}}
    assert document["capabilities"]["models"] == []


def test_a_job_for_an_inactive_operation_is_refused_typed(tmp_path):
    (tmp_path / "inputs").mkdir(); (tmp_path / "outputs").mkdir()
    paths = container.JobPaths(tmp_path / "job.json", tmp_path / "inputs", tmp_path / "outputs")
    with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "deploy"}):
        plugins.reset()
        with pytest.raises(Exception) as raised:
            container.execute({"operation": "train"}, paths, ())
    assert raised.value.code == ErrorCode.UNSUPPORTED_OPERATION.value


@pytest.mark.parametrize("module, name", [(MEASURE_MODULE, "trt_accuracy")])
def test_a_method_needs_a_job_context(module, name):
    """``measure.trt_accuracy`` reads the engines and the dataset from its Job: called bare it
    refuses ``invalid_arguments``."""
    cls = registry.get(module, name)
    with pytest.raises(KhaiError, match=f"{module}.{name}") as raised:
        cls(dict(cls.defaults)).run({}, None)
    assert raised.value.code == "invalid_arguments"


def test_describe_says_which_methods_are_built():
    """``compile.tensorrt`` and the TensorRT measures are built: the describe document marks them
    ``built: true`` and the host routes their Jobs."""
    with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "deploy"}):
        plugins.reset()
        methods = container.describe()["capabilities"]["methods"]
    assert {key: entry["built"] for key, entry in methods.items()} == {
        "compile.tensorrt": True, "measure.trt_accuracy": True, "measure.trt_latency": True}
