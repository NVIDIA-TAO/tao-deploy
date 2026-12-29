# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy stack's plug-in: its entry point, what describe reports under KHAI_STACK=deploy, and the
typed refusal of an operation it does not run."""
import ast
import os
from unittest import mock

import pytest

from khai.core.cv.defaults import method_params
from khai.core.cv.vocab import ErrorCode, Module, Operation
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
    assert set(document["operations"]) == {"compile", "measure", "run_engine", "build_plugin", "profile_engine",
                                           "profile_kernels"}
    assert document["capabilities"]["stacks"] == {"deploy": {"compile": ["tensorrt"],
                                                             "measure": ["trt_accuracy", "trt_latency"],
                                                             "run_engine": ["tensorrt"],
                                                             "build_plugin": ["nvcc"],
                                                             "profile_engine": ["nsys"],
                                                             "profile_kernels": ["ncu"]}}
    assert document["capabilities"]["models"] == []


def test_a_job_for_an_inactive_operation_is_refused_typed(tmp_path):
    (tmp_path / "inputs").mkdir(); (tmp_path / "outputs").mkdir()
    paths = container.JobPaths(tmp_path / "job.json", tmp_path / "inputs", tmp_path / "outputs")
    with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "deploy"}):
        plugins.reset()
        with pytest.raises(Exception) as raised:
            container.execute({"operation": "train"}, paths, ())
    assert raised.value.code == ErrorCode.UNSUPPORTED_OPERATION.value


@pytest.mark.parametrize("module, name", [(Module.MEASURE, "trt_accuracy")])
def test_a_skeleton_method_fails_not_implemented_naming_itself(module, name):
    cls = registry.get(module, name)
    with pytest.raises(KhaiError, match=f"{module.value}.{name}") as raised:
        cls(method_params(cls.module, cls.name)).run({}, None)
    assert raised.value.code == "not_implemented"
