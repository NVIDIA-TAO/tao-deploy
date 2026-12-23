# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy stack's method contracts: each method declares its ``params_model`` and ``defaults``;
``describe()`` reports them under ``capabilities.methods`` and they equal the golden fixtures
(``tests/ops/fixtures/methods/``, captured from the base before the contracts moved here)."""

import json
import os
from pathlib import Path
from unittest import mock

import pytest
from khai.op import container, plugins
from khai_deploy.ops.methods.compile.params import TensorRT as TensorRTParams
from khai_deploy.ops.methods.measure.params import TrtAccuracy as TrtAccuracyParams
from khai_deploy.ops.methods.measure.params import TrtLatency as TrtLatencyParams

FIXTURES = Path(__file__).parent / "fixtures" / "methods"
METHODS = ("compile.tensorrt", "measure.trt_accuracy", "measure.trt_latency")
PROFILE = {"min": [1, 3, 256, 256], "opt": [8, 3, 256, 256], "max": [32, 3, 256, 256]}


@pytest.fixture(autouse=True)
def reset_plugins():
    plugins.reset()
    yield
    plugins.reset()


def test_every_deploy_method_matches_its_fixture():
    with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "deploy"}):
        plugins.reset()
        methods = container.describe()["capabilities"]["methods"]
    for key in METHODS:
        fixture = json.loads((FIXTURES / f"{key}.json").read_text())
        entry = methods[key]
        assert entry["schema"] == fixture["schema"]
        assert entry["defaults"] == fixture["defaults"]
        assert entry["operation"]
    assert set(methods) == set(METHODS)


def test_the_declared_params_keep_their_validators():
    """The params models the contracts ran in tao-khai: the TensorRT build's batch profile and
    ordering, the hardware compatibility enum and the measure methods' positive sizes."""
    params = {
        "workspace_mb": 8192,
        "optimization_level": 3,
        "batch": {"min": 1, "opt": 8, "max": 32},
        "hardware_compatibility": "none",
        "timing_cache": True,
        "strict_precision": True,
    }
    parsed = TensorRTParams.parse(params)
    assert parsed.batch.profile([3, 256, 256]).model_dump() == PROFILE
    with pytest.raises(ValueError, match="min <= opt <= max"):
        TensorRTParams.check({**params, "batch": {"min": 1, "opt": 64, "max": 32}})
    with pytest.raises(ValueError):
        TensorRTParams.check({**params, "hardware_compatibility": "turing_plus"})
    TrtLatencyParams.check({"warmup_runs": 10, "timed_runs": 100, "batch": 8, "use_samples": True, "combine": "sum"})
    with pytest.raises(ValueError):
        TrtAccuracyParams.check({"batch": 0})
