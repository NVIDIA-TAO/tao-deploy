# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy stack's plug-in: the compile and measure methods."""

from pathlib import Path

from khai.core.cv.api import load
from khai.core.cv.api import MEASURE_MODULE
from khai.op.api import method_components
from khai.op.api import Registries, StackPlugin

from khai_deploy.contracts import (
    COMPILE as COMPILE_OPERATION,
    COMPILER,
    DEPLOYMENT_CHECKER,
    ENGINE_EVALUATOR,
    MEASURE,
)
from khai_deploy.ops.modules import Module

_ROOT = Path(__file__).resolve().parent

# component -> (kind, the deploy module whose method does the work)
PACK_BACKED = {
    "student.compile": (COMPILER, Module.COMPILE),
    "student.check-deployment": (DEPLOYMENT_CHECKER, MEASURE_MODULE),
    "student.engine-eval": (ENGINE_EVALUATOR, MEASURE_MODULE),
}


def _register(tables: Registries) -> None:
    """Import the deploy stack's method packages and offer its pack-backed Job components."""
    load("khai_deploy.ops.methods")  # registers the compile and measure methods

    tables.components.append(method_components(PACK_BACKED))


PLUGIN = StackPlugin(
    name="deploy",
    operations=frozenset({COMPILE_OPERATION, MEASURE}),
    packs_root=None,
    gear_root=_ROOT.parent / "gear",
    register=_register,
    khai_api={"op": 1, "core": 1},
)
