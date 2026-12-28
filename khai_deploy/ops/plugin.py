# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy stack's plug-in: the compile, measure and run_engine methods."""

from pathlib import Path

from khai.core.cv.loading import load
from khai.core.cv.vocab import ComponentId, ComponentKind, Module, Operation
from khai.op.components.base import method_components
from khai.op.plugins import Registries, StackPlugin

_ROOT = Path(__file__).resolve().parent

# component -> (kind, the deploy module whose method does the work)
PACK_BACKED = {
    ComponentId.COMPILER: (ComponentKind.COMPILER, Module.COMPILE),
    ComponentId.DEPLOYMENT_CHECKER: (ComponentKind.DEPLOYMENT_CHECKER, Module.MEASURE),
    ComponentId.ENGINE_RUNNER: (ComponentKind.ENGINE_RUNNER, Module.RUN_ENGINE),
}


def _register(tables: Registries) -> None:
    """Import the deploy stack's method packages and offer its pack-backed Job components."""
    load("khai_deploy.ops.methods")  # registers the compile, measure and run_engine methods

    tables.components.append(method_components(PACK_BACKED))


PLUGIN = StackPlugin(
    name="deploy",
    operations=frozenset({Operation.COMPILE, Operation.MEASURE, Operation.RUN_ENGINE}),
    packs_root=None,
    register=_register,
    shared_sources=(),
)
