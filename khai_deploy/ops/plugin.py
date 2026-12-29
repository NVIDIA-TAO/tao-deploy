# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy stack's plug-in: the compile, measure, run_engine, build_plugin, profile_engine and
profile_kernels methods, and the commands ``khai-op`` offers for them."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
    ComponentId.PLUGIN_BUILDER: (ComponentKind.PLUGIN_BUILDER, Module.BUILD_PLUGIN),
    ComponentId.ENGINE_PROFILER: (ComponentKind.ENGINE_PROFILER, Module.PROFILE_ENGINE),
    ComponentId.KERNEL_PROFILER: (ComponentKind.KERNEL_PROFILER, Module.PROFILE_KERNELS),
}


def _commands(tables: Registries) -> Mapping[str, Any]:
    """The deploy ops ``khai-op`` offers as commands, besides as Jobs."""
    return load("khai_deploy.ops.commands:COMMANDS")


def _register(tables: Registries) -> None:
    """Import the deploy stack's method packages and offer its pack-backed Job components and its commands."""
    load("khai_deploy.ops.methods")  # registers the deploy methods

    tables.components.append(method_components(PACK_BACKED))
    tables.commands.append(_commands)


PLUGIN = StackPlugin(
    name="deploy",
    operations=frozenset({Operation.COMPILE, Operation.MEASURE, Operation.RUN_ENGINE, Operation.BUILD_PLUGIN,
                          Operation.PROFILE_ENGINE, Operation.PROFILE_KERNELS}),
    packs_root=None,
    register=_register,
    shared_sources=(),
)
