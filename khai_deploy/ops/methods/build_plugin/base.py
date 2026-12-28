# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The build_plugin interface every build_plugin method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class BuildPluginMethod(Method):
    """(source files of custom layers) → a plugin library that ``compile`` loads."""

    module = Module.BUILD_PLUGIN

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``PluginBuild`` of ``request``; every build_plugin method implements it."""
        raise NotImplementedError
