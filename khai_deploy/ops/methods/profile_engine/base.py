# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The profile_engine interface every profile_engine method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class ProfileEngineMethod(Method):
    """(compiled engine, stages of its nodes) → the GPU time of each layer and stage."""

    module = Module.PROFILE_ENGINE

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``EngineProfile`` of ``request``; every profile_engine method implements it."""
        raise NotImplementedError
