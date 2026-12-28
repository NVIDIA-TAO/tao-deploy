# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The run_engine interface every run_engine method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class RunEngineMethod(Method):
    """(compiled engine, samples of input tensors) → every output tensor, as it came out."""

    module = Module.RUN_ENGINE

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``EngineOutputs`` of ``request``; every run_engine method implements it."""
        raise NotImplementedError
