# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The profile_kernels interface every profile_kernels method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class ProfileKernelsMethod(Method):
    """(compiled engine, layers) → the hardware counters of the layers' kernels."""

    module = Module.PROFILE_KERNELS

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``KernelProfile`` of ``request``; every profile_kernels method implements it."""
        raise NotImplementedError
