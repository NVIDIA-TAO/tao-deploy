# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a TensorRT engine for the deployment precision and batch.

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_deploy.ops.methods.compile.base import CompileMethod


@register(Method.TENSORRT)
class TensorRT(CompileMethod):
    """Build a TensorRT engine for the deployment precision and batch."""

    requires = (Hook.EXPORT,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "compile.tensorrt is designed, not built yet")
