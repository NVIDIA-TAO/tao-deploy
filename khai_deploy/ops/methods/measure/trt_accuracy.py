# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score TensorRT engines on a dataset role with the task's shared evaluation (``EngineEvaluateRequest`` →
``EngineEvaluation``).

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.methods.measure import MeasureMethod
from khai.op.registry import register


@register(Method.TRT_ACCURACY)
class TrtAccuracy(MeasureMethod):
    """Run TensorRT engines on a dataset role and score their predictions."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "measure.trt_accuracy is designed, not built yet")
