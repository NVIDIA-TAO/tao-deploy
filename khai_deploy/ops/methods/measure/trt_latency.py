# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time TensorRT engines on the deploy worker's GPU (``EngineMeasureRequest`` → ``DeploymentCheck``).

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.methods.measure import MeasureMethod
from khai.op.registry import register


@register(Method.TRT_LATENCY)
class TrtLatency(MeasureMethod):
    """Time TensorRT engines: median and p95 latency, throughput and device memory."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "measure.trt_latency is designed, not built yet")
