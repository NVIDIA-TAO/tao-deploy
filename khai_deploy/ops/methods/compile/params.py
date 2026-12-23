# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``compile`` method params: how the deployment engine is built (shapes only; values: the method's
declared ``defaults``).
"""

from khai.core.cv.api import Document, Positive
from pydantic import Field, model_validator

from khai_deploy.engine import HardwareCompatibility, ShapeProfile


class BatchRange(Document):
    """The batch sizes an engine is built for: the smallest, the one it is tuned for and the largest."""

    min: Positive
    opt: Positive
    max: Positive

    @model_validator(mode="after")
    def _ordered(self) -> "BatchRange":
        """``min <= opt <= max``."""
        if not self.min <= self.opt <= self.max:
            raise ValueError("the batch range needs min <= opt <= max")
        return self

    def profile(self, shape: list[int]) -> ShapeProfile:
        """The optimization profile of an input whose first axis is the batch and the rest ``shape``."""
        return ShapeProfile(min=[self.min, *shape], opt=[self.opt, *shape], max=[self.max, *shape])


class TensorRT(Document):
    """TensorRT engine build: the builder workspace and optimization level, the batch range of the dynamic
    batch axis (the only dynamic axis an engine takes), where else the engine may run, whether a timing
    cache is kept, and whether a deployment precision other than the export's fails the build. A quantized
    export is built strongly typed (the graph's types decide each layer's precision); an unquantized one in
    FP32, or lowered to FP16 by the builder when the deployment asks for FP16 and ``strict_precision`` is
    false.
    """

    workspace_mb: Positive  # builder workspace
    optimization_level: int = Field(ge=0, le=5)  # TensorRT's builder optimization level
    batch: BatchRange  # fallback when export.json names no "batch" dimension
    hardware_compatibility: HardwareCompatibility
    timing_cache: bool  # keep the build's timing cache (and reuse the request's)
    strict_precision: bool  # true: Deployment.precision unlike the export's precision fails the build
