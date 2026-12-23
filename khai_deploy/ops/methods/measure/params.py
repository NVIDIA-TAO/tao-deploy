# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``measure`` method params: how the TensorRT engines are measured on the deploy worker's GPU (shapes
only; values: the method's declared ``defaults``). The container-GPU measure belongs to the model
stack.
"""

from khai.core.cv.api import Document, Positive, Text


class TrtLatency(Document):
    """Timing a TensorRT engine on the deploy worker's GPU: untimed warm-up runs, then timed runs (CUDA
    events) at ``batch``; ``use_samples`` feeds samples of the request's dataset instead of inputs of the
    engine's shapes and types.
    """

    warmup_runs: Positive  # untimed runs first
    timed_runs: Positive  # runs timed: median, p95, throughput
    batch: Positive
    use_samples: bool
    combine: Text  # "sum", or the name of one timed graph


class TrtAccuracy(Document):
    """Scoring a TensorRT engine: run it on the request's dataset, ``batch`` samples at a time, and score
    the predictions with the task's shared evaluation.
    """

    batch: Positive
