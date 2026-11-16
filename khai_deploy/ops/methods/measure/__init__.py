# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""measure: (TensorRT engines, deployment target) → latency, memory or task metrics, on the target's GPU.

Methods (one file each, registered by name):

* ``trt_latency``   Time the engines: median and p95 latency, throughput, device memory.  (skeleton)
* ``trt_accuracy``  Run the engines on a dataset role and score them with the task's shared evaluation.  (skeleton)
"""
from khai_deploy.ops.methods.measure.trt_accuracy import TrtAccuracy
from khai_deploy.ops.methods.measure.trt_latency import TrtLatency

__all__ = ["TrtAccuracy", "TrtLatency"]
