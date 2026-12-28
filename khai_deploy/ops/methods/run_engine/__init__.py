# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run_engine: (compiled engine, samples of input tensors) → every output tensor, as it came out.

Methods (one file each, registered by name):

* ``tensorrt``  Run a TensorRT engine on each sample on the Job's GPU.
"""
from khai_deploy.ops.methods.run_engine.base import RunEngineMethod
from khai_deploy.ops.methods.run_engine.tensorrt import TensorRT

__all__ = ["RunEngineMethod", "TensorRT"]
