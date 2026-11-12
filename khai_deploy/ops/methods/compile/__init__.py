# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""compile: (exported model, deployment target) → deployment engine.

Methods (one file each, registered by name):

* ``tensorrt``  Build a TensorRT engine for the deployment precision and batch.  (skeleton)

Planned, add one file each when needed:

* ``onnxruntime`` (ONNX Runtime session)
"""
from khai_deploy.ops.methods.compile.base import CompileMethod
from khai_deploy.ops.methods.compile.tensorrt import TensorRT

__all__ = ["CompileMethod", "TensorRT"]
