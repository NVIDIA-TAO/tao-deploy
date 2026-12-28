# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""build_plugin: (source files of custom layers) → a plugin library that ``compile`` loads.

Methods (one file each, registered by name):

* ``nvcc``  Build a TensorRT plugin library for the Job's GPU, against the container's own TensorRT.
"""
from khai_deploy.ops.methods.build_plugin.base import BuildPluginMethod
from khai_deploy.ops.methods.build_plugin.nvcc import Nvcc

__all__ = ["BuildPluginMethod", "Nvcc"]
