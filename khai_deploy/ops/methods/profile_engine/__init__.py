# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""profile_engine: (compiled engine, stages of its nodes) → the GPU time of each layer and stage.

Methods (one file each, registered by name):

* ``nsys``  Trace a TensorRT engine's kernels with Nsight Systems on the Job's GPU.
"""
from khai_deploy.ops.methods.profile_engine.base import ProfileEngineMethod
from khai_deploy.ops.methods.profile_engine.nsys import Nsys

__all__ = ["Nsys", "ProfileEngineMethod"]
