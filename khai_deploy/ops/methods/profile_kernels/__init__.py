# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""profile_kernels: (compiled engine, layers) → the hardware counters of the layers' kernels.

Methods (one file each, registered by name):

* ``ncu``  Measure a TensorRT engine's kernels with Nsight Compute on the Job's GPU.
"""
from khai_deploy.ops.methods.profile_kernels.base import ProfileKernelsMethod
from khai_deploy.ops.methods.profile_kernels.ncu import Ncu

__all__ = ["Ncu", "ProfileKernelsMethod"]
