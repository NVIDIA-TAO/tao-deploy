# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy ops' CUDA layer, through pycuda (the driver API): the context a Job runs in
(``context``) and the hardware profile of the GPU it holds (``hardware``). Device buffers, streams and
events for running engines land with the engine runner.

pycuda is loaded when a method needs it, never at import, and ``pycuda.autoinit`` is never used: a
Job pushes the device's primary context (the one TensorRT's CUDA runtime uses too) and pops it.
"""
