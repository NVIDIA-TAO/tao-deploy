# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy ops' TensorRT layer: loading TensorRT and routing its log (``runtime``). The engine
builder, the engine inspector and the engine runner land with the compile and measure methods.

Only API that TensorRT 10.3 (Jetson, L4T) already has is used; newer API is probed with ``hasattr``.
"""
