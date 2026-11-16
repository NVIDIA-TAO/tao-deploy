# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy gear's methods. Importing registers the built-in compile and measure methods."""
from khai_deploy.ops.methods import compile as compile_methods  # noqa: F401
from khai_deploy.ops.methods import measure as measure_methods  # noqa: F401
