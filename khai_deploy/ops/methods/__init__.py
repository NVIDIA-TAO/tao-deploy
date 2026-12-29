# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy gear's methods. Importing registers the built-in compile, measure, run_engine,
build_plugin, profile_engine and profile_kernels methods."""
from khai_deploy.ops.methods import build_plugin as build_plugin_methods  # noqa: F401
from khai_deploy.ops.methods import compile as compile_methods  # noqa: F401
from khai_deploy.ops.methods import measure as measure_methods  # noqa: F401
from khai_deploy.ops.methods import profile_engine as profile_engine_methods  # noqa: F401
from khai_deploy.ops.methods import profile_kernels as profile_kernels_methods  # noqa: F401
from khai_deploy.ops.methods import run_engine as run_engine_methods  # noqa: F401
