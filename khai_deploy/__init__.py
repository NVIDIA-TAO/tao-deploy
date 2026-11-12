# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai-deploy: the deploy part of the KHAI model gear — its rules (step builders for the host) and
its ops (the compile methods and the deploy stack plug-in for the operation container)."""
from importlib.metadata import version

__version__ = version("khai-deploy")   # the installed khai-deploy distribution's version
