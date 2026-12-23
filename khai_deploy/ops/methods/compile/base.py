# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The compile interface every compile method implements."""
from collections.abc import Mapping
from typing import Any

from khai.op.api import Method

from khai_deploy.ops.modules import Module


class CompileMethod(Method):
    """(exported model, deployment target) → deployment engine."""

    module = Module.COMPILE
    operations = ("compile",)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The deployment engine for ``request``; every compile method implements it."""
        raise NotImplementedError
