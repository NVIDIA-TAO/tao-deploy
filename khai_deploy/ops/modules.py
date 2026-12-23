# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The name of the deploy stack's module, listed nowhere in tao-khai. A module is declared
by the base class of its methods (``ops/methods/compile/base.py``) and described under
``capabilities.methods`` as ``<module>.<method>``; ``measure`` is tao-khai's own base
(``khai.op.methods.measure``).
"""

from khai.core.cv.api import Name


class Module(Name):
    """A module this stack's methods declare."""

    COMPILE = "compile"  # deployment engine (TensorRT)
