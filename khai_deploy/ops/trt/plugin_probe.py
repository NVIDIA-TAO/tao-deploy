# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What one TensorRT plugin library registers, alone: run as ``python -m khai_deploy.ops.trt.plugin_probe <library>``
in a fresh process (``ops.trt.plugins``), it loads the library the way ``trtexec --staticPlugins`` does and prints the
plugins it added to TensorRT's plugin registry as JSON: ``[[name, version, namespace], ...]``.

A fresh process holds only what TensorRT registers by itself, so every plugin the library registers is new there, even
one whose name a TensorRT plugin or another library also uses (in the process that loads them all, TensorRT keeps the
first registration and drops a later one without a word). A library TensorRT cannot load exits non-zero with the
loader's message on stderr. What the library itself prints while it loads goes to stderr too, so stdout holds the JSON
alone.
"""
import ctypes
import json
import os
import sys
from typing import Optional

from khai_deploy.ops.trt import runtime


def registered(trt) -> set[tuple[str, str, str]]:
    """The plugins TensorRT's registry holds: ``(name, version, namespace)`` of every creator."""
    registry = trt.get_plugin_registry()
    creators = registry.all_creators if hasattr(registry, "all_creators") else registry.plugin_creator_list
    return {(creator.name, creator.plugin_version, creator.plugin_namespace) for creator in creators}


def main(argv: Optional[list[str]] = None) -> int:
    """Print the plugins the library ``argv[0]`` registers; 2 for a wrong call, 1 when it cannot be loaded."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m khai_deploy.ops.trt.plugin_probe <plugin library>", file=sys.stderr)
        return 2
    trt = runtime.tensorrt()
    before = registered(trt)
    answer = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    try:
        ctypes.CDLL(args[0], mode=ctypes.RTLD_GLOBAL)
    except OSError as error:
        print(str(error), file=sys.stderr)
        return 1
    with answer:
        print(json.dumps(sorted(registered(trt) - before)), file=answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
