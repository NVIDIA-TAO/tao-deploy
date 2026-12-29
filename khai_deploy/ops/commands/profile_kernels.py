# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op profile_kernels``: a compiled engine and some of its layers -> the hardware counters of their kernels
(``profile_kernels.ncu``)."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import Module, Operation
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobContext
from khai_deploy.ops.commands.base import chosen_method, command_parser, execute, staged_document, written
from khai_deploy.ops.commands.compile import REPORT as COMPILE_REPORT, staged_compiled

TRACE, REPORT = "counters.ncu-rep", "profile_kernels.json"


def profile_kernels(argv: Sequence[str]) -> None:
    """``khai-op profile_kernels``: an engine and layers -> ``profile_kernels.json`` (their kernels' counters) and
    ``counters.ncu-rep`` (ncu's report) in ``--output``.
    """
    parser = command_parser(
        Operation.PROFILE_KERNELS,
        "Read the hardware counters of the kernels of chosen layers of a compiled TensorRT engine with ncu, and say "
        f"whether compute, memory or latency limits each. Writes {REPORT} and {TRACE} into --output. Take the layers' "
        "names from profile_engine.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--compiled", type=Path, metavar="PATH",
                       help=f"A compile: the --output folder of khai-op compile, or its result ({COMPILE_REPORT})")
    given.add_argument("--request", type=Path, help="A KernelProfileRequest (JSON); the options below go over it")
    parser.add_argument("--layers", nargs="+", metavar="NAME", help="The layers, by TensorRT's names")
    parser.add_argument("--graph", help="The graph whose engine to profile (needed when the compile has several)")
    args = parser.parse_args(argv)
    if args.compiled and not args.layers:
        parser.error("--compiled needs --layers")

    def run(context: JobContext) -> dict[str, Any]:
        """Profile the kernels and write ncu's report; the ``KernelProfile`` naming it."""
        artifacts = context.artifacts
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            compiled, model = staged_compiled(args.compiled, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "compiled": compiled}
        if args.graph:
            request["graph"] = args.graph
        if args.layers:
            request["layers"] = args.layers
        result = chosen_method(Module.PROFILE_KERNELS, args).run(request, context)
        return {**result, "trace": written(result["trace"], args.output, TRACE, artifacts)}

    execute(run, args.output, REPORT)
