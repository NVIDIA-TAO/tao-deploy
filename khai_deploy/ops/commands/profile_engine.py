# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op profile_engine``: a compiled engine -> the GPU time of each of its layers, and of each stage of the model
(``profile_engine.nsys``)."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import Module, Operation
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobContext
from khai_deploy.ops.commands.base import (
    chosen_method,
    command_parser,
    execute,
    read_json,
    staged_document,
    written,
)
from khai_deploy.ops.commands.compile import REPORT as COMPILE_REPORT, staged_compiled

PROFILE, TRACE, REPORT = "profile.json", "trace.nsys-rep", "profile_engine.json"


def profile_engine(argv: Sequence[str]) -> None:
    """``khai-op profile_engine``: an engine -> ``profile.json`` (every layer), ``trace.nsys-rep`` (nsys's report) and
    ``profile_engine.json`` (the totals, the stages, the slowest layers) in ``--output``.
    """
    parser = command_parser(
        Operation.PROFILE_ENGINE,
        "Find where a compiled TensorRT engine's GPU time goes, per layer and per stage of the model, from an nsys "
        "trace. "
        f"Writes {PROFILE} (every layer), {TRACE} and {REPORT} into --output. For how long a run takes, use measure.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--compiled", type=Path, metavar="PATH",
                       help=f"A compile: the --output folder of khai-op compile, or its result ({COMPILE_REPORT})")
    given.add_argument("--request", type=Path, help="An EngineProfileRequest (JSON); the options below go over it")
    parser.add_argument("--graph", help="The graph whose engine to profile (needed when the compile has several)")
    parser.add_argument("--stages", type=Path,
                        help='JSON list of the model\'s stages: {"stage": "feature", "nodes": ["/feature/*"]}, a node '
                             "an ONNX node's name or a pattern with *")
    args = parser.parse_args(argv)

    def run(context: JobContext) -> dict[str, Any]:
        """Profile the engine and write the profile and the trace; the ``EngineProfile`` naming them."""
        artifacts = context.artifacts
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            compiled, model = staged_compiled(args.compiled, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "compiled": compiled}
        if args.graph:
            request["graph"] = args.graph
        if args.stages:
            request["stages"] = read_json(args.stages, "--stages", list)
        result = chosen_method(Module.PROFILE_ENGINE, args).run(request, context)
        return {**result, "profile": written(result["profile"], args.output, PROFILE, artifacts),
                "trace": written(result["trace"], args.output, TRACE, artifacts)}

    execute(run, args.output, REPORT)
