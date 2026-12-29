# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op measure``: compiled engines -> their latency, throughput and memory on this GPU (``measure.trt_latency``).

One call measures one compile. To compare two, call it for each in turn, several times (A, B, A, B, ...), so that a
drift of the GPU's clock or temperature reaches both.
"""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import Module, Operation
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobContext
from khai_deploy.ops.commands.base import chosen_method, command_parser, execute, read_json, staged_document
from khai_deploy.ops.commands.compile import HERE, REPORT as COMPILE_REPORT, staged_compiled

REPORT = "measure.json"


def measure(argv: Sequence[str]) -> None:
    """``khai-op measure``: engines -> ``measure.json`` (the ``DeploymentCheck``) in ``--output``."""
    parser = command_parser(
        Operation.MEASURE,
        "Time compiled TensorRT engines on this machine's GPU: median, p95 and p99 latency, throughput, device memory, "
        "and the GPU clock and power mode they were taken at. "
        f"Writes {REPORT} into --output. A guard that does not hold is not a failure: it is the result's holds.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--compiled", type=Path, metavar="PATH",
                       help=f"A compile: the --output folder of khai-op compile, or its result ({COMPILE_REPORT})")
    given.add_argument("--request", type=Path, help="An EngineMeasureRequest (JSON); the options below go over it")
    parser.add_argument("--graphs", nargs="*", metavar="NAME", help="The graphs to time (default: every graph)")
    parser.add_argument("--guards", type=Path,
                        help='JSON list of limits: {"task": "system", "metric": "latency_ms", "max": 33.0}')
    parser.add_argument("--deployment", type=Path,
                        help="JSON object: device, runtime, precision, batch (default: this machine's GPU)")
    args = parser.parse_args(argv)

    def run(context: JobContext) -> dict[str, Any]:
        """Time the engines; the ``DeploymentCheck``."""
        artifacts = context.artifacts
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            compiled, model = staged_compiled(args.compiled, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "compiled": compiled, "deployment": HERE}
        if args.graphs:
            request["graphs"] = args.graphs
        if args.guards:
            request["guards"] = read_json(args.guards, "--guards", list)
        if args.deployment:
            request["deployment"] = read_json(args.deployment, "--deployment")
        return chosen_method(Module.MEASURE, args).run(request, context)

    execute(run, args.output, REPORT)
