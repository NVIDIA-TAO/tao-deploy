# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op build_plugin``: CUDA C++ source files -> a TensorRT plugin library (``build_plugin.nvcc``)."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module, Operation
from khai.core.errors import ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobArtifacts, JobContext
from khai_deploy.ops.commands.base import (
    chosen_method,
    command_parser,
    execute,
    read_json,
    staged_document,
    staged_file,
    written,
)

LIBRARY, LOG, REPORT = "libplugins.so", "build.log", "build.json"


def build_plugin(argv: Sequence[str]) -> None:
    """``khai-op build_plugin``: source files -> ``libplugins.so``, ``build.log`` and ``build.json`` in ``--output``."""
    parser = command_parser(
        Operation.BUILD_PLUGIN,
        "Build a TensorRT plugin library from CUDA C++ sources for this machine's GPU. Writes "
        f"{LIBRARY}, {LOG} and {REPORT} (the plugins it registers) into --output.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--sources", nargs="+", type=Path, metavar="PATH",
                       help="Source files, and folders whose files keep their paths below the folder")
    given.add_argument("--request", type=Path, help="A PluginBuildRequest (JSON)")
    parser.add_argument("--defines", type=Path, help="JSON object of macros to set, over the request's")
    parser.add_argument("--define", action="append", default=[], metavar="NAME[=VALUE]",
                        help="A macro to set, over --defines (without a value: 1)")
    args = parser.parse_args(argv)

    def run(context: JobContext) -> dict[str, Any]:
        """Build the library and write it and the compiler's log; the ``PluginBuild`` naming both."""
        artifacts = context.artifacts
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            request = {"schema_version": SCHEMA_VERSION, "sources": _sources(args.sources, artifacts)}
        macros = {**(read_json(args.defines, "--defines") if args.defines else {}),
                  **dict(_define(text) for text in args.define)}
        if macros:
            earlier = request.get("defines") or {}
            if not isinstance(earlier, Mapping):
                raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                      f"--request {args.request}: defines: not an object")
            request["defines"] = {**earlier, **macros}
        result = chosen_method(Module.BUILD_PLUGIN, args).run(request, context)
        return {**result, "library": written(result["library"], args.output, LIBRARY, artifacts),
                "log": written(result["log"], args.output, LOG, artifacts)}

    execute(run, args.output, REPORT)


def _define(text: str) -> tuple[str, str]:
    """``NAME[=VALUE]`` as a macro; without a value it is 1, as for a compiler."""
    name, equals, value = text.partition("=")
    return name, value if equals else "1"


def _sources(paths: Sequence[Path], artifacts: JobArtifacts) -> list[dict[str, Any]]:
    """The request's ``sources`` for ``paths``: a file under its name, a folder's files (hidden ones left out) under
    their paths below it.
    """
    found = []
    for path in paths:
        if path.is_dir():
            files = [(file.relative_to(path), file) for file in sorted(path.rglob("*")) if file.is_file()]
            found += [(name, file) for name, file in files if not any(part.startswith(".") for part in name.parts)]
        elif path.is_file():
            found.append((Path(path.name), path))
        else:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--sources {path}: no such file or folder")
    return [{"path": name.as_posix(), "file": staged_file(file, ArtifactSchema.TRT_PLUGIN_SOURCE, artifacts)}
            for name, file in found]
