# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op compile``: an export -> a TensorRT engine per graph (``compile.tensorrt``)."""
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.schema.components import Compiled
from khai.core.cv.schema.export import EXPORT_SCHEMA, ExportMetadata, parse_export_metadata
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module, Operation, Runtime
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

EXPORT_FILE = OutputFile.EXPORT_METADATA.value  # in the folder of an export
TIMING_CACHE, PLUGIN_FOLDER, REPORT = "timing_cache.bin", "plugins", "compile.json"
HERE = {"device": "local", "runtime": Runtime.TENSORRT.value}  # the engines are for this machine's GPU


def compile_engines(argv: Sequence[str]) -> None:
    """``khai-op compile``: an export -> each graph's ``<graph>.engine`` and ``<graph>.engine.json``, the timing cache,
    the plugin libraries the engines need and ``compile.json`` in ``--output``.
    """
    parser = command_parser(
        Operation.COMPILE,
        "Build a TensorRT engine from each graph of an export, on this machine's GPU. Writes <graph>.engine and "
        f"<graph>.engine.json, {TIMING_CACHE}, the plugin libraries the engines need and {REPORT} into --output.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--exported", type=Path, metavar="PATH",
                       help=f"An export: its folder, its {EXPORT_FILE}, or the export step's result (JSON)")
    given.add_argument("--request", type=Path, help="A CompileRequest (JSON); the options below go over it")
    parser.add_argument("--plugins", nargs="*", type=Path, metavar="LIBRARY",
                        help="TensorRT plugin libraries (.so) the graphs need, loaded in this order")
    parser.add_argument("--graphs", nargs="*", metavar="NAME", help="The graphs to build (default: every graph)")
    parser.add_argument("--timing-cache", type=Path, help="The timing cache of an earlier build, to reuse")
    parser.add_argument("--deployment", type=Path,
                        help="JSON object: device, runtime, precision, batch (default: this machine's GPU)")
    args = parser.parse_args(argv)

    def run(context: JobContext) -> dict[str, Any]:
        """Build the engines and write them; the ``Compiled`` naming every file."""
        artifacts = context.artifacts
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            exported, model = _exported(args.exported, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "exported": exported, "deployment": HERE}
        if args.plugins:
            request["plugins"] = [staged_file(path, ArtifactSchema.TRT_PLUGIN_LIBRARY, artifacts)
                                  for path in args.plugins]
        if args.graphs:
            request["graphs"] = args.graphs
        if args.timing_cache:
            request["timing_cache"] = staged_file(args.timing_cache, ArtifactSchema.TIMING_CACHE, artifacts)
        if args.deployment:
            request["deployment"] = read_json(args.deployment, "--deployment")
        result = chosen_method(Module.COMPILE, args).run(request, context)
        return _written(result, args.output, artifacts)

    execute(run, args.output, REPORT)


def staged_compiled(path: Path, artifacts: JobArtifacts) -> tuple[dict[str, Any], str]:
    """The ``Compiled`` of ``path`` (the folder of a compile or its result), its files staged, and the model it is of:
    the ``--compiled`` of the commands that take engines.
    """
    path = path / REPORT if path.is_dir() else path
    compiled = staged_document(path, "--compiled", artifacts)
    try:
        Compiled.check(compiled, "compile result")
        model = artifacts.read_json(compiled["engines"][0]["metadata"])["model"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--compiled {path}: {error}") from None
    return compiled, model


def _exported(path: Path, artifacts: JobArtifacts) -> tuple[dict[str, Any], str]:
    """The ``Exported`` of ``path`` (an export's folder, its ``export.json`` or an ``Exported`` document), its files
    staged, and the model it is of.
    """
    path = path / EXPORT_FILE if path.is_dir() else path
    document = read_json(path, "--exported")
    if document.get("schema") != EXPORT_SCHEMA:
        exported = staged_document(path, "--exported", artifacts)
        reference = exported.get("metadata")
        if not isinstance(reference, Mapping) or "sha256" not in reference:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"--exported {path}: neither an {EXPORT_FILE} nor an export step's result")
        return exported, _metadata(lambda: artifacts.read_json(reference), path).model
    metadata, folder = _metadata(lambda: document, path), path.parent
    listed = [(entry, ArtifactSchema.EXPORT_SIDECAR) for entry in metadata.sidecars]
    for graph in metadata.graphs:
        listed += [(graph.file, ArtifactSchema.ONNX_MODEL),
                   *((entry, ArtifactSchema.ONNX_DATA) for entry in graph.external_data)]
    return {"schema_version": SCHEMA_VERSION, "metadata": staged_file(path, ArtifactSchema.EXPORT_METADATA, artifacts),
            "files": [staged_file(folder / entry.path, schema, artifacts) for entry, schema in listed],
            "provenance": {}}, metadata.model


def _metadata(read: Callable[[], Any], path: Path) -> ExportMetadata:
    """What ``read`` reads as ``export.json``; ``invalid_arguments`` when it is not one."""
    try:
        return parse_export_metadata(read())
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--exported {path}: {error}") from None


def _written(result: Mapping[str, Any], output: Path, artifacts: JobArtifacts) -> dict[str, Any]:
    """The files of a ``Compiled`` written into ``output``; the ``Compiled`` naming them there. The plugin libraries are
    among them: whoever loads the engines loads those first.
    """
    engines = [{"graph": entry["graph"],
                "engine": written(entry["engine"], output, f"{entry['graph']}.engine", artifacts),
                "metadata": written(entry["metadata"], output, f"{entry['graph']}.engine.json", artifacts)}
               for entry in result["engines"]]
    cache = result.get("timing_cache")
    return {**result, "engines": engines,
            "timing_cache": written(cache, output, TIMING_CACHE, artifacts) if cache else None,
            "plugins": [written(library, output, f"{PLUGIN_FOLDER}/{library['sha256'][:12]}.so", artifacts)
                        for library in result.get("plugins") or []]}
