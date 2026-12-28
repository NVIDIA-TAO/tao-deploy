# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy ops as commands: ``khai-op <operation> --...``, for a workflow step or a shell that has no Job.

A command does what the operation's Job does, with the same method: it stages the files it is given, runs the method and
writes the result into ``--output``, each file under a fixed name. Here the command is the host, so it resolves the
method and its params the way the host does for a Job (``khai.core.cv.resolved.method_choice``): from ``--values`` (what
``python -m khai.core.cv values`` prints) when given, else from khai's shipped defaults. The result names them.

The result document names the files written beside it as ``{"path": ..., "schema": ...}``. A request document's
references name their files by ``uri`` (``file://...``). The log goes to stderr, the result document also to stdout. A
failure prints its reason last and exits 2 when the input is at fault, else 1, as the Job does.
"""
import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from khai.core.cv.container import Exit
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.document import Document
from khai.core.cv.resolved import method_choice
from khai.core.cv.schema.components import PluginBuildRequest
from khai.core.cv.validation import PENDING_PREFIX
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module, Operation
from khai.core.errors import KhaiError, ValidationError
from khai.op import registry
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.resolved import MethodChoice, Resolved

LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
LIBRARY_OUTPUT, LOG_OUTPUT, BUILD_OUTPUT = "libplugins.so", "build.log", "build.json"


def build_plugin(argv: Sequence[str]) -> None:
    """``khai-op build_plugin``: source files -> ``libplugins.so``, ``build.log`` and ``build.json`` in ``--output``."""
    parser = argparse.ArgumentParser(
        prog=f"khai-op {Operation.BUILD_PLUGIN.value}",
        description="Build a TensorRT plugin library from CUDA C++ sources for this machine's GPU. Writes "
                    f"{LIBRARY_OUTPUT}, {LOG_OUTPUT} and {BUILD_OUTPUT} (the plugins it registers) into --output.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--sources", nargs="+", type=Path, metavar="PATH",
                       help="Source files, and folders whose files keep their paths below the folder")
    given.add_argument("--request", type=Path, help="A plugin build request (JSON) whose references are file:// URIs")
    parser.add_argument("--defines", type=Path, help="JSON object of macros to set, over the request's")
    parser.add_argument("--define", action="append", default=[], metavar="NAME[=VALUE]",
                        help="A macro to set, over --defines (without a value: 1)")
    _shared_options(parser)
    args = parser.parse_args(argv)

    def run(context: JobContext) -> dict[str, Any]:
        if args.request:
            request = _staged(_request(args.request, PluginBuildRequest), context.artifacts)
        else:
            request = {"schema_version": SCHEMA_VERSION, "sources": _sources(args.sources, context.artifacts)}
        defines = {**request.get("defines", {}), **(_json(args.defines, "--defines") if args.defines else {}),
                   **dict(_define(text) for text in args.define)}
        result = _method(Module.BUILD_PLUGIN, args.values).run({**request, "defines": defines}, context)
        files = {"library": LIBRARY_OUTPUT, "log": LOG_OUTPUT}
        return {**result, **{key: _written(result[key], args.output / name, context.artifacts)
                             for key, name in files.items()}}

    _main(run, args.output / BUILD_OUTPUT)


COMMANDS = {Operation.BUILD_PLUGIN.value: build_plugin}


def _shared_options(parser: argparse.ArgumentParser) -> None:
    """The options every deploy command has."""
    parser.add_argument("--output", required=True, type=Path, help="Folder for the results (made when missing)")
    parser.add_argument("--values", type=Path, help="The host-resolved decision values {options, scoring} "
                                                    "(python -m khai.core.cv values); default: khai's shipped defaults")


def _main(run: Callable[[JobContext], dict[str, Any]], report: Path) -> None:
    """Run ``run`` with a workspace of its own, write its result to ``report`` and print it; a typed failure ends the
    process with its reason on stderr.
    """
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stderr)
    try:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder) / "workspace"
            workspace.mkdir()
            result = run(JobContext(JobArtifacts(Path(folder) / "inputs", Path(folder) / "outputs"), workspace))
        with _replacing(report) as pending:
            pending.write_text(json.dumps(result, indent=2) + "\n")
    except KhaiError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        raise SystemExit(int(Exit.USAGE if error.code == ErrorCode.INVALID_ARGUMENTS else Exit.FAILED)) from None
    print(json.dumps(result, indent=2))


def _method(module: Module, values: Path | None) -> Any:
    """The method of ``module``, with its params: the ``--values`` file's, else the shipped defaults'."""
    if values is not None:
        choice = Resolved.of(_json(values, "--values")).method(module)
    else:
        choice = MethodChoice(**method_choice(load_defaults(), module))
    return registry.get(module, choice.name)(choice.params)


def _request(path: Path, model: type[Document]) -> dict[str, Any]:
    """The request document in ``path``, checked against ``model`` before any of its files is read."""
    try:
        return dict(model.check(_json(path, "--request"), f"--request {path}"))
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None


def _json(path: Path, option: str) -> dict[str, Any]:
    """The JSON object in ``path``; ``invalid_arguments`` naming ``option`` when it is none."""
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {path}: {error}") from None
    if not isinstance(value, dict):
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {path}: not a JSON object")
    return value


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
    return [{"path": name.as_posix(), "file": artifacts.put_file(file, ArtifactSchema.TRT_PLUGIN_SOURCE)}
            for name, file in found]


def _staged(value: Any, artifacts: JobArtifacts) -> Any:
    """``value`` with the file of every reference staged from its ``uri``; ``invalid_arguments`` for one that is not a
    file here, ``checksum_mismatch`` for one whose content is not the reference's.
    """
    if isinstance(value, Mapping) and {"uri", "sha256", "schema"} <= value.keys():
        uri = urlsplit(str(value["uri"]))
        path = Path(unquote(uri.path))
        if uri.scheme != "file" or not path.is_file():
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{value['uri']} is not a file here")
        staged = artifacts.put_file(path, value["schema"])
        if staged["sha256"] != value["sha256"]:
            raise KhaiError(ErrorCode.CHECKSUM_MISMATCH.value, f"{path} is not the file {value['sha256']}")
        return staged
    if isinstance(value, Mapping):
        return {key: _staged(child, artifacts) for key, child in value.items()}
    return [_staged(child, artifacts) for child in value] if isinstance(value, list) else value


def _written(reference: Mapping[str, str], path: Path, artifacts: JobArtifacts) -> dict[str, str]:
    """The file of ``reference`` written to ``path``; how the result document names it."""
    with _replacing(path) as pending:
        shutil.copyfile(artifacts.path(reference), pending)
    return {"path": path.name, "schema": reference["schema"]}


@contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """A file to write that takes ``path``'s place at the end of the block: never written in place (a loaded library
    keeps its bytes), and readable by whoever the umask lets read it, as the reader may be another account.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(PENDING_PREFIX + path.name)
    yield pending
    os.replace(pending, path)


__all__ = ["COMMANDS", "build_plugin"]
