# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What every deploy command shares: its options, its method, the files it stages and the files it writes.

Here the command is the host, so it resolves the method and its params the way the host does for a Job
(``khai.core.cv.resolved.method_choice``): from ``--values`` (what ``python -m khai.core.cv values`` prints) when given,
else from khai's shipped defaults, with ``--params`` and ``--param`` on top. The result names them.
"""
import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from khai.core.cv.container import Exit
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.resolved import method_choice
from khai.core.cv.validation import PENDING_PREFIX, file_sha256
from khai.core.cv.vocab import ErrorCode, Module, Operation
from khai.core.errors import KhaiError, ValidationError
from khai.op import registry
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.resolved import Resolved

EXITS = {ErrorCode.INVALID_ARGUMENTS.value: Exit.USAGE, ErrorCode.NOT_IMPLEMENTED.value: Exit.NOT_IMPLEMENTED}
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
CHECKPOINT = "checkpoint"  # the field that says which checkpoint a model came from: no deploy op reads that file


def command_parser(operation: Operation, description: str) -> argparse.ArgumentParser:
    """The parser of ``khai-op <operation>``, with the options every deploy command has."""
    parser = argparse.ArgumentParser(prog=f"khai-op {operation.value}", description=description)
    parser.add_argument("--output", required=True, type=Path, help="Folder for the results (made when missing)")
    parser.add_argument("--params", type=Path, help="JSON object of method params to change")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="A method param to change, over --params (VALUE: JSON, or plain text)")
    parser.add_argument("--values", type=Path, help="The host-resolved decision values {options, scoring} "
                                                    "(python -m khai.core.cv values); default: khai's shipped defaults")
    return parser


def execute(run: Callable[[JobContext], dict[str, Any]], output: Path, report: str) -> None:
    """Run ``run`` with a workspace of its own, write its result to ``report`` in ``output`` and print it; a typed
    failure ends the process with its reason on stderr and the exit code of the Job (``Exit``).
    """
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stderr)
    try:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder) / "workspace"
            workspace.mkdir()
            result = run(JobContext(JobArtifacts(Path(folder) / "inputs", Path(folder) / "outputs"), workspace))
        write_document(result, output / report)
    except KhaiError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        raise SystemExit(int(EXITS.get(str(error.code), Exit.FAILED))) from None
    print(json.dumps(result, indent=2))


def chosen_method(module: Module, args: argparse.Namespace) -> Any:
    """The method of ``module`` with its params: the ``--values`` file's, else the shipped defaults', with ``--params``
    and ``--param`` on top (a nested object changes only the keys it has).
    """
    defaults = load_defaults()
    if args.values is not None:
        choice = Resolved.of(read_json(args.values, "--values")).method(module)
        defaults = {"methods": {module.value: {"default": choice.name, choice.name: dict(choice.params)}}}
    params = read_json(args.params, "--params") if args.params else {}
    for text in args.param:
        name, equals, value = text.partition("=")
        if not equals:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--param {text}: expected NAME=VALUE")
        params[name] = _value(value)
    choice = method_choice(defaults, module, {"method": {"params": params}})
    return registry.get(module, choice["name"])(choice["params"])


def _value(text: str) -> Any:
    """A param's value: JSON (``5``, ``true``, ``{"min": 1}``), else the text itself (``c++20``)."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def read_json(path: Path, option: str, kind: type = dict) -> Any:
    """The JSON object (or ``kind``: ``list``) in ``path``; ``invalid_arguments`` naming ``option`` when it is none."""
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {path}: {error}") from None
    if not isinstance(value, kind):
        wanted = "list" if kind is list else "object"
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {path}: not a JSON {wanted}")
    return value


# --- Files in ------------------------------------------------------------------------------------------------------


def staged_document(path: Path, option: str, artifacts: JobArtifacts, kind: type = dict) -> Any:
    """The JSON document in ``path`` with every file it names staged (``_staged``)."""
    return _staged(read_json(path, option, kind), path.parent, artifacts)


def staged_file(path: Path, schema: str, artifacts: JobArtifacts) -> dict[str, str]:
    """``path`` staged by digest as the host stages a Job's inputs (linked, or copied across file systems); its
    reference. ``invalid_arguments`` when it is not a file here.
    """
    if not path.is_file():
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{path} is not a file here")
    source, sha = path.resolve(), file_sha256(path)
    target = artifacts.inputs / sha
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    return {"uri": target.as_uri(), "sha256": sha, "schema": str(schema)}


def _staged(value: Any, folder: Path, artifacts: JobArtifacts) -> Any:
    """``value`` with every file it names staged: a reference's at its ``uri`` (``checksum_mismatch`` when its content
    is another), ``{"path", "schema"}`` below ``folder``. A ``checkpoint`` stays as it is.
    """
    if isinstance(value, list):
        return [_staged(child, folder, artifacts) for child in value]
    if not isinstance(value, Mapping):
        return value
    if value.keys() == {"path", "schema"}:
        return staged_file(folder / str(value["path"]), value["schema"], artifacts)
    if {"uri", "sha256", "schema"} <= value.keys():
        uri = urlsplit(str(value["uri"]))
        if uri.scheme != "file":
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{value['uri']} is not a file here")
        reference = staged_file(Path(unquote(uri.path)), value["schema"], artifacts)
        if reference["sha256"] != value["sha256"]:
            raise KhaiError(ErrorCode.CHECKSUM_MISMATCH.value,
                            f"{unquote(uri.path)} is not the file {value['sha256']}")
        return reference
    return {key: child if key == CHECKPOINT else _staged(child, folder, artifacts) for key, child in value.items()}


# --- Files out -----------------------------------------------------------------------------------------------------


def written(reference: Mapping[str, str], output: Path, name: str, artifacts: JobArtifacts) -> dict[str, str]:
    """The file of ``reference`` written to ``name`` below ``output``; how a document in ``output`` names it."""
    with _replacing(output / name) as pending:
        shutil.copyfile(artifacts.path(reference), pending)
    return {"path": name, "schema": reference["schema"]}


def write_document(value: Mapping[str, Any], path: Path) -> None:
    """``value`` written to ``path`` as JSON."""
    with _replacing(path) as pending:
        pending.write_text(json.dumps(value, indent=2) + "\n")


@contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """A file to write that takes ``path``'s place at the end of the block: never written in place (a loaded library
    keeps its bytes), and readable by whoever the umask lets read it, as the reader may be another account.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(PENDING_PREFIX + path.name)
    try:
        yield pending
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
