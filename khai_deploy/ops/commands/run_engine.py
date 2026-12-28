# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op run_engine``: a compiled engine and samples of input tensors -> every output tensor
(``run_engine.tensorrt``)."""
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.schema.components import Compiled
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module, Operation
from khai.core.errors import ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobArtifacts, JobContext
from khai_deploy.ops.commands.base import (
    chosen_method,
    command_parser,
    execute,
    staged_document,
    staged_file,
    write_document,
    written,
)
from khai_deploy.ops.commands.compile import REPORT as COMPILE_REPORT

TENSOR_SUFFIX = ".npy"
TENSOR_FOLDER, MANIFEST, REPORT = "outputs", "outputs.json", "run_engine.json"


def run_engine(argv: Sequence[str]) -> None:
    """``khai-op run_engine``: an engine and samples -> ``outputs/<sample>/<output>.npy``, ``outputs.json`` (the
    manifest naming them) and ``run_engine.json`` in ``--output``.
    """
    parser = command_parser(
        Operation.RUN_ENGINE,
        "Run a compiled TensorRT engine on samples of input tensors and keep every output. Writes "
        f"{TENSOR_FOLDER}/<sample>/<output>{TENSOR_SUFFIX}, {MANIFEST} (which names them) and {REPORT} into --output.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--compiled", type=Path, metavar="PATH",
                       help=f"A compile: the --output folder of khai-op compile, or its result ({COMPILE_REPORT})")
    given.add_argument("--request", type=Path, help="An EngineRunRequest (JSON); the options below go over it")
    parser.add_argument("--samples", type=Path, metavar="PATH",
                        help=f"The samples: a folder of <sample>/<input>{TENSOR_SUFFIX} files, or a JSON list of "
                             "{id, inputs: {<input>: file}}")
    parser.add_argument("--graph", help="The graph whose engine to run (needed when the compile has several)")
    args = parser.parse_args(argv)
    if args.compiled and not args.samples:
        parser.error("--compiled needs --samples")

    def run(context: JobContext) -> dict[str, Any]:
        """Run the engine and write its outputs; the ``EngineOutputs`` naming their manifest."""
        artifacts = context.artifacts
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            compiled, model = _compiled(args.compiled, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "compiled": compiled}
        if args.samples:
            request["samples"] = _samples(args.samples, artifacts)
        if args.graph:
            request["graph"] = args.graph
        result = chosen_method(Module.RUN_ENGINE, args).run(request, context)
        manifest = _written(artifacts.read_json(result["outputs"]), args.output, artifacts)
        write_document(manifest, args.output / MANIFEST)
        return {**result, "outputs": {"path": MANIFEST, "schema": result["outputs"]["schema"]}}

    execute(run, args.output, REPORT)


def _compiled(path: Path, artifacts: JobArtifacts) -> tuple[dict[str, Any], str]:
    """The ``Compiled`` of ``path`` (the folder of a compile or its result), its files staged, and the model it is
    of."""
    path = path / COMPILE_REPORT if path.is_dir() else path
    compiled = staged_document(path, "--compiled", artifacts)
    try:
        Compiled.check(compiled, "compile result")
        model = artifacts.read_json(compiled["engines"][0]["metadata"])["model"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--compiled {path}: {error}") from None
    return compiled, model


def _samples(path: Path, artifacts: JobArtifacts) -> list[dict[str, Any]]:
    """The request's ``samples``: the JSON list in ``path``, or a sample per folder in ``path``, with an input per
    ``.npy`` file in it.
    """
    if not path.is_dir():
        return staged_document(path, "--samples", artifacts, list)
    samples = []
    for folder in sorted(child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")):
        tensors = {file.name.removesuffix(TENSOR_SUFFIX): staged_file(file, ArtifactSchema.INPUT_TENSOR, artifacts)
                   for file in sorted(folder.glob(f"*{TENSOR_SUFFIX}"))}
        samples.append({"id": folder.name, "inputs": tensors})
    if not samples:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"--samples {path}: no <sample>/<input>{TENSOR_SUFFIX} files")
    return samples


def _written(manifest: Mapping[str, Any], output: Path, artifacts: JobArtifacts) -> dict[str, Any]:
    """Every output tensor of ``manifest`` written into ``output``; the manifest naming them there."""
    samples = []
    for sample in manifest["samples"]:
        names = _file_names([tensor["name"] for tensor in sample["outputs"]])
        samples.append({**sample, "outputs": [
            {**tensor, "file": written(tensor["file"], output, f"{TENSOR_FOLDER}/{sample['id']}/{name}", artifacts)}
            for tensor, name in zip(sample["outputs"], names)]})
    return {**manifest, "samples": samples}


def _file_names(outputs: Sequence[str]) -> list[str]:
    """A file name for each output tensor: its name, with ``_`` for what a file name cannot hold (an ONNX tensor name
    may have a ``/``), and its number too when that makes two alike.
    """
    plain = [re.sub(r"[^A-Za-z0-9_.-]", "_", name).lstrip(".") for name in outputs]
    if len(set(plain)) != len(plain) or "" in plain:
        plain = [f"{index}_{name}" for index, name in enumerate(plain)]
    return [name + TENSOR_SUFFIX for name in plain]
