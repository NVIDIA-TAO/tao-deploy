# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A TensorRT engine build with ``trtexec``, the builder tool the deploy image's TensorRT ships.

``command`` is the whole decision: the ``trtexec`` arguments of one build, from the graph's inputs as
``export.json`` lists them (``khai.core.cv.schema.export``), the batch range of its dynamic batch
dimension, the precision typing, the builder workspace and the timing cache. It reads and runs nothing.
``find`` locates the tool; ``run`` executes a command inside the Job: the tool's output goes to a log
file, the Job's progress ticks while it runs (so its cancel file or deadline stops the build) and a
failed build raises with the tool's last lines.
"""
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.api import ErrorCode, Name
from khai.core.cv.api import CapabilityError, KhaiError, ValidationError
from khai.op.api import Update, current

from khai_deploy.engine import HardwareCompatibility

TOOL = "trtexec"
PHASE = "compile"                    # the progress phase of a running build
PROFILES = ("min", "opt", "max")     # the shapes of an optimization profile, in trtexec's argument order
TOOL_OPTIMIZATION_LEVEL = 3          # trtexec's own builder optimization level: only another one is passed
COMPATIBILITY_LEVELS = {HardwareCompatibility.AMPERE_PLUS.value: "ampere+"}   # none: trtexec's own, not passed
WAIT_S = 1.0                         # one wait on the tool; the Job's progress ticks between waits
STOP_GRACE_S = 10.0                  # a stopped build may end on its own this long, then it is killed
KEPT_LINES = 20                      # the tool's last lines a failed build quotes


class Typing(Name):
    """How TensorRT decides the precision of each layer of a build."""

    FLOAT32 = "fp32"                 # the builder's own: every layer in FP32 (an unquantized export)
    LOWERED_FP16 = "fp16"            # the builder may run layers of an FP32 graph in FP16
    GRAPH = "strongly_typed"         # the graph's own types decide (a quantized export: FP16 cast or Q/DQ)


TYPING_FLAGS = {Typing.FLOAT32: (), Typing.LOWERED_FP16: ("--fp16",), Typing.GRAPH: ("--stronglyTyped",)}


@dataclass(frozen=True)
class EngineFiles:
    """The files of one build: the ONNX graph, the engine to write, the timing cache the build reads (when
    the file exists) and updates (``None``: no timing cache) and the plugin libraries the export ships.
    """

    onnx: Path
    engine: Path
    timing_cache: Path | None
    plugins: tuple[Path, ...] = ()


@dataclass(frozen=True)
class BuildOptions:
    """How one engine is built: the GPU ordinal, the builder workspace in MiB, the ``{"min", "opt", "max"}``
    batch sizes of the dynamic batch dimension, the precision typing, the builder optimization level and the
    hardware compatibility (``HardwareCompatibility``).
    """

    device: int
    workspace_mb: int
    batch: Mapping[str, int]
    typing: Typing
    optimization_level: int
    hardware_compatibility: str
    constraints: tuple[Mapping[str, Any], ...] = ()   # the export's layer/tensor precision constraints


@dataclass(frozen=True)
class EngineBuild:
    """One build: the tool, its files, the graph's inputs (``export.json``: ``name`` and ``shape``, an int per
    static dimension and a name per dynamic one) and the build options.
    """

    executable: str
    files: EngineFiles
    inputs: Sequence[Mapping[str, Any]]
    options: BuildOptions
    outputs: Sequence[Mapping[str, Any]] = ()


def command(build: EngineBuild) -> list[str]:
    """The ``trtexec`` arguments of ``build``: the graph and the engine, no inference after the build, the
    device and workspace, the optimization profile of every input with a dynamic batch, the precision typing,
    the timing cache, and the optimization level and hardware compatibility when they are not the tool's own.
    ``ValidationError`` (``invalid_settings``) for an input with a dynamic dimension other than the batch.
    """
    files, options = build.files, build.options
    arguments = [build.executable, f"--onnx={files.onnx}", f"--saveEngine={files.engine}", "--skipInference",
                 f"--device={options.device}", f"--memPoolSize=workspace:{options.workspace_mb}"]
    arguments += shape_arguments(build.inputs, options.batch)
    arguments += TYPING_FLAGS[options.typing]
    arguments += [f"--plugins={path}" for path in files.plugins]
    arguments += constraint_arguments(options.constraints, build.inputs, build.outputs)
    if files.timing_cache is not None:
        arguments.append(f"--timingCacheFile={files.timing_cache}")
    if options.optimization_level != TOOL_OPTIMIZATION_LEVEL:
        arguments.append(f"--builderOptimizationLevel={options.optimization_level}")
    if options.hardware_compatibility in COMPATIBILITY_LEVELS:
        arguments.append(f"--hardwareCompatibilityLevel={COMPATIBILITY_LEVELS[options.hardware_compatibility]}")
    return arguments


def dynamic_inputs(inputs: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The inputs whose batch (first) dimension is dynamic; ``ValidationError`` (``invalid_settings``) for an
    input with any other dynamic dimension: an engine takes a dynamic batch only.
    """
    dynamic = []
    for tensor in inputs:
        batch, *rest = tensor["shape"]
        if any(not isinstance(size, int) for size in rest):
            raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                                  f"Only the batch dimension may be dynamic: input {tensor['name']} has shape "
                                  f"{list(tensor['shape'])}")
        if not isinstance(batch, int):
            dynamic.append(tensor)
    return dynamic


def shape_arguments(inputs: Sequence[Mapping[str, Any]], batch: Mapping[str, int]) -> list[str]:
    """``--minShapes``, ``--optShapes`` and ``--maxShapes`` over the inputs with a dynamic batch, each at
    ``batch``'s size for that profile; none when every input is static.
    """
    dynamic = dynamic_inputs(inputs)
    if not dynamic:
        return []
    return [f"--{profile}Shapes=" + ",".join(_shape(tensor, batch[profile]) for tensor in dynamic)
            for profile in PROFILES]


def _shape(tensor: Mapping[str, Any], batch: int) -> str:
    """``<name>:<batch>x<dim>x...`` of ``tensor`` at ``batch``."""
    return tensor["name"] + ":" + "x".join(str(size) for size in (batch, *tensor["shape"][1:]))


def constraint_arguments(constraints: Sequence[Mapping[str, Any]], inputs: Sequence[Mapping[str, Any]],
                         outputs: Sequence[Mapping[str, Any]]) -> list[str]:
    """The arguments of the export's precision constraints: ``--precisionConstraints=obey`` with each layer
    pattern's ``--layerPrecisions`` spec and each matched input/output tensor's ``--*IOFormats`` spec.
    ``invalid_settings`` for a tensor constraint that names no graph input or output.
    """
    if not constraints:
        return []
    io = {tensor["name"]: "inputIOFormats" for tensor in inputs} | \
         {tensor["name"]: "outputIOFormats" for tensor in outputs}
    layers, tensors = [], {"inputIOFormats": [], "outputIOFormats": []}
    for constraint in constraints:
        match, precision = constraint["match"], constraint["precision"]
        layers += [f"{pattern}:{precision}" for pattern in match.get("layers") or ()]
        for name in match.get("tensors") or ():
            flag = io.get(name)
            if flag is None:
                raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                                      f"The export's {precision} constraint names tensor {name}, which is "
                                      "no graph input or output")
            tensors[flag].append(f"{name}:{precision}")
    arguments = ["--precisionConstraints=obey"]
    if layers:
        arguments.append("--layerPrecisions=" + ",".join(layers))
    arguments += [f"--{flag}=" + ",".join(specs) for flag, specs in tensors.items() if specs]
    return arguments


def find() -> str:
    """The ``trtexec`` on PATH; ``CapabilityError`` (``not_available``) when there is none. Nothing is installed."""
    executable = shutil.which(TOOL)
    if executable is None:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              f"A TensorRT engine build needs {TOOL} on PATH: the deploy image's base provides it")
    return executable


def run(arguments: Sequence[str], log: Path) -> None:
    """Run ``arguments`` to its end with its output appended to ``log``. The Job's progress ticks while it
    runs: once the Job is cancelled or its deadline passed the tool is stopped and ``Cancelled`` raised.
    ``KhaiError`` (``op_failed``) with the tool's last lines when it exits with an error.
    """
    with log.open("ab") as output:
        process = subprocess.Popen(list(arguments), stdout=output, stderr=subprocess.STDOUT)
        try:
            code = _wait(process)
        except BaseException:
            _stop(process)
            raise
    if code != 0:
        lines = last_lines(log)
        raise KhaiError(ErrorCode.OP_FAILED.value, f"{TOOL} failed with exit code {code}: " + " | ".join(lines),
                        {"exit_code": code, "last_lines": lines})


def _wait(process: subprocess.Popen) -> int:
    """The tool's exit code; between waits the Job's progress ticks, which raises ``Cancelled`` when the Job
    must stop.
    """
    started = time.monotonic()
    while True:
        try:
            return process.wait(timeout=WAIT_S)
        except subprocess.TimeoutExpired:
            current().tick(Update(PHASE, message=f"{TOOL} running for {time.monotonic() - started:.0f}s"))


def _stop(process: subprocess.Popen) -> None:
    """End the tool: ask it to terminate, kill it when it has not ended within ``STOP_GRACE_S``."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def last_lines(log: Path) -> list[str]:
    """The last ``KEPT_LINES`` non-empty lines of ``log``."""
    with log.open(errors="replace") as stream:
        return list(deque((line.rstrip() for line in stream if line.strip()), maxlen=KEPT_LINES))


__all__ = [
    "PHASE",
    "TOOL",
    "BuildOptions",
    "EngineBuild",
    "EngineFiles",
    "Typing",
    "command",
    "constraint_arguments",
    "dynamic_inputs",
    "find",
    "last_lines",
    "run",
    "shape_arguments",
]
