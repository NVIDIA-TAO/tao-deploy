# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What one ``compile.tensorrt`` request builds, settled before any build starts: the graphs of the export,
the precision the engines run at and how TensorRT gets there, and the build options. Pure: it reads the
request, the method's params and ``export.json`` only, and refuses what cannot be built with a reason.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import ExportMetadata
from khai.core.cv.api import ErrorCode, Precision, Runtime
from khai.core.cv.api import ValidationError

from khai_deploy.engine import engine_precision
from khai_deploy.ops.trt.trtexec import BuildOptions, Typing, dynamic_inputs

DEVICE = 0   # the GPU a Job builds on: the first one its container sees


@dataclass(frozen=True)
class CompilePlan:
    """One request's builds: ``export.json`` (complete, as plain JSON), the graphs to build, the options every
    build shares, the precision the engines run at and whether the timing cache is kept.
    """

    export: Mapping[str, Any]
    graphs: tuple[Mapping[str, Any], ...]
    options: BuildOptions
    precision: str
    timing_cache: bool
    plugins: tuple[Mapping[str, Any], ...] = ()   # the export's plugin libraries (sidecar file entries)


def _refuse(message: str) -> ValidationError:
    """``invalid_settings`` with ``message``: the request, the params and the export do not go together."""
    return ValidationError(ErrorCode.INVALID_SETTINGS.value, message)


def engine_typing(exported: str, wanted: str) -> Typing:
    """How TensorRT builds a ``wanted`` engine from an export of precision ``exported``. The same precision: an
    unquantized export in the builder's FP32, a quantized one strongly typed (the graph's types decide). An FP32
    export may be lowered to FP16 by the builder; any other difference is refused (``invalid_settings``).
    """
    if wanted == exported:
        return Typing.FLOAT32 if exported == Precision.FP32 else Typing.GRAPH
    if (exported, wanted) == (Precision.FP32, Precision.FP16):
        return Typing.LOWERED_FP16
    raise _refuse(f"TensorRT cannot build a {wanted} engine from a {exported} export: quantize to {wanted}, "
                  "then export and compile that")


def selected_graphs(export: Mapping[str, Any], names: Sequence[str]) -> tuple[Mapping[str, Any], ...]:
    """The graphs of ``export`` that ``names`` selects, in the export's order (no name: every graph);
    ``invalid_settings`` for a name the export has no graph of.
    """
    known = [graph["name"] for graph in export["graphs"]]
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise _refuse(f"The export has no graph {', '.join(unknown)} (its graphs: {', '.join(known)})")
    return tuple(graph for graph in export["graphs"] if not names or graph["name"] in names)


def check_batch(graph: Mapping[str, Any], batch: Mapping[str, int], wanted: int | None) -> None:
    """``invalid_settings`` unless the deployment's batch ``wanted`` (``None``: any) is one the engine of
    ``graph`` takes: inside ``batch``'s range for a dynamic batch, the export's own for a static one. A graph
    with a dynamic dimension other than the batch is refused whatever the deployment's batch.
    """
    dynamic = dynamic_inputs(graph["inputs"])   # refuses a dynamic dimension other than the batch
    if wanted is None:
        return
    if dynamic and not batch["min"] <= wanted <= batch["max"]:
        raise _refuse(f"The deployment's batch {wanted} is outside the engine's batch range "
                      f"{batch['min']}..{batch['max']} (compile.tensorrt batch)")
    static = sorted({tensor["shape"][0] for tensor in graph["inputs"] if tensor not in dynamic} - {wanted})
    if static:
        raise _refuse(f"The deployment's batch {wanted} disagrees with the static batch {static[0]} of graph "
                      f"{graph['name']}: export it at batch {wanted} or with a dynamic batch")


def _precision(deployment: Mapping[str, Any], exported: str, params: Mapping[str, Any]) -> str:
    """The precision the engines run at: the deployment's (the export's when it names none);
    ``invalid_settings`` when it differs from the export's and ``strict_precision`` is set.
    """
    wanted = str(deployment.get("precision") or exported)
    if params["strict_precision"] and wanted != exported:
        raise _refuse(f"The deployment asks for {wanted} and the export is {exported}: export at {wanted}, or "
                      "set compile.tensorrt strict_precision to false")
    return wanted


def compile_plan(request: Mapping[str, Any], params: Mapping[str, Any], export: ExportMetadata,
                 formats: Sequence[str] = ("onnx",)) -> CompilePlan:
    """The plan of ``request`` (a ``CompileRequest``) under the method's ``params``, from its ``export.json``.
    ``invalid_settings`` for a runtime other than TensorRT, an unknown graph, a precision TensorRT cannot reach
    from the export, a dynamic dimension other than the batch or a deployment batch the engine would not take;
    ``export_format_not_accepted`` for an export format outside ``formats`` (the method's ``accepts``).
    """
    deployment = request["deployment"]
    if deployment["runtime"] != Runtime.TENSORRT:
        raise _refuse(f"compile.tensorrt builds for runtime {Runtime.TENSORRT.value}, not {deployment['runtime']}")
    if export.format not in formats:
        raise ValidationError(ErrorCode.EXPORT_FORMAT_NOT_ACCEPTED.value,
                              f"compile.tensorrt builds from an {', '.join(formats)} export, "
                              f"not {export.format}")
    exported = engine_precision(export.quantization).value
    precision = _precision(deployment, exported, params)
    document = export.model_dump(mode="json", by_alias=True)
    graphs = selected_graphs(document, request.get("graphs") or ())
    declared = export.dimensions.get("batch")
    batch = dict(params["batch"]) if declared is None else declared.model_dump()
    for graph in graphs:
        check_batch(graph, batch, deployment.get("batch"))
    options = BuildOptions(DEVICE, params["workspace_mb"], batch, engine_typing(exported, precision),
                           params["optimization_level"], params["hardware_compatibility"],
                           tuple(c.model_dump(mode="json") for c in export.constraints or ()))
    plugins = tuple(document.get("plugins") or ())
    return CompilePlan(document, graphs, options, precision, params["timing_cache"], plugins)


__all__ = ["DEVICE", "CompilePlan", "check_batch", "compile_plan", "engine_typing", "selected_graphs"]
