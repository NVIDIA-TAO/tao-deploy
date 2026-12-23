# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai_deploy.contracts``: the request and result classes of what the deploy image runs (the
compiler, the engine measurement and the engine evaluation). tao-khai holds none of them; the
export a compile request reads and the hardware profile are tao-khai's."""

import ast
import sys
from pathlib import Path

import pytest
from khai.core.validation import validate_json
from khai_deploy import contracts
from khai_deploy.contracts import (
    Compiled,
    CompileRequest,
    EngineEvaluateRequest,
    EngineEvaluation,
    EngineMeasureRequest,
)

SOURCE = Path(contracts.__file__)


def _ref(schema, digest="a"):
    return {"uri": f"cache://{schema}", "sha256": digest * 64, "schema": schema}


CHECKPOINT = _ref("model-checkpoint-quantized", "b")
DATA = _ref("khai.dataset.v1", "c")
EXPORTED = {
    "schema_version": 1,
    "metadata": _ref("model-export-metadata"),
    "files": [_ref("model-onnx", "d")],
    "provenance": {},
}
DEPLOYMENT = {"device": "a100", "runtime": "trt", "precision": "int8"}
# The A100 of the D0 spike, in the TensorRT 26.03 image.
HARDWARE = {
    "gpu": "NVIDIA A100 80GB PCIe",
    "compute_capability": "8.0",
    "memory_mb": 81182,
    "driver": "580.95.05",
    "cuda": "13.0",
    "tensorrt": "10.16.0.72",
    "arch": "x86_64",
    "platform": "discrete",
}
COMPILED = {
    "schema_version": 1,
    "engines": [
        {
            "graph": "vision",
            "engine": _ref("model-trt-engine", "e"),
            "metadata": _ref("model-engine-metadata", "1"),
        }
    ],
    "checkpoint": CHECKPOINT,
    "precision": "int8",
    "hardware": HARDWARE,
    "timing_cache": _ref("trt-timing-cache", "f"),
    "provenance": {},
}


def test_the_compiler_builds_from_an_export_and_returns_one_engine_per_graph():
    request = {"schema_version": 1, "model": "siglip2-pas", "exported": EXPORTED, "deployment": DEPLOYMENT}
    CompileRequest.check(request)
    CompileRequest.check({**request, "graphs": ["vision"], "timing_cache": _ref("trt-timing-cache", "f")})
    request_schema, result_schema = contracts.compiler_schemas()
    validate_json(request, request_schema)
    validate_json(COMPILED, result_schema)
    Compiled.check(COMPILED)
    with pytest.raises(ValueError, match="named once"):
        CompileRequest.check({**request, "graphs": ["vision", "vision"]})
    with pytest.raises(ValueError):
        CompileRequest.check({**request, "exported": None})
    with pytest.raises(ValueError, match="one engine"):
        Compiled.check({**COMPILED, "engines": COMPILED["engines"] * 2})
    with pytest.raises(ValueError):
        Compiled.check({**COMPILED, "engines": []})


def test_an_engine_measurement_judges_guards_on_samples_named_with_their_role():
    request = {
        "schema_version": 1,
        "model": "siglip2-pas",
        "compiled": COMPILED,
        "deployment": DEPLOYMENT,
        "guards": [{"task": "system", "metric": "latency_ms", "max": 15}],
        "method": {"name": "trt_latency", "params": {"batch": 8}},
    }
    EngineMeasureRequest.check(request)
    EngineMeasureRequest.check({**request, "dataset": DATA, "dataset_role": "proxy"})
    with pytest.raises(ValueError, match="given together"):
        EngineMeasureRequest.check({**request, "dataset": DATA})


def test_an_engine_evaluation_feeds_the_engines_as_the_export_says_and_reports_task_metrics():
    EngineEvaluateRequest.check(
        {
            "schema_version": 1,
            "model": "siglip2-pas",
            "task": "embedding.retrieval.v1",
            "compiled": COMPILED,
            "exported": EXPORTED,
            "unlabeled_dataset": DATA,
            "dataset_role": "proxy",
            "method": {"name": "trt_accuracy"},
        }
    )
    EngineEvaluation.check(
        {
            "schema_version": 1,
            "metrics": {"retrieval_map": 0.74},
            "checkpoint": CHECKPOINT,
            "predictions": _ref("model-predictions", "9"),
            "hardware": HARDWARE,
            "provenance": {},
        }
    )
    with pytest.raises(ValueError):
        EngineEvaluateRequest.check(
            {
                "schema_version": 1,
                "model": "siglip2-pas",
                "compiled": COMPILED,
                "exported": EXPORTED,
                "unlabeled_dataset": DATA,
            }
        )


def test_the_contracts_import_khai_core_and_pydantic_only():
    """The ops and the generator of ``gear/components.yaml`` both import this module, in an
    image without PyTorch."""
    allowed = ("khai.core", "pydantic")
    imported = []
    for node in ast.walk(ast.parse(SOURCE.read_text())):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    outside = [
        name for name in imported
        if not any(name == prefix or name.startswith(prefix + ".") for prefix in allowed)
        and name.split(".")[0] not in sys.stdlib_module_names
    ]
    assert outside == []
