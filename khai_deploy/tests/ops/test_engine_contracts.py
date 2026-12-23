# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``engine.json`` (``khai_deploy.engine``): the metadata the compile writes beside each TensorRT
engine, its consistency rules and the precision an engine runs at.
"""

from copy import deepcopy

import pytest
from khai.core.cv.schema.export import Quantization
from khai.core.cv.vocab import Precision
from khai.core.validation import validate_json
from khai_deploy.engine import (
    ENGINE_SCHEMA,
    EngineMetadata,
    engine_precision,
    parse_engine_metadata,
)

SHA = "a" * 64


def _ref(schema, digest="a"):
    return {"uri": f"cache://{schema}", "sha256": digest * 64, "schema": schema}


CHECKPOINT = _ref("model-checkpoint-quantized", "b")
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
PROFILE = {"min": [1, 3, 256, 256], "opt": [8, 3, 256, 256], "max": [32, 3, 256, 256]}
# The SigLIP2-PAS INT8 vision engine of the D0 spike.
ENGINE = {
    "schema": ENGINE_SCHEMA,
    "model": "siglip2-pas",
    "engine": {"path": "vision.engine", "sha256": "e" * 64, "size_bytes": 455309468},
    "source": {"export": SHA, "graph": "vision", "onnx": "d" * 64, "checkpoint": "b" * 64},
    "precision": "int8",
    "hardware": HARDWARE,
    "build": {
        "strongly_typed": True,
        "optimization_level": 3,
        "hardware_compatibility": "none",
        "workspace_mb": 8192,
    },
    "io": [
        {
            "name": "image",
            "dtype": "uint8",
            "shape": ["batch", 3, 256, 256],
            "mode": "input",
            "profile": PROFILE,
        },
        {"name": "image_embedding", "dtype": "float32", "shape": ["batch", 1152], "mode": "output"},
    ],
    "layers": {"total": 424, "by_precision": {"int8": 111, "fp32": 203, "int64": 108, "other": 2}},
    "timing_cache": {"sha256": "f" * 64, "reused": False},
    "build_seconds": 84.3,
    "producer": {"package": "khai-deploy", "version": "0.1.0", "libraries": {"tensorrt": "10.16.0.72"}},
}


def _with(document, path, value):
    """A copy of ``document`` with the item at ``path`` (keys and list indexes) set to ``value``."""
    copy = deepcopy(document)
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return copy


def test_an_int8_engine_json_is_valid_in_the_model_and_its_published_schema():
    parsed = parse_engine_metadata(ENGINE)
    assert isinstance(parsed, EngineMetadata)
    assert parsed.io[0].profile.opt == [8, 3, 256, 256]
    validate_json(ENGINE, EngineMetadata.model_json_schema(by_alias=True))


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("io", 0, "profile"), None, "dynamic inputs have a profile"),
        (("io", 1, "profile"), PROFILE, "dynamic inputs have a profile"),
        (("io", 0, "profile", "min"), [1, 3, 256], "one rank"),
        (("io", 0, "profile", "max"), [32, 3, 288, 256], "keeps the static axis 2"),
        (("io", 0, "profile", "opt"), [64, 3, 256, 256], "min <= opt <= max"),
        (("io", 1, "name"), "image", "names must be unique"),
        (
            ("io", 1),
            {"name": "mask", "dtype": "int64", "shape": [1, 64], "mode": "input"},
            "inputs and outputs",
        ),
        (("layers", "total"), 400, "add up to the total"),
        (("build", "strongly_typed"), "yes", "strongly_typed"),
        (("build", "optimization_level"), 6, "optimization_level"),
        (("hardware", "compute_capability"), "sm80", "compute_capability"),
        (("hardware", "platform"), "jetson", "aarch64"),
        (("precision",), "int4", "precision"),
    ],
)
def test_engine_json_rejects_inconsistent_documents(path, value, match):
    with pytest.raises(ValueError, match=match):
        parse_engine_metadata(_with(ENGINE, path, value))


def test_engine_json_records_whether_the_build_was_strongly_typed():
    """A quantized export is built strongly typed; an unquantized one is not (FP32, or lowered to FP16)."""
    assert parse_engine_metadata(ENGINE).build.strongly_typed is True
    lowered = _with(_with(ENGINE, ("build", "strongly_typed"), False), ("precision",), "fp16")
    parsed = parse_engine_metadata(lowered)
    assert (parsed.build.strongly_typed, parsed.precision) == (False, "fp16")


def test_a_jetson_engine_is_built_for_its_own_gpu_only():
    jetson = {
        **HARDWARE,
        "gpu": "Orin",
        "compute_capability": "8.7",
        "arch": "aarch64",
        "platform": "jetson",
        "tensorrt": "10.3.0",
    }
    document = _with(ENGINE, ("hardware",), jetson)
    parse_engine_metadata(document)
    with pytest.raises(ValueError, match="its own GPU only"):
        parse_engine_metadata(_with(document, ("build", "hardware_compatibility"), "ampere_plus"))


def test_engine_json_of_another_schema_is_rejected():
    for document in ({**ENGINE, "schema": "khai.engine.v2"}, {**ENGINE, "schema": None}, [ENGINE]):
        with pytest.raises(ValueError, match="Unsupported engine metadata schema"):
            parse_engine_metadata(document)


def test_an_engine_runs_at_the_exports_precision_or_fp32():
    fp16 = Quantization.parse(
        {
            "precision": "fp16",
            "method": "ptq_fp16",
            "tool": "torch",
            "tool_version": "2.15",
            "explicit": False,
            "checkpoint": SHA,
        }
    )
    assert engine_precision(fp16) == Precision.FP16
    assert engine_precision(None) == Precision.FP32
