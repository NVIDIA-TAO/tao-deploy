# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Staged engine loading the measure methods share: verify a ``CompiledEngine``'s bytes and
``engine.json`` against the Job's inputs (``load_engine``) and its origin against the request
(``check_origin``).
"""
import hashlib
from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import ErrorCode
from khai.core.cv.api import ValidationError

from khai_deploy.contracts import Compiled, CompiledEngine
from khai_deploy.engine import EngineMetadata, parse_engine_metadata


@dataclass(frozen=True)
class LoadedEngine:
    """A verified graph's metadata and serialized engine."""

    graph: str
    metadata: EngineMetadata
    serialized: bytes


def load_engine(entry: CompiledEngine, artifacts: Any) -> LoadedEngine:
    """``entry``'s engine bytes and ``engine.json``, each verified against the other and the
    request's digests; ``ValidationError`` when either is not staged or mismatched.
    """
    try:
        metadata = parse_engine_metadata(artifacts.read_json(entry.metadata.to_json()))
        serialized = artifacts.path(entry.engine.to_json()).read_bytes()
    except FileNotFoundError:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"the engine of graph {entry.graph} or its engine.json is not staged for this "
                              "Job") from None
    except ValueError as error:
        code = ErrorCode.CHECKSUM_MISMATCH if "digest mismatch" in str(error) else ErrorCode.INVALID_ARGUMENTS
        raise ValidationError(code.value, f"graph {entry.graph}: {error}") from None
    if hashlib.sha256(serialized).hexdigest() != entry.engine.sha256:
        raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"graph {entry.graph}: engine digest mismatch")
    if (metadata.engine.sha256 != entry.engine.sha256 or metadata.source.graph != entry.graph
            or metadata.engine.size_bytes != len(serialized)):
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"the engine.json of graph {entry.graph} describes another engine")
    return LoadedEngine(entry.graph, metadata, serialized)


def check_origin(engine: LoadedEngine, model: str | None, compiled: Compiled) -> None:
    """``ValidationError`` when ``engine``'s metadata does not match the request's model and the
    compiled checkpoint, precision and hardware (``model`` ``None``: a model-free run, any model).
    """
    metadata = engine.metadata
    if ((model is not None and metadata.model != model)
            or metadata.source.checkpoint != compiled.checkpoint.sha256
            or metadata.precision != compiled.precision
            or metadata.hardware.to_json() != compiled.hardware.to_json()):
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"graph {engine.graph}: engine metadata does not match the compiled model, "
                              "checkpoint, precision or hardware")
