# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a Job holds of a compile result: each engine with its ``engine.json``, and the TensorRT plugin libraries the
engines need, staged in the Job's inputs and verified by digest.

``staged_engine`` reads one compiled engine and checks its ``engine.json`` describes it. ``plugin_libraries`` finds
each plugin library a request names; ``needed_plugins`` checks that the compile result names every library an
engine's ``engine.json`` lists, so the libraries are loaded (``trt.plugins``) before TensorRT loads the engine.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema.components import CompiledEngine
from khai.core.cv.schema.deploy import EngineMetadata, parse_engine_metadata
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai_deploy.ops.trt.plugins import PluginLibrary


@dataclass(frozen=True)
class StagedEngine:
    """One compiled engine in the Job: its graph, its ``engine.json`` and its bytes."""

    graph: str
    metadata: EngineMetadata
    serialized: bytes


def staged_engine(entry: CompiledEngine, artifacts: Any) -> StagedEngine:
    """``entry``'s ``engine.json`` and engine bytes, from the Job's inputs; the engine is the one its ``engine.json``
    describes. ``invalid_arguments`` when either is not staged or they do not match, ``checksum_mismatch`` for a
    file whose digest differs.
    """
    try:
        metadata = parse_engine_metadata(artifacts.read_json(entry.metadata.to_json()))
        serialized = artifacts.path(entry.engine.to_json()).read_bytes()
    except FileNotFoundError:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"the engine of graph {entry.graph} or its engine.json is not staged for this "
                              f"Job") from None
    except ValueError as error:
        code = ErrorCode.CHECKSUM_MISMATCH if "digest mismatch" in str(error) else ErrorCode.INVALID_ARGUMENTS
        raise ValidationError(code.value, f"graph {entry.graph}: {error}") from None
    if metadata.engine.sha256 != entry.engine.sha256 or metadata.source.graph != entry.graph:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"the engine.json of graph {entry.graph} describes another engine")
    return StagedEngine(entry.graph, metadata, serialized)


def plugin_libraries(references: Sequence[Mapping[str, str]], artifacts: Any) -> list[PluginLibrary]:
    """Where the Job holds each plugin library of ``references``; ``invalid_arguments`` for one not staged,
    ``checksum_mismatch`` for one whose bytes are not its digest.
    """
    libraries = []
    for reference in references:
        try:
            path = artifacts.path(reference)
        except FileNotFoundError:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"plugin library {reference['sha256'][:12]} is not staged for this Job") from None
        except ValueError as error:
            raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"plugin library: {error}") from None
        libraries.append(PluginLibrary(sha256=reference["sha256"], path=path))
    return libraries


def needed_plugins(engines: Sequence[StagedEngine], references: Sequence[Mapping[str, str]]) -> None:
    """``invalid_arguments`` when an engine's ``engine.json`` lists a plugin library the compile result does not
    name (TensorRT could not load the engine without it).
    """
    given = {reference["sha256"] for reference in references}
    for engine in engines:
        missing = [library.sha256[:12] for library in engine.metadata.plugins if library.sha256 not in given]
        if missing:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"the engine of graph {engine.graph} needs plugin library {', '.join(missing)}, "
                                  f"which the compile result does not name")
