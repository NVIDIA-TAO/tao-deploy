# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export a compile Job builds from: ``export.json`` (``khai.export.v1``) and the files it lists.

A Job's inputs are staged by digest (``inputs/<sha256>``), but an ONNX graph names its external data by file name
next to itself. ``stage_export`` checks ``export.json`` and every file it lists against the ``Exported`` result
(each listed digest is one of its files, each file's size is the listed one) and lays the files out again under
their exported paths, linked, in the Job's workspace. The graphs a build takes are checked to have at most one
dynamic axis, the batch: the first axis of every input and output, under one name.
"""
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.schema.export import ExportMetadata, FileEntry, Graph, parse_export_metadata
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.core.errors import ValidationError

EXPORT_FOLDER = "export"  # the workspace folder the export is laid out in


@dataclass(frozen=True)
class StagedExport:
    """A checked export laid out under ``root`` at its exported paths: its metadata, the digest of its
    ``export.json`` and the reference of the checkpoint it was exported from.
    """

    metadata: ExportMetadata
    digest: str
    root: Path
    checkpoint: dict[str, str]

    def graph_file(self, graph: Graph) -> Path:
        """The ONNX file of ``graph`` (its external data beside it, at their exported paths)."""
        return self.root / graph.file.path


def stage_export(exported: Mapping[str, Any], artifacts: Any, workspace: Path) -> StagedExport:
    """Check the ``Exported`` result's ``export.json`` and files and lay them out under ``workspace/export``.

    ``invalid_arguments`` for an ``export.json`` that is not a valid ``khai.export.v1`` document, a listed file
    that is not among the exported files or not staged, or one whose size differs from the listed one;
    ``checksum_mismatch`` for a staged file whose bytes do not match its digest.
    """
    metadata_ref = exported["metadata"]
    try:
        metadata = parse_export_metadata(artifacts.read_json(metadata_ref))
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"export.json: {error}") from None
    files = {reference["sha256"]: reference for reference in exported["files"]}
    root = workspace / EXPORT_FOLDER
    for entry in _listed(metadata):
        reference = files.get(entry.sha256)
        if reference is None:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value, f"export.json lists {entry.path}, which is not among the exported files"
            )
        _link(_staged(artifacts, reference, entry), root / entry.path)
    return StagedExport(metadata, metadata_ref["sha256"], root, _checkpoint(exported, metadata))


def select_graphs(metadata: ExportMetadata, names: Sequence[str]) -> list[Graph]:
    """The graphs ``names`` names, in the export's order (every graph when ``names`` is empty);
    ``invalid_arguments`` for a name the export has no graph of.
    """
    known = {graph.name for graph in metadata.graphs}
    unknown = sorted(set(names) - known)
    if unknown:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"The export has no graph {', '.join(unknown)} (it has {', '.join(sorted(known))})"
        )
    return [graph for graph in metadata.graphs if not names or graph.name in names]


def batch_axis(graph: Graph) -> bool:
    """Whether ``graph`` has a dynamic batch axis. Only the first axis of a tensor may be dynamic, under one name
    for every tensor of the graph, and then every input has it; ``invalid_arguments`` otherwise (an engine is built
    for a batch range only).
    """
    names = set()
    for tensor in (*graph.inputs, *graph.outputs):
        named = [axis for axis, size in enumerate(tensor.shape) if isinstance(size, str)]
        if any(axis != 0 for axis in named):
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"graph {graph.name}: {tensor.name} {tensor.shape} has a dynamic axis other than the batch (the first)",
            )
        names.update(tensor.shape[axis] for axis in named)
    if len(names) > 1:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"graph {graph.name}: the batch axis has one name, not {sorted(names)}"
        )
    if names and any(not isinstance(tensor.shape[0], str) for tensor in graph.inputs):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"graph {graph.name}: every input of a batched graph has the batch axis"
        )
    return bool(names)


def _listed(metadata: ExportMetadata) -> Iterable[FileEntry]:
    """Every file ``export.json`` lists: each graph's file and external data, then the sidecars."""
    for graph in metadata.graphs:
        yield graph.file
        yield from graph.external_data
    yield from metadata.sidecars


def _staged(artifacts: Any, reference: Mapping[str, str], entry: FileEntry) -> Path:
    """The verified staged file of ``reference``, of ``entry``'s size."""
    try:
        path = artifacts.path(reference)
    except FileNotFoundError:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{entry.path} is not staged for this Job") from None
    except ValueError as error:
        raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"{entry.path}: {error}") from None
    size = path.stat().st_size
    if size != entry.size_bytes:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"{entry.path} has {size} bytes; export.json lists {entry.size_bytes}"
        )
    return path


def _link(source: Path, target: Path) -> None:
    """``target`` as a hard link to ``source``, or a symbolic link across file systems."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        target.symlink_to(source)


def _checkpoint(exported: Mapping[str, Any], metadata: ExportMetadata) -> dict[str, str]:
    """The reference of the checkpoint the export came from (``export.json``'s ``source``): the exporter's
    provenance names it; an export without that provenance gets a reference made of the digest (the run matches
    checkpoints by digest only).
    """
    named = (exported.get("provenance") or {}).get("checkpoint")
    if isinstance(named, Mapping) and named.get("sha256") == metadata.source:
        return dict(named)
    schema = ArtifactSchema.QUANTIZED_CHECKPOINT if metadata.quantization else ArtifactSchema.CHECKPOINT
    return {"uri": f"sha256:{metadata.source}", "sha256": metadata.source, "schema": schema.value}
