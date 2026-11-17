# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export a compile Job builds from: export.json and the files it lists are checked against the Exported
result and laid out again at their exported paths (external data beside its graph); a graph may only have a
dynamic batch axis. The Job's real artifact store stages the files by digest, as khai-op run does."""
import hashlib
import json
from copy import deepcopy

import pytest
from khai.core.errors import KhaiError
from khai.op.jobs.jobs import JobArtifacts
from khai_deploy.ops.exported import batch_axis, select_graphs, stage_export

SOURCE = "c" * 64


def _entry(path, content):
    return {"path": path, "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}


FILES = {"vision.onnx": b"vision graph", "text.onnx": b"text graph", "text.onnx.data": b"weights" * 10,
         "tokenizer/tokenizer.json": b"{}"}


def _graph(name, inputs, outputs, file, external=()):
    return {"name": name, "file": _entry(file, FILES[file]),
            "external_data": [_entry(path, FILES[path]) for path in external], "inputs": inputs, "outputs": outputs}


def _tensor(name, dtype, shape):
    return {"name": name, "dtype": dtype, "shape": shape}


EXPORT = {
    "schema": "khai.export.v1", "model": "siglip2-pas", "format": "onnx", "opset_version": 17, "batch_size": -1,
    "source": SOURCE, "producer": {"package": "khai-pytorch", "version": "0.1.0"},
    "graphs": [
        _graph("vision", [_tensor("image", "uint8", ["batch", 3, 256, 256])],
               [_tensor("image_embedding", "float16", ["batch", 1152])], "vision.onnx"),
        _graph("text", [_tensor("input_ids", "int64", ["batch", 64])],
               [_tensor("text_embedding", "float16", ["batch", 1152])], "text.onnx", ["text.onnx.data"]),
    ],
    "sidecars": [_entry("tokenizer/tokenizer.json", FILES["tokenizer/tokenizer.json"])],
    "validation": {"onnx_checker": True},
}


@pytest.fixture
def job(tmp_path):
    """A Job's artifact store with the export staged by digest; returns (artifacts, Exported, workspace)."""
    inputs, workspace = tmp_path / "inputs", tmp_path / "workspace"
    inputs.mkdir()
    workspace.mkdir()

    def stage(document=EXPORT, files=FILES, provenance=None):
        def put(content, schema):
            sha = hashlib.sha256(content).hexdigest()
            (inputs / sha).write_bytes(content)
            return {"uri": f"file://{sha}", "sha256": sha, "schema": schema}
        exported = {"schema_version": 1, "metadata": put(json.dumps(document).encode(), "model-export-metadata"),
                    "files": [put(content, "model-onnx") for content in files.values()],
                    "provenance": provenance or {}}
        return JobArtifacts(inputs, tmp_path / "outputs"), exported, workspace
    return stage


def test_the_export_is_laid_out_at_its_exported_paths(job):
    artifacts, exported, workspace = job()
    staged = stage_export(exported, artifacts, workspace)
    assert staged.digest == exported["metadata"]["sha256"]
    for path, content in FILES.items():
        assert (staged.root / path).read_bytes() == content
    text = staged.metadata.graphs[1]
    assert staged.graph_file(text) == staged.root / "text.onnx"
    assert (staged.graph_file(text).parent / "text.onnx.data").is_file()  # external data beside its graph


def test_the_checkpoint_is_the_exporters_reference_or_one_made_of_the_source_digest(job):
    named = {"uri": "file:///cache/ckpt", "sha256": SOURCE, "schema": "model-checkpoint"}
    artifacts, exported, workspace = job(provenance={"checkpoint": named})
    assert stage_export(exported, artifacts, workspace).checkpoint == named
    artifacts, exported, workspace = job(provenance={"checkpoint": {**named, "sha256": "d" * 64}})
    made = stage_export(exported, artifacts, workspace / "again").checkpoint
    assert made == {"uri": f"sha256:{SOURCE}", "sha256": SOURCE, "schema": "model-checkpoint"}


def test_a_listed_file_missing_from_the_exported_files_is_refused(job):
    artifacts, exported, workspace = job(files={k: v for k, v in FILES.items() if k != "text.onnx.data"})
    with pytest.raises(KhaiError, match="text.onnx.data, which is not among the exported files") as raised:
        stage_export(exported, artifacts, workspace)
    assert raised.value.code == "invalid_arguments"


def test_a_file_of_another_size_or_corrupted_bytes_is_refused(job, tmp_path):
    document = deepcopy(EXPORT)
    document["sidecars"][0]["size_bytes"] = 3
    artifacts, exported, workspace = job(document=document)
    with pytest.raises(KhaiError, match="has 2 bytes; export.json lists 3"):
        stage_export(exported, artifacts, workspace)
    artifacts, exported, workspace = job()
    (tmp_path / "inputs" / exported["files"][0]["sha256"]).write_bytes(b"tampered")
    with pytest.raises(KhaiError) as raised:
        stage_export(exported, artifacts, workspace / "again")
    assert raised.value.code == "checksum_mismatch"


def test_an_invalid_export_json_is_refused(job):
    artifacts, exported, workspace = job(document={**EXPORT, "schema": "khai.export.v2"})
    with pytest.raises(KhaiError, match="Unsupported export metadata schema") as raised:
        stage_export(exported, artifacts, workspace)
    assert raised.value.code == "invalid_arguments"


def test_graphs_are_selected_by_name_in_the_exports_order(job):
    artifacts, exported, workspace = job()
    metadata = stage_export(exported, artifacts, workspace).metadata
    assert [graph.name for graph in select_graphs(metadata, [])] == ["vision", "text"]
    assert [graph.name for graph in select_graphs(metadata, ["text"])] == ["text"]
    with pytest.raises(KhaiError, match="no graph audio"):
        select_graphs(metadata, ["audio", "text"])


@pytest.mark.parametrize(("inputs", "outputs", "match"), [
    ([["batch", 3, "height", 256]], [["batch", 8]], "other than the batch"),
    ([["batch", 16]], [["n", 8]], "one name"),
    ([["batch", 16], [1, 16]], [["batch", 8]], "every input of a batched graph"),
])
def test_only_a_dynamic_batch_axis_is_built(job, inputs, outputs, match):
    artifacts, exported, workspace = job()
    graph = stage_export(exported, artifacts, workspace).metadata.graphs[0]
    graph = graph.model_copy(update={
        "inputs": [graph.inputs[0].model_copy(update={"name": f"i{index}", "shape": shape})
                   for index, shape in enumerate(inputs)],
        "outputs": [graph.outputs[0].model_copy(update={"shape": shape}) for shape in outputs],
    })
    with pytest.raises(KhaiError, match=match):
        batch_axis(graph)


def test_static_and_batched_graphs_are_told_apart(job):
    artifacts, exported, workspace = job()
    graph = stage_export(exported, artifacts, workspace).metadata.graphs[0]
    assert batch_axis(graph)
    static = graph.model_copy(update={
        "inputs": [graph.inputs[0].model_copy(update={"shape": [1, 3, 256, 256]})],
        "outputs": [graph.outputs[0].model_copy(update={"shape": [1, 1152]})],
    })
    assert not batch_axis(static)
