# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT builds of tiny graphs on the GPU, strongly typed unless a test says FP16: FP32 (external data), FP16
(uint8 image input) and INT8 (Q/DQ) engines compute what NumPy does; the batch range becomes the profile; the timing
cache is reused when it matches and replaced when not; a dynamic axis besides the batch and an unparsable graph are
refused typed. The engine is then described: its I/O, its layers by precision and engine.json. Runs in the deploy
image (``make image-test``); skipped elsewhere."""
import numpy as np
import pytest
from khai.core.cv.schema.deploy import BuildMode
from khai.core.cv.schema.export import Graph
from khai.core.cv.vocab import Precision
from khai.core.errors import KhaiError
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.metadata import engine_io, engine_metadata
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.builder import BuildOptions, build_engine, builds_fp16
from khai_deploy.ops.trt.inspect import device_memory_bytes, io_tensors, layer_counts

pytestmark = pytest.mark.gpu

OPTIONS = BuildOptions(workspace_mb=256, optimization_level=3, hardware_compatibility="none", batch=(1, 4, 8))


def _build(path, options=OPTIONS):
    with cuda_context(0):
        return build_engine(path, options)


def _engine(serialized):
    return runtime.tensorrt().Runtime(runtime.logger()).deserialize_cuda_engine(serialized)


def test_an_fp32_graph_with_external_data_builds_and_computes_its_matmul(graphs, engine_run, expected):
    built = _build(graphs.fp32())
    assert built.seconds > 0 and built.timing_cache and not built.cache_reused
    x = np.random.default_rng(1).standard_normal((3, 16)).astype(np.float32)
    y = engine_run(built.serialized, {"x": x})["y"]
    np.testing.assert_allclose(y, x @ expected["weights"], rtol=1e-2, atol=1e-2)  # TF32 on Ampere and later


def test_an_fp16_graph_runs_in_half_precision_on_its_uint8_image(graphs, engine_run, expected):
    built = _build(graphs.fp16_image())
    image = np.random.default_rng(2).integers(0, 256, (2, 3, 4, 4), dtype=np.uint8)
    embedding = engine_run(built.serialized, {"image": image})["embedding"]
    assert embedding.dtype == np.float16
    reference = (image.reshape(2, -1).astype(np.float32) / 255) @ expected["image_weights"].astype(np.float32)
    np.testing.assert_allclose(embedding.astype(np.float32), reference, rtol=2e-2, atol=2e-2)
    with cuda_context(0):
        counts = layer_counts(_engine(built.serialized))
    assert counts["by_precision"].get("fp16", 0) > 0 and "fp32" not in counts["by_precision"]


def test_a_qdq_graph_builds_int8_layers_close_to_its_fake_quantized_reference(graphs, engine_run, expected):
    built = _build(graphs.int8())
    with cuda_context(0):
        counts = layer_counts(_engine(built.serialized))
    assert counts["by_precision"].get("int8", 0) > 0
    assert counts["total"] == sum(counts["by_precision"].values())
    x = np.random.default_rng(3).standard_normal((4, 16)).astype(np.float32)
    scale, weight_scale = expected["scale"], expected["weight_scale"]
    xq = np.clip(np.round(x / scale), -128, 127) * scale
    wq = np.clip(np.round(expected["weights"] / weight_scale), -127, 127) * weight_scale
    y = engine_run(built.serialized, {"x": x})["y"]
    np.testing.assert_allclose(y, xq @ wq, rtol=1e-2, atol=1e-2)


def _fp16(**options):
    return BuildOptions(**{**OPTIONS.__dict__, "mode": BuildMode.FP16, **options})


@pytest.mark.skipif(not builds_fp16(), reason="needs a TensorRT before 11")
def test_an_fp16_build_of_an_fp32_graph_keeps_its_inputs_and_outputs(graphs, engine_run, expected):
    built = _build(graphs.fp32(), _fp16())
    with cuda_context(0):
        assert [tensor.dtype for tensor in io_tensors(_engine(built.serialized))] == ["float32", "float32"]
    x = np.random.default_rng(1).standard_normal((3, 16)).astype(np.float32)
    np.testing.assert_allclose(engine_run(built.serialized, {"x": x})["y"], x @ expected["weights"], rtol=2e-2,
                               atol=2e-2)


@pytest.mark.skipif(not builds_fp16(), reason="needs a TensorRT before 11")
def test_an_fp16_build_keeps_the_int8_layers_of_a_qdq_graph(graphs):
    built = _build(graphs.int8(), _fp16(quantized=Precision.INT8))
    with cuda_context(0):
        assert layer_counts(_engine(built.serialized))["by_precision"].get("int8", 0) > 0


@pytest.mark.skipif(builds_fp16(), reason="needs TensorRT 11")
def test_an_fp16_build_is_refused_by_a_tensorrt_that_only_builds_strongly_typed(graphs):
    with pytest.raises(KhaiError, match="only builds strongly typed") as raised:
        _build(graphs.fp32(), _fp16())
    assert raised.value.code == "not_available"


def test_the_batch_range_is_the_profile_and_the_io_keeps_the_exported_batch_name(graphs):
    built = _build(graphs.fp32())
    with cuda_context(0):
        engine = _engine(built.serialized)
        tensors = io_tensors(engine)
        assert device_memory_bytes(engine) >= 0
    x, y = tensors
    assert (x.name, x.mode, x.dtype, x.shape) == ("x", "input", "float32", (-1, 16))
    assert x.profile == ((1, 16), (4, 16), (8, 16))
    assert (y.mode, y.profile) == ("output", None)


def test_the_timing_cache_is_reused_when_it_matches_and_replaced_when_not(graphs):
    first = _build(graphs.fp32())
    again = _build(graphs.fp32(), BuildOptions(**{**OPTIONS.__dict__, "timing_cache": first.timing_cache}))
    assert again.cache_reused
    garbage = _build(graphs.fp32(), BuildOptions(**{**OPTIONS.__dict__, "timing_cache": b"not a timing cache"}))
    assert not garbage.cache_reused and garbage.timing_cache
    kept = _build(graphs.fp32(), BuildOptions(**{**OPTIONS.__dict__, "keep_timing_cache": False}))
    assert kept.timing_cache is None


def test_a_dynamic_axis_besides_the_batch_and_an_unparsable_graph_are_refused(graphs):
    with pytest.raises(KhaiError, match="dynamic axis other than the batch") as raised:
        _build(graphs.two_dynamic_axes())
    assert raised.value.code == "invalid_arguments"
    broken = graphs.folder / "broken.onnx"
    broken.write_bytes(b"not an onnx graph")
    with pytest.raises(KhaiError, match="TensorRT cannot parse broken.onnx") as raised:
        _build(broken)
    assert raised.value.code == "invalid_arguments"


def test_engine_json_describes_a_built_engine(graphs):
    built = _build(graphs.fp32())
    with cuda_context(0):
        engine = _engine(built.serialized)
        tensors, layers = io_tensors(engine), layer_counts(engine)
    graph = Graph.parse({
        "name": "main", "file": {"path": "fp32.onnx", "sha256": "a" * 64, "size_bytes": 1},
        "inputs": [{"name": "x", "dtype": "float32", "shape": ["batch", 16]}],
        "outputs": [{"name": "y", "dtype": "float32", "shape": ["batch", 8]}],
    })
    io = engine_io(graph, tensors)
    assert io[0] == {"name": "x", "dtype": "float32", "shape": ["batch", 16], "mode": "input",
                     "profile": {"min": [1, 16], "opt": [4, 16], "max": [8, 16]}}
    hardware = {"gpu": "g", "compute_capability": "8.0", "memory_mb": 1, "driver": "d", "cuda": "13.0",
                "tensorrt": runtime.version(), "arch": "x86_64", "platform": "discrete"}
    document = engine_metadata(
        model="tiny", engine={"path": "main.engine", "sha256": "e" * 64, "size_bytes": len(built.serialized)},
        source={"export": "1" * 64, "graph": "main", "onnx": "2" * 64, "checkpoint": "3" * 64}, precision="fp32",
        hardware=hardware, build={"strongly_typed": True, "optimization_level": 3, "hardware_compatibility": "none",
                                  "workspace_mb": 256},
        io=io, layers=layers, timing_cache=None, build_seconds=built.seconds,
        producer={"package": "khai-deploy", "version": "0", "libraries": {}})
    assert document["schema"] == "khai.engine.v1"
    renamed = Graph.parse({**graph.to_json(), "outputs": [{"name": "z", "dtype": "float32", "shape": ["batch", 8]}]})
    with pytest.raises(KhaiError, match="are not the graph's") as raised:
        engine_io(renamed, tensors)
    assert raised.value.code == "op_failed"
