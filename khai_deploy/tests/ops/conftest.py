# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test support for the deploy ops: tiny ONNX graphs made with ``onnx.helper`` (no PyTorch), shaped like the
exports (a dynamic ``batch`` axis; FP32 with external data, FP16 with a uint8 image input, INT8 Q/DQ; one static
graph; one KhaiScale plugin node), a minimal engine run that checks an engine's numbers against NumPy, and the
KhaiScale plugin library built with nvcc for the GPU's SM (``data/khai_scale_plugin.cu``). ``gpu`` marks the tests
that need them; they skip without onnx, pycuda, TensorRT or a CUDA device (run them with ``make image-test``).

Job support (``fixture: jobs``): an export staged by digest into a Job's inputs the way the host stages it, and a
Job run the way ``khai-op run`` runs it, under ``KHAI_STACK=deploy``."""
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from khai.core.cv.container import JobRequest, Root, Stage
from khai.core.cv.loading import optional_module
from khai.core.cv.payloads import OPERATION_TYPE
from khai.op import container, plugins
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.trt import runtime


def _available() -> bool:
    try:
        cuda, trt, onnx = (optional_module(name) for name in ("pycuda.driver", "tensorrt", "onnx"))
    except ImportError:
        return False
    if None in (cuda, trt, onnx):
        return False
    try:
        cuda.init()
        return cuda.Device.count() > 0
    except cuda.Error:
        return False


GPU = _available()
needs_gpu = pytest.mark.skipif(not GPU, reason="needs onnx, pycuda, TensorRT and a CUDA device (make image-test)")

RNG = np.random.default_rng(0)
WEIGHTS = RNG.standard_normal((16, 8)).astype(np.float32)
IMAGE_WEIGHTS = (RNG.standard_normal((48, 8)) / 8).astype(np.float16)
SCALE = np.float32(0.05)
WEIGHT_SCALE = np.float32(np.abs(WEIGHTS).max() / 127)


def _save(model, path: Path, external: bool = False) -> Path:
    onnx = optional_module("onnx")
    onnx.checker.check_model(model)
    if external:
        onnx.save_model(model, str(path), save_as_external_data=True, location=path.name + ".data",
                        size_threshold=0)
    else:
        onnx.save_model(model, str(path))
    return path


def _model(nodes, inputs, outputs, initializers, name):
    onnx = optional_module("onnx")
    helper = onnx.helper
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def fp32_graph(path: Path) -> Path:
    """``x`` float32 [batch, 16] -> MatMul -> ``y`` float32 [batch, 8]; weights as external data."""
    onnx = optional_module("onnx")
    helper, numpy_helper, f32 = onnx.helper, onnx.numpy_helper, onnx.TensorProto.FLOAT
    return _save(_model(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        [helper.make_tensor_value_info("x", f32, ["batch", 16])],
        [helper.make_tensor_value_info("y", f32, ["batch", 8])],
        [numpy_helper.from_array(WEIGHTS, "w")], "fp32"), path, external=True)


def static_graph(path: Path) -> Path:
    """``x`` float32 [2, 16] -> MatMul -> ``y`` float32 [2, 8]: a graph without a dynamic axis."""
    onnx = optional_module("onnx")
    helper, numpy_helper, f32 = onnx.helper, onnx.numpy_helper, onnx.TensorProto.FLOAT
    return _save(_model(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        [helper.make_tensor_value_info("x", f32, [2, 16])],
        [helper.make_tensor_value_info("y", f32, [2, 8])],
        [numpy_helper.from_array(WEIGHTS, "w")], "static"), path)


def fp16_image_graph(path: Path) -> Path:
    """``image`` uint8 [batch, 3, 4, 4] -> float16, / 255, flattened -> MatMul -> ``embedding`` float16 [batch, 8]."""
    onnx = optional_module("onnx")
    helper, numpy_helper, proto = onnx.helper, onnx.numpy_helper, onnx.TensorProto
    nodes = [
        helper.make_node("Cast", ["image"], ["pixels"], to=proto.FLOAT16),
        helper.make_node("Div", ["pixels", "max"], ["scaled"]),
        helper.make_node("Flatten", ["scaled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "w"], ["embedding"]),
    ]
    initializers = [numpy_helper.from_array(np.array(255, np.float16), "max"),
                    numpy_helper.from_array(IMAGE_WEIGHTS, "w")]
    return _save(_model(nodes, [helper.make_tensor_value_info("image", proto.UINT8, ["batch", 3, 4, 4])],
                        [helper.make_tensor_value_info("embedding", proto.FLOAT16, ["batch", 8])],
                        initializers, "fp16"), path)


def int8_graph(path: Path) -> Path:
    """``x`` float32 [batch, 16] -> Q/DQ (int8) -> MatMul with Q/DQ int8 weights -> ``y`` float32 [batch, 8]."""
    onnx = optional_module("onnx")
    helper, numpy_helper, f32 = onnx.helper, onnx.numpy_helper, onnx.TensorProto.FLOAT
    quantized = np.clip(np.round(WEIGHTS / WEIGHT_SCALE), -127, 127).astype(np.int8)
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["xd"]),
        helper.make_node("DequantizeLinear", ["wq", "ws", "z"], ["wd"]),
        helper.make_node("MatMul", ["xd", "wd"], ["y"]),
    ]
    initializers = [numpy_helper.from_array(SCALE, "s"), numpy_helper.from_array(np.int8(0), "z"),
                    numpy_helper.from_array(WEIGHT_SCALE, "ws"), numpy_helper.from_array(quantized, "wq")]
    return _save(_model(nodes, [helper.make_tensor_value_info("x", f32, ["batch", 16])],
                        [helper.make_tensor_value_info("y", f32, ["batch", 8])], initializers, "int8"), path)


def two_dynamic_axes_graph(path: Path) -> Path:
    """``x`` float32 [batch, length] -> Relu -> ``y``: a dynamic axis besides the batch."""
    onnx = optional_module("onnx")
    helper, f32 = onnx.helper, onnx.TensorProto.FLOAT
    return _save(_model([helper.make_node("Relu", ["x"], ["y"])],
                        [helper.make_tensor_value_info("x", f32, ["batch", "length"])],
                        [helper.make_tensor_value_info("y", f32, ["batch", "length"])], [], "dynamic"), path)


def plugin_graph(path: Path) -> Path:
    """``x`` float16 [batch, 16] -> KhaiScale (the test plugin, y = 2 * x) -> ``y`` float16 [batch, 16]."""
    onnx = optional_module("onnx")
    helper, f16 = onnx.helper, onnx.TensorProto.FLOAT16
    graph = helper.make_graph([helper.make_node("KhaiScale", ["x"], ["y"], domain=PLUGIN_DOMAIN)], "plugin",
                              [helper.make_tensor_value_info("x", f16, ["batch", 16])],
                              [helper.make_tensor_value_info("y", f16, ["batch", 16])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PLUGIN_DOMAIN, 1)],
                              ir_version=8)
    return _save(model, path)


PLUGIN_DOMAIN = "trt.plugins"
PLUGIN_SOURCE = Path(__file__).parent / "data" / "khai_scale_plugin.cu"


def build_plugin_library(folder: Path) -> Path:
    """The KhaiScale plugin library, built with nvcc for the GPU's SM against TensorRT's headers."""
    nvcc = shutil.which("nvcc")
    headers = next((path.parent for root in ("/usr/include", "/usr/local/include", "/usr/local/cuda/include")
                    for path in Path(root).rglob("NvInfer.h")), None) if nvcc else None
    if nvcc is None or headers is None:
        pytest.skip("needs nvcc and TensorRT's headers to build the test plugin (make image-test)")
    with cuda_context(0) as context:
        sm = context.compute_capability.replace(".", "")
    library = folder / "libkhai_scale.so"
    subprocess.run([nvcc, "-std=c++17", "-O2", "-diag-suppress", "997", f"-arch=sm_{sm}", "-shared",
                    "-Xcompiler", "-fPIC", "--cudart=static", f"-I{headers}", str(PLUGIN_SOURCE), "-lnvinfer",
                    "-o", str(library)], check=True, capture_output=True)
    return library


def run_engine(serialized: bytes, inputs: dict) -> dict:
    """Run a serialized engine once on ``inputs`` (NumPy arrays by tensor name) inside a CUDA context; its outputs.
    Test support only: the deploy ops' own engine runner is ``trt.engine``."""
    trt = runtime.tensorrt()
    with cuda_context(0) as context:
        cuda = context.cuda
        engine = trt.Runtime(runtime.logger()).deserialize_cuda_engine(serialized)
        execution = engine.create_execution_context()
        buffers, outputs = [], {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                host = np.ascontiguousarray(inputs[name])
                execution.set_input_shape(name, host.shape)
                device = cuda.mem_alloc(host.nbytes)
                cuda.memcpy_htod(device, host)
            else:
                continue
            buffers.append(device)
            execution.set_tensor_address(name, int(device))
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(execution.get_tensor_shape(name))
                host = np.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(name)))
                device = cuda.mem_alloc(host.nbytes)
                buffers.append(device)
                execution.set_tensor_address(name, int(device))
                outputs[name] = (host, device)
        stream = cuda.Stream()
        execution.execute_async_v3(stream.handle)
        stream.synchronize()
        result = {}
        for name, (host, device) in outputs.items():
            cuda.memcpy_dtoh(host, device)
            result[name] = host
        for buffer in buffers:
            buffer.free()
        return result


class Graphs:
    """The tiny graphs, written into one folder (``fixture: graphs``)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def fp32(self) -> Path:
        return fp32_graph(self.folder / "fp32.onnx")

    def fp16_image(self) -> Path:
        return fp16_image_graph(self.folder / "fp16.onnx")

    def int8(self) -> Path:
        return int8_graph(self.folder / "int8.onnx")

    def static(self) -> Path:
        return static_graph(self.folder / "static.onnx")

    def two_dynamic_axes(self) -> Path:
        return two_dynamic_axes_graph(self.folder / "dynamic.onnx")

    def plugin(self) -> Path:
        return plugin_graph(self.folder / "plugin.onnx")


@pytest.fixture
def graphs(tmp_path):
    """The tiny ONNX graphs (skips without onnx, pycuda, TensorRT or a CUDA device)."""
    if not GPU:
        pytest.skip("needs onnx, pycuda, TensorRT and a CUDA device (make image-test)")
    folder = tmp_path / "graphs"
    folder.mkdir()
    return Graphs(folder)


@pytest.fixture(scope="session")
def plugin_library(tmp_path_factory):
    """The KhaiScale plugin library (built once per session; skips without a GPU, nvcc or TensorRT's headers)."""
    if not GPU:
        pytest.skip("needs onnx, pycuda, TensorRT and a CUDA device (make image-test)")
    return build_plugin_library(tmp_path_factory.mktemp("plugin"))


@pytest.fixture
def engine_run():
    """``run_engine``: run a serialized engine once on NumPy inputs."""
    return run_engine


@pytest.fixture
def expected():
    """The tiny graphs' weights and scales, to compute their outputs with NumPy."""
    return {"weights": WEIGHTS, "image_weights": IMAGE_WEIGHTS, "scale": SCALE, "weight_scale": WEIGHT_SCALE}


# --- Jobs ----------------------------------------------------------------------------------------------------------
SOURCE = "5" * 64  # the checkpoint the test exports come from
FP16 = {"precision": "fp16", "method": "ptq_fp16", "tool": "modelopt", "tool_version": "0.41", "explicit": False,
        "checkpoint": SOURCE}


def file_entry(path: str, content: bytes) -> dict:
    """An ``export.json`` file entry."""
    return {"path": path, "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}


def tensor(name: str, dtype: str, shape: list) -> dict:
    """An ``export.json`` tensor."""
    return {"name": name, "dtype": dtype, "shape": shape}


def put(inputs: Path, content: bytes, schema: str) -> dict:
    """``content`` written into a Job's ``inputs`` by digest; its reference."""
    inputs.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(content).hexdigest()
    (inputs / sha).write_bytes(content)
    return {"uri": f"file://{sha}", "sha256": sha, "schema": schema}


class Export:
    """An export's files and ``export.json``, staged by digest into a Job's inputs the way the host stages them."""

    def __init__(self, files, graphs, quantization=None, batch_size=-1):
        self.files = files  # exported path -> bytes
        self.document = {
            "schema": "khai.export.v1", "model": "tiny", "format": "onnx", "opset_version": 17,
            "batch_size": batch_size, "source": SOURCE, "producer": {"package": "khai-pytorch", "version": "0"},
            "graphs": [{"name": name, "file": file_entry(file, files[file]),
                        "external_data": [file_entry(path, files[path]) for path in external],
                        "inputs": inputs, "outputs": outputs}
                       for name, file, external, inputs, outputs in graphs],
            "quantization": quantization, "validation": {"onnx_checker": True},
        }

    def stage(self, inputs: Path) -> dict:
        """The ``Exported`` result, its objects written into ``inputs``."""
        return {"schema_version": 1,
                "metadata": put(inputs, json.dumps(self.document).encode(), "model-export-metadata"),
                "files": [put(inputs, content, "model-onnx") for content in self.files.values()], "provenance": {}}


def tiny_export(graphs: "Graphs", quantization=FP16) -> Export:
    """An Export of the tiny graphs: ``image`` (FP16, uint8 image input) and ``matmul`` (FP32, its weights as external
    data, which the graph names ``fp32.onnx.data``: it must sit beside the graph under that name).
    """
    image, matmul = graphs.fp16_image(), graphs.fp32()
    data = matmul.with_name("fp32.onnx.data")
    files = {image.name: image.read_bytes(), matmul.name: matmul.read_bytes(), data.name: data.read_bytes()}
    return Export(files, [
        ("image", image.name, (), [tensor("image", "uint8", ["batch", 3, 4, 4])],
         [tensor("embedding", "float16", ["batch", 8])]),
        ("matmul", matmul.name, (data.name,), [tensor("x", "float32", ["batch", 16])],
         [tensor("y", "float32", ["batch", 8])]),
    ], quantization)


def plugin_export(graphs: "Graphs") -> Export:
    """An Export of the KhaiScale plugin graph ``scale`` (FP16, ``x`` -> 2 * x)."""
    graph = graphs.plugin()
    return Export({graph.name: graph.read_bytes()}, [
        ("scale", graph.name, (), [tensor("x", "float16", ["batch", 16])], [tensor("y", "float16", ["batch", 16])]),
    ], FP16)


def run_job(root: Path, step: str, operation: str, component: str, methods: dict,
            request: Callable[[Path], dict]) -> tuple:
    """Run a component Job as ``khai-op run`` does, under KHAI_STACK=deploy, in a Job directory laid out as the host
    lays it out under ``root``; ``request(inputs)`` stages its inputs and returns the component's request. The Job's
    paths and exit code.
    """
    directory = root / Root.JOBS.value / "plan_1" / "project_1" / step
    (directory / "inputs").mkdir(parents=True)
    paths = container.JobPaths(directory / "job.json", directory / "inputs", directory / "outputs")
    payload = {"contract_version": 1, "operation": operation, "model": "tiny", "pack": "", "checkpoint": "",
               "config": {}, "output": ".",
               "options": {"component": component, "methods": methods, "request": request(paths.inputs)}}
    job = {"schema_version": 1, "operation": operation, "payload_type": OPERATION_TYPE, "payload": payload,
           "plan_id": "plan_1", "project_id": "project_1", "run_id": "run_1", "step_id": step,
           "stage": Stage.RUN.value, "idempotency_key": step}
    paths.job.write_text(json.dumps(JobRequest.check(job, "job")))
    values = {**container.settings(), "cancel_poll_s": 0, "roots": {name: str(root / name) for name in Root.values()}}
    with mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: "deploy"}):
        plugins.reset()
        try:
            return paths, container.run(paths, values)
        finally:
            plugins.reset()


@pytest.fixture
def jobs():
    """Job support: ``Export``, ``tensor``, ``put``, ``tiny_export(graphs)``, ``plugin_export(graphs)``,
    ``run_job(...)``, ``SOURCE``, ``FP16``."""
    return SimpleNamespace(Export=Export, tensor=tensor, put=put, tiny_export=tiny_export,
                           plugin_export=plugin_export, run_job=run_job, SOURCE=SOURCE, FP16=FP16)
