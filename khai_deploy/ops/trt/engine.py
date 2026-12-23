# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A built engine, loaded with this worker's TensorRT: the proof that it runs where it was built, and what
the engine says of itself. The caller holds the GPU's CUDA context (``ops.cuda.context.cuda_context``).
"""
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from khai.core.cv.api import ErrorCode
from khai.core.cv.api import KhaiError, ValidationError

from khai_deploy.ops.cuda.context import CudaContext
from khai_deploy.ops.cuda.memory import Buffer
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.inspect import (
    EngineTensorInfo,
    device_memory_bytes,
    io_tensors,
)


def layer_count(path: Path) -> int:
    """The number of layers of the engine at ``path``; ``KhaiError`` (``op_failed``) with TensorRT's recent
    errors when this worker's TensorRT cannot load it.
    """
    trt = runtime.tensorrt()
    log = runtime.logger()
    log.clear()
    engine = trt.Runtime(log).deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"TensorRT cannot load the engine it built ({path.name}): " + " | ".join(log.errors()))
    return engine.num_layers


class EngineRunner:
    """A deserialized engine and its context/buffers; close before leaving the CUDA context."""

    def __init__(self, serialized: bytes, context: CudaContext, name: str = "engine") -> None:
        trt, logger = runtime.tensorrt(), runtime.logger()
        logger.clear()
        self.name, self.cuda = name, context.cuda
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(serialized)
        if self.engine is None:
            errors = "; ".join(logger.errors()) or "no error was reported"
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"TensorRT cannot load {name}: {errors}")
        self.tensors = io_tensors(self.engine)
        self.execution = self.engine.create_execution_context()
        if self.execution is None:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"TensorRT cannot make an execution context for {name}")
        self.buffers: dict[str, Buffer] = {}
        self.batch: int | None = None

    def __enter__(self) -> "EngineRunner":  # noqa: PYI034 - Python 3.10 has no typing.Self
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def inputs(self) -> list[EngineTensorInfo]:
        """Inputs in engine order."""
        return [tensor for tensor in self.tensors if tensor.mode == "input"]

    @property
    def outputs(self) -> list[EngineTensorInfo]:
        """Outputs in engine order."""
        return [tensor for tensor in self.tensors if tensor.mode == "output"]

    @property
    def device_memory_bytes(self) -> int:
        """Execution-context memory besides weights."""
        return device_memory_bytes(self.engine)

    def batch_range(self) -> tuple[int, int] | None:
        """Dynamic inputs' common batch limits, or None for a static engine."""
        ranges = {(tensor.profile[0][0], tensor.profile[2][0]) for tensor in self.inputs if tensor.profile}
        if len(ranges) > 1:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: its inputs have different batch ranges {ranges}")
        return next(iter(ranges), None)

    def prepare(self, batch: int) -> None:
        """Set input shapes and allocate/bind I/O, refusing an unsupported batch."""
        limits = self.batch_range()
        if limits is not None and not limits[0] <= batch <= limits[1]:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"{self.name} runs batches {limits[0]}..{limits[1]}, not {batch}")
        if limits is None and self.inputs and self.inputs[0].shape[0] != batch:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"{self.name} is built for batch {self.inputs[0].shape[0]}, not {batch}")
        self._free()
        for tensor in self.inputs:
            shape = self._shape(tensor, batch)
            if tensor.profile is not None and not self.execution.set_input_shape(tensor.name, shape):
                raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: TensorRT refused {tensor.name} {shape}")
        trt = runtime.tensorrt()
        for tensor in self.tensors:
            shape = tuple(self.execution.get_tensor_shape(tensor.name))
            if any(size < 0 for size in shape):
                raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: {tensor.name} {shape} is not resolved")
            dtype = trt.nptype(self.engine.get_tensor_dtype(tensor.name))
            buffer = self.buffers[tensor.name] = Buffer(self.cuda, shape, dtype)
            if self.execution.set_tensor_address(tensor.name, buffer.address) is False:
                raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: cannot bind {tensor.name}")
        self.batch = batch

    def feed(self, inputs: Mapping[str, np.ndarray], stream: Any) -> None:
        """Upload every input at its prepared shape and dtype."""
        self._require_prepared()
        for tensor in self.inputs:
            if tensor.name not in inputs:
                raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{self.name}: no value for input {tensor.name}")
            value, buffer = np.asarray(inputs[tensor.name]), self.buffers[tensor.name]
            if value.shape != buffer.host.shape or value.dtype != buffer.host.dtype:
                raise ValidationError(
                    ErrorCode.INVALID_ARGUMENTS.value,
                    f"{self.name}: input {tensor.name} is {value.dtype}{list(value.shape)}, "
                    f"the engine takes {buffer.host.dtype}{list(buffer.host.shape)}",
                )
            np.copyto(buffer.host, value)
            buffer.upload(stream)

    def enqueue(self, stream: Any) -> None:
        """Launch one run with the last uploaded inputs."""
        self._require_prepared()
        if not self.execution.execute_async_v3(stream.handle):
            errors = "; ".join(runtime.logger().errors()) or "no error was reported"
            raise KhaiError(ErrorCode.OP_FAILED.value, f"TensorRT could not run {self.name}: {errors}")

    def run(self, inputs: Mapping[str, np.ndarray], stream: Any) -> dict[str, np.ndarray]:
        """Upload, execute, download and return owned output copies."""
        self.feed(inputs, stream)
        self.enqueue(stream)
        for tensor in self.outputs:
            self.buffers[tensor.name].download(stream)
        stream.synchronize()
        return {tensor.name: self.buffers[tensor.name].host.copy() for tensor in self.outputs}

    def synthetic_inputs(self, seed: int = 0) -> dict[str, np.ndarray]:
        """Timing inputs: uint8 pixels, 0/1 integers and masks, standard-normal floats."""
        self._require_prepared()
        rng, values = np.random.default_rng(seed), {}
        for tensor in self.inputs:
            shape, dtype = self.buffers[tensor.name].host.shape, self.buffers[tensor.name].host.dtype
            if dtype == np.uint8:
                values[tensor.name] = rng.integers(0, 256, size=shape, dtype=np.uint8)
            elif dtype.kind in "iub":
                values[tensor.name] = rng.integers(0, 2, size=shape).astype(dtype)
            else:
                values[tensor.name] = rng.standard_normal(shape).astype(dtype)
        return values

    def close(self) -> None:
        """Release buffers, then the execution context, engine and runtime in lifetime order."""
        self._free()
        self.execution = self.engine = self.runtime = None

    def _free(self) -> None:
        for buffer in self.buffers.values():
            buffer.free()
        self.buffers, self.batch = {}, None

    def _require_prepared(self) -> None:
        if self.batch is None:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: prepare a batch before feeding it")

    @staticmethod
    def _shape(tensor: EngineTensorInfo, batch: int) -> tuple[int, ...]:
        return (batch, *tensor.shape[1:]) if tensor.profile is not None else tensor.shape
