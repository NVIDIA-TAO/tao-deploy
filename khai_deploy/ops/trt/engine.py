# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a TensorRT engine: deserialize it, make one execution context, bind I/O buffers for one batch and
enqueue runs on a stream (``execute_async_v3``).

An engine is built with at most one dynamic axis, the batch (``trt.builder``): ``prepare(batch)`` sets every
dynamic input to that batch (within its profile) and binds an input and output buffer per tensor. Inputs are
fed as NumPy arrays of the engine's element types and shapes; ``synthetic_inputs`` makes such arrays when only
the shapes matter (timing). Use inside a CUDA context (``ops.cuda.context``); ``close`` (or the ``with``
block) frees the buffers and the engine.
"""
import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, ValidationError
from khai_deploy.ops.cuda.context import CudaContext
from khai_deploy.ops.cuda.memory import Buffer
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.inspect import EngineTensorInfo, device_memory_bytes, io_tensors

LOG = logging.getLogger(__name__)


class EngineRunner:
    """One deserialized engine, its execution context and, once prepared, its I/O buffers for one batch."""

    def __init__(self, serialized: bytes, context: CudaContext, name: str = "engine") -> None:
        """Deserialize ``serialized`` in ``context``; ``invalid_arguments`` (with TensorRT's errors) when this
        TensorRT cannot load it (another TensorRT version, another GPU, not an engine).
        """
        trt, logger = runtime.tensorrt(), runtime.logger()
        logger.clear()
        self.name, self.cuda = name, context.cuda
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
        if self.engine is None:
            errors = "; ".join(logger.errors()) or "no error was reported"
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"TensorRT cannot load {name}: {errors}")
        self.tensors = io_tensors(self.engine)
        self.execution = self.engine.create_execution_context()
        if self.execution is None:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"TensorRT cannot make an execution context for {name}")
        self.buffers: dict[str, Buffer] = {}
        self.batch: int | None = None

    def __enter__(self) -> "EngineRunner":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def inputs(self) -> list[EngineTensorInfo]:
        """The engine's inputs, in its order."""
        return [tensor for tensor in self.tensors if tensor.mode == "input"]

    @property
    def outputs(self) -> list[EngineTensorInfo]:
        """The engine's outputs, in its order."""
        return [tensor for tensor in self.tensors if tensor.mode == "output"]

    @property
    def device_memory_bytes(self) -> int:
        """The device memory the execution context takes besides the weights."""
        return device_memory_bytes(self.engine)

    def batch_range(self) -> tuple[int, int] | None:
        """The smallest and largest batch the engine runs (its dynamic inputs' profile); None for a static engine."""
        ranges = {(tensor.profile[0][0], tensor.profile[2][0]) for tensor in self.inputs if tensor.profile}
        if len(ranges) > 1:
            raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: its inputs have different batch ranges {ranges}")
        return next(iter(ranges), None)

    def prepare(self, batch: int) -> None:
        """Set every dynamic input to ``batch`` and bind a buffer per tensor (replacing earlier ones).
        ``invalid_arguments`` for a batch outside the engine's profile, or another than a static engine's.
        """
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
            if -1 in shape:
                raise KhaiError(ErrorCode.OP_FAILED.value, f"{self.name}: {tensor.name} {shape} is not resolved")
            dtype = trt.nptype(self.engine.get_tensor_dtype(tensor.name))
            buffer = self.buffers[tensor.name] = Buffer(self.cuda, shape, dtype)
            self.execution.set_tensor_address(tensor.name, buffer.address)
        self.batch = batch

    def feed(self, inputs: Mapping[str, np.ndarray], stream: Any) -> None:
        """Copy ``inputs`` (every engine input by name, of its prepared shape and element type) to the device
        on ``stream``; ``invalid_arguments`` for a missing input or another shape or element type.
        """
        self._require_prepared()
        for tensor in self.inputs:
            if tensor.name not in inputs:
                raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                      f"{self.name}: no value for input {tensor.name}")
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
        """Enqueue one run on ``stream`` (the inputs as last fed); ``op_failed`` when TensorRT refuses it."""
        if not self.execution.execute_async_v3(stream.handle):
            errors = "; ".join(runtime.logger().errors()) or "no error was reported"
            raise KhaiError(ErrorCode.OP_FAILED.value, f"TensorRT could not run {self.name}: {errors}")

    def run(self, inputs: Mapping[str, np.ndarray], stream: Any) -> dict[str, np.ndarray]:
        """Feed ``inputs``, run once and return copies of the outputs by name."""
        self.feed(inputs, stream)
        self.enqueue(stream)
        for tensor in self.outputs:
            self.buffers[tensor.name].download(stream)
        stream.synchronize()
        return {tensor.name: self.buffers[tensor.name].host.copy() for tensor in self.outputs}

    def synthetic_inputs(self, seed: int = 0) -> dict[str, np.ndarray]:
        """Inputs of the prepared batch's shapes and the engine's element types, for timing: uint8 images over
        0..255, 0 / 1 for integer and boolean inputs (always valid token ids and masks), standard normal floats.
        """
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
        """Free the buffers, the execution context and the engine."""
        self._free()
        self.execution = self.engine = None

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
