# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU resource/validation checks; the real TensorRT/CUDA path has separate GPU tests."""

from types import SimpleNamespace

import numpy as np
import pytest
from khai.core.errors import KhaiError
from khai_deploy.ops.trt import engine
from khai_deploy.ops.trt.inspect import EngineTensorInfo


@pytest.fixture
def runner(monkeypatch):
    allocations = []
    execution = SimpleNamespace(
        set_input_shape=lambda name, shape: True,
        get_tensor_shape=lambda name: (2, 4),
        set_tensor_address=lambda name, address: True,
        execute_async_v3=lambda handle: False,
    )
    native = SimpleNamespace(
        create_execution_context=lambda: execution,
        get_tensor_dtype=lambda name: np.float32,
    )
    logger = SimpleNamespace(clear=lambda: None, errors=lambda: ["launch failed"])
    trt = SimpleNamespace(
        Runtime=lambda log: SimpleNamespace(deserialize_cuda_engine=lambda data: native),
        nptype=lambda dtype: dtype,
    )

    class Buffer:
        def __init__(self, cuda, shape, dtype):
            self.host, self.address, self.freed = np.empty(shape, dtype=dtype), len(allocations) + 1, 0
            allocations.append(self)

        def free(self):
            self.freed += 1

        def upload(self, stream):
            pass

    monkeypatch.setattr(engine.runtime, "tensorrt", lambda: trt)
    monkeypatch.setattr(engine.runtime, "logger", lambda: logger)
    monkeypatch.setattr(engine, "io_tensors", lambda native: [
        EngineTensorInfo("x", "input", "float32", (-1, 4), ((1, 4), (2, 4), (4, 4))),
        EngineTensorInfo("y", "output", "float32", (-1, 4)),
    ])
    monkeypatch.setattr(engine, "Buffer", Buffer)
    return SimpleNamespace(engine=engine.EngineRunner(b"engine", SimpleNamespace(cuda=None)),
                           execution=execution, allocations=allocations)


def test_invalid_batch_allocates_nothing_and_reprepare_releases_old_buffers(runner):
    with runner.engine as loaded:
        with pytest.raises(KhaiError, match="runs batches 1..4, not 8"):
            loaded.prepare(8)
        assert not runner.allocations
        loaded.prepare(2)
        loaded.prepare(2)
        assert [buffer.freed for buffer in runner.allocations] == [1, 1, 0, 0]
    runner.engine.close()
    assert all(buffer.freed == 1 for buffer in runner.allocations)


def test_binding_failure_releases_partially_allocated_buffers(runner):
    runner.execution.set_tensor_address = lambda name, address: name != "y"
    with pytest.raises(KhaiError, match="cannot bind y"), runner.engine as loaded:
        loaded.prepare(2)
    assert len(runner.allocations) == 2 and all(buffer.freed == 1 for buffer in runner.allocations)


def test_invalid_inputs_and_failed_execution_still_release_buffers(runner):
    with pytest.raises(KhaiError, match="launch failed"), runner.engine as loaded:
        loaded.prepare(2)
        stream = SimpleNamespace(handle=1)
        with pytest.raises(KhaiError, match="no value for input x"):
            loaded.feed({}, stream)
        with pytest.raises(KhaiError, match="the engine takes"):
            loaded.feed({"x": np.zeros((1, 4), np.float32)}, stream)
        loaded.feed({"x": np.zeros((2, 4), np.float32)}, stream)
        loaded.enqueue(stream)
    assert all(buffer.freed == 1 for buffer in runner.allocations)
