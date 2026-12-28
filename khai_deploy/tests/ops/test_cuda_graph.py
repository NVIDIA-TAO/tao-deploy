# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capturing work as a CUDA graph (``ops.cuda.graph``), on the GPU (``make image-test``): a captured engine computes on
its input buffers as they are at each launch; work that cannot be captured gives no graph, and the stream still works.
"""
import numpy as np
import pytest
from khai.core.errors import KhaiError
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.cuda.graph import capture
from khai_deploy.ops.trt.builder import BuildOptions, build_engine
from khai_deploy.ops.trt.engine import EngineRunner

OPTIONS = BuildOptions(workspace_mb=256, optimization_level=3, hardware_compatibility="none", batch=(1, 4, 8))


@pytest.fixture
def serialized(graphs):
    with cuda_context(0):
        return build_engine(graphs.fp32(), OPTIONS).serialized


def _download(runner, stream):
    runner.buffers["y"].download(stream)
    stream.synchronize()
    return runner.buffers["y"].host.copy()


@pytest.mark.gpu
def test_a_captured_engine_computes_on_what_its_inputs_hold_at_each_launch(serialized, expected):
    with cuda_context(0) as context, EngineRunner(serialized, context, "fp32") as runner:
        stream = context.cuda.Stream()
        runner.prepare(4)
        runner.feed(runner.synthetic_inputs(), stream)
        with capture(stream, runner.enqueue) as graph:
            for seed in (1, 2):
                x = np.random.default_rng(seed).standard_normal((4, 16)).astype(np.float32)
                runner.feed({"x": x}, stream)
                graph.launch(stream)
                np.testing.assert_allclose(_download(runner, stream), x @ expected["weights"], rtol=1e-2, atol=1e-2)
        graph.close()  # a second close does nothing


@pytest.mark.gpu
def test_work_that_cannot_be_captured_gives_no_graph_and_leaves_the_stream_usable(serialized, expected, caplog):
    with cuda_context(0) as context, EngineRunner(serialized, context, "fp32") as runner:
        stream, calls = context.cuda.Stream(), []

        def refuses(stream):
            calls.append("run")
            if len(calls) == 2:
                raise KhaiError("op_failed", "refused in a capture")

        def waits(stream):  # waiting for the GPU is what a capture does not allow
            runner.enqueue(stream)
            try:
                stream.synchronize()
            except context.cuda.Error:
                pass

        runner.prepare(4)
        x = np.ones((4, 16), np.float32)
        runner.feed({"x": x}, stream)
        assert capture(stream, refuses) is None and "refused in a capture" in caplog.text
        assert capture(stream, waits) is None and "CUDA_ERROR_STREAM_CAPTURE" in caplog.text
        runner.enqueue(stream)
        np.testing.assert_allclose(_download(runner, stream), x @ expected["weights"], rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
def test_an_error_of_the_first_normal_run_is_raised(graphs):
    def fails(stream):
        raise KhaiError("op_failed", "broken")

    with cuda_context(0) as context, pytest.raises(KhaiError, match="broken"):
        capture(context.cuda.Stream(), fails)
