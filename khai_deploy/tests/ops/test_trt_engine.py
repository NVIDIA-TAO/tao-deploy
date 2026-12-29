# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Running a built engine (``ops.trt.engine``) and timing it (``ops.cuda.timing``).

On the GPU (``make image-test``): the runner computes what NumPy does at any batch of the profile and at a static
engine's batch, refuses another batch, an input of another shape or type and bytes that are not an engine, makes
synthetic inputs of the engine's types and frees its buffers; CUDA events time its runs; the context is popped
after an error. Without a GPU: the timing summary and the timing loop on a fake driver."""
import numpy as np
import pytest
from khai.core.errors import KhaiError
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.cuda.timing import summarize, time_runs
from khai_deploy.ops.trt.builder import BuildOptions, build_engine
from khai_deploy.ops.trt.engine import EngineRunner

TF32 = {"rtol": 1e-2, "atol": 1e-2}  # TensorRT runs float32 matmuls in TF32 on Ampere and later
OPTIONS = BuildOptions(workspace_mb=256, optimization_level=3, hardware_compatibility="none", batch=(1, 4, 8))


def _built(path):
    with cuda_context(0):
        return build_engine(path, OPTIONS).serialized


def test_the_timing_summary_is_the_median_the_percentiles_and_the_mean():
    timing = summarize([4.0, 1.0, 3.0, 2.0, 100.0])
    assert (timing.runs, timing.median_ms, timing.mean_ms) == (5, 3.0, 22.0)
    assert 80.0 < timing.p95_ms < timing.p99_ms < 100.0
    with pytest.raises(ValueError, match="no timed run"):
        summarize([])


def test_time_runs_warms_up_untimed_then_times_each_run_between_two_events():
    calls = []

    class Stream:
        def synchronize(self):
            calls.append("sync")

    class Event:
        def record(self, stream):
            calls.append("record")

        def synchronize(self):
            pass

        def time_since(self, start):
            return 2.5

    class Cuda:
        pass

    Cuda.Event = Event
    times = time_runs(Cuda, Stream(), lambda stream: calls.append("run"), warmup=2, timed=3)
    assert times == [2.5, 2.5, 2.5]
    assert calls[:3] == ["run", "run", "sync"]
    assert calls[3:] == ["record", "run", "record"] * 3


@pytest.mark.gpu
def test_the_runner_computes_the_matmul_at_every_batch_of_its_profile(graphs, expected):
    serialized = _built(graphs.fp32())
    with cuda_context(0) as context, EngineRunner(serialized, context, "fp32") as runner:
        stream = context.cuda.Stream()
        assert runner.batch_range() == (1, 8) and runner.device_memory_bytes >= 0
        for batch in (1, 3, 8):
            runner.prepare(batch)
            x = np.random.default_rng(batch).standard_normal((batch, 16)).astype(np.float32)
            y = runner.run({"x": x}, stream)["y"]
            np.testing.assert_allclose(y, x @ expected["weights"], **TF32)
        with pytest.raises(KhaiError, match="runs batches 1..8, not 9") as raised:
            runner.prepare(9)
        assert raised.value.code == "invalid_arguments"


@pytest.mark.gpu
def test_a_static_engine_runs_only_its_batch(graphs, expected):
    serialized = _built(graphs.static())
    with cuda_context(0) as context, EngineRunner(serialized, context, "static") as runner:
        assert runner.batch_range() is None
        with pytest.raises(KhaiError, match="built for batch 2, not 4"):
            runner.prepare(4)
        runner.prepare(2)
        x = np.ones((2, 16), np.float32)
        np.testing.assert_allclose(runner.run({"x": x}, context.cuda.Stream())["y"], x @ expected["weights"],
                                   **TF32)


@pytest.mark.gpu
def test_inputs_of_another_shape_or_type_and_unprepared_runs_are_refused(graphs):
    serialized = _built(graphs.fp16_image())
    with cuda_context(0) as context, EngineRunner(serialized, context, "image") as runner:
        stream = context.cuda.Stream()
        with pytest.raises(KhaiError, match="prepare a batch"):
            runner.feed({}, stream)
        runner.prepare(2)
        for inputs, message in (({}, "no value for input image"),
                                ({"image": np.zeros((2, 3, 4, 4), np.float32)}, "float32"),
                                ({"image": np.zeros((3, 3, 4, 4), np.uint8)}, r"\[3, 3, 4, 4\]")):
            with pytest.raises(KhaiError, match=message) as raised:
                runner.feed(inputs, stream)
            assert raised.value.code == "invalid_arguments"


@pytest.mark.gpu
def test_synthetic_inputs_have_the_engines_types_and_the_prepared_batch(graphs):
    serialized = _built(graphs.fp16_image())
    with cuda_context(0) as context, EngineRunner(serialized, context, "image") as runner:
        runner.prepare(4)
        image = runner.synthetic_inputs()["image"]
        assert image.dtype == np.uint8 and image.shape == (4, 3, 4, 4) and image.max() > 1
        outputs = runner.run(runner.synthetic_inputs(), context.cuda.Stream())
        assert outputs["embedding"].dtype == np.float16 and outputs["embedding"].shape == (4, 8)
        runner.close()
        assert runner.buffers == {} and runner.engine is None


@pytest.mark.gpu
def test_cuda_events_time_the_runners_runs(graphs):
    serialized = _built(graphs.fp32())
    with cuda_context(0) as context, EngineRunner(serialized, context, "fp32") as runner:
        stream = context.cuda.Stream()
        runner.prepare(8)
        runner.feed(runner.synthetic_inputs(), stream)
        times = time_runs(context.cuda, stream, runner.enqueue, warmup=3, timed=20)
    assert len(times) == 20 and all(time > 0 for time in times)


@pytest.mark.gpu
def test_bytes_that_are_not_an_engine_are_refused_and_the_context_is_popped(graphs):
    with cuda_context(0) as context:
        cuda = context.cuda
        with pytest.raises(KhaiError, match="TensorRT cannot load junk") as raised:
            EngineRunner(b"not an engine", context, "junk")
    assert raised.value.code == "invalid_arguments"
    assert cuda.Context.get_current() is None
