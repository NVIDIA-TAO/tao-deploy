# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One engine run a number of times, alone in a process: what ``ops.profiled_engine`` starts under a profiler, as
``python -m khai_deploy.ops.trt.traced_runs <job.json>``.

The job names the engine's file, its plugin libraries, the batch, the runs and the ``answer`` file. The answer is the
engine's layers as TensorRT describes them and the GPU's state over the profiled runs, or the typed error that stopped
it, ``{"error": {"code", "message"}}``. The runs are launched kernel by kernel, not as a CUDA graph, and one ends before
the next starts, so a trace has each one's kernels under their layers.
"""
import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from khai.core.errors import KhaiError
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.gpu_state import gpu_monitor
from khai_deploy.ops.trt.engine import EngineRunner
from khai_deploy.ops.trt.inspect import layers
from khai_deploy.ops.trt.plugins import PluginLibrary, load_plugin_libraries


def traced_runs(job: Mapping[str, Any]) -> dict[str, Any]:
    """Run the job's engine; its layers and the GPU's state."""
    libraries = [PluginLibrary(entry["sha256"], Path(entry["path"])) for entry in job["plugins"]]
    with cuda_context(job["device"]) as device:
        load_plugin_libraries(libraries)
        with EngineRunner(Path(job["engine"]).read_bytes(), device, job["graph"]) as runner:
            stream, monitor = device.cuda.Stream(), gpu_monitor(device)
            runner.prepare(job["batch"])
            runner.feed(runner.synthetic_inputs(), stream)
            stream.synchronize()

            def run(times: int) -> None:
                for _ in range(times):
                    runner.enqueue(stream)
                    stream.synchronize()

            run(job["warmup_runs"])
            with monitor.sampling():
                run(job["profiled_runs"])
            return {"layers": layers(runner.engine), "gpu_state": monitor.state()}


def main(argv: Optional[list[str]] = None) -> int:
    """Run the job in ``argv[0]`` and write its answer; 2 for a wrong call, 1 for a typed failure."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m khai_deploy.ops.trt.traced_runs <job.json>", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    job, code = json.loads(Path(args[0]).read_text()), 0
    try:
        answer = traced_runs(job)
    except KhaiError as error:
        answer, code = {"error": {"code": str(error.code), "message": str(error)}}, 1
    Path(job["answer"]).write_text(json.dumps(answer))
    return code


if __name__ == "__main__":
    sys.exit(main())
