# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One compiled engine, ready to run under a profiler: what ``profile_engine`` and ``profile_kernels`` share.

``profiled_engine`` finds the request's engine and plugin libraries in the Job and checks that they run here. ``run``
starts ``ops.trt.traced_runs``, a process of its own that runs the engine, under a profiler given by the caller.
"""
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from khai.core.cv.schema.components import Compiled
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError
from khai_deploy.ops.compiled import StagedEngine, needed_plugins, plugin_libraries, staged_engine
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.hardware import check_runs_here, hardware_profile
from khai_deploy.ops.process import last_lines
from khai_deploy.ops.trt.plugins import PluginLibrary

DEVICE = 0  # the Job's GPU: the first the container sees
RUNS_MODULE = "khai_deploy.ops.trt.traced_runs"

Profiler = Callable[[Sequence[str], Path], tuple[Path, str]]  # (command, folder) -> its report, what was printed


@dataclass(frozen=True)
class ProfiledEngine:
    """An engine in the Job, its file, the plugin libraries it needs and the GPU it is to run on."""

    engine: StagedEngine
    path: Path
    libraries: list[PluginLibrary]
    hardware: dict[str, Any]

    def run(self, profiler: Profiler, folder: Path, batch: int, warmup_runs: int,
            profiled_runs: int) -> tuple[Path, dict[str, Any]]:
        """Run the engine under ``profiler`` with its files in ``folder`` (made here): the profiler's report, and the
        engine's ``layers`` as TensorRT describes them with the ``gpu_state`` over the profiled runs. A typed error of
        the process is raised here; ``op_failed`` when it did not finish.
        """
        folder.mkdir()
        job, answer = folder / "job.json", folder / "answer.json"
        job.write_text(json.dumps({
            "device": DEVICE, "graph": self.engine.graph, "engine": str(self.path), "answer": str(answer),
            "plugins": [{"sha256": library.sha256, "path": str(library.path)} for library in self.libraries],
            "batch": batch, "warmup_runs": warmup_runs, "profiled_runs": profiled_runs}))
        report, written = profiler([sys.executable, "-m", RUNS_MODULE, str(job)], folder)
        if not answer.is_file():
            raise KhaiError(ErrorCode.OP_FAILED.value,
                            f"the profiled runs of graph {self.engine.graph} did not finish: {last_lines(written)}")
        given = json.loads(answer.read_text())
        if "error" in given:
            raise KhaiError(given["error"]["code"], given["error"]["message"])
        layers = [layer if isinstance(layer, dict) else {"Name": str(layer)} for layer in given["layers"]]
        return report, {**given, "layers": layers}


def profiled_engine(compiled: Compiled, graph: Optional[str], artifacts: Any) -> ProfiledEngine:
    """The engine of ``graph`` (the only one when None) from the Job's inputs. ``invalid_arguments`` or
    ``checksum_mismatch`` as ``ops.compiled`` and ``ops.hardware.check_runs_here`` say, ``not_available`` without a GPU.
    """
    entry = next(entry for entry in compiled.engines if graph in (None, entry.graph))
    engine = staged_engine(entry, artifacts)
    references = [reference.to_json() for reference in compiled.plugins]
    needed_plugins([engine], references)
    libraries = plugin_libraries(references, artifacts)
    with cuda_context(DEVICE) as device:
        here = hardware_profile(device)
    check_runs_here(engine.metadata.hardware.to_json(), engine.metadata.build.hardware_compatibility, here,
                    engine.graph)
    return ProfiledEngine(engine, artifacts.path(entry.engine.to_json()), libraries, here)
