# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``profile_engine.nsys``: EngineProfileRequest -> EngineProfile.

Without a GPU: a small trace with nsys's tables is read (kernels go to the layer whose range launched them, warm-up runs
are left out), nodes and layers get their stages, and a request, a failed run and a missing nsys are refused typed. On
the GPU (``make image-test``): a ``student.profile-engine`` Job and the command profile real engines, one with a plugin
layer, and the time of the layers adds up to the run's.
"""
import json
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from khai.core.cv.container import RESULT_FILE, Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import EngineProfile, StageNodes
from khai.core.cv.schema.deploy import EngineProfileDocument, parse_engine_profile
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import registry
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai_deploy.ops import nsys
from khai_deploy.ops.methods.profile_engine import nsys as method
from khai_deploy.ops.process import run_bounded

MS = 1_000_000
PROCESS, OTHER_PROCESS = 7 << 24, 8 << 24
THREAD = PROCESS + 1
PARAMS = {**method_params(Module.PROFILE_ENGINE, "nsys"), "warmup_runs": 2, "profiled_runs": 5}
COMPILE = {**method_params(Module.COMPILE, "tensorrt"), "workspace_mb": 256, "batch": {"min": 1, "opt": 4, "max": 8}}


class Trace:
    """A SQLite trace as nsys exports one: only the tables of what happened."""

    def __init__(self, path):
        self.path, self.texts, self.correlation = path, [], 0
        self.connection = sqlite3.connect(path)
        self.connection.executescript(
            "CREATE TABLE StringIds (id INTEGER, value TEXT);"
            "CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, eventType INTEGER, text TEXT, textId INTEGER,"
            " globalTid INTEGER);"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER,"
            " correlationId INTEGER);"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, globalPid INTEGER,"
            " correlationId INTEGER, shortName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER,"
            " blockY INTEGER, blockZ INTEGER);")

    def text(self, value):
        if value not in self.texts:
            self.texts.append(value)
            self.connection.execute("INSERT INTO StringIds VALUES (?, ?)", (len(self.texts), value))
        return self.texts.index(value) + 1

    def range(self, start, end, text, by_id=False):
        self.connection.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, ?, ?)",
                                (start, end, None if by_id else text, self.text(text) if by_id else None, THREAD))

    def work(self, called, start, end, name):
        """``name`` launched by a call at ``called``; another process has a call of the same number."""
        self.correlation += 1
        for time, thread in ((called, THREAD), (0, OTHER_PROCESS + 1)):
            self.connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
                                    (time, time + 1, thread, self.correlation))
        if name == "memcpy":
            self.connection.execute("CREATE TABLE IF NOT EXISTS CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER,"
                                    " globalPid INTEGER, correlationId INTEGER)")
            self.connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?)",
                                    (start, end, PROCESS, self.correlation))
        else:
            self.connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, 4, 2, 1, 64, 1, 1)",
                                    (start, end, PROCESS, self.correlation, self.text(name)))

    def close(self):
        self.connection.commit()
        self.connection.close()
        return self.path


def _trace(path, runs=3):
    """``runs`` runs, 100 ms apart: ``conv`` (1 ms, then a nested ``conv.copy``'s 0.5 ms copy), ``gru`` twice (2 ms in
    all) and 0.25 ms outside every layer. The kernels run after every launch, so only the calls tell whose they are; the
    first run's are ten times as long.
    """
    trace = Trace(path)
    trace.work(5, 10, 10 + 50 * MS, "upload")  # before any run
    for run in range(runs):
        t, slow = (run + 1) * 100 * MS, 10 if run == 0 else 1
        trace.range(t, t + 1000, "ExecutionContext::enqueueV3")
        trace.range(t + 1, t + 990, "{ForeignNode[all]}")
        trace.range(t + 10, t + 100, "conv", by_id=True)
        trace.range(t + 50, t + 60, "conv.copy")
        trace.range(t + 200, t + 300, "gru")
        trace.range(t + 400, t + 500, "gru")
        g = t + 2000
        for called, ms, name in ((20, 1, "sm80_conv"), (55, 0.5, "memcpy"), (210, 0.5, "gemm"), (220, 0.5, "gemm"),
                                 (450, 1, "lookup"), (700, 0.25, "signal")):
            trace.work(t + called, g, g + int(ms * MS * slow), name)
            g += int(ms * MS * slow)
    return trace.close()


# --- Without a GPU -------------------------------------------------------------------------------------------------


def test_gpu_work_goes_to_the_layer_that_launched_it_and_warm_up_runs_are_left_out(tmp_path):
    runs = nsys.read_runs(_trace(tmp_path / "t.sqlite"), ["conv", "conv.copy", "gru", "idle"], enqueued=3, profiled=2)
    found = {layer: {name: (round(work.ms, 6), work.launches) for name, work in kernels.items()}
             for layer, kernels in runs.layers.items()}
    assert found == {"conv": {"sm80_conv": (1.0, 1.0)}, "conv.copy": {"memcpy": (0.5, 1.0)},
                     "gru": {"gemm": (1.0, 2.0), "lookup": (1.0, 1.0)}}
    assert (runs.unattributed.ms, runs.unattributed.launches) == (0.25, 1.0)
    assert runs.span_ms == pytest.approx(3.75)


def test_a_trace_without_all_its_runs_or_without_gpu_work_is_refused(tmp_path):
    path = _trace(tmp_path / "t.sqlite")
    with pytest.raises(KhaiError, match="the trace has 3 engine runs of the 4 made") as raised:
        nsys.read_runs(path, ["conv"], enqueued=4, profiled=2)
    assert raised.value.code == "op_failed"
    empty = Trace(tmp_path / "empty.sqlite")
    empty.range(1, 2, "ExecutionContext::enqueueV3")
    with pytest.raises(KhaiError, match="no GPU work in the profiled runs"):
        nsys.read_runs(empty.close(), ["conv"], enqueued=1, profiled=1)
    sqlite3.connect(tmp_path / "none.sqlite").close()
    with pytest.raises(KhaiError, match="has 0 engine runs"):
        nsys.read_runs(tmp_path / "none.sqlite", ["conv"], enqueued=1, profiled=1)


def _stages(**stages):
    return [StageNodes(stage=stage, nodes=nodes) for stage, nodes in stages.items()]


def test_a_node_has_the_stage_that_names_it_and_a_layer_that_of_most_of_its_nodes():
    stages = method.Stages(_stages(feature=["/feature/*", "/a[1]*"], gru=["/feature/last", "*/update/*"]))
    assert stages.of_node("/feature/conv.0/Conv") == "feature"
    assert stages.of_node("/feature/last") == "gru"  # by name, before the pattern of an earlier stage
    assert stages.of_node("/feature/update/x") == "feature"  # the first pattern
    assert stages.of_node("/a[1]/x") == "feature" and stages.of_node("/a1/x") is None  # only * is special
    assert stages.of_layer(["/x/update/a", "/x/update/b", "/feature/a", "/other"]) == "gru"
    assert stages.of_layer(["/x/update/a", "/feature/a"]) == "feature"  # as many of each: the first stage given
    assert stages.of_layer(["/other"]) == stages.of_layer([]) == "unassigned"
    assert method.Stages([]).of_layer(["/feature/a"]) is None


DESCRIBED = [
    {"Name": "conv", "LayerType": "correlation", "TacticName": "sm80_conv",
     "Metadata": "[ONNX Layer: /feature/Conv]\x1f[ONNX Layer: /feature/Slice_output_0[Constant]]"},
    {"Name": "conv.copy", "LayerType": "kgen", "Metadata": ""},
    {"Name": "gru", "LayerType": "PluginV2", "PluginType": "Gru", "Metadata": "[ONNX Layer: /gru/Conv]"},
    {"Name": "idle"},
]


def _profile(tmp_path, stages):
    runs = nsys.read_runs(_trace(tmp_path / "t.sqlite"), [layer["Name"] for layer in DESCRIBED], 3, 2)
    return method.profiled(DESCRIBED, runs, stages, batch=1, averaged=2)


def test_the_time_of_the_layers_adds_up_by_stage_to_the_runs(tmp_path):
    profile = _profile(tmp_path, _stages(feature=["/feature/*"], gru=["/gru/*"], other=["/none/*"]))
    assert profile["totals"] == {"batch": 1, "runs": 2, "gpu_ms": 3.75, "span_ms": 3.75, "launches": 6.0,
                                 "unattributed_ms": 0.25}
    assert [(entry["stage"], entry["ms"], entry["layers"], entry["launches"]) for entry in profile["stages"]] == [
        ("feature", 1.0, 1, 1.0), ("gru", 2.0, 1, 3.0), ("other", 0.0, 0, 0.0), ("unassigned", 0.75, 2, 2.0)]
    assert sum(entry["share"] for entry in profile["stages"]) == pytest.approx(1, abs=1e-4)
    conv, copy, gru, idle = profile["layers"]
    assert conv["nodes"] == ["/feature/Conv", "/feature/Slice_output_0[Constant]"] and conv["tactic"] == "sm80_conv"
    assert gru["plugin"] == "Gru" and gru["stage"] == "gru" and [part["name"] for part in gru["kernels"]] == [
        "gemm", "lookup"]
    assert (copy["stage"], copy["ms"]) == ("unassigned", 0.5) and (idle["ms"], idle["kernels"]) == (0.0, [])


def test_without_stages_there_is_only_the_time_of_the_layers(tmp_path):
    profile = _profile(tmp_path, [])
    assert profile["stages"] == [] and all("stage" not in layer for layer in profile["layers"])


def test_a_program_that_takes_too_long_is_stopped_with_its_children(tmp_path):
    command = ["bash", "-c", "setsid sleep 60 & echo $! > child; echo started; wait"]  # its own session, as nsys's
    code, written = run_bounded(command, tmp_path, tmp_path, 1)
    assert (code, written) == (None, "started\n")
    time.sleep(0.2)  # a killed process takes a moment to go
    assert not _running(f"/proc/{(tmp_path / 'child').read_text().strip()}")


def _running(process):
    """Whether the process of this ``/proc`` folder still runs: it is there and not a zombie nobody waited for."""
    try:
        return Path(process, "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def _fake_nsys(folder, monkeypatch, script):
    """An ``nsys`` first on the PATH that runs ``script``."""
    folder.mkdir()
    program = folder / "nsys"
    program.write_text(f"#!/bin/bash\n{script}\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")


def test_an_nsys_that_is_missing_fails_or_hangs_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "none"))
    with pytest.raises(KhaiError, match="nsys .* is not installed here") as raised:
        nsys.nsys()
    assert raised.value.code == "not_available"
    _fake_nsys(tmp_path / "fails", monkeypatch, "echo '[=====50%     ]'; echo no permission; exit 3")
    with pytest.raises(KhaiError, match=r"wrote no trace.nsys-rep \(exit code 3\): no permission") as raised:
        nsys.trace(["true"], tmp_path, 60)
    assert raised.value.code == "op_failed"
    _fake_nsys(tmp_path / "hangs", monkeypatch, "sleep 60")
    with pytest.raises(KhaiError, match="nsys profile did not finish within 1 s"):
        nsys.trace(["true"], tmp_path, 1)


def _run(request, context, **params):
    return registry.get(Module.PROFILE_ENGINE, "nsys")({**PARAMS, **params}).run(request, context)


def _context(folder):
    context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
    context.workspace.mkdir(parents=True)
    return context


def test_a_request_is_refused_before_the_gpu_is_used(tmp_path):
    for context, match in ((None, "inside a Job"), (_context(tmp_path), "engine profile request")):
        with pytest.raises(KhaiError, match=match) as raised:
            _run({}, context)
        assert raised.value.code == "invalid_arguments"


# --- On the GPU ----------------------------------------------------------------------------------------------------


def _compiled(export, jobs, folder, plugins=()):
    """``export`` compiled in a Job of its own; ``stage(inputs)`` puts what it made into another Job's inputs."""
    context = _context(folder)
    request = {"schema_version": 1, "model": "tiny", "exported": export.stage(folder / "inputs"),
               "deployment": {"device": "local", "runtime": "trt"},
               "plugins": [jobs.put(folder / "inputs", content, "trt-plugin-library") for content in plugins]}
    result = registry.get(Module.COMPILE, "tensorrt")(COMPILE).run(request, context)

    def stage(inputs):
        inputs.mkdir(parents=True, exist_ok=True)
        for source in (*context.artifacts.root.iterdir(), *(folder / "inputs").iterdir()):
            shutil.copy(source, inputs)
        return result
    return stage


def _check(document, stages):
    """The sums hold; the layers by name."""
    totals = document.totals
    assert sum(layer.ms for layer in document.layers) + totals.unattributed_ms == pytest.approx(totals.gpu_ms, abs=1e-3)
    assert [entry.stage for entry in document.stages] == stages
    if stages:
        assert sum(entry.ms for entry in document.stages) == pytest.approx(totals.gpu_ms, abs=1e-3)
    assert 0 < totals.gpu_ms and totals.unattributed_ms <= 0.05 * totals.gpu_ms
    return {layer.name: layer for layer in document.layers}


@pytest.mark.gpu
def test_a_profile_engine_job_times_each_layer_and_stage_of_one_engine(graphs, jobs, tmp_path):
    stage = _compiled(jobs.tiny_export(graphs), jobs, tmp_path / "compile")

    def request(inputs):
        return {"schema_version": 1, "model": "tiny", "compiled": stage(inputs), "graph": "matmul",
                "stages": [{"stage": "all", "nodes": ["*"]}]}

    methods = {"profile_engine": {"name": "nsys", "params": {**PARAMS, "batch": 3}}}
    paths, code = jobs.run_job(tmp_path / "khai", "profile_1", "profile_engine", "student.profile-engine", methods,
                               request)
    answer = json.loads((paths.outputs / RESULT_FILE).read_text())
    assert code == Exit.SUCCEEDED, answer
    result = EngineProfile.parse(json.loads((paths.outputs / answer["report"]).read_text()))
    assert (result.graph, result.totals.batch, result.totals.runs) == ("matmul", 3, 5)
    assert result.gpu_state.clock_mhz and result.provenance["nsys"][0].isdigit()
    objects = paths.outputs / "objects"
    document = parse_engine_profile(json.loads((objects / result.profile.sha256).read_text()))
    assert isinstance(document, EngineProfileDocument) and document.stages[0].ms > 0
    _check(document, ["all", "unassigned"])
    assert (objects / result.trace.sha256).stat().st_size > 0


@pytest.mark.gpu
def test_a_plugin_layer_is_timed_under_its_type_and_a_wrong_batch_is_refused_typed(graphs, jobs, plugin_library,
                                                                                  tmp_path):
    stage = _compiled(jobs.plugin_export(graphs), jobs, tmp_path / "compile", [plugin_library.read_bytes()])
    context = _context(tmp_path / "profile")
    request = {"schema_version": 1, "model": "tiny", "compiled": stage(context.artifacts.inputs)}
    result = _run(request, context, top_layers=1)
    layers = _check(parse_engine_profile(context.artifacts.read_json(result["profile"])), [])
    (plugin,) = (layer for layer in layers.values() if layer.plugin == "KhaiScale")
    assert plugin.ms > 0 and plugin.launches == 1 and np.isclose(plugin.kernels[0].ms, plugin.ms)
    assert len(result["slowest_layers"]) == 1 and result["stages"] == []
    with pytest.raises(KhaiError, match="runs batches 1..8, not 9") as raised:
        _run(request, _staged(tmp_path / "wrong", stage), batch=9)
    assert raised.value.code == "invalid_arguments"


@pytest.mark.gpu
def test_a_profile_that_takes_too_long_leaves_nothing_running(graphs, jobs, tmp_path):
    stage = _compiled(jobs.tiny_export(graphs), jobs, tmp_path / "compile")
    context = _context(tmp_path / "profile")
    request = {"schema_version": 1, "model": "tiny", "graph": "image", "compiled": stage(context.artifacts.inputs)}
    with pytest.raises(KhaiError, match="nsys profile did not finish within 2 s") as raised:
        _run(request, context, profiled_runs=10_000_000, timeout_s=2)
    assert raised.value.code == "op_failed"
    time.sleep(0.5)  # a killed process takes a moment to go
    left = [folder for folder in Path("/proc").glob("[0-9]*") if _running(folder) and str(tmp_path) in _command(folder)]
    assert left == []


def _command(process):
    try:
        return (process / "cmdline").read_text()
    except OSError:
        return ""


def _staged(folder, stage):
    context = _context(folder)
    stage(context.artifacts.inputs)
    return context
