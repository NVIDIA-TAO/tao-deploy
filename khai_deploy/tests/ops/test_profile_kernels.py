# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``profile_kernels.ncu``: KernelProfileRequest -> KernelProfile.

Without a GPU: ncu's CSV is read, its launches are given to the layers of the trace (or refused when they are others),
a kernel's limit is judged, and a machine whose counters are not for this account is ``not_available``. On the GPU: the
command measures an engine's plugin layer where the driver allows it (a Jetson Thor), and says so where it does not.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from khai.core.cv.container import Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import KernelProfile, KernelProfileRequest
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import plugins, registry
from khai_deploy.ops import ncu, nsys
from khai_deploy.ops.commands import base
from khai_deploy.ops.commands.profile_kernels import profile_kernels
from khai_deploy.ops.methods.profile_kernels import ncu as method

PARAMS = method_params(Module.PROFILE_KERNELS, "ncu")
COLUMNS = ("ID", "Kernel Name", "Block Size", "Grid Size", "Section Name", "Metric Name", "Metric Unit", "Metric Value",
           "Rule Name")


def _csv(*rows):
    """ncu's output: what it prints first, then the table."""
    lines = [COLUMNS, *rows]
    return "==PROF== a line before\n" + "\n".join(",".join(f'"{value}"' for value in line) for line in lines) + "\n"


def _row(number, name, metric, unit, value, grid="(4, 2, 1)", section="Speed Of Light"):
    return (number, name, "(64, 1, 1)", grid, section, metric, unit, value, "")


def test_the_counters_of_each_launch_are_read_by_section_without_the_advice():
    text = _csv(_row(1, "conv", "Duration", "ms", "1,234.5"), _row(0, "conv", "Memory Throughput", "%", "80.5"),
                _row(0, "conv", "", "", ""), _row(0, "conv", "Function Cache Configuration", "", "PREFER_NONE",
                                                  section="Occupancy"))
    first, second = ncu.parsed(text)
    assert (first.name, first.grid, first.block) == ("conv", (4, 2, 1), (64, 1, 1))
    assert first.sections == {"Speed Of Light": {"Memory Throughput [%]": 80.5},
                              "Occupancy": {"Function Cache Configuration": "PREFER_NONE"}}
    assert second.sections == {"Speed Of Light": {"Duration [ms]": 1234.5}}
    assert ncu.parsed("==ERROR== nothing\n") == []


def _launch(called, name, layer, grid=(4, 2, 1)):
    return nsys.Launch(0, called, called + 1, called, name, layer, grid, (64, 1, 1))


def _counters(name, grid=(4, 2, 1), **sections):
    return ncu.Counters(name, grid, (64, 1, 1), sections)


def test_a_measured_launch_goes_to_the_layer_that_made_it_though_layers_share_the_kernel():
    traced = method.numbered([_launch(1, "conv", "a"), _launch(2, "copy", "x"), _launch(3, "conv", "b", (8, 1, 1)),
                              _launch(4, "conv", "a")])
    assert [number for _, number in traced] == [0, 0, 1, 2]
    measured = [_counters("conv", first={}), _counters("conv", (8, 1, 1), second={}), _counters("conv", third={})]
    pairs = method.matched(traced, measured, {"conv"})
    assert [(launch.layer, number, *counters.sections) for launch, number, counters in pairs] == [
        ("a", 0, "first"), ("b", 1, "second"), ("a", 2, "third")]
    for other in (measured[:2], [measured[1], measured[0], measured[2]], [*measured[:2], _counters("copy")]):
        with pytest.raises(KhaiError, match="ncu measured other launches") as raised:
            method.matched(traced, other, {"conv"})
        assert raised.value.code == "op_failed"


@pytest.mark.parametrize("compute, memory, bound", [
    (74.0, 73.8, "both"), (74.5, 45.9, "compute"), (57.6, 70.0, "memory"), (20.0, 13.0, "latency"),
    (50.0, 30.0, "unclear"), (60.0, 0.0, "compute"), (40.0, 40.0, "latency"), ("n/a", 90.0, None)])
def test_what_limits_a_kernel(compute, memory, bound):
    chosen = registry.get(Module.PROFILE_KERNELS, "ncu")(PARAMS)
    assert chosen._bound(_counters("k", speed={method.COMPUTE: compute, method.MEMORY: memory})) == bound
    assert chosen._bound(_counters("k", occupancy={"Achieved Occupancy [%]": 90.0})) is None


def test_a_layer_the_engine_does_not_have_is_refused_with_the_names_like_it():
    names = ["/head/Conv_myl4_6", "/head/Relu_myl4_7", "gwc"]
    method._known(["gwc"], names)
    with pytest.raises(KhaiError, match="no layer /head/Conv .*it has /head/Conv_myl4_6") as raised:
        method._known(["/head/Conv"], names)
    assert raised.value.code == "invalid_arguments"


@pytest.mark.parametrize("script, code, reason", [
    ("echo ==ERROR== ERR_NVGPUCTRPERM - no; exit 1", "not_available", "NVreg_RestrictProfilingToAdminUsers=0"),
    ("echo no section X; exit 1", "op_failed", r"wrote no counters.ncu-rep \(exit code 1\): no section X"),
    ("sleep 60", "op_failed", "did not finish within 1 s"),
])
def test_an_ncu_that_may_not_read_the_counters_fails_or_hangs_is_reported(tmp_path, monkeypatch, script, code, reason):
    program = tmp_path / "ncu"
    program.write_text(f"#!/bin/bash\n{script}\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    with pytest.raises(KhaiError, match=reason) as raised:
        ncu.profile(["true"], tmp_path, {"conv"}, ["SpeedOfLight"], 1)
    assert raised.value.code == code


def test_the_command_hands_on_the_layers_and_writes_ncus_report(tmp_path, monkeypatch, capsys):
    seen = {}
    compiled = {"schema_version": 1, "engines": [{"graph": "ffs", "engine": _ref("model-trt-engine"),
                                                  "metadata": _ref("model-engine-metadata")}],
                "checkpoint": _ref("model-checkpoint"), "precision": "fp16", "hardware": HARDWARE, "provenance": {}}

    class Method:
        def __init__(self, params):
            seen["params"] = params

        def run(self, request, context):
            seen["request"] = request
            report = context.workspace / "report"
            report.write_bytes(b"report")
            return {"schema_version": 1, "graph": "ffs", "batch": 1, "layers": [{"layer": "gwc", "kernels": []}],
                    "trace": context.artifacts.put_file(report, "profiler-trace"),
                    "checkpoint": _ref("model-checkpoint"), "hardware": HARDWARE, "gpu_state": {}, "provenance": {}}

    monkeypatch.setattr(base.registry, "get", lambda module, name: Method)
    command = sys.modules[profile_kernels.__module__]
    monkeypatch.setattr(command, "staged_compiled", lambda path, artifacts: (compiled, "ffs"))
    profile_kernels(["--compiled", str(tmp_path), "--layers", "gwc", "/head/Conv",
                     "--param", 'sections=["LaunchStats"]', "--output", str(tmp_path / "out")])
    assert KernelProfileRequest.check(seen["request"])["layers"] == ["gwc", "/head/Conv"]
    assert seen["params"]["sections"] == ["LaunchStats"]
    result = json.loads((tmp_path / "out" / "profile_kernels.json").read_text())
    assert result == json.loads(capsys.readouterr().out)
    assert (tmp_path / "out" / result["trace"]["path"]).read_bytes() == b"report"
    with pytest.raises(SystemExit) as raised:
        profile_kernels(["--compiled", str(tmp_path), "--output", str(tmp_path / "out")])
    assert raised.value.code == Exit.USAGE


HARDWARE = {"gpu": "Thor", "compute_capability": "11.0", "memory_mb": 1, "driver": "1", "cuda": "13.2",
            "tensorrt": "10.16.0.72", "arch": "aarch64", "platform": "jetson"}


def _ref(schema):
    return {"uri": "file://" + "5" * 64, "sha256": "5" * 64, "schema": schema}


# --- On the GPU ----------------------------------------------------------------------------------------------------


@pytest.mark.gpu
def test_the_command_measures_a_plugin_layer_where_the_driver_allows_it(graphs, jobs, plugin_library, tmp_path):
    export, out = jobs.plugin_export(graphs), tmp_path / "compile"
    folder = tmp_path / "export"
    folder.mkdir()
    for name, content in export.files.items():
        (folder / name).write_bytes(content)
    (folder / "export.json").write_text(json.dumps(export.document))
    done = _khai_op("compile", "--exported", folder, "--plugins", plugin_library, "--param", "workspace_mb=256",
                    "--output", out)
    assert done.returncode == Exit.SUCCEEDED, done.stderr
    done = _khai_op("profile_kernels", "--compiled", out, "--layers", "none", "--output", tmp_path / "none")
    assert done.returncode == Exit.USAGE and "the engine has no layer none" in done.stderr.splitlines()[-1]

    traced = _khai_op("profile_engine", "--compiled", out, "--param", "profiled_runs=1", "--output", tmp_path / "time")
    layer = next(layer["name"] for layer in json.loads(traced.stdout)["slowest_layers"] if layer.get("plugin"))
    done = _khai_op("profile_kernels", "--compiled", out, "--layers", layer, "--output", tmp_path / "kernels")
    if done.returncode != Exit.SUCCEEDED:
        assert done.returncode == Exit.FAILED and "not_available: this account may not read" in done.stderr
        pytest.skip("the driver keeps the GPU's performance counters for administrators here")
    result = KernelProfile.parse({**json.loads(done.stdout), "trace": _ref("profiler-trace")})
    (kernel,) = result.layers[0].kernels
    metrics = {name: value for section in kernel.counters.values() for name, value in section.items()}
    assert kernel.launch == 0 and kernel.bound and metrics["Duration [ns]"] > 0
    assert (tmp_path / "kernels" / "counters.ncu-rep").stat().st_size > 0


def _khai_op(*arguments):
    return subprocess.run([str(Path(sys.executable).with_name("khai-op")), *map(str, arguments)], capture_output=True,
                          text=True, check=False, env={**os.environ, plugins.KHAI_STACK_ENV: "deploy"})
