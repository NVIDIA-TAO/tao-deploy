# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The clocks and power setting of a measurement (``ops.gpu_state``), on a made-up Jetson and without NVML. The real
ones are read by ``test_measure_trt_latency``'s GPU tests."""
import time

import pytest
from khai_deploy.ops import gpu_state
from khai_deploy.ops.gpu_state import GpuMonitor, jetson_power_mode

MODES = "# < POWER_MODEL ID=id_num NAME=mode_name >\n< POWER_MODEL ID=0 NAME=MAXN >\nGPU MAX_FREQ -1\n" \
        "< POWER_MODEL ID=1 NAME=120W >\n< PM_CONFIG DEFAULT=1 >\n"


@pytest.fixture
def jetson(tmp_path, monkeypatch):
    """A Thor's files; ``jetson(name=content, ...)`` changes them."""
    gpu = tmp_path / "devfreq" / "gpu-gpc-0"
    for folder in (gpu, tmp_path / "devfreq" / "8188050000.vic", tmp_path / "devfreq" / "gpu-nvd-0"):
        folder.mkdir(parents=True)
        (folder / "cur_freq").write_text("1\n")
    paths = {"status": tmp_path / "status", "modes": tmp_path / "nvpmodel.conf",
             **{name: gpu / name for name in ("cur_freq", "min_freq", "max_freq")}}

    def write(**files):
        for name, content in files.items():
            paths[name].write_text(content)

    write(status="pmode:0000", modes=MODES, cur_freq="1575000000\n", min_freq="315000000\n", max_freq="1575000000\n")
    for name, path in (("DEVFREQ", tmp_path / "devfreq"), ("POWER_MODE_STATUS", paths["status"]),
                       ("POWER_MODES", paths["modes"])):
        monkeypatch.setattr(gpu_state, name, path)
    return write


def test_a_jetson_says_its_clock_whether_it_is_locked_and_its_power_mode(jetson):
    monitor = gpu_state._jetson()
    with monitor.sampling():
        pass
    state = {key: value for key, value in monitor.state().items() if value is not None}
    assert state == {"clock_mhz": 1575, "clock_lowest_mhz": 1575, "clock_limit_mhz": 1575, "clocks_locked": False,
                     "power_mode": "MAXN"}
    jetson(min_freq="1575000000\n")
    assert monitor.state()["clocks_locked"] is True


def test_a_power_mode_is_named_when_the_modes_are_readable(jetson):
    jetson(status="pmode:0001 fmode:quiet")
    assert jetson_power_mode() == "120W"
    gpu_state.POWER_MODES.unlink()
    assert jetson_power_mode() == "mode 1"
    gpu_state.POWER_MODE_STATUS.unlink()  # a container without the host's file
    assert jetson_power_mode() is None


@pytest.mark.parametrize("name, gpu", [("gpu-gpc-0", True), ("17000000.gpu", True), ("17000000.ga10b", True),
                                       ("gpu-nvd-0", False), ("8188050000.vic", False)])
def test_the_gpu_is_told_from_the_other_clocks(name, gpu):
    assert bool(gpu_state.JETSON_GPU.fullmatch(name)) is gpu


def test_the_clock_is_sampled_while_the_block_runs_and_unread_samples_are_left_out():
    clocks = iter([(1400, 900), (None, None), (1000, 900)])
    monitor = GpuMonitor(lambda: next(clocks, (1400, 900)), dict)
    with monitor.sampling():
        time.sleep(gpu_state.INTERVAL_S * 6)
    state = monitor.state()
    assert (state["clock_mhz"], state["clock_lowest_mhz"], state["memory_clock_mhz"]) == (1400, 1000, 900)


def test_a_machine_that_says_nothing_gives_an_empty_state(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(gpu_state, "NVML_LIBRARY", "libno-such-library.so")
    monkeypatch.setattr(gpu_state, "DEVFREQ", tmp_path / "none")
    monkeypatch.setattr(gpu_state, "POWER_MODE_STATUS", tmp_path / "none")
    for monitor in (gpu_state._discrete("0000:01:00.0"), gpu_state._jetson()):
        with monitor.sampling():
            pass
        assert not any(monitor.state().values())
    assert "clocks cannot be read" in caplog.text
