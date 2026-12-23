# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's hardware profile (``ops.cuda.hardware``) and the load of a built engine (``ops.trt.engine``):
the profile is a valid ``HardwareProfile`` of the context's GPU; a driver version that cannot be read is
``not_available``; an engine that does not load fails with TensorRT's errors. Fakes stand in for pycuda,
TensorRT and ``nvidia-smi`` (``conftest.fake_gpu``)."""
import subprocess
from types import SimpleNamespace

import pytest
from khai.core.errors import CapabilityError, KhaiError
from khai_deploy.contracts import HardwareProfile
from khai_deploy.ops.cuda import hardware
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.trt import engine, runtime

# The A100 of the D0 spike, in the TensorRT 26.03 image.
HARDWARE = {
    "gpu": "NVIDIA A100 80GB PCIe",
    "compute_capability": "8.0",
    "memory_mb": 81182,
    "driver": "580.95.05",
    "cuda": "13.0",
    "tensorrt": "10.16.0.72",
    "arch": "x86_64",
    "platform": "discrete",
}


def test_a_hardware_profile_is_typed():
    HardwareProfile.check(HARDWARE)
    with pytest.raises(ValueError):
        HardwareProfile.check({**HARDWARE, "arch": "ppc64le"})
    with pytest.raises(ValueError):
        HardwareProfile.check({**HARDWARE, "memory_mb": 0})
    with pytest.raises(ValueError):
        HardwareProfile.check({**HARDWARE, "platform": "jetson"})   # a Jetson is an aarch64 machine


def test_the_profile_is_the_contexts_gpu_and_the_workers_software(fake_gpu):
    with cuda_context(0) as context:
        profile = hardware.profile(context, runtime.version())
    HardwareProfile.check(profile, "hardware profile")
    assert profile == {"gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81182,
                       "driver": "580.95.05", "cuda": "13.0", "tensorrt": "10.16.0.72", "arch": "x86_64",
                       "platform": "discrete"}


def test_the_cuda_version_is_the_drivers(fake_gpu, monkeypatch):
    monkeypatch.setattr(fake_gpu.driver, "get_driver_version", lambda: 12040)
    with cuda_context(0) as context:
        assert context.cuda_version == "12.4"


def test_a_worker_with_the_l4t_release_file_is_a_jetson(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "TEGRA_RELEASE", tmp_path / "absent")
    assert hardware.gpu_platform() == "discrete"
    (tmp_path / "nv_tegra_release").write_text("# R36 (release)")
    monkeypatch.setattr(hardware, "TEGRA_RELEASE", tmp_path / "nv_tegra_release")
    assert hardware.gpu_platform() == "jetson"


def _answer(**fields):
    return lambda *args, **kwargs: SimpleNamespace(**{"returncode": 0, "stdout": "", "stderr": "", **fields})


def test_the_driver_version_is_what_nvidia_smi_answers(monkeypatch):
    monkeypatch.setattr(hardware.subprocess, "run", _answer(stdout="580.95.05\n580.95.05\n"))
    assert hardware.driver_version() == "580.95.05"


def _raises(error):
    def run(*args, **kwargs):
        raise error
    return run


@pytest.mark.parametrize("run, message", [
    (_raises(FileNotFoundError("nvidia-smi")), "cannot be read here: .*nvidia-smi"),
    (_raises(subprocess.TimeoutExpired("nvidia-smi", 10)), "timed out"),
    (_answer(returncode=9, stderr="NVIDIA-SMI has failed"), r"NVIDIA-SMI has failed \(exit 9\)"),
    (_answer(), "answered nothing"),
])
def test_a_driver_version_that_cannot_be_read_is_not_available(monkeypatch, run, message):
    monkeypatch.setattr(hardware.subprocess, "run", run)
    with pytest.raises(CapabilityError, match=message) as raised:
        hardware.driver_version()
    assert raised.value.code == "not_available"


def test_a_loaded_engine_reports_its_layers(fake_gpu, tmp_path):
    (tmp_path / "model.engine").write_bytes(b"engine")
    assert engine.layer_count(tmp_path / "model.engine") == 424


def test_an_engine_that_does_not_load_fails_with_tensorrts_errors(fake_gpu, tmp_path, monkeypatch):
    (tmp_path / "model.engine").write_bytes(b"not an engine")
    monkeypatch.setattr(fake_gpu.tensorrt, "LAYERS", None)
    runtime.logger().log(fake_gpu.tensorrt.ILogger.Severity.ERROR, "an earlier build's error")
    with pytest.raises(KhaiError, match="cannot load the engine it built") as raised:
        engine.layer_count(tmp_path / "model.engine")
    assert raised.value.code == "op_failed"
    assert "magicTagRead" in raised.value.message
    assert "earlier build" not in raised.value.message   # the kept errors are cleared before the load
