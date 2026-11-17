# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hardware profile of a deploy Job: the device (name, compute capability, memory), the driver and its CUDA
version, TensorRT, the CPU architecture and Jetson / discrete. A fake device stands in for pycuda; the gpu test
reads the real one (in the deploy image)."""
import pytest
from khai.core.cv.loading import optional_module
from khai.core.cv.schema.deploy import HardwareProfile
from khai.core.errors import KhaiError
from khai_deploy.ops import hardware
from khai_deploy.ops.cuda.context import CudaContext, cuda_context

PROC = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  615.71.09  Release Build  (dvs-builder)  2026\n"


class _Device:
    def __init__(self, ordinal):
        self.ordinal = ordinal

    def name(self):
        return _Cuda.name

    def compute_capability(self):
        return (8, 0)

    def total_memory(self):
        return 81920 << 20


class _Cuda:
    name = "NVIDIA A100 80GB PCIe"
    Device = _Device

    @staticmethod
    def get_driver_version():
        return 13020


@pytest.fixture
def machine(monkeypatch, tmp_path):
    def setup(arch="x86_64", proc=PROC, tegra=None, name="NVIDIA A100 80GB PCIe"):
        monkeypatch.setattr(_Cuda, "name", name)
        monkeypatch.setattr(hardware.platform, "machine", lambda: arch)
        monkeypatch.setattr(hardware.runtime, "version", lambda: "10.16.0.72")
        driver, release = tmp_path / "version", tmp_path / "nv_tegra_release"
        for path, text in ((driver, proc), (release, tegra)):
            path.unlink(missing_ok=True)
            if text is not None:
                path.write_text(text)
        monkeypatch.setattr(hardware, "DRIVER_VERSION_FILE", driver)
        monkeypatch.setattr(hardware, "TEGRA_RELEASE_FILE", release)
        return CudaContext(_Cuda, 0)
    return setup


def test_a_discrete_gpu_is_profiled(machine):
    assert hardware.hardware_profile(machine()) == {
        "gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81920, "driver": "615.71.09",
        "cuda": "13.2", "tensorrt": "10.16.0.72", "arch": "x86_64", "platform": "discrete", "mig": False,
    }


def test_a_jetson_names_its_l4t_release_and_a_mig_slice_is_marked(machine):
    jetson = hardware.hardware_profile(
        machine(arch="aarch64", proc=None, tegra="# R36 (release), REVISION: 4.0, GCID: 1, BOARD: generic\n",
                name="Orin")
    )
    assert (jetson["platform"], jetson["arch"], jetson["driver"]) == ("jetson", "aarch64", "L4T R36.4.0")
    assert hardware.hardware_profile(machine(name="NVIDIA A100 80GB PCIe MIG 1g.10gb"))["mig"]


def test_an_unreadable_driver_version_is_unknown(machine):
    assert hardware.hardware_profile(machine(proc=None))["driver"] == "unknown"
    assert hardware.hardware_profile(machine(proc="no version here"))["driver"] == "unknown"


def _has_gpu():
    try:
        cuda = optional_module("pycuda.driver")
        trt = optional_module("tensorrt")
    except ImportError:
        return False
    if cuda is None or trt is None:
        return False
    try:
        cuda.init()
        return cuda.Device.count() > 0
    except cuda.Error:
        return False


A100 = {"gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81920, "driver": "615.71.09",
        "cuda": "13.2", "tensorrt": "10.16.0.72", "arch": "x86_64", "platform": "discrete"}
L40S = {**A100, "gpu": "NVIDIA L40S", "compute_capability": "8.9"}


def test_an_engine_runs_on_its_gpu_and_tensorrt_and_a_compatible_one_from_ampere_on():
    hardware.check_runs_here(A100, "none", A100, "vision")
    hardware.check_runs_here(A100, "ampere_plus", L40S, "vision")


@pytest.mark.parametrize("here, compatibility, message", [
    (L40S, "none", r"compute capability 8.0 \(NVIDIA A100 80GB PCIe\), this GPU is 8.9 \(NVIDIA L40S\)"),
    ({**A100, "tensorrt": "10.3.0"}, "none", "built with TensorRT 10.16.0.72, this worker has 10.3.0"),
    ({**A100, "compute_capability": "7.5"}, "ampere_plus", "runs from Ampere"),
    ({**A100, "platform": "jetson", "arch": "aarch64"}, "none", "built on a discrete GPU"),
])
def test_an_engine_does_not_run_on_another_gpu_tensorrt_or_platform(here, compatibility, message):
    with pytest.raises(KhaiError, match=message) as raised:
        hardware.check_runs_here(A100, compatibility, here, "vision")
    assert raised.value.code == "invalid_arguments"
    assert "engine vision cannot run on this worker" in str(raised.value)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_gpu(), reason="needs pycuda, TensorRT and a CUDA device (the deploy image)")
def test_the_real_device_is_profiled():
    with cuda_context(0) as context:
        profile = hardware.hardware_profile(context)
    HardwareProfile.check(profile)
    assert profile["driver"] != "unknown" and profile["tensorrt"].startswith("10.")
