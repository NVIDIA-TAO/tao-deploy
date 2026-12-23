# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stand-ins the compile suites share, for a host with no TensorRT and no GPU: a ``trtexec`` on PATH that
records its arguments and writes (or refuses to write) an engine, and a fake pycuda driver and TensorRT
module. The real tool and libraries are exercised in the deploy image only (the ``gpu`` tests)."""
import json
import os
import stat
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
from khai_deploy.ops.cuda import context as cuda_context_module
from khai_deploy.ops.cuda import hardware
from khai_deploy.ops.trt import runtime

FAKE_TOOL = '''#!{python}
"""A stand-in for trtexec: MODE build writes the engine (and the timing cache), fail exits 3 after an
error line, empty exits 0 without an engine, hang writes its pid and sleeps."""
import json
import os
import sys
import time
from pathlib import Path

options = dict(argument[2:].split("=", 1) for argument in sys.argv[1:] if "=" in argument)
with open(os.environ["FAKE_TRTEXEC_RECORD"], "a") as record:
    record.write(json.dumps(sys.argv) + "\\n")
mode = os.environ.get("FAKE_TRTEXEC_MODE", "build")
print("&&&& RUNNING TensorRT.trtexec", flush=True)
if mode == "fail":
    print("[E] Error[4]: ITensor::getDimensions: Error Code 4: Shape Error", file=sys.stderr)
    print("[E] Engine could not be created from network", file=sys.stderr)
    sys.exit(3)
if mode == "hang":
    Path(os.environ["FAKE_TRTEXEC_PID"]).write_text(str(os.getpid()))
    time.sleep(600)
if mode == "build":
    Path(options["saveEngine"]).write_bytes(b"engine of " + Path(options["onnx"]).read_bytes())
    if "timingCacheFile" in options:
        with open(options["timingCacheFile"], "ab") as cache:
            cache.write(b"timing;")
print("&&&& PASSED TensorRT.trtexec")
'''


@dataclass(frozen=True)
class FakeTool:
    """The fake ``trtexec`` on PATH: its path, the file its runs are recorded in and the pid file of a hung run."""

    path: Path
    record: Path
    pid: Path

    def runs(self) -> list[list[str]]:
        """The argv of every run so far."""
        if not self.record.is_file():
            return []
        return [json.loads(line) for line in self.record.read_text().splitlines()]


@pytest.fixture
def fake_trtexec(tmp_path, monkeypatch):
    """Install the fake ``trtexec`` as the only one on PATH; ``FAKE_TRTEXEC_MODE`` picks what it does."""
    folder = tmp_path / "bin"
    folder.mkdir()
    tool = FakeTool(folder / "trtexec", tmp_path / "trtexec-runs.jsonl", tmp_path / "trtexec.pid")
    tool.path.write_text(FAKE_TOOL.format(python=sys.executable))
    tool.path.chmod(tool.path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(folder))
    monkeypatch.setenv("FAKE_TRTEXEC_RECORD", str(tool.record))
    monkeypatch.setenv("FAKE_TRTEXEC_PID", str(tool.pid))
    monkeypatch.setenv("FAKE_TRTEXEC_MODE", "build")
    return tool


class _CudaError(Exception):
    pass


class FakeDriver:
    """The slice of ``pycuda.driver`` a compile Job uses: one A100-like device and its primary context."""

    Error = _CudaError

    def __init__(self):
        self.calls = []
        driver = self

        class Device:
            def __init__(self, ordinal):
                self.ordinal = ordinal

            @staticmethod
            def count():
                return 1

            def retain_primary_context(self):
                return SimpleNamespace(push=lambda: driver.calls.append("push"), pop=lambda: driver.calls.append("pop"))

            def name(self):
                return "NVIDIA A100 80GB PCIe"

            def compute_capability(self):
                return (8, 0)

        self.Device = Device
        self.Context = SimpleNamespace(synchronize=lambda: None)

    def init(self):
        pass

    def mem_get_info(self):
        return 80000 << 20, 81182 << 20

    def get_driver_version(self):
        return 13000


class FakeTensorRT:
    """The slice of TensorRT a compile Job uses: the version, the logger base and a runtime whose engines have
    ``LAYERS`` layers (``None``: the engine does not load, and an error is logged)."""

    __version__ = "10.16.0.72"
    LAYERS = 424

    class ILogger:
        class Severity(Enum):
            INTERNAL_ERROR = 0
            ERROR = 1
            WARNING = 2
            INFO = 3
            VERBOSE = 4

        def __init__(self):
            pass

    class Runtime:
        def __init__(self, logger):
            self.logger = logger

        def deserialize_cuda_engine(self, data):
            if FakeTensorRT.LAYERS is None:
                self.logger.log(FakeTensorRT.ILogger.Severity.ERROR, "Serialization assertion magicTagRead failed")
                return None
            return SimpleNamespace(num_layers=FakeTensorRT.LAYERS)


@pytest.fixture
def fake_gpu(monkeypatch):
    """A fake pycuda driver, TensorRT module and NVIDIA driver version stand in for the deploy image's."""
    driver = FakeDriver()
    monkeypatch.setattr(cuda_context_module, "driver", lambda: driver)
    monkeypatch.setattr(runtime, "optional_module", lambda name: FakeTensorRT)
    monkeypatch.setattr(runtime, "_LOGGER", None)
    monkeypatch.setattr(FakeTensorRT, "LAYERS", 424)
    monkeypatch.setattr(hardware, "driver_version", lambda: "580.95.05")
    monkeypatch.setattr(hardware, "TEGRA_RELEASE", Path(os.devnull) / "absent")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
    return SimpleNamespace(driver=driver, tensorrt=FakeTensorRT)
