# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The clocks and power setting a measurement is taken at (``khai.core.cv.schema.deploy.GpuState``).

``GpuMonitor`` samples the GPU's clock from a thread while the timed runs run (``with monitor.sampling():``). What the
machine does not say is None; reading it never fails a measurement.

* A Jetson: the GPU's clock and limits are in ``/sys/class/devfreq``, which a container sees. Its clocks are locked
  (``jetson_clocks``) when the lowest clock allowed is the highest. The power mode is in the host's
  ``/var/lib/nvpmodel/status`` (its number) and ``/etc/nvpmodel.conf`` (its name): mount both into the container. The
  memory clock is readable by root only.
* Another GPU: NVML, the driver's management library, called directly.
"""
import ctypes
import logging
import re
import statistics
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from khai.core.cv.schema.deploy import GpuState
from khai_deploy.ops import hardware
from khai_deploy.ops.cuda.context import CudaContext

LOG = logging.getLogger(__name__)
DEVFREQ = Path("/sys/class/devfreq")
JETSON_GPU = re.compile(r"gpu-gpc-\d+|[0-9a-f]+\.(gpu|ga10b|gv11b)")  # Thor; Orin and Xavier
POWER_MODE_STATUS = Path("/var/lib/nvpmodel/status")  # "pmode:0000"
POWER_MODES = Path("/etc/nvpmodel.conf")
NVML_LIBRARY = "libnvidia-ml.so.1"
NVML_GRAPHICS, NVML_MEMORY = 0, 2  # nvmlClockType_t
INTERVAL_S = 0.05
HZ_PER_MHZ, MW_PER_W = 1_000_000, 1000

Clocks = tuple[Optional[int], Optional[int]]  # the GPU's and its memory's, in MHz


class GpuMonitor:
    """Samples a GPU's clocks, and says what it saw with the GPU's limits (``state``)."""

    def __init__(self, read: Callable[[], Clocks], settings: Callable[[], dict[str, Any]]) -> None:
        self._read, self._settings, self._samples = read, settings, []

    @contextmanager
    def sampling(self) -> Iterator[None]:
        """Sample until the block ends, at least once."""
        done = threading.Event()

        def sample() -> None:
            while True:
                self._samples.append(self._read())
                if done.wait(INTERVAL_S):
                    return

        thread = threading.Thread(target=sample, name="gpu-clock", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def state(self) -> dict[str, Any]:
        """The ``GpuState`` over every sample so far, checked, as JSON data."""
        gpu, memory = ([sample[index] for sample in self._samples if sample[index]] for index in (0, 1))
        state = {"clock_mhz": _median(gpu), "clock_lowest_mhz": min(gpu, default=None),
                 "memory_clock_mhz": _median(memory), **self._settings()}
        return GpuState.parse(state, "GPU state").to_json()


def gpu_monitor(context: CudaContext) -> GpuMonitor:
    """The monitor of ``context``'s device."""
    if hardware.TEGRA_RELEASE_FILE.is_file():
        return _jetson()
    return _discrete(context.cuda.Device(context.device).pci_bus_id())


def _median(values: list[int]) -> Optional[int]:
    return round(statistics.median(values)) if values else None


# --- A Jetson ------------------------------------------------------------------------------------------------------


def _jetson() -> GpuMonitor:
    folders = sorted(DEVFREQ.iterdir()) if DEVFREQ.is_dir() else []
    gpu = next((folder for folder in folders if JETSON_GPU.fullmatch(folder.name)), None)

    def clock(name: str) -> Optional[int]:
        text = _text(gpu / name) if gpu else ""
        return int(text) // HZ_PER_MHZ or None if text.isdigit() else None

    def settings() -> dict[str, Any]:
        lowest, limit = clock("min_freq"), clock("max_freq")
        return {"clock_limit_mhz": limit, "power_mode": jetson_power_mode(),
                "clocks_locked": lowest == limit if lowest and limit else None}

    return GpuMonitor(lambda: (clock("cur_freq"), None), settings)


def jetson_power_mode() -> Optional[str]:
    """The nvpmodel mode's name (``MAXN``), its number (``mode 0``) when the modes are not readable here, or None when
    the status is not.
    """
    found = re.search(r"pmode:(\d+)", _text(POWER_MODE_STATUS))
    if not found:
        return None
    number = int(found.group(1))
    names = dict(re.findall(r"^<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=(\S+)\s*>", _text(POWER_MODES), re.MULTILINE))
    return names.get(str(number), f"mode {number}")


def _text(path: Path) -> str:
    """The text of ``path``, stripped; empty when it cannot be read."""
    try:
        return path.read_text().strip()
    except (OSError, UnicodeDecodeError):
        return ""


# --- Another GPU -----------------------------------------------------------------------------------------------------


def _discrete(pci_bus_id: str) -> GpuMonitor:
    """NVML's monitor of the GPU at ``pci_bus_id`` (CUDA's numbering is not NVML's)."""
    device = ctypes.c_void_p()
    try:
        nvml = ctypes.CDLL(NVML_LIBRARY)
        failed = nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.encode(), ctypes.byref(device))
    except (OSError, AttributeError) as error:
        nvml, failed = None, error
    if failed:
        LOG.warning("the GPU's clocks cannot be read (NVML: %s)", failed)
        return GpuMonitor(lambda: (None, None), dict)

    def value(call: str, *arguments: int) -> Optional[int]:
        """What an NVML getter gives; None when this GPU does not support it (a MIG slice)."""
        number = ctypes.c_uint()
        return number.value or None if getattr(nvml, call)(device, *arguments, ctypes.byref(number)) == 0 else None

    def settings() -> dict[str, Any]:
        limit = value("nvmlDeviceGetEnforcedPowerLimit")
        return {"clock_limit_mhz": value("nvmlDeviceGetMaxClockInfo", NVML_GRAPHICS),
                "power_limit_w": limit / MW_PER_W if limit else None}

    return GpuMonitor(lambda: (value("nvmlDeviceGetClockInfo", NVML_GRAPHICS),
                               value("nvmlDeviceGetClockInfo", NVML_MEMORY)), settings)
