# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nsight Compute (``ncu``): the hardware counters of chosen kernels of a program.

``profile`` runs a program under ``ncu`` and has it measure every launch of the kernels with the given names. ncu runs
such a launch alone, once for each set of counters it can read together, with the memory it changes put back in between.
``read`` gives the counters of each launch from ncu's report.

Reading the counters needs a permission nsys does not: the driver keeps them for administrators unless it is told
otherwise (``RmProfilingAdminOnly``), and then ``profile`` is ``not_available``.
"""
import csv
import logging
import re
import shutil
import subprocess
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import CapabilityError, KhaiError
from khai_deploy.ops.process import last_lines, run_bounded

LOG = logging.getLogger(__name__)
REPORT = "counters.ncu-rep"
NO_PERMISSION = "ERR_NVGPUCTRPERM"
NAME_BASE = "function"  # a kernel's name without its arguments, as nsys's short name

Shape = tuple[int, int, int]  # x, y, z


@dataclass
class Counters:
    """One measured launch: the kernel's name, its grid (in blocks) and block size, and its counters by section and
    metric (``"Memory Throughput [%]"``).
    """

    name: str
    grid: Shape
    block: Shape
    sections: dict[str, dict[str, Union[float, str]]] = field(default_factory=dict)


def ncu() -> str:
    """The ncu of this machine; ``not_available`` when there is none."""
    found = shutil.which("ncu")
    if found is None:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              "ncu (Nsight Compute) is not installed here: the deploy image's base has it")
    return found


def version() -> str:
    """ncu's version, e.g. ``2026.1.0.0``."""
    text = subprocess.run([ncu(), "--version"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"Version ([0-9]+(?:\.[0-9]+)+)", text)
    return found.group(1) if found else "unknown"


def profile(command: Sequence[str], folder: Path, kernels: Collection[str], sections: Sequence[str],
            timeout_s: int) -> tuple[Path, str]:
    """Run ``command`` under ncu with its files in ``folder``, measuring ``sections`` of every launch of ``kernels`` (by
    name): the report, and what the program and ncu wrote. The GPU's clocks are left as they are.

    ``not_available`` when this account may not read the counters; ``op_failed`` when it does not end within
    ``timeout_s`` or leaves no report (a section ncu does not have, no such kernel).
    """
    report = folder / REPORT
    names = "|".join(re.escape(name) for name in sorted(kernels))
    arguments = ["--force-overwrite", "--clock-control", "none", "--kernel-name-base", NAME_BASE,
                 "--kernel-name", f"regex:^({names})$", "--export", str(report)]
    for section in sections:
        arguments += ["--section", section]
    code, written = run_bounded([ncu(), *arguments, *command], folder, folder, timeout_s)
    LOG.info("ncu:\n%s", written.strip())
    if code is None:
        raise KhaiError(ErrorCode.OP_FAILED.value, f"ncu did not finish within {timeout_s} s")
    if NO_PERMISSION in written:
        raise CapabilityError(
            ErrorCode.NOT_AVAILABLE.value,
            f"this account may not read the GPU's performance counters ({NO_PERMISSION}). The machine's administrator "
            "can allow it (the nvidia driver's option NVreg_RestrictProfilingToAdminUsers=0); see "
            "https://developer.nvidia.com/ERR_NVGPUCTRPERM")
    if not report.is_file():
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"ncu wrote no {report.name} (exit code {code}): {last_lines(written)}")
    return report, written


def read(report: Path, timeout_s: int) -> list[Counters]:
    """The launches measured in ``report``, in the order they were made; ``op_failed`` when ncu cannot read it."""
    arguments = ["--import", str(report), "--csv", "--page", "details", "--print-kernel-base", NAME_BASE,
                 "--print-units", "base"]  # else a metric's unit, and so its name here, changes with its size
    code, written = run_bounded([ncu(), *arguments], report.parent, report.parent, timeout_s)
    if code != 0:
        raise KhaiError(ErrorCode.OP_FAILED.value, f"ncu cannot read its report: {last_lines(written)}")
    return parsed(written)


def parsed(text: str) -> list[Counters]:
    """The launches in ncu's CSV ``text``: a row per metric, and rows of advice, which are left out."""
    lines = text.splitlines()
    first = next((index for index, line in enumerate(lines) if line.startswith('"ID"')), len(lines))
    launches: dict[int, Counters] = {}
    for row in csv.DictReader(lines[first:]):
        launch = launches.setdefault(int(row["ID"]), Counters(row["Kernel Name"], _shape(row["Grid Size"]),
                                                              _shape(row["Block Size"])))
        if row["Metric Name"]:
            unit = f" [{row['Metric Unit']}]" if row["Metric Unit"] else ""
            section = launch.sections.setdefault(row["Section Name"], {})
            section[row["Metric Name"] + unit] = _value(row["Metric Value"])
    return [launches[number] for number in sorted(launches)]


def _shape(text: str) -> Shape:
    """``"(128, 1, 1)"``."""
    x, y, z = (int(number) for number in re.findall(r"\d+", text))
    return x, y, z


def _value(text: str) -> Union[float, str]:
    """A metric's value: a number, else ncu's text."""
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return text
