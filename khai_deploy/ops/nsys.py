# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nsight Systems (``nsys``): a program traced while it runs TensorRT engines, and what the trace says about each run.

``trace`` runs a program under ``nsys profile`` (CUDA calls and NVTX ranges; no CPU sampling, which needs privileges a
container does not have) and converts the report to SQLite. ``read_runs`` reads that: TensorRT marks every enqueued run
and, inside it, every layer with an NVTX range on the thread that launches it, so a kernel belongs to the layer whose
range its launch call is in. That is exact, unlike matching kernels to layers by name or order. It holds only for an
engine launched kernel by kernel: a captured CUDA graph is one launch for all its layers.
"""
import logging
import re
import shutil
import sqlite3
import statistics
import subprocess
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import CapabilityError, KhaiError
from khai_deploy.ops.process import last_lines, run_bounded

LOG = logging.getLogger(__name__)
REPORT_SUFFIX, DATABASE_SUFFIX = ".nsys-rep", ".sqlite"
PROGRESS_BAR = re.compile(r"^\[=*\d+% *\]\s*", re.MULTILINE)  # nsys draws one per percent
RUN_RANGE = "ExecutionContext::enqueue"  # TensorRT's range around one run (enqueueV2 or V3)
PUSH_POP_RANGE = 59  # NVTX_EVENTS.eventType of a range opened and closed on one thread
PROCESS_SHIFT = 24  # a globalTid is the process's globalPid with the thread in its lowest 24 bits
KERNELS = "CUPTI_ACTIVITY_KIND_KERNEL"
COPIES = {"CUPTI_ACTIVITY_KIND_MEMCPY": "memcpy", "CUPTI_ACTIVITY_KIND_MEMSET": "memset"}
CALLS = "CUPTI_ACTIVITY_KIND_RUNTIME"
RANGES = "NVTX_EVENTS"
NS_PER_MS = 1e6


@dataclass
class Work:
    """GPU time in one run: its milliseconds and its launches, both averaged over the runs."""

    ms: float = 0.0
    launches: float = 0.0

    def add(self, ms: float, launches: float) -> None:
        """Add another piece of work."""
        self.ms += ms
        self.launches += launches


@dataclass
class Runs:
    """What an average run did: the GPU time of each layer by kernel name (``layers``) and that outside every layer
    (``unattributed``), and the time from its first kernel's start to its last one's end.
    """

    span_ms: float
    layers: dict[str, dict[str, Work]] = field(default_factory=dict)
    unattributed: Work = field(default_factory=Work)


def nsys() -> str:
    """The nsys of this machine; ``not_available`` when there is none."""
    found = shutil.which("nsys")
    if found is None:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              "nsys (Nsight Systems) is not installed here: the deploy image's base has it")
    return found


def version() -> str:
    """nsys's version, e.g. ``2026.1.2.63``."""
    text = subprocess.run([nsys(), "--version"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"[0-9]+(?:\.[0-9]+)+", text)
    return found.group() if found else "unknown"


def trace(command: Sequence[str], folder: Path, timeout_s: int) -> tuple[Path, str]:
    """Run ``command`` under nsys with its files in ``folder``: the report, and what the program and nsys wrote.
    ``op_failed`` when it does not end within ``timeout_s`` or leaves no report. Whether the program itself did its work
    is for the caller to see.
    """
    report = folder / f"trace{REPORT_SUFFIX}"
    written = _nsys(["profile", "--force-overwrite=true", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
                     f"--output={report}", *command], report, folder, timeout_s)
    return report, written


def database(report: Path, timeout_s: int) -> Path:
    """``report`` converted to a SQLite file beside it; ``op_failed`` when nsys cannot."""
    output = report.with_suffix(DATABASE_SUFFIX)
    _nsys(["export", "--type=sqlite", "--force-overwrite=true", f"--output={output}", str(report)], output,
          report.parent, timeout_s)
    return output


def _nsys(arguments: Sequence[str], output: Path, folder: Path, timeout_s: int) -> str:
    """Run nsys, which must write ``output``; what it and its program printed."""
    code, written = run_bounded([nsys(), *arguments], folder, folder, timeout_s)
    written = PROGRESS_BAR.sub("", written)
    LOG.info("nsys %s:\n%s", arguments[0], written.strip())
    if code is None:
        raise KhaiError(ErrorCode.OP_FAILED.value, f"nsys {arguments[0]} did not finish within {timeout_s} s")
    if not output.is_file():
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"nsys {arguments[0]} wrote no {output.name} (exit code {code}): {last_lines(written)}")
    return written


# --- Reading a trace -----------------------------------------------------------------------------------------------

Range = tuple[int, int, str]  # start, end (ns) and text
Shape = tuple[int, int, int]  # x, y, z


@dataclass(frozen=True)
class Launch:
    """One kernel, copy or fill of a run: when it ran and when it was launched (ns), its name, its layer (None: outside
    every layer) and, for a kernel, its grid (in blocks) and block size.
    """

    run: int
    start: int
    end: int
    called: int
    name: str
    layer: Optional[str]
    grid: Optional[Shape]
    block: Optional[Shape]


def read_runs(path: Path, layers: Collection[str], enqueued: int, profiled: int) -> Runs:
    """The average of the last ``profiled`` of the ``enqueued`` runs in the SQLite trace ``path`` of one engine whose
    layers are named ``layers``. ``op_failed`` when the trace does not hold those runs, or no GPU work in them.
    """
    spans: dict[int, tuple[int, int]] = {}
    result = Runs(0.0, defaultdict(lambda: defaultdict(Work)))
    for launch in _launches(path, layers, enqueued, profiled):
        first, last = spans.get(launch.run, (launch.start, launch.end))
        spans[launch.run] = (min(first, launch.start), max(last, launch.end))
        work = result.unattributed if launch.layer is None else result.layers[launch.layer][launch.name]
        work.add((launch.end - launch.start) / NS_PER_MS / profiled, 1 / profiled)
    result.span_ms = statistics.fmean((last - first) / NS_PER_MS for first, last in spans.values())
    return result


def read_kernels(path: Path, layers: Collection[str], enqueued: int) -> list[Launch]:
    """The kernels of the last of the ``enqueued`` runs, in the order they were launched; as ``read_runs``."""
    return sorted((launch for launch in _launches(path, layers, enqueued, 1) if launch.grid is not None),
                  key=lambda launch: launch.called)


def _launches(path: Path, layers: Collection[str], enqueued: int, profiled: int) -> list[Launch]:
    """Every launch of the last ``profiled`` runs."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        ranges = _ranges(connection)
        runs = sorted((start, end) for thread in ranges.values() for start, end, text in thread
                      if text.startswith(RUN_RANGE))
        if len(runs) != enqueued:
            raise KhaiError(ErrorCode.OP_FAILED.value,
                            f"the trace has {len(runs)} engine runs of the {enqueued} made: it is not complete")
        runs, names, found = runs[-profiled:], set(layers), []
        starts = [start for start, _ in runs]
        finders = {thread: _Innermost(entry for entry in entries if entry[2] in names)
                   for thread, entries in ranges.items()}
        for start, end, name, thread, called, *shape in _work(connection):
            index = bisect_right(starts, called) - 1
            if index < 0 or called > runs[index][1]:
                continue  # a warm-up run's, or the engine's loading
            layer = finders[thread].at(called) if thread in finders else None
            grid, block = (tuple(shape[:3]), tuple(shape[3:])) if shape else (None, None)
            found.append(Launch(index, start, end, called, name, layer, grid, block))
    if not found:
        raise KhaiError(ErrorCode.OP_FAILED.value, "the trace has no GPU work in the profiled runs")
    return found


class _Innermost:
    """The innermost range around a time, over one thread's ranges, which nest and never cross."""

    def __init__(self, ranges: Iterable[Range]) -> None:
        self._starts: list[int] = []
        self._ranges: list[tuple[int, str, Optional[int]]] = []  # end, text, the enclosing range's index
        open_ranges: list[int] = []
        for start, end, text in sorted(ranges, key=lambda entry: (entry[0], -entry[1])):
            while open_ranges and self._ranges[open_ranges[-1]][0] < start:
                open_ranges.pop()
            self._starts.append(start)
            self._ranges.append((end, text, open_ranges[-1] if open_ranges else None))
            open_ranges.append(len(self._ranges) - 1)

    def at(self, time: int) -> Optional[str]:
        """The text of the innermost range that ``time`` is in."""
        index: Optional[int] = bisect_right(self._starts, time) - 1
        if index < 0:
            return None
        while index is not None:
            end, text, index = self._ranges[index]
            if time <= end:
                return text
        return None


def _ranges(connection: sqlite3.Connection) -> dict[int, list[Range]]:
    """Every closed NVTX range, by thread."""
    found: dict[int, list[Range]] = defaultdict(list)
    if _has(connection, RANGES):
        for start, end, text, thread in connection.execute(
                f"SELECT n.start, n.end, COALESCE(n.text, s.value), n.globalTid FROM {RANGES} n "
                "LEFT JOIN StringIds s ON s.id = n.textId WHERE n.eventType = ? AND n.end IS NOT NULL",
                (PUSH_POP_RANGE,)):
            found[thread].append((start, end, text or ""))
    return found


def _work(connection: sqlite3.Connection) -> Iterator[tuple]:
    """Every kernel, copy and fill: its start and end, its name, the thread and time of its launch call and, for a
    kernel, its grid and block size (x, y, z of each).
    """
    calls = {}
    if _has(connection, CALLS):
        calls = {(thread >> PROCESS_SHIFT, correlation): (thread, start) for thread, correlation, start in
                 connection.execute(f"SELECT globalTid, correlationId, start FROM {CALLS}")}
    queries = [f"SELECT w.start, w.end, s.value, w.globalPid, w.correlationId, w.gridX, w.gridY, w.gridZ, "
               f"w.blockX, w.blockY, w.blockZ FROM {table} w "
               "LEFT JOIN StringIds s ON s.id = w.shortName" for table in (KERNELS,) if _has(connection, table)]
    queries += [f"SELECT start, end, '{name}', globalPid, correlationId FROM {table}"
                for table, name in COPIES.items() if _has(connection, table)]
    for query in queries:
        for start, end, name, process, correlation, *shape in connection.execute(query):
            called = calls.get((process >> PROCESS_SHIFT, correlation))
            if called is not None:
                yield start, end, name or "kernel", *called, *shape


def _has(connection: sqlite3.Connection, table: str) -> bool:
    """Whether the trace has ``table``: nsys leaves out the table of what did not happen."""
    query = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
    return connection.execute(query, (table,)).fetchone() is not None
