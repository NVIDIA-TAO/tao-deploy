# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program run to its end or to a time limit, with everything it started."""
import os
import signal
import subprocess
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

QUOTED_LINES = 20
MARK = "KHAI_BOUNDED_RUN"  # in the environment of a program and so of everything it starts


def run_bounded(command: Sequence[str], folder: Path, scratch: Path, timeout_s: int) -> tuple[Optional[int], str]:
    """The exit code (``None``: stopped after ``timeout_s``) and the output of ``command``, run in ``folder`` with its
    temporary files in ``scratch``. A program may do its work in processes of its own (nvcc's compilers; nsys starts the
    traced program and its agent in other sessions), so what is stopped is every process with the run's ``MARK``.
    """
    mark = uuid.uuid4().hex
    with subprocess.Popen(command, cwd=folder, env={**os.environ, "TMPDIR": str(scratch), MARK: mark},
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace", start_new_session=True) as process:
        try:
            written, _ = process.communicate(timeout=timeout_s)
        except BaseException as error:  # also an interrupt: nothing outlives the op
            _stop(mark)
            process.kill()
            written, _ = process.communicate()
            if not isinstance(error, subprocess.TimeoutExpired):
                raise
            return None, written
    return process.returncode, written


def last_lines(written: str) -> str:
    """The last ``QUOTED_LINES`` lines a program wrote, for a failure."""
    return "\n".join([line for line in written.splitlines() if line.strip()][-QUOTED_LINES:]) or "it wrote nothing"


def _stop(mark: str) -> None:
    """Kill every process that has ``mark``, until there is none: one may start another meanwhile."""
    entry, killed = f"{MARK}={mark}".encode(), set()
    while True:
        found = {process for process in _processes(entry) if process not in killed}
        if not found:
            return
        for process in found:
            try:
                os.kill(process, signal.SIGKILL)
            except ProcessLookupError:
                pass  # it ended by itself
        killed |= found


def _processes(entry: bytes) -> list[int]:
    """The processes with ``entry`` in the environment they started with (of this account: others' is not readable)."""
    found = []
    for folder in Path("/proc").glob("[0-9]*"):
        try:
            if entry in (folder / "environ").read_bytes().split(b"\0"):
                found.append(int(folder.name))
        except OSError:
            continue  # ended, or not ours to read
    return found
