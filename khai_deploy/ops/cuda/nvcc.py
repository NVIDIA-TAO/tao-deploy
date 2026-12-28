# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nvcc: CUDA C++ source files compiled and linked into one shared library, for one GPU.

The GPU code is generated for the given compute capability only (``-gencode arch=compute_<cc>,code=sm_<cc>``), so the
driver never has to compile newer PTX than it knows. The library links the CUDA runtime statically and leaves no symbol
undefined: a missing function is a link error that names it, not a load failure later. ``--resource-usage`` makes the
log report each kernel's registers and spills.
"""
import logging
import os
import re
import shutil
import signal
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import CapabilityError, KhaiError, ValidationError

LOG = logging.getLogger(__name__)
HIDDEN_VIRTUAL = "997"  # "function ... is hidden by ...": true of every TensorRT plugin class, and harmless
TRT_DEPRECATED = "-Wno-deprecated-declarations"  # TensorRT's own plugin interface names types it calls deprecated
QUOTED_LINES = 20  # of the compiler's errors, in a typed failure (the whole log is in the Job's log)
ERROR_LINE = re.compile(r"\berror\b|undefined reference|cannot find|multiple definition", re.IGNORECASE)


def nvcc() -> str:
    """The nvcc of this machine; ``not_available`` when there is none."""
    found = shutil.which("nvcc")
    if found is None:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              "nvcc is not installed here: the deploy image's base has it")
    return found


def version() -> str:
    """nvcc's version, e.g. ``13.2.51``."""
    text = subprocess.run([nvcc(), "--version"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"\bV([0-9]+(?:\.[0-9]+)+)", text)
    return found.group(1) if found else "unknown"


def shared_library(units: Sequence[str], output: Path, *, folder: Path, include: Sequence[Path],
                   libraries: Sequence[str], compute_capability: str, params: Mapping[str, Any],
                   defines: Optional[Mapping[str, Any]] = None) -> str:
    """Compile ``units`` (paths below ``folder``, which is also the first include folder) and link them with
    ``libraries`` into ``output``; the log: the command, then what the compiler wrote. ``params``: ``cxx_standard``,
    ``optimization_level`` and ``timeout_s`` (``khai.core.cv.schema.methods.build_plugin.Nvcc``).

    ``invalid_arguments`` with the compiler's errors when the sources do not build, ``op_failed`` when the compiler
    does not finish in time, ``not_available`` without nvcc.
    """
    target = compute_capability.replace(".", "")
    command = [
        nvcc(), f"-std={params['cxx_standard']}", f"-O{params['optimization_level']}", "-diag-suppress", HIDDEN_VIRTUAL,
        "-gencode", f"arch=compute_{target},code=sm_{target}", "--resource-usage",
        "-shared", "-Xcompiler", "-fPIC", "-Xcompiler", TRT_DEPRECATED, "--cudart=static", "-Xlinker", "--no-undefined",
        "-I.", *(f"-I{path}" for path in include), *(f"-D{name}={value}" for name, value in (defines or {}).items()),
        *units, *(f"-l{name}" for name in libraries), "-o", str(output),
    ]
    code, written = _run(command, folder, output.parent, params["timeout_s"])
    log = f"$ {' '.join(command)}\n{written}"
    if code is None:
        LOG.error("%s", log)
        raise KhaiError(ErrorCode.OP_FAILED.value, f"nvcc did not finish within {params['timeout_s']} s")
    if code != 0:
        LOG.error("%s", log)
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"the sources do not build (nvcc exit code {code}):\n{_errors(written)}")
    LOG.info("%s", log)
    return log


def _run(command: Sequence[str], folder: Path, scratch: Path, timeout_s: int) -> tuple[Optional[int], str]:
    """The exit code (``None``: stopped after ``timeout_s``) and the output of ``command``, run in ``folder``
    with its temporary files in ``scratch``. nvcc runs the compilers as its own children, so its whole process group is
    stopped.
    """
    with subprocess.Popen(command, cwd=folder, env={**os.environ, "TMPDIR": str(scratch)},
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace", start_new_session=True) as process:
        try:
            written, _ = process.communicate(timeout=timeout_s)
        except BaseException as error:  # also an interrupt: no compiler outlives the op
            os.killpg(process.pid, signal.SIGKILL)
            written, _ = process.communicate()
            if not isinstance(error, subprocess.TimeoutExpired):
                raise
            return None, written
    return process.returncode, written


def _errors(written: str) -> str:
    """The first ``QUOTED_LINES`` error lines of the compiler's output; its last lines when none says error."""
    lines = [line for line in written.splitlines() if line.strip()]
    errors = [line for line in lines if ERROR_LINE.search(line)]
    return "\n".join(errors[:QUOTED_LINES] or lines[-QUOTED_LINES:]) or "nvcc wrote nothing"
