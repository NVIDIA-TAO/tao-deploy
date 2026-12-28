# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA graphs: the work a function enqueues on a stream, captured once and then launched as one piece, so that the
GPU does not wait for the host to launch each kernel (what ``trtexec --useCudaGraph`` does).

pycuda has no graph API, so this calls the driver library's own. Use inside a CUDA context (``ops.cuda.context``).
"""
import ctypes
import logging
from collections.abc import Callable
from typing import Any, Optional

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError

LOG = logging.getLogger(__name__)
DRIVER_LIBRARY = "libcuda.so.1"  # loaded already: pycuda links it
CAPTURE_THREAD_LOCAL = 1  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: only this thread's calls can break the capture


class CapturedGraph:
    """A captured CUDA graph, ready to launch. What it uses (buffers, the execution context) must outlive it."""

    def __init__(self, driver: Any, executable: ctypes.c_void_p) -> None:
        self._driver, self._executable = driver, executable

    def __enter__(self) -> "CapturedGraph":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def launch(self, stream: Any) -> None:
        """Enqueue the graph on ``stream``; ``op_failed`` when the driver refuses it."""
        _check(self._driver, "cuGraphLaunch", self._driver.cuGraphLaunch(self._executable, _handle(stream)))

    def close(self) -> None:
        """Free the graph (once)."""
        if self._executable is not None:
            self._driver.cuGraphExecDestroy(self._executable)
            self._executable = None


def capture(stream: Any, enqueue: Callable[[Any], None]) -> Optional[CapturedGraph]:
    """What ``enqueue(stream)`` enqueues, as a graph; None when it cannot be captured (an engine with a conditional or
    a data dependent shape waits for the GPU, which a capture does not allow).

    ``enqueue`` first runs once normally: a first run may initialize things that are not part of the work, and an error
    it raises there is its own.
    """
    enqueue(stream)
    stream.synchronize()
    driver, graph = _driver(), ctypes.c_void_p()
    _check(driver, "cuStreamBeginCapture", driver.cuStreamBeginCapture_v2(_handle(stream), CAPTURE_THREAD_LOCAL))
    refused: Optional[Exception] = None
    try:
        enqueue(stream)
    except KhaiError as error:
        refused = error
    finally:  # always leave the capture: the stream is of no use otherwise
        ended = driver.cuStreamEndCapture(_handle(stream), ctypes.byref(graph))
    try:
        if refused is not None or ended != 0:
            LOG.warning("this work cannot be captured as a CUDA graph: %s", refused or _error_name(driver, ended))
            return None
        executable = ctypes.c_void_p()
        _check(driver, "cuGraphInstantiate",
               driver.cuGraphInstantiateWithFlags(ctypes.byref(executable), graph, ctypes.c_ulonglong(0)))
        return CapturedGraph(driver, executable)
    finally:
        if graph:
            driver.cuGraphDestroy(graph)


def _driver() -> Any:
    return ctypes.CDLL(DRIVER_LIBRARY)


def _handle(stream: Any) -> ctypes.c_void_p:
    return ctypes.c_void_p(stream.handle)


def _error_name(driver: Any, code: int) -> str:
    """The name of a driver error, e.g. ``CUDA_ERROR_STREAM_CAPTURE_INVALIDATED``."""
    name = ctypes.c_char_p()
    known = driver.cuGetErrorName(code, ctypes.byref(name)) == 0 and name.value
    return name.value.decode() if known else f"CUDA error {code}"


def _check(driver: Any, call: str, code: int) -> None:
    if code != 0:
        raise KhaiError(ErrorCode.OP_FAILED.value, f"{call} failed: {_error_name(driver, code)}")
