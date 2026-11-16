# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT for the deploy ops: the module, loaded when a method needs it, and the one logger of the
process, which writes TensorRT's messages to the Job's log (``operation.log``) and keeps its recent
errors so a failed build or load can say why.
"""
import logging
from collections import deque
from types import ModuleType
from typing import Any

from khai.core.cv.loading import optional_module
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import CapabilityError

LOG = logging.getLogger(__name__)
KEPT_ERRORS = 20  # the recent TensorRT errors a typed failure quotes

_LOGGER: Any = None


def tensorrt() -> ModuleType:
    """The ``tensorrt`` module; ``not_available`` when TensorRT is not installed or cannot load."""
    try:
        module = optional_module("tensorrt")
    except ImportError as error:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value, f"TensorRT cannot load here: {error}") from None
    if module is None:
        raise CapabilityError(
            ErrorCode.NOT_AVAILABLE.value, "TensorRT is not installed here: the deploy image's base provides it"
        )
    return module


def logger() -> Any:
    """The process's TensorRT logger (an ``ILogger``): TensorRT expects one logger per process, so
    every builder, runtime and parser of a Job shares it.

    It logs each message at the matching ``logging`` level (verbose as debug) and keeps the last
    ``KEPT_ERRORS`` error messages (``errors()``; ``clear()`` forgets them).
    """
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = _make_logger(tensorrt())
    return _LOGGER


def _make_logger(trt: ModuleType) -> Any:
    severity = trt.ILogger.Severity
    levels = {
        severity.INTERNAL_ERROR: logging.CRITICAL,
        severity.ERROR: logging.ERROR,
        severity.WARNING: logging.WARNING,
        severity.INFO: logging.INFO,
        severity.VERBOSE: logging.DEBUG,
    }

    class Logger(trt.ILogger):
        """TensorRT's messages, in the Job's log."""

        def __init__(self) -> None:
            trt.ILogger.__init__(self)
            self._errors: deque[str] = deque(maxlen=KEPT_ERRORS)

        def log(self, level: Any, msg: str) -> None:
            python_level = levels.get(level, logging.INFO)
            if python_level >= logging.ERROR:
                self._errors.append(msg)
            LOG.log(python_level, "TensorRT: %s", msg)

        def errors(self) -> list[str]:
            """The recent error messages, oldest first."""
            return list(self._errors)

        def clear(self) -> None:
            """Forget the kept errors (before a new build or load)."""
            self._errors.clear()

    return Logger()


def version() -> str:
    """The loaded TensorRT's version, e.g. ``10.16.0.72``."""
    return tensorrt().__version__
