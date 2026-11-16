# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT for the deploy ops: a missing TensorRT is ``not_available``; the process's one logger writes
TensorRT's messages to the Job's log at the matching level and keeps the recent errors. A fake module
stands in for TensorRT; the ``gpu`` test uses the real one (in the deploy image)."""
import logging
from enum import Enum

import pytest
from khai.core.cv.loading import optional_module
from khai.core.errors import CapabilityError
from khai_deploy.ops.trt import runtime


class _FakeTensorRT:
    __version__ = "10.16.0.72"

    class ILogger:
        class Severity(Enum):
            INTERNAL_ERROR = 0
            ERROR = 1
            WARNING = 2
            INFO = 3
            VERBOSE = 4

        def __init__(self):
            pass


@pytest.fixture
def fake_tensorrt(monkeypatch):
    monkeypatch.setattr(runtime, "optional_module", lambda name: _FakeTensorRT)
    monkeypatch.setattr(runtime, "_LOGGER", None)
    return _FakeTensorRT


def test_a_missing_tensorrt_is_not_available(monkeypatch):
    monkeypatch.setattr(runtime, "optional_module", lambda name: None)
    with pytest.raises(CapabilityError, match="TensorRT is not installed") as raised:
        runtime.tensorrt()
    assert raised.value.code == "not_available"


def test_the_logger_is_one_per_process_and_logs_at_the_matching_level(fake_tensorrt, caplog):
    severity = fake_tensorrt.ILogger.Severity
    logger = runtime.logger()
    assert runtime.logger() is logger
    with caplog.at_level(logging.DEBUG, logger=runtime.LOG.name):
        logger.log(severity.VERBOSE, "tactic picked")
        logger.log(severity.WARNING, "weights are FP32")
        logger.log(severity.ERROR, "parse failed")
        logger.log(severity.INTERNAL_ERROR, "assertion")
    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [
        (logging.DEBUG, "TensorRT: tactic picked"),
        (logging.WARNING, "TensorRT: weights are FP32"),
        (logging.ERROR, "TensorRT: parse failed"),
        (logging.CRITICAL, "TensorRT: assertion"),
    ]
    assert logger.errors() == ["parse failed", "assertion"]
    logger.clear()
    assert logger.errors() == []
    assert runtime.version() == "10.16.0.72"


def test_the_logger_keeps_only_the_recent_errors(fake_tensorrt):
    logger = runtime.logger()
    for index in range(runtime.KEPT_ERRORS + 5):
        logger.log(fake_tensorrt.ILogger.Severity.ERROR, f"error {index}")
    assert logger.errors() == [f"error {index}" for index in range(5, runtime.KEPT_ERRORS + 5)]


def _has_tensorrt():
    try:
        return optional_module("tensorrt") is not None
    except ImportError:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _has_tensorrt(), reason="needs TensorRT (the deploy image)")
def test_real_tensorrt_takes_the_logger(monkeypatch):
    monkeypatch.setattr(runtime, "_LOGGER", None)
    trt = runtime.tensorrt()
    builder = trt.Builder(runtime.logger())
    assert builder is not None
    assert runtime.version().startswith("10.")
