# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Running ``trtexec`` inside a Job: a missing tool is ``not_available``; its output goes to the log; a
failed build is ``op_failed`` with the tool's last lines; the Job's cancel file or deadline stops the tool.
A fake tool on PATH stands in for TensorRT's (``conftest.fake_trtexec``)."""
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from khai.core.cv.container import CANCEL_FILE
from khai.core.errors import CapabilityError, KhaiError
from khai.op.progress import Cancelled, Pace, Progress, active
from khai_deploy.ops.trt import trtexec


def _arguments(tool, tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"onnx")
    return [str(tool.path), f"--onnx={tmp_path / 'model.onnx'}", f"--saveEngine={tmp_path / 'model.engine'}"]


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(path):
    deadline = time.monotonic() + 10
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(0.01)
    return path.is_file()


def test_a_missing_tool_is_not_available(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(CapabilityError, match="needs trtexec on PATH") as raised:
        trtexec.find()
    assert raised.value.code == "not_available"


def test_the_tool_on_path_is_found(fake_trtexec):
    assert trtexec.find() == str(fake_trtexec.path)


def test_a_build_runs_to_its_end_with_its_output_in_the_log(fake_trtexec, tmp_path):
    arguments, log = _arguments(fake_trtexec, tmp_path), tmp_path / "trtexec.log"
    trtexec.run(arguments, log)
    assert (tmp_path / "model.engine").read_bytes() == b"engine of onnx"
    assert fake_trtexec.runs() == [arguments]
    assert trtexec.last_lines(log) == ["&&&& RUNNING TensorRT.trtexec", "&&&& PASSED TensorRT.trtexec"]


def test_a_failed_build_raises_with_the_tools_last_lines(fake_trtexec, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_TRTEXEC_MODE", "fail")
    with pytest.raises(KhaiError, match="trtexec failed with exit code 3: .*Engine could not be created") as raised:
        trtexec.run(_arguments(fake_trtexec, tmp_path), tmp_path / "trtexec.log")
    assert raised.value.code == "op_failed"
    assert raised.value.detail["exit_code"] == 3
    assert list(raised.value.detail["last_lines"])[-1] == "[E] Engine could not be created from network"
    assert not (tmp_path / "model.engine").exists()


def test_only_the_last_lines_are_quoted(tmp_path):
    log = tmp_path / "trtexec.log"
    log.write_text("".join(f"line {index}\n\n" for index in range(trtexec.KEPT_LINES + 5)))
    assert trtexec.last_lines(log) == [f"line {index}" for index in range(5, trtexec.KEPT_LINES + 5)]


def _run_hanging_tool(tool, tmp_path, pace):
    """Run the hanging tool in a Job of ``pace``; the ``Cancelled`` that stopped it."""
    job = tmp_path / "job"
    job.mkdir(exist_ok=True)
    with active(Progress(job, pace)), pytest.raises(Cancelled) as raised:
        trtexec.run(_arguments(tool, tmp_path), tmp_path / "trtexec.log")
    return raised.value


def test_the_jobs_cancel_file_stops_the_tool(fake_trtexec, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_TRTEXEC_MODE", "hang")
    monkeypatch.setattr(trtexec, "WAIT_S", 0.05)
    job = tmp_path / "job"
    job.mkdir()

    def cancel_once_started():
        _wait_for(fake_trtexec.pid)
        (job / CANCEL_FILE).write_text("")

    canceller = threading.Thread(target=cancel_once_started)
    canceller.start()
    error = _run_hanging_tool(fake_trtexec, tmp_path, Pace(every_s=60, poll_s=0))
    canceller.join()
    assert error.code == "cancelled"
    assert not _alive(int(fake_trtexec.pid.read_text()))


def test_the_jobs_deadline_stops_the_tool(fake_trtexec, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_TRTEXEC_MODE", "hang")
    monkeypatch.setattr(trtexec, "WAIT_S", 0.05)
    deadline = datetime.now(timezone.utc) + timedelta(seconds=2)
    error = _run_hanging_tool(fake_trtexec, tmp_path, Pace(every_s=60, poll_s=0, deadline=deadline))
    assert error.code == "deadline_passed"
    if fake_trtexec.pid.is_file():   # the tool had started: it is gone once run returns
        assert not _alive(int(fake_trtexec.pid.read_text()))
