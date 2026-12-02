# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUDA context of a deploy op: the primary context is pushed for the block and popped however the
block ends; a missing pycuda, driver or device is ``not_available``. A fake driver stands in for pycuda;
the ``gpu`` tests use the real one (in the deploy image)."""
from types import SimpleNamespace

import pytest
from khai.core.cv.loading import optional_module
from khai.core.errors import CapabilityError
from khai_deploy.ops.cuda import context as cuda_context_module
from khai_deploy.ops.cuda.context import cuda_context


class _Error(Exception):
    pass


class _FakeDriver:
    """The slice of ``pycuda.driver`` the context uses; ``calls`` records the order of events."""

    Error = _Error

    def __init__(self, devices=1, init_fails=False, synchronize_fails=False):
        self.calls, self.devices = [], devices
        self.init_fails, self.synchronize_fails = init_fails, synchronize_fails
        driver = self

        class Device:
            def __init__(self, ordinal):
                self.ordinal = ordinal

            @staticmethod
            def count():
                return driver.devices

            def retain_primary_context(self):
                return SimpleNamespace(push=lambda: driver.calls.append("push"),
                                       pop=lambda: driver.calls.append("pop"))

            def name(self):
                return "Fake GPU"

            def compute_capability(self):
                return (8, 0)

        class Context:
            @staticmethod
            def synchronize():
                driver.calls.append("synchronize")
                if driver.synchronize_fails:
                    raise _Error("sticky error")

        self.Device, self.Context = Device, Context

    def init(self):
        if self.init_fails:
            raise _Error("no driver")

    def mem_get_info(self):
        return 3 << 20, 8 << 20


@pytest.fixture
def fake(monkeypatch):
    def install(**kwargs):
        driver = _FakeDriver(**kwargs)
        monkeypatch.setattr(cuda_context_module, "driver", lambda: driver)
        return driver
    return install


def test_the_block_runs_in_the_pushed_primary_context_and_pops_it(fake):
    driver = fake()
    with cuda_context(0) as context:
        driver.calls.append("work")
        assert (context.name, context.compute_capability, context.memory_mb()) == ("Fake GPU", "8.0", (3.0, 8.0))
    assert driver.calls == ["push", "work", "synchronize", "pop"]


def test_the_context_is_popped_when_the_block_fails(fake):
    driver = fake()
    with pytest.raises(RuntimeError, match="engine failed"), cuda_context(0):
        raise RuntimeError("engine failed")
    assert driver.calls == ["push", "synchronize", "pop"]


def test_the_context_is_popped_when_the_final_synchronize_fails(fake):
    driver = fake(synchronize_fails=True)
    with cuda_context(0):
        pass
    assert driver.calls == ["push", "synchronize", "pop"]


@pytest.mark.parametrize("kwargs, device, message", [
    ({"init_fails": True}, 0, "cannot start"),
    ({"devices": 1}, 1, "not visible"),
    ({"devices": 0}, 0, "not visible"),
])
def test_no_driver_or_device_is_not_available(fake, kwargs, device, message):
    driver = fake(**kwargs)
    with pytest.raises(CapabilityError, match=message) as raised, cuda_context(device):
        pass
    assert raised.value.code == "not_available"
    assert "push" not in driver.calls


def test_a_missing_pycuda_is_not_available(monkeypatch):
    monkeypatch.setattr(cuda_context_module, "optional_module", lambda name: None)
    with pytest.raises(CapabilityError, match=r"install khai-deploy\[ops,cuda\]") as raised:
        cuda_context_module.driver()
    assert raised.value.code == "not_available"


def _has_gpu():
    try:
        cuda = optional_module("pycuda.driver")
    except ImportError:
        return False
    if cuda is None:
        return False
    try:
        cuda.init()
        return cuda.Device.count() > 0
    except cuda.Error:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _has_gpu(), reason="needs pycuda and a CUDA device")
def test_real_pycuda_shares_the_primary_context_and_leaves_none_current():
    cuda = optional_module("pycuda.driver")
    with cuda_context(0) as context:
        assert cuda.Context.get_current() is not None
        free, total = context.memory_mb()
        assert 0 < free <= total
        buffer = cuda.mem_alloc(1 << 20)
        assert context.memory_mb()[0] <= free
        buffer.free()
    assert cuda.Context.get_current() is None
