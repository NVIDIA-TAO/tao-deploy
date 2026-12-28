# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``trt.plugins``: the plugin library set of a build, checked before anything is loaded.

Without a GPU, against a stand-in TensorRT registry (a library's probe and load are stubbed): a library given twice,
one that cannot be loaded, registers no plugin, or registers a plugin TensorRT's own library, an earlier library of the
set or a library loaded earlier in the process already registers, is refused typed and nothing is loaded; a library
loaded once is reused without a probe; one that does not register in the process what it registered alone fails the
op. The probe's command line. The real libraries are loaded on the GPU (``test_compile_tensorrt``).
"""
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from khai.core.errors import KhaiError
from khai_deploy.ops.trt import plugin_probe, plugins

BUILT_IN = ("ROIAlign_TRT", "2", "")
SCALE = ("KhaiScale", "1", "")
SHIFT = ("KhaiShift", "1", "")
OTHER_NAMESPACE = ("KhaiScale", "1", "ffs")


class Registry:
    """TensorRT's plugin registry, as ``plugin_probe.registered`` reads it; ``loads`` maps a path to what it adds."""

    def __init__(self, loads):
        self.creators, self.loads, self.loaded, self.probed = [], loads, [], []

    def add(self, plugins_):
        self.creators += [SimpleNamespace(name=name, plugin_version=version, plugin_namespace=namespace)
                          for name, version, namespace in plugins_]

    @property
    def plugin_creator_list(self):
        return list(self.creators)


@pytest.fixture
def registry(monkeypatch):
    """A stand-in TensorRT (its plugin library registers ``BUILT_IN``); ``fresh process`` probes and in-process
    loads of a library path register ``registry.loads[path]``.
    """
    state = Registry({})
    trt = SimpleNamespace(get_plugin_registry=lambda: state,
                          init_libnvinfer_plugins=lambda logger, namespace: state.creators or state.add([BUILT_IN]))

    def probe(library):
        state.probed.append(library.path.name)
        result = state.loads[library.path.name]
        if isinstance(result, Exception):
            raise result
        return tuple(result)

    def cdll(path, mode):
        state.loaded.append(Path(path).name)
        state.add(state.loads.get(f"{Path(path).name} in process", state.loads[Path(path).name]))
        return object()

    monkeypatch.setattr(plugins.runtime, "tensorrt", lambda: trt)
    monkeypatch.setattr(plugins.runtime, "logger", lambda: None)
    monkeypatch.setattr(plugins, "_LOADED", {})
    monkeypatch.setattr(plugins, "_probe", probe)
    monkeypatch.setattr(plugins.ctypes, "CDLL", cdll)
    return state


def _library(name):
    return plugins.PluginLibrary(sha256=hashlib.sha256(name.encode()).hexdigest(), path=Path("/job/inputs") / name)


def _record(name, *registered):
    return {"sha256": _library(name).sha256,
            "plugins": [{"name": n, "version": v, "namespace": ns} for n, v, ns in registered]}


def test_libraries_load_in_order_and_record_what_they_register(registry):
    registry.loads.update({"scale.so": [SCALE, OTHER_NAMESPACE], "shift.so": [SHIFT]})
    records = plugins.load_plugin_libraries([_library("scale.so"), _library("shift.so")])
    assert records == [_record("scale.so", SCALE, OTHER_NAMESPACE), _record("shift.so", SHIFT)]
    assert registry.loaded == ["scale.so", "shift.so"]
    again = plugins.load_plugin_libraries([_library("scale.so")])  # a later build of this process
    assert again == [_record("scale.so", SCALE, OTHER_NAMESPACE)]
    assert registry.probed == ["scale.so", "shift.so"] and registry.loaded == ["scale.so", "shift.so"]
    assert plugins.load_plugin_libraries([]) == []


@pytest.mark.parametrize("loads, names, message", [
    ({"scale.so": [SCALE]}, ["scale.so", "scale.so"], "a plugin library is given once"),
    ({"empty.so": []}, ["empty.so"], "registers no TensorRT plugin"),
    ({"roi.so": [SHIFT, BUILT_IN]}, ["roi.so"],
     r"registers a plugin another library has: ROIAlign_TRT v2 \(already registered by TensorRT's plugin library\)"),
    ({"scale.so": [SCALE], "copy.so": [SHIFT, SCALE]}, ["scale.so", "copy.so"],
     r"KhaiScale v1 \(already registered by plugin library [0-9a-f]{12}\); TensorRT would keep the first"),
    ({"broken.so": KhaiError("invalid_arguments", "plugin library x cannot be loaded: libnvinfer.so.11")},
     ["broken.so"], "libnvinfer.so.11"),
])
def test_a_library_set_tensorrt_would_not_load_as_given_is_refused_before_any_load(registry, loads, names, message):
    registry.loads.update(loads)
    with pytest.raises(KhaiError, match=message) as raised:
        plugins.load_plugin_libraries([_library(name) for name in names])
    assert raised.value.code == "invalid_arguments"
    assert registry.loaded == []


def test_a_library_checked_alone_is_not_loaded_and_may_repeat_one_loaded_earlier(registry):
    registry.loads.update({"scale.so": [SCALE], "new.so": [SCALE, SHIFT], "roi.so": [BUILT_IN]})
    plugins.load_plugin_libraries([_library("scale.so")])
    assert plugins.check_plugin_library(_library("new.so")) == _record("new.so", SCALE, SHIFT)
    with pytest.raises(KhaiError, match="already registered by TensorRT's plugin library"):
        plugins.check_plugin_library(_library("roi.so"))
    assert registry.loaded == ["scale.so"]


def test_a_plugin_of_a_library_loaded_by_an_earlier_build_is_not_registered_again(registry):
    registry.loads.update({"scale.so": [SCALE], "copy.so": [SCALE]})
    plugins.load_plugin_libraries([_library("scale.so")])
    with pytest.raises(KhaiError, match=r"already registered by plugin library [0-9a-f]{12}, loaded earlier") as raised:
        plugins.load_plugin_libraries([_library("copy.so")])
    assert raised.value.code == "invalid_arguments" and registry.loaded == ["scale.so"]


def test_a_library_that_registers_otherwise_in_this_process_fails_the_op(registry):
    registry.loads.update({"scale.so": [SCALE], "scale.so in process": []})
    with pytest.raises(KhaiError, match="did not register KhaiScale v1 in this process") as raised:
        plugins.load_plugin_libraries([_library("scale.so")])
    assert raised.value.code == "op_failed" and plugins._LOADED == {}


def test_the_probe_runs_one_library_in_a_fresh_process_and_reports_why_it_cannot_load(monkeypatch):
    calls = []

    def run(command, **options):
        calls.append((command, options))
        if command[-1].endswith("broken.so"):
            return subprocess.CompletedProcess(command, 1, "", "loading...\nlibnvinfer.so.11: cannot open\n")
        if command[-1].endswith("slow.so"):
            raise subprocess.TimeoutExpired(command, options["timeout"])
        return subprocess.CompletedProcess(command, 0, json.dumps([list(SCALE)]), "")

    monkeypatch.setattr(plugins.subprocess, "run", run)
    assert plugins._probe(_library("scale.so")) == (SCALE,)
    command, options = calls[0]
    assert command[1:] == ["-m", "khai_deploy.ops.trt.plugin_probe", "/job/inputs/scale.so"]
    assert options["timeout"] == plugins.PROBE_SECONDS
    for name, message in (("broken.so", "cannot be loaded: libnvinfer.so.11: cannot open"),
                          ("slow.so", "did not load within")):
        with pytest.raises(KhaiError, match=message) as raised:
            plugins._probe(_library(name))
        assert raised.value.code == "invalid_arguments"


def test_the_probe_takes_one_library(capsys):
    assert plugin_probe.main([]) == 2
    assert "usage" in capsys.readouterr().err
