# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT plugin libraries for a build or a load: each ``.so`` (by digest) is checked, then loaded into this process
the way ``trtexec --staticPlugins`` loads it (``dlopen`` with global symbols, so the library's own registration puts
its plugin creators into TensorRT's registry).

The check, before anything is loaded: each library is probed alone in a fresh process (``ops.trt.plugin_probe``) for
the plugins it registers, ``(name, version, namespace)``; a library that cannot be loaded there or registers no plugin
is refused, and so is one that registers a plugin TensorRT's own plugin library or an earlier library of the set
already registers. That is the duplicate-name check: in one process TensorRT keeps the first registration of a name
and drops a later one silently, so a build would use the other library's plugin. TensorRT's own plugins are
registered first (``init_libnvinfer_plugins``), as the ONNX parser expects.

A library loaded once stays loaded for the life of the process: loading the same library (same digest) again reuses
it. What TensorRT registers before its plugin library (its built-in creators) is not checked against a library's
plugins.
"""
import ctypes
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, ValidationError
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.plugin_probe import registered

LOG = logging.getLogger(__name__)
PROBE_MODULE = "khai_deploy.ops.trt.plugin_probe"
PROBE_SECONDS = 120  # loading one library in a fresh process (TensorRT's import included)
TENSORRT = "TensorRT's plugin library"

Plugin = tuple[str, str, str]  # (name, version, namespace)


@dataclass(frozen=True)
class PluginLibrary:
    """A plugin library to load: its digest (``sha256`` of the ``.so``) and where the Job holds it."""

    sha256: str
    path: Path


_LOADED: dict[str, tuple[Any, tuple[Plugin, ...]]] = {}  # digest -> (the library's handle, the plugins it registered)


def load_plugin_libraries(libraries: Sequence[PluginLibrary]) -> list[dict[str, Any]]:
    """Check, then load ``libraries`` in order; each library's ``engine.json`` record (``PluginLibrary``): its digest
    and the plugins it registered, ``{name, version, namespace}``.

    ``invalid_arguments`` for a library given twice, one that cannot be loaded, registers no plugin, or registers a
    plugin TensorRT's plugin library or an earlier library already registers; ``op_failed`` when a library loaded in
    this process does not register what it registered alone.
    """
    digests = [library.sha256 for library in libraries]
    if len(digests) != len(set(digests)):
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, "a plugin library is given once")
    trt = runtime.tensorrt()
    owners = _tensorrts(trt)
    for digest, (_, plugins) in _LOADED.items():
        if digest not in digests:  # loaded by an earlier build of this process, not part of this set
            owners.update({plugin: f"plugin library {_short(digest)}, loaded earlier" for plugin in plugins})
    planned = _checked(libraries, owners)
    for library, plugins in planned:
        _load(trt, library, plugins)
    return [_record(library, plugins) for library, plugins in planned]


def check_plugin_library(library: PluginLibrary) -> dict[str, Any]:
    """Check ``library`` alone, as ``load_plugin_libraries`` does, without loading it into this process; its
    ``engine.json`` record. ``invalid_arguments`` when it cannot be loaded, registers no plugin, or registers a plugin
    TensorRT's plugin library already registers.
    """
    ((_, plugins),) = _checked([library], _tensorrts(runtime.tensorrt()))
    return _record(library, plugins)


def _tensorrts(trt: Any) -> dict[Plugin, str]:
    """The plugins TensorRT registers itself (its plugin library is registered first), each with its owner's name."""
    trt.init_libnvinfer_plugins(runtime.logger(), "")
    ours = {plugin for _, plugins in _LOADED.values() for plugin in plugins}
    return {plugin: TENSORRT for plugin in registered(trt) - ours}


def _checked(libraries: Sequence[PluginLibrary],
             owners: dict[Plugin, str]) -> list[tuple[PluginLibrary, tuple[Plugin, ...]]]:
    """Each library with the plugins it registers; ``invalid_arguments`` for one that registers none, or one that
    ``owners`` or an earlier library has (``owners`` gains every library's plugins).
    """
    planned = []
    for library in libraries:
        plugins = _LOADED[library.sha256][1] if library.sha256 in _LOADED else _probe(library)
        if not plugins:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"plugin library {_short(library.sha256)} registers no TensorRT plugin")
        taken = [(plugin, owners[plugin]) for plugin in plugins if plugin in owners]
        if taken:
            names = ", ".join(f"{_name(plugin)} (already registered by {owner})" for plugin, owner in taken)
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"plugin library {_short(library.sha256)} registers a plugin another library has: {names}; TensorRT "
                f"would keep the first and drop this one",
            )
        owners.update({plugin: f"plugin library {_short(library.sha256)}" for plugin in plugins})
        planned.append((library, plugins))
    return planned


def _record(library: PluginLibrary, plugins: tuple[Plugin, ...]) -> dict[str, Any]:
    """``library`` in ``engine.json``: its digest and the plugins it registers."""
    return {"sha256": library.sha256,
            "plugins": [{"name": name, "version": version, "namespace": namespace}
                        for name, version, namespace in plugins]}


def _probe(library: PluginLibrary) -> tuple[Plugin, ...]:
    """The plugins ``library`` registers alone (``ops.trt.plugin_probe`` in a fresh process); ``invalid_arguments``
    when it cannot be loaded there.
    """
    try:
        done = subprocess.run([sys.executable, "-m", PROBE_MODULE, str(library.path)], capture_output=True, text=True,
                              timeout=PROBE_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"plugin library {_short(library.sha256)} did not load within {PROBE_SECONDS} s"
                              ) from None
    if done.returncode != 0:
        reason = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"plugin library {_short(library.sha256)} cannot be loaded: {reason}")
    return tuple(tuple(plugin) for plugin in json.loads(done.stdout))


def _load(trt: Any, library: PluginLibrary, plugins: tuple[Plugin, ...]) -> None:
    """Load ``library`` into this process (once); ``op_failed`` unless its ``plugins`` are then registered."""
    if library.sha256 in _LOADED:
        return
    try:
        handle = ctypes.CDLL(str(library.path), mode=ctypes.RTLD_GLOBAL)
    except OSError as error:
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"plugin library {_short(library.sha256)} cannot be loaded: {error}") from None
    missing = set(plugins) - registered(trt)
    if missing:
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"plugin library {_short(library.sha256)} did not register "
                        f"{', '.join(_name(plugin) for plugin in sorted(missing))} in this process")
    _LOADED[library.sha256] = (handle, plugins)
    LOG.info("plugin library %s: %s", _short(library.sha256), ", ".join(_name(plugin) for plugin in plugins))


def _short(sha256: str) -> str:
    return sha256[:12]


def _name(plugin: Plugin) -> str:
    """``namespace::name`` version ``v``."""
    name, version, namespace = plugin
    return f"{namespace + '::' if namespace else ''}{name} v{version}"
