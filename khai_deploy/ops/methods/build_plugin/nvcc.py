# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a TensorRT plugin library from CUDA C++ source files (``PluginBuildRequest`` -> ``PluginBuild``).

The sources are written into the Job's workspace under their paths and every ``.cu``, ``.cpp``, ``.cc`` and ``.cxx`` of
them is compiled with nvcc (``ops.cuda.nvcc``) for the compute capability of the Job's GPU, against the TensorRT headers
and library of this container: the TensorRT that ``compile`` and ``run_engine`` use. The library must then load in a
fresh process and register at least one plugin that TensorRT's own library does not have (``ops.trt.plugins``, the check
``compile`` makes); whether a plugin computes the right numbers is for an engine that uses it to show.

The sources may be an agent's: nothing of them is run before that check, which loads the library, so the container is
what bounds what they can do.
"""
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

from khai.core.cv.schema.components import COMPILED_SUFFIXES, PluginBuild, PluginBuildRequest, PluginSource
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Method
from khai.core.errors import CapabilityError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.registry import register
from khai_deploy.ops.cuda import nvcc
from khai_deploy.ops.cuda.context import cuda_context
from khai_deploy.ops.hardware import hardware_profile
from khai_deploy.ops.methods.build_plugin.base import BuildPluginMethod
from khai_deploy.ops.trt import runtime
from khai_deploy.ops.trt.plugins import PluginLibrary, check_plugin_library

DEVICE = 0  # the Job's GPU: the first the container sees
LIBRARY_FILE = "libplugins.so"
TENSORRT_LIBRARY = "nvinfer"
HEADER = "NvInfer.h"
HEADER_ROOTS = ("/usr/include", "/usr/local/include", "/usr/local/cuda/include")


@register(Method.NVCC)
class Nvcc(BuildPluginMethod):
    """Build a TensorRT plugin library with nvcc for the Job's GPU and check that TensorRT can load it."""

    def run(self, request: Any, context: Any) -> dict[str, Any]:
        """The ``PluginBuild``: the library, the plugins it registers, the compiler's log and the GPU.

        ``invalid_arguments`` outside a Job, for an invalid request, a source not staged, sources that do not build
        (with the compiler's errors), or a library that cannot be loaded, registers no plugin or registers one
        TensorRT already has; ``checksum_mismatch`` for a staged source whose digest differs; ``not_available``
        without a GPU, pycuda, TensorRT, its headers or nvcc; ``op_failed`` when nvcc does not finish in time.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "build_plugin.nvcc runs inside a Job: it reads the sources there")
        try:
            parsed = PluginBuildRequest.parse(request, "plugin build request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        tree, library = context.workspace / "sources", context.workspace / LIBRARY_FILE
        write_sources(parsed.sources, tree, context.artifacts)
        headers = tensorrt_headers()
        with cuda_context(DEVICE) as device:
            here = hardware_profile(device)
        log = nvcc.shared_library(
            [source.path for source in parsed.sources if source.path.endswith(COMPILED_SUFFIXES)], library, folder=tree,
            include=[headers], libraries=[TENSORRT_LIBRARY], compute_capability=here["compute_capability"],
            params=self.params, defines=parsed.defines)
        plugins = check_plugin_library(PluginLibrary(file_sha256(library), library))["plugins"]
        result = {
            "schema_version": SCHEMA_VERSION,
            "library": context.artifacts.put_file(library, ArtifactSchema.TRT_PLUGIN_LIBRARY),
            "plugins": plugins,
            "log": context.artifacts.put_stream(BytesIO(log.encode()), ArtifactSchema.OPERATION_LOG),
            "hardware": here,
            "provenance": {"method": f"build_plugin.{self.name}", "tensorrt": runtime.version(), "nvcc": nvcc.version(),
                           "sources": {source.path: source.file.sha256 for source in parsed.sources},
                           "defines": dict(parsed.defines), "params": dict(self.params)},
        }
        return dict(PluginBuild.check(result, "plugin build result"))


def write_sources(sources: Sequence[PluginSource], tree: Path, artifacts: Any) -> None:
    """Write every source file under its path in ``tree``."""
    for source in sources:
        try:
            content = artifacts.path(source.file.to_json()).read_bytes()
        except FileNotFoundError:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"source {source.path} is not staged for this Job") from None
        except ValueError as error:
            raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"source {source.path}: {error}") from None
        path = tree / source.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def tensorrt_headers() -> Path:
    """The folder of TensorRT's headers; ``not_available`` when they are not installed."""
    found = next((path.parent for root in HEADER_ROOTS for path in sorted(Path(root).rglob(HEADER))), None)
    if found is None:
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              f"TensorRT's headers ({HEADER}) are not installed here: the deploy image's base has them")
    return found
