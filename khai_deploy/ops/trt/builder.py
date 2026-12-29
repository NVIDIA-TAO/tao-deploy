# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a TensorRT engine from one ONNX graph, strongly typed or in FP16 (``BuildMode``).

Strongly typed, the graph's types (its Q/DQ nodes, its float16 weights) decide every layer's precision. In FP16, as
``trtexec --fp16``, TensorRT runs each layer in FP16 or FP32, whichever is faster, and in INT8 or FP8 where the graph
has Q/DQ nodes; the graph's float types only say where it starts from. That also leaves TensorRT more ways to lay the
tensors out, which is often but not always faster: on a Thor, Fast-FoundationStereo's FP16 graph gains 14 % with its two
plugins and loses 1 % without. TensorRT 11 only builds strongly typed (``builds_fp16``).

The graph is parsed from its file, so external data beside it is read in place. A dynamic batch axis (the first axis
of an input, ``-1`` in the network) gets one optimization profile from the batch range; any other dynamic axis is
refused. The build records detailed layer information (for ``trt.inspect``), limits the auxiliary streams when asked,
uses the given timing cache when it matches this GPU and TensorRT (else a fresh one) and returns the cache after the
build. Plugin nodes need their libraries loaded first (``trt.plugins``). Run inside a CUDA context
(``ops.cuda.context``).
"""
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from khai.core.cv.loading import optional_module
from khai.core.cv.schema.deploy import BuildMode, HardwareCompatibility
from khai.core.cv.vocab import ErrorCode, Precision
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai_deploy.ops.trt import runtime

LOG = logging.getLogger(__name__)
MIB = 1 << 20


@dataclass(frozen=True)
class BuildOptions:
    """How to build: the builder workspace, the optimization level, the hardware compatibility, the batch range
    (``min``, ``opt``, ``max``) of a dynamic batch axis, an earlier timing cache to reuse (None: start empty),
    whether to return the cache after the build and the auxiliary streams the engine may use (0: every layer on the
    main stream; None: TensorRT decides), who decides the layers' precision (``mode``) and, in FP16, the precision of
    the graph's Q/DQ nodes (``quantized``: INT8 or FP8; None: it has none).
    """

    workspace_mb: int
    optimization_level: int
    hardware_compatibility: str
    batch: Sequence[int]
    timing_cache: Optional[bytes] = None
    keep_timing_cache: bool = True
    max_aux_streams: Optional[int] = None
    mode: BuildMode = BuildMode.STRONGLY_TYPED
    quantized: Optional[Precision] = None


@dataclass(frozen=True)
class BuiltEngine:
    """A built engine: its serialized bytes, the build's seconds, the timing cache after the build (None when not
    kept) and whether the given cache was reused.
    """

    serialized: bytes
    seconds: float
    timing_cache: Optional[bytes]
    cache_reused: bool


def builds_fp16() -> bool:
    """Whether the installed TensorRT can build in FP16 (``BuildMode.FP16``): not from version 11 on. True without a
    TensorRT: the build itself says that it is missing.
    """
    try:
        trt = optional_module("tensorrt")
    except ImportError:
        return True
    return trt is None or hasattr(trt.BuilderFlag, "FP16")


def build_engine(onnx: Path, options: BuildOptions) -> BuiltEngine:
    """Build an engine from the ONNX graph at ``onnx``.

    ``invalid_arguments`` when TensorRT cannot parse the graph or it has a dynamic axis other than the first;
    ``not_available`` for a hardware compatibility or a build mode this TensorRT does not offer; ``op_failed`` (with
    TensorRT's recent errors) when the build fails.
    """
    trt, logger = runtime.tensorrt(), runtime.logger()
    logger.clear()
    typed = options.mode == BuildMode.STRONGLY_TYPED
    if not typed and not builds_fp16():
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              f"TensorRT {runtime.version()} only builds strongly typed engines")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if typed else 0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        errors = "; ".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"TensorRT cannot parse {onnx.name}: {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, options.workspace_mb * MIB)
    config.builder_optimization_level = options.optimization_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if not typed:
        config.set_flag(trt.BuilderFlag.FP16)
        if options.quantized is not None:
            config.set_flag(getattr(trt.BuilderFlag, Precision(options.quantized).name))
    if options.max_aux_streams is not None:
        config.max_aux_streams = options.max_aux_streams
    _hardware_compatibility(trt, config, options.hardware_compatibility)
    profile = _batch_profile(builder, network, options.batch, onnx.name)
    if profile is not None:
        config.add_optimization_profile(profile)
    reused = _timing_cache(config, options.timing_cache)
    started = time.monotonic()
    serialized = builder.build_serialized_network(network, config)
    seconds = time.monotonic() - started
    if serialized is None:
        errors = "; ".join(logger.errors()) or "no error was reported"
        raise KhaiError(ErrorCode.OP_FAILED.value, f"TensorRT could not build an engine from {onnx.name}: {errors}")
    cache = bytes(memoryview(config.get_timing_cache().serialize())) if options.keep_timing_cache else None
    LOG.info("built %s in %.1f s (%.1f MiB)", onnx.name, seconds, serialized.nbytes / MIB)
    return BuiltEngine(bytes(memoryview(serialized)), seconds, cache, reused)


def _batch_profile(builder: Any, network: Any, batch: Sequence[int], graph: str) -> Any:
    """One optimization profile setting every input's batch axis to the batch range; None for a graph without a
    dynamic axis. ``invalid_arguments`` for a dynamic axis other than the first.
    """
    profile, dynamic = builder.create_optimization_profile(), False
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        shape = list(tensor.shape)
        if -1 in shape[1:]:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"{graph}: input {tensor.name} {shape} has a dynamic axis other than the batch (the first)",
            )
        if shape and shape[0] == -1:
            dynamic = True
            profile.set_shape(tensor.name, *[(size, *shape[1:]) for size in batch])
    return profile if dynamic else None


def _hardware_compatibility(trt: Any, config: Any, level: str) -> None:
    """Build for other GPU architectures too when ``level`` asks; ``not_available`` where TensorRT cannot."""
    if level == HardwareCompatibility.NONE.value:
        return
    if not hasattr(config, "hardware_compatibility_level"):
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value, f"This TensorRT cannot build hardware compatible engines ({level})")
    config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS


def _timing_cache(config: Any, earlier: Optional[bytes]) -> bool:
    """Use ``earlier`` as the build's timing cache when it matches this GPU and TensorRT, else an empty one;
    whether ``earlier`` was used.
    """
    if earlier:
        logger = runtime.logger()
        known = len(logger.errors())
        try:
            cache = config.create_timing_cache(earlier)
            # An unreadable cache is logged as an error and yields an empty one, which TensorRT still accepts.
            if config.set_timing_cache(cache, ignore_mismatch=False) and len(logger.errors()) == known:
                return True
        except (RuntimeError, TypeError) as error:
            LOG.warning("the given timing cache cannot be read: %s", error)
        LOG.warning("the given timing cache cannot be read or does not match this GPU and TensorRT; building with an "
                    "empty one")
    config.set_timing_cache(config.create_timing_cache(b""), ignore_mismatch=False)
    return False
