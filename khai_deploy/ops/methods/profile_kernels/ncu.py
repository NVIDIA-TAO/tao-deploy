# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What limits the kernels of chosen layers of a TensorRT engine (``KernelProfileRequest`` -> ``KernelProfile``).

Nsight Compute measures kernels by name, and layers share names: TensorRT uses one implementation for many
convolutions. So the engine runs twice, each time in a process of its own (``ops.profiled_engine``). A trace
(``ops.nsys``) says which launch, of all those of its name in a run, is each layer's; then ``ops.ncu`` measures every
launch of those names in one run, and the layers' are picked by that number. An engine launches its kernels in the same
order in every run; that the two runs agree is checked, by the number of launches and each one's grid and block size.

``bound`` judges a kernel by its compute and memory throughput as a part of the GPU's peak, from ncu's section
``SpeedOfLight``: what is at or above ``params.busy_percent`` binds it (``both`` when both are); with neither above
``params.idle_percent`` it is latency (it waits for memory or runs too few threads); else it is unclear.
"""
import difflib
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from khai.core.cv.schema.components import KernelProfile, KernelProfileRequest
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Method
from khai.core.errors import KhaiError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.registry import register
from khai_deploy.ops import ncu, nsys
from khai_deploy.ops.methods.profile_kernels.base import ProfileKernelsMethod
from khai_deploy.ops.profiled_engine import profiled_engine
from khai_deploy.ops.trt import runtime

LOG = logging.getLogger(__name__)
COMPUTE, MEMORY = "Compute (SM) Throughput [%]", "Memory Throughput [%]"
WARMUP_RUNS = 1  # of the trace: what a first run launches besides its layers' kernels is not in the profiled one


@register(Method.NCU)
class Ncu(ProfileKernelsMethod):
    """Measure the kernels of chosen layers of a TensorRT engine with Nsight Compute."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``KernelProfile``: each layer's kernels with their counters, ncu's report and the GPU.

        ``invalid_arguments`` outside a Job, for an invalid request, a layer the engine does not have, layers that
        launch no kernel at all, or an engine, plugin library or batch as ``profile_engine.nsys`` says;
        ``checksum_mismatch`` for a staged file whose digest differs; ``not_available`` without ncu, nsys, a GPU, pycuda
        or TensorRT, or when this account may not read the counters; ``op_failed`` when TensorRT cannot run the engine,
        a profiler fails or does not finish within ``params.timeout_s``, or the two runs do not agree.
        """
        if context is None:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  "profile_kernels.ncu runs inside a Job: it reads the engine there")
        try:
            parsed = KernelProfileRequest.parse(request, "kernel profile request")
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        nsys.nsys(), ncu.ncu()
        ready = profiled_engine(parsed.compiled, parsed.graph, context.artifacts)
        batch, timeout_s = self.params["batch"], self.params["timeout_s"]
        report, answer = ready.run(lambda command, folder: nsys.trace(command, folder, timeout_s),
                                   context.workspace / "trace", batch, WARMUP_RUNS, 1)
        names = [layer["Name"] for layer in answer["layers"]]
        _known(parsed.layers, names)
        wanted = numbered(nsys.read_kernels(nsys.database(report, timeout_s), names, WARMUP_RUNS + 1))
        kernels = {launch.name for launch, _ in wanted if launch.layer in parsed.layers}
        if not kernels:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"{', '.join(parsed.layers)}: launch no kernel, so there is nothing to measure")
        report, answer = ready.run(
            lambda command, folder: ncu.profile(command, folder, kernels, self.params["sections"], timeout_s),
            context.workspace / "counters", batch, 0, 1)
        measured = matched(wanted, ncu.read(report, timeout_s), kernels)
        layers = [{"layer": layer, "kernels": [
            {"name": launch.name, "launch": number, "counters": counters.sections, "bound": self._bound(counters)}
            for launch, number, counters in measured if launch.layer == layer]} for layer in parsed.layers]
        for layer in layers:
            for kernel in layer["kernels"]:
                LOG.info("layer %s: %s: bound by %s", layer["layer"], kernel["name"], kernel["bound"])
        result = {
            "schema_version": SCHEMA_VERSION,
            "graph": ready.engine.graph,
            "batch": batch,
            "layers": layers,
            "trace": context.artifacts.put_file(report, ArtifactSchema.PROFILER_TRACE),
            "checkpoint": parsed.compiled.checkpoint.to_json(),
            "hardware": ready.hardware,
            "gpu_state": answer["gpu_state"],
            "provenance": {"method": f"profile_kernels.{self.name}", "tensorrt": runtime.version(),
                           "nsys": nsys.version(), "ncu": ncu.version(),
                           "engine": ready.engine.metadata.engine.sha256,
                           "plugins": [library.sha256 for library in ready.libraries], "params": dict(self.params)},
        }
        return dict(KernelProfile.check(result, "kernel profile result"))

    def _bound(self, counters: ncu.Counters) -> Optional[str]:
        """What limits the kernel; None when its throughputs were not measured."""
        metrics = {name: value for section in counters.sections.values() for name, value in section.items()}
        compute, memory = metrics.get(COMPUTE), metrics.get(MEMORY)
        if not isinstance(compute, float) or not isinstance(memory, float):
            return None
        busy = [name for name, value in (("compute", compute), ("memory", memory))
                if value >= self.params["busy_percent"]]
        if busy:
            return "both" if len(busy) == 2 else busy[0]
        return "latency" if max(compute, memory) <= self.params["idle_percent"] else "unclear"


def _known(layers: Sequence[str], names: Sequence[str]) -> None:
    """``invalid_arguments`` for a layer the engine does not have, with the names most like it."""
    for layer in layers:
        if layer not in names:
            near = difflib.get_close_matches(layer, names, cutoff=0.5) or \
                [name for name in names if layer in name][:3]
            hint = f"; it has {', '.join(near)}" if near else ""
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"the engine has no layer {layer} (profile_engine lists its layers){hint}")


def numbered(launches: Sequence[nsys.Launch]) -> list[tuple[nsys.Launch, int]]:
    """Each launch of a run with its number among those of its kernel name, from 0."""
    seen: dict[str, int] = defaultdict(int)
    result = []
    for launch in launches:
        result.append((launch, seen[launch.name]))
        seen[launch.name] += 1
    return result


def matched(traced: Sequence[tuple[nsys.Launch, int]], measured: Sequence[ncu.Counters],
            kernels: set[str]) -> list[tuple[nsys.Launch, int, ncu.Counters]]:
    """The traced launches of ``kernels`` with ncu's counters of the same launch; ``op_failed`` when ncu's run did not
    launch the same ones.
    """
    by_name: dict[str, list[ncu.Counters]] = defaultdict(list)
    for counters in measured:
        by_name[counters.name].append(counters)
    pairs = [(launch, number) for launch, number in traced if launch.name in kernels]
    same = len(pairs) == len(measured) and all(
        number < len(by_name[launch.name])
        and (by_name[launch.name][number].grid, by_name[launch.name][number].block) == (launch.grid, launch.block)
        for launch, number in pairs)
    if not same:
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"ncu measured other launches ({len(measured)}) than the trace has ({len(pairs)}): whose "
                        "counters they are is not known")
    return [(launch, number, by_name[launch.name][number]) for launch, number in pairs]
