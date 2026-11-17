# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU timing with CUDA events: the device time of work enqueued on one stream, without the host's launch
overhead between runs. Use inside a CUDA context (``ops.cuda.context``).
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Timing:
    """Timed runs in milliseconds: the median, the 95th percentile and the mean."""

    runs: int
    median_ms: float
    p95_ms: float
    mean_ms: float


def time_runs(cuda: ModuleType, stream: Any, enqueue: Callable[[Any], None], warmup: int, timed: int) -> list[float]:
    """Milliseconds per run of ``enqueue(stream)``: ``warmup`` untimed runs, then ``timed`` runs each between two
    events on ``stream`` (waiting for each run before the next, so runs do not overlap).
    """
    for _ in range(warmup):
        enqueue(stream)
    stream.synchronize()
    start, end, times = cuda.Event(), cuda.Event(), []
    for _ in range(timed):
        start.record(stream)
        enqueue(stream)
        end.record(stream)
        end.synchronize()
        times.append(end.time_since(start))
    return times


def summarize(times_ms: Sequence[float]) -> Timing:
    """The median, 95th percentile and mean of ``times_ms`` (at least one run)."""
    if not times_ms:
        raise ValueError("no timed run")
    values = np.asarray(times_ms, dtype=np.float64)
    return Timing(len(values), float(np.percentile(values, 50)), float(np.percentile(values, 95)),
                  float(values.mean()))
