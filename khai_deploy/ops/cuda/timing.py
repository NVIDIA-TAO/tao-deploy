# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-event timing on one stream, adapted from the upstream deploy implementation."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Timing:
    """Device timings in milliseconds: the median, p95 and mean."""

    runs: int
    median_ms: float
    p95_ms: float
    mean_ms: float


def time_runs(cuda: ModuleType, stream: Any, enqueue: Callable[[Any], None],
              warmup: int, timed: int) -> list[float]:
    """Warm up, then time independent runs with events on ``stream``."""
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
    """Summarize at least one finite, nonnegative device timing."""
    if not times_ms:
        raise ValueError("no timed run")
    values = np.asarray(times_ms, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("timings must be finite and nonnegative")
    return Timing(len(values), float(np.percentile(values, 50)), float(np.percentile(values, 95)),
                  float(values.mean()))
