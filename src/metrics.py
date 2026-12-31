"""Timing summaries used by the benchmark."""
from __future__ import annotations

import math
import statistics


def percentile(samples: list[float], q: float) -> float:
    """Nearest-rank percentile, q in (0, 100]."""
    if not samples:
        raise ValueError("no samples")
    ordered = sorted(samples)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(samples_ms: list[float]) -> dict[str, float]:
    return {
        "runs": len(samples_ms),
        "mean": statistics.fmean(samples_ms),
        "median": statistics.median(samples_ms),
        "p95": percentile(samples_ms, 95),
    }
