"""Performance statistics with explicit successful/failed request accounting."""
from __future__ import annotations

import math


def percentile(values, quantile):
    """Linear interpolation, equivalent to NumPy's default percentile method."""
    if not 0 <= quantile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(float(x) for x in values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * quantile / 100
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def distribution(values):
    values = list(values)
    return {"count": len(values), "mean": sum(values) / len(values) if values else None,
            "p50": percentile(values, 50), "p95": percentile(values, 95),
            "p99": percentile(values, 99)}


def summarize_requests(rows, elapsed_seconds):
    if elapsed_seconds <= 0:
        raise ValueError("elapsed_seconds must be positive")
    successful = [row for row in rows if row["success"]]
    count, ok = len(rows), len(successful)
    timing_keys = ("decode_ms", "gpu_lock_wait_ms", "predict_call_ms", "local_pipeline_ms",
                   "model_preprocess_ms", "model_inference_ms", "model_postprocess_ms")
    return {
        "requests": count, "successful": ok, "failed": count - ok,
        "success_rate": ok / count if count else None,
        "error_rate": (count - ok) / count if count else None,
        "elapsed_seconds": elapsed_seconds, "successful_rps": ok / elapsed_seconds,
        "successful_http_latency_ms": distribution(row["latency_ms"] for row in successful),
        "all_attempt_http_latency_ms": distribution(row["latency_ms"] for row in rows),
        "server_timings_ms": {key: distribution(row[key] for row in successful if row.get(key) is not None)
                              for key in timing_keys},
    }
