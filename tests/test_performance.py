import pytest
from detection_eval.performance import distribution, percentile, summarize_requests


def test_percentile_linear_interpolation():
    assert percentile([40, 10, 30, 20], 50) == 25
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)
    assert percentile([10, 20, 30, 40], 99) == pytest.approx(39.7)
    assert percentile([8], 99) == 8
    assert percentile([], 99) is None


@pytest.mark.parametrize("q", [-1, 101])
def test_invalid_percentile(q):
    with pytest.raises(ValueError):
        percentile([1], q)


def test_failure_count_throughput_and_latency_population():
    rows = [{"success": True, "latency_ms": 10, "model_inference_ms": 3},
            {"success": False, "latency_ms": 1000},
            {"success": True, "latency_ms": 30, "model_inference_ms": 5}]
    result = summarize_requests(rows, 2)
    assert result["requests"] == 3
    assert result["successful"] == 2
    assert result["failed"] == 1
    assert result["success_rate"] == pytest.approx(2 / 3)
    assert result["error_rate"] == pytest.approx(1 / 3)
    assert result["successful_rps"] == 1
    assert result["successful_http_latency_ms"]["p50"] == 20
    assert result["all_attempt_http_latency_ms"]["p50"] == 30
    assert result["server_timings_ms"]["model_inference_ms"]["p50"] == 4


def test_all_failed_has_no_success_latency_or_stage_statistics():
    result = summarize_requests([{"success": False, "latency_ms": 50}], 1)
    assert result["successful_rps"] == 0
    assert result["error_rate"] == 1
    assert result["successful_http_latency_ms"]["p99"] is None
    assert result["server_timings_ms"]["decode_ms"]["count"] == 0


def test_empty_population_is_explicit():
    result = summarize_requests([], 1)
    assert result["success_rate"] is None
    assert distribution([])["mean"] is None


@pytest.mark.parametrize("duration", [0, -1])
def test_bad_duration(duration):
    with pytest.raises(ValueError):
        summarize_requests([], duration)
