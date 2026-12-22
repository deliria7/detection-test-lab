from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from detection_eval.service import InferenceService, create_app


@pytest.fixture
def payload():
    ok, data = cv2.imencode(".png", np.zeros((48, 80, 3), dtype=np.uint8))
    assert ok
    return data.tobytes()


def fake_predictor(image):
    assert image.shape == (48, 80, 3)
    return {"detections": [{"class_id": 2, "name": "car", "score": 0.8, "xyxy": [10., 12., 70., 40.]}],
            "model_speed_ms": {"preprocess": 1., "inference": 2., "postprocess": 3.}}


def test_valid_image_preserves_original_coordinates_and_timings(payload):
    with TestClient(create_app(fake_predictor)) as client:
        assert client.get("/health").json() == {"ready": True, "gpu_concurrency": 1}
        response = client.post("/predict", content=payload, headers={"content-type": "image/png"})
    assert response.status_code == 200
    body = response.json()
    assert body["image"] == {"width": 80, "height": 48}
    assert body["coordinate_system"] == "original_image_pixels_xyxy"
    assert body["detections"][0] == {"class_id": 2, "name": "car", "score": 0.8, "xyxy": [10., 12., 70., 40.]}
    assert body["model_speed_ms"]["inference"] == 2.
    assert body["timing_ms"]["local_pipeline_excluding_queue"] >= 0


@pytest.mark.parametrize("content,content_type,status", [
    (b"", "image/png", 400),
    (b"this is text", "image/png", 422),
    (b"\x89PNG\r\n\x1a\ntruncated", "image/png", 422),
    (b"{\"image\":1}", "application/json", 415),
    (b"plain", "text/plain", 415),
])
def test_bad_payloads_do_not_call_model(content, content_type, status):
    def never(image):
        pytest.fail("Invalid input reached model")
    with TestClient(create_app(never)) as client:
        response = client.post("/predict", content=content, headers={"content-type": content_type})
    assert response.status_code == status


def test_unready_health_and_prediction(payload):
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", content=payload, headers={"content-type": "image/png"}).status_code == 503


def test_empty_detections_are_success(payload):
    with TestClient(create_app(lambda image: {"detections": []})) as client:
        response = client.post("/predict", content=payload, headers={"content-type": "application/octet-stream"})
    assert response.status_code == 200
    assert response.json()["detections"] == []


def test_payload_size_limit(payload):
    with TestClient(create_app(fake_predictor, max_body_bytes=10)) as client:
        assert client.post("/predict", content=payload, headers={"content-type": "image/png"}).status_code == 413


def test_predictor_failure_is_not_silently_empty_success(payload):
    def broken(image):
        raise RuntimeError("inference failed")
    with TestClient(create_app(broken), raise_server_exceptions=False) as client:
        response = client.post("/predict", content=payload, headers={"content-type": "image/png"})
    assert response.status_code == 500


def test_factory_loads_once_on_startup(payload):
    calls = []
    def factory():
        calls.append(1)
        return fake_predictor
    with TestClient(create_app(predictor_factory=factory)) as client:
        for _ in range(2):
            assert client.post("/predict", content=payload, headers={"content-type": "image/png"}).status_code == 200
    assert len(calls) == 1


def test_concurrent_calls_are_serialized_and_queue_is_measured(payload):
    counts = {"active": 0, "peak": 0, "calls": 0}
    counter_lock = Lock()
    def slow(image):
        with counter_lock:
            counts["active"] += 1
            counts["peak"] = max(counts["peak"], counts["active"])
        time.sleep(.02)
        with counter_lock:
            counts["active"] -= 1
            counts["calls"] += 1
        return {"detections": []}
    service = InferenceService(slow)
    with ThreadPoolExecutor(max_workers=4) as executor:
        responses = list(executor.map(service.predict, [payload] * 8))
    assert counts == {"active": 0, "peak": 1, "calls": 8}
    assert max(r["timing_ms"]["gpu_lock_wait"] for r in responses) > 0
    for response in responses:
        timing = response["timing_ms"]
        assert timing["handler_including_gpu_queue"] == pytest.approx(
            timing["local_pipeline_excluding_queue"] + timing["gpu_lock_wait"])
