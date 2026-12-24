"""Local image-body HTTP API supporting both serial single-image and Dynamic Batching GPU inference."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from threading import Condition, Event, Lock, Thread
import time
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from .inference import predict_checked


class YoloPredictor:
    def __init__(self, weights, config):
        import torch
        import ultralytics
        from ultralytics import YOLO
        if ultralytics.__version__ != "8.4.84":
            raise RuntimeError("This benchmark requires ultralytics==8.4.84")
        self.torch = torch
        self.config = config
        self.model = YOLO(str(weights), task="detect")

    def _gpu_memory_snapshot(self) -> dict[str, float]:
        c = self.config
        if self.torch.cuda.is_available() and str(c["device"]) != "cpu":
            return {
                "allocated_mib": self.torch.cuda.memory_allocated(c["device"]) / 2**20,
                "reserved_mib": self.torch.cuda.memory_reserved(c["device"]) / 2**20,
            }
        return {}

    def _extract_detections(self, result) -> list[dict[str, Any]]:
        return [
            {
                "class_id": int(cls),
                "name": self.model.names[int(cls)],
                "score": float(score),
                "xyxy": [float(v) for v in box],
            }
            for box, score, cls in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
            )
        ]

    def __call__(self, image):
        c = self.config
        result = predict_checked(
            self.model,
            source=image,
            imgsz=c["imgsz"],
            conf=c["confidence"],
            iou=c["nms_iou"],
            max_det=c["max_det"],
            device=c["device"],
            quantize=c["quantize"],
            rect=c["rect"],
            agnostic_nms=False,
            save=False,
            verbose=False,
        )[0]
        return {
            "detections": self._extract_detections(result),
            "model_speed_ms": result.speed,
            "gpu_memory": self._gpu_memory_snapshot(),
        }

    def predict_batch(self, images: list[np.ndarray]) -> list[dict[str, Any]]:
        """将多张图像合并为单次 GPU 批前向推理，显著降低高并发下的单卡锁排队耗时。"""
        if not images:
            return []
        if len(images) == 1:
            return [self(images[0])]
        c = self.config
        results = predict_checked(
            self.model,
            source=images,
            imgsz=c["imgsz"],
            conf=c["confidence"],
            iou=c["nms_iou"],
            max_det=c["max_det"],
            device=c["device"],
            quantize=c["quantize"],
            rect=False,
            agnostic_nms=False,
            save=False,
            verbose=False,
        )
        gpu = self._gpu_memory_snapshot()
        return [
            {
                "detections": self._extract_detections(res),
                "model_speed_ms": res.speed,
                "gpu_memory": gpu,
            }
            for res in results
        ]


class InferenceService:
    def __init__(self, predictor=None):
        self.predictor = predictor
        self.lock = Lock()

    def predict(self, payload: bytes):
        started = time.perf_counter()
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(422, "Payload cannot be decoded as an image")
        decoded = time.perf_counter()
        with self.lock:
            acquired = time.perf_counter()
            result = self.predictor(image)
            finished = time.perf_counter()
        height, width = image.shape[:2]
        return {
            "image": {"width": width, "height": height},
            "coordinate_system": "original_image_pixels_xyxy",
            "detections": result["detections"],
            "timing_ms": {
                "decode": (decoded - started) * 1000,
                "gpu_lock_wait": (acquired - decoded) * 1000,
                "predict_call": (finished - acquired) * 1000,
                "local_pipeline_excluding_queue": ((decoded - started) + (finished - acquired)) * 1000,
                "handler_including_gpu_queue": (finished - started) * 1000,
            },
            "model_speed_ms": result.get("model_speed_ms", {}),
            "gpu_memory": result.get("gpu_memory", {}),
        }

    def shutdown(self) -> None:
        return None


@dataclass
class _BatchRequest:
    image: np.ndarray
    started: float
    decoded: float
    future: Future


class DynamicBatchInferenceService:
    """动态微批推理调度器：按 max_batch_size 或 max_wait_ms 聚合并发请求并送入单次 GPU 批推理。"""

    def __init__(
        self,
        predictor=None,
        max_batch_size: int = 8,
        max_wait_ms: float = 10.0,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size 必须 >= 1")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms 必须 >= 0")
        self.predictor = predictor
        self.max_batch_size = int(max_batch_size)
        self.max_wait_ms = float(max_wait_ms)
        self._cond = Condition()
        self._queue: deque[_BatchRequest] = deque()
        self._stop = Event()
        self._worker: Thread | None = None
        self.total_batches = 0
        self.total_requests = 0

    def start(self) -> None:
        with self._cond:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop.clear()
            self._worker = Thread(target=self._run_loop, name="dynamic-batch-worker", daemon=True)
            self._worker.start()

    def shutdown(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5.0)
            self._worker = None

    def _run_loop(self) -> None:
        wait_s = self.max_wait_ms / 1000.0
        while True:
            batch: list[_BatchRequest] = []
            with self._cond:
                while not self._queue and not self._stop.is_set():
                    self._cond.wait(timeout=0.1)
                if not self._queue and self._stop.is_set():
                    return
                first = self._queue.popleft()
                batch.append(first)
                deadline = first.decoded + wait_s
                while len(batch) < self.max_batch_size and not self._stop.is_set():
                    if self._queue:
                        batch.append(self._queue.popleft())
                        continue
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
                while len(batch) < self.max_batch_size and self._queue:
                    batch.append(self._queue.popleft())

            acquired = time.perf_counter()
            images = [item.image for item in batch]
            try:
                if hasattr(self.predictor, "predict_batch"):
                    results = self.predictor.predict_batch(images)
                else:
                    results = [self.predictor(img) for img in images]
                if len(results) != len(batch):
                    raise RuntimeError(
                        f"批量推理返回数量不匹配: expected={len(batch)}, got={len(results)}"
                    )
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
                continue

            finished = time.perf_counter()
            self.total_batches += 1
            self.total_requests += len(batch)

            batch_len = len(batch)
            for item, res in zip(batch, results):
                height, width = item.image.shape[:2]
                decode_ms = (item.decoded - item.started) * 1000
                queue_ms = max(0.0, (acquired - item.decoded) * 1000)
                predict_ms = (finished - acquired) * 1000
                payload = {
                    "image": {"width": width, "height": height},
                    "coordinate_system": "original_image_pixels_xyxy",
                    "batch_size": batch_len,
                    "detections": res["detections"],
                    "timing_ms": {
                        "decode": decode_ms,
                        "gpu_lock_wait": queue_ms,
                        "predict_call": predict_ms,
                        "local_pipeline_excluding_queue": decode_ms + predict_ms,
                        "handler_including_gpu_queue": (finished - item.started) * 1000,
                    },
                    "model_speed_ms": res.get("model_speed_ms", {}),
                    "gpu_memory": res.get("gpu_memory", {}),
                }
                if not item.future.done():
                    item.future.set_result(payload)

    def predict(self, payload: bytes):
        if self._worker is None or not self._worker.is_alive():
            self.start()
        started = time.perf_counter()
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(422, "Payload cannot be decoded as an image")
        decoded = time.perf_counter()
        fut: Future = Future()
        req = _BatchRequest(image=image, started=started, decoded=decoded, future=fut)
        with self._cond:
            self._queue.append(req)
            if len(self._queue) >= self.max_batch_size or len(self._queue) == 1:
                self._cond.notify()
        return fut.result()


def create_app(
    predictor=None,
    predictor_factory=None,
    max_body_bytes=10 * 1024 * 1024,
    batch_size: int = 1,
    max_wait_ms: float = 10.0,
):
    use_dynamic = int(batch_size) > 1
    service: InferenceService | DynamicBatchInferenceService = (
        DynamicBatchInferenceService(predictor, max_batch_size=int(batch_size), max_wait_ms=float(max_wait_ms))
        if use_dynamic
        else InferenceService(predictor)
    )

    @asynccontextmanager
    async def lifespan(app):
        if predictor_factory is not None:
            service.predictor = await run_in_threadpool(predictor_factory)
        if isinstance(service, DynamicBatchInferenceService):
            service.start()
        try:
            yield
        finally:
            service.shutdown()

    app = FastAPI(title="Local detection evaluation API", lifespan=lifespan)
    app.state.inference = service

    @app.get("/health")
    async def health():
        ready = service.predictor is not None
        body: dict[str, Any] = {"ready": ready, "gpu_concurrency": 1}
        if isinstance(service, DynamicBatchInferenceService):
            body.update(
                batch_mode="dynamic",
                max_batch_size=service.max_batch_size,
                max_wait_ms=service.max_wait_ms,
                total_batches=service.total_batches,
                total_requests=service.total_requests,
            )
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.post("/predict")
    async def predict(request: Request):
        if service.predictor is None:
            raise HTTPException(503, "Model is not ready")
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type not in ("application/octet-stream", "image/jpeg", "image/png", "image/webp", "image/bmp"):
            raise HTTPException(415, "Send raw image bytes with image/* or application/octet-stream")
        payload = bytearray()
        async for chunk in request.stream():
            payload.extend(chunk)
            if len(payload) > max_body_bytes:
                raise HTTPException(413, "Image payload exceeds size limit")
        if not payload:
            raise HTTPException(400, "Image payload is empty")
        return await run_in_threadpool(service.predict, bytes(payload))

    return app
