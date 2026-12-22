"""Local image-body HTTP API; one model call at a time on the GPU."""
from __future__ import annotations

from contextlib import asynccontextmanager
from threading import Lock
import time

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

    def __call__(self, image):
        c = self.config
        result = predict_checked(self.model,
            source=image, imgsz=c["imgsz"], conf=c["confidence"],
            iou=c["nms_iou"], max_det=c["max_det"], device=c["device"],
            quantize=c["quantize"], rect=c["rect"], agnostic_nms=False,
            save=False, verbose=False,
        )[0]
        detections = [
            {"class_id": int(cls), "name": self.model.names[int(cls)],
             "score": float(score), "xyxy": [float(v) for v in box]}
            for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(),
                                      result.boxes.conf.cpu().tolist(),
                                      result.boxes.cls.cpu().tolist())
        ]
        gpu = {}
        if self.torch.cuda.is_available() and str(c["device"]) != "cpu":
            gpu = {"allocated_mib": self.torch.cuda.memory_allocated(c["device"]) / 2**20,
                   "reserved_mib": self.torch.cuda.memory_reserved(c["device"]) / 2**20}
        return {"detections": detections, "model_speed_ms": result.speed, "gpu_memory": gpu}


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
            "timing_ms": {"decode": (decoded - started) * 1000,
                          "gpu_lock_wait": (acquired - decoded) * 1000,
                          "predict_call": (finished - acquired) * 1000,
                          "local_pipeline_excluding_queue": ((decoded - started) + (finished - acquired)) * 1000,
                          "handler_including_gpu_queue": (finished - started) * 1000},
            "model_speed_ms": result.get("model_speed_ms", {}),
            "gpu_memory": result.get("gpu_memory", {}),
        }


def create_app(predictor=None, predictor_factory=None, max_body_bytes=10 * 1024 * 1024):
    service = InferenceService(predictor)

    @asynccontextmanager
    async def lifespan(app):
        if predictor_factory is not None:
            service.predictor = await run_in_threadpool(predictor_factory)
        yield

    app = FastAPI(title="Local detection evaluation API", lifespan=lifespan)
    app.state.inference = service

    @app.get("/health")
    async def health():
        ready = service.predictor is not None
        return JSONResponse({"ready": ready, "gpu_concurrency": 1}, status_code=200 if ready else 503)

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
