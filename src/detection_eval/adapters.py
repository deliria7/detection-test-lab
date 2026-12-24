"""统一目标检测器适配器协议（DetectorAdapter）与可扩展插件注册表。

通过标准化输入输出契约（原始图像字节 -> 标准 xyxy 检测框列表），将评测、回归门禁
与具体推理后端解耦：支持本地 PyTorch/YOLO、远程黑盒 HTTP 检测接口（如 TensorRT/C++
服务）以及本地 ONNX Runtime 插件零改代码接入。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable

import cv2
import httpx
import numpy as np


@dataclass(frozen=True)
class DetectionBox:
    class_id: int
    name: str
    score: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if len(self.xyxy) != 4 or not all(math.isfinite(float(v)) for v in self.xyxy):
            raise ValueError(f"非法检测框坐标 xyxy: {self.xyxy!r}")
        x1, y1, x2, y2 = (float(v) for v in self.xyxy)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"检测框宽高必须为正: {self.xyxy!r}")
        if not math.isfinite(float(self.score)) or not (0.0 <= float(self.score) <= 1.0):
            raise ValueError(f"非法置信度 score: {self.score!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "name": str(self.name),
            "score": float(self.score),
            "xyxy": [float(v) for v in self.xyxy],
        }

    def to_coco_xywh(self) -> list[float]:
        x1, y1, x2, y2 = (float(v) for v in self.xyxy)
        return [x1, y1, x2 - x1, y2 - y1]


@dataclass(frozen=True)
class PredictionOutput:
    detections: list[DetectionBox]
    width: int
    height: int
    latency_ms: float
    backend: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": {"width": self.width, "height": self.height},
            "coordinate_system": "original_image_pixels_xyxy",
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 3),
            "detections": [box.to_dict() for box in self.detections],
            "metadata": self.metadata,
        }


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("图像字节流不能为空")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图像字节流，请确认格式为有效的 JPEG/PNG/BMP/WEBP")
    return image


class DetectorAdapter(ABC):
    """所有检测器后端必须实现的统一抽象接口。"""

    backend_name: str = "abstract"

    @abstractmethod
    def predict_bytes(self, image_bytes: bytes) -> PredictionOutput:
        """接收原始图像字节，返回标准原图像素坐标系 xyxy 检测结果。"""

    def predict_batch_bytes(self, payloads: list[bytes]) -> list[PredictionOutput]:
        """批量预测默认回退实现；支持 GPU 批处理的适配器可重写此方法。"""
        return [self.predict_bytes(p) for p in payloads]

    def health(self) -> dict[str, Any]:
        return {"backend": self.backend_name, "ready": True}

    def close(self) -> None:
        """可选释放底层连接或模型资源。"""


ADAPTER_REGISTRY: dict[str, type[DetectorAdapter]] = {}


def register_adapter(name: str) -> Callable[[type[DetectorAdapter]], type[DetectorAdapter]]:
    """装饰器：注册自定义检测器插件到全局工厂表。"""

    def decorator(cls: type[DetectorAdapter]) -> type[DetectorAdapter]:
        if not issubclass(cls, DetectorAdapter):
            raise TypeError(f"{cls!r} 必须继承 DetectorAdapter")
        cls.backend_name = name
        ADAPTER_REGISTRY[name] = cls
        return cls

    return decorator


def list_registered_adapters() -> list[str]:
    return sorted(ADAPTER_REGISTRY.keys())


def create_adapter(config: dict[str, Any]) -> DetectorAdapter:
    """根据声明式配置构造指定后端的 DetectorAdapter 实例。"""
    if not isinstance(config, dict) or not config.get("backend"):
        raise ValueError("适配器配置必须包含非空 'backend' 字段")
    backend = str(config["backend"])
    if backend not in ADAPTER_REGISTRY:
        raise ValueError(
            f"未知检测器适配器 {backend!r}，当前已注册：{list_registered_adapters()}"
        )
    params = {k: v for k, v in config.items() if k != "backend"}
    cls = ADAPTER_REGISTRY[backend]
    return cls(**params)


def _normalize_detection(raw: dict[str, Any], box_format: str = "xyxy") -> DetectionBox:
    if box_format == "xyxy" and "xyxy" in raw:
        coords = raw["xyxy"]
        x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
    elif "bbox" in raw and len(raw["bbox"]) == 4:
        b = [float(v) for v in raw["bbox"]]
        if box_format == "xywh":
            x1, y1, x2, y2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        else:
            x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
    else:
        raise ValueError(f"无法从检测项解析坐标字段（format={box_format}）: {raw!r}")

    return DetectionBox(
        class_id=int(raw.get("class_id", raw.get("category_id", 0))),
        name=str(raw.get("name", raw.get("label", str(raw.get("class_id", 0))))),
        score=float(raw["score"]),
        xyxy=(x1, y1, x2, y2),
    )


@register_adapter("callable")
class CallableAdapter(DetectorAdapter):
    """封装任意本地 Python 函数或测试替身的轻量适配器。"""

    def __init__(
        self,
        fn: Callable[[np.ndarray], dict[str, Any]],
        batch_fn: Callable[[list[np.ndarray]], list[dict[str, Any]]] | None = None,
        box_format: str = "xyxy",
    ) -> None:
        self._fn = fn
        self._batch_fn = batch_fn
        self.box_format = box_format

    def predict_bytes(self, image_bytes: bytes) -> PredictionOutput:
        t0 = time.perf_counter()
        image = decode_image_bytes(image_bytes)
        h, w = image.shape[:2]
        raw = self._fn(image)
        boxes = [_normalize_detection(d, self.box_format) for d in raw.get("detections", [])]
        return PredictionOutput(
            detections=boxes,
            width=w,
            height=h,
            latency_ms=(time.perf_counter() - t0) * 1000,
            backend=self.backend_name,
            metadata={"model_speed_ms": raw.get("model_speed_ms", {})},
        )

    def predict_batch_bytes(self, payloads: list[bytes]) -> list[PredictionOutput]:
        if self._batch_fn is None:
            return super().predict_batch_bytes(payloads)
        t0 = time.perf_counter()
        images = [decode_image_bytes(p) for p in payloads]
        raw_list = self._batch_fn(images)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        outputs: list[PredictionOutput] = []
        for image, raw in zip(images, raw_list):
            h, w = image.shape[:2]
            boxes = [_normalize_detection(d, self.box_format) for d in raw.get("detections", [])]
            outputs.append(
                PredictionOutput(
                    detections=boxes,
                    width=w,
                    height=h,
                    latency_ms=elapsed_ms,
                    backend=self.backend_name,
                    metadata={"batch_size": len(images)},
                )
            )
        return outputs


@register_adapter("yolo_local")
class LocalYoloAdapter(DetectorAdapter):
    """本地 Ultralytics YOLO 适配器，支持单图与真 GPU 批推理。"""

    def __init__(self, weights: str, config: dict[str, Any] | None = None) -> None:
        from .service import YoloPredictor

        defaults = {
            "imgsz": 640,
            "confidence": 0.25,
            "nms_iou": 0.7,
            "max_det": 100,
            "device": "cpu",
            "quantize": False,
            "rect": False,
        }
        merged = {**defaults, **(config or {})}
        self.weights = str(weights)
        self.predictor = YoloPredictor(weights, merged)

    def predict_bytes(self, image_bytes: bytes) -> PredictionOutput:
        t0 = time.perf_counter()
        image = decode_image_bytes(image_bytes)
        h, w = image.shape[:2]
        raw = self.predictor(image)
        boxes = [_normalize_detection(d, "xyxy") for d in raw.get("detections", [])]
        return PredictionOutput(
            detections=boxes,
            width=w,
            height=h,
            latency_ms=(time.perf_counter() - t0) * 1000,
            backend=self.backend_name,
            metadata={
                "weights": self.weights,
                "model_speed_ms": raw.get("model_speed_ms", {}),
                "gpu_memory": raw.get("gpu_memory", {}),
            },
        )

    def predict_batch_bytes(self, payloads: list[bytes]) -> list[PredictionOutput]:
        if not payloads:
            return []
        t0 = time.perf_counter()
        images = [decode_image_bytes(p) for p in payloads]
        raw_list = self.predictor.predict_batch(images)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        outputs: list[PredictionOutput] = []
        for image, raw in zip(images, raw_list):
            h, w = image.shape[:2]
            boxes = [_normalize_detection(d, "xyxy") for d in raw.get("detections", [])]
            outputs.append(
                PredictionOutput(
                    detections=boxes,
                    width=w,
                    height=h,
                    latency_ms=elapsed_ms,
                    backend=self.backend_name,
                    metadata={"batch_size": len(images), "weights": self.weights},
                )
            )
        return outputs


@register_adapter("http_blackbox")
class HttpBlackboxAdapter(DetectorAdapter):
    """远程黑盒 HTTP 检测服务适配器：零代码改动接入 PyTorch/TensorRT/C++ 服务。"""

    def __init__(
        self,
        endpoint: str,
        health_endpoint: str | None = None,
        content_type: str = "image/jpeg",
        box_format: str = "xyxy",
        detections_key: str = "detections",
        timeout: float = 15.0,
        retries: int = 1,
        headers: dict[str, str] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not endpoint or not endpoint.startswith(("http://", "https://")):
            raise ValueError(f"非法 HTTP 推理地址: {endpoint!r}")
        self.endpoint = endpoint
        self.health_endpoint = health_endpoint or endpoint.rsplit("/", 1)[0] + "/health"
        self.content_type = content_type
        self.box_format = box_format
        self.detections_key = detections_key
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.headers = dict(headers or {})
        self._external_client = http_client is not None
        self._client = http_client or httpx.Client(timeout=timeout)

    def predict_bytes(self, image_bytes: bytes) -> PredictionOutput:
        image = decode_image_bytes(image_bytes)
        h, w = image.shape[:2]
        req_headers = {"Content-Type": self.content_type, **self.headers}

        last_exc: Exception | None = None
        t0 = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                resp = self._client.post(
                    self.endpoint,
                    content=image_bytes,
                    headers=req_headers,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                body = resp.json()
                raw_dets = body.get(self.detections_key)
                if not isinstance(raw_dets, list):
                    raise ValueError(f"远端响应缺少列表字段 {self.detections_key!r}: {body!r}")
                boxes = [_normalize_detection(d, self.box_format) for d in raw_dets]
                img_meta = body.get("image") or {}
                return PredictionOutput(
                    detections=boxes,
                    width=int(img_meta.get("width", w)),
                    height=int(img_meta.get("height", h)),
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    backend=self.backend_name,
                    metadata={
                        "endpoint": self.endpoint,
                        "attempt": attempt + 1,
                        "remote_timing_ms": body.get("timing_ms", {}),
                    },
                )
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt >= self.retries:
                    raise RuntimeError(f"远程黑盒检测调用失败 ({self.endpoint}): {exc}") from exc
        raise RuntimeError(f"远程黑盒检测调用失败: {last_exc}")

    def health(self) -> dict[str, Any]:
        try:
            resp = self._client.get(self.health_endpoint, timeout=5.0)
            return {
                "backend": self.backend_name,
                "endpoint": self.health_endpoint,
                "ready": resp.status_code == 200,
                "status_code": resp.status_code,
            }
        except httpx.HTTPError as exc:
            return {
                "backend": self.backend_name,
                "endpoint": self.health_endpoint,
                "ready": False,
                "error": str(exc),
            }

    def close(self) -> None:
        if not self._external_client:
            self._client.close()


@register_adapter("onnx_local")
class OnnxDetectorAdapter(DetectorAdapter):
    """可选本地 ONNX Runtime 检测适配器（延迟导入 onnxruntime，无重型强依赖）。"""

    def __init__(
        self,
        model_path: str,
        class_names: dict[int, str] | None = None,
        input_size: int = 640,
        conf_threshold: float = 0.25,
        providers: list[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError("使用 onnx_local 适配器前请先安装 onnxruntime（pip install onnxruntime）") from exc
        self.model_path = str(model_path)
        self.class_names = class_names or {}
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.session = ort.InferenceSession(
            self.model_path,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_bytes(self, image_bytes: bytes) -> PredictionOutput:
        t0 = time.perf_counter()
        image = decode_image_bytes(image_bytes)
        h, w = image.shape[:2]
        resized = cv2.resize(image, (self.input_size, self.input_size))
        blob = resized[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        outputs = self.session.run(None, {self.input_name: blob})
        boxes: list[DetectionBox] = []
        if outputs and outputs[0].ndim >= 2:
            raw = np.squeeze(outputs[0])
            if raw.ndim == 2 and raw.shape[1] >= 6:
                sx, sy = w / self.input_size, h / self.input_size
                for row in raw:
                    score = float(row[4])
                    if score < self.conf_threshold:
                        continue
                    cid = int(row[5])
                    x1, y1, x2, y2 = (
                        max(0.0, float(row[0]) * sx),
                        max(0.0, float(row[1]) * sy),
                        min(float(w), float(row[2]) * sx),
                        min(float(h), float(row[3]) * sy),
                    )
                    if x2 > x1 and y2 > y1:
                        boxes.append(
                            DetectionBox(
                                class_id=cid,
                                name=self.class_names.get(cid, str(cid)),
                                score=score,
                                xyxy=(x1, y1, x2, y2),
                            )
                        )
        return PredictionOutput(
            detections=boxes,
            width=w,
            height=h,
            latency_ms=(time.perf_counter() - t0) * 1000,
            backend=self.backend_name,
            metadata={"model_path": self.model_path},
        )


def evaluate_adapter_on_images(
    adapter: DetectorAdapter,
    image_items: list[tuple[int, bytes]],
    category_name_to_coco_id: dict[str, int] | None = None,
    batch_size: int = 1,
) -> dict[str, Any]:
    """使用任意 DetectorAdapter 执行统一批量预测并导出标准 COCO predictions 结构。"""
    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []
    step = max(1, int(batch_size))

    for start in range(0, len(image_items), step):
        chunk = image_items[start : start + step]
        payloads = [p for _, p in chunk]
        outputs = (
            adapter.predict_batch_bytes(payloads)
            if step > 1
            else [adapter.predict_bytes(payloads[0])]
        )
        for (image_id, _), out in zip(chunk, outputs):
            latencies.append(out.latency_ms)
            for box in out.detections:
                coco_cid = (
                    category_name_to_coco_id.get(box.name, box.class_id)
                    if category_name_to_coco_id is not None
                    else box.class_id
                )
                predictions.append(
                    {
                        "image_id": int(image_id),
                        "category_id": int(coco_cid),
                        "name": box.name,
                        "bbox": box.to_coco_xywh(),
                        "score": float(box.score),
                    }
                )

    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
    return {
        "backend": adapter.backend_name,
        "image_count": len(image_items),
        "prediction_count": len(predictions),
        "latency_ms": {"p50": round(p50, 3), "p95": round(p95, 3)},
        "predictions": predictions,
    }
