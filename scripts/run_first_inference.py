"""Run one frozen image through YOLO11n and compare predictions with ground truth."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / ".cache/ultralytics", ROOT / ".cache/matplotlib"):
    folder.mkdir(exist_ok=True, parents=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from detection_eval import compare_detections
from detection_eval.inference import predict_checked


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def obtain_weights(path: Path, source: str) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.part")
    print("Downloading official YOLO11n weights...", flush=True)
    with urlopen(source, timeout=60) as response, temporary.open("wb") as output:
        expected = int(response.headers.get("Content-Length", 0))
        size = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            size += len(chunk)
    if expected and expected != size:
        raise RuntimeError(f"Incomplete model download: {size}/{expected}")
    temporary.replace(path)


def load_sample(config: dict):
    manifest_path = ROOT / config["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["images"][config["sample_index"]]
    image_path = manifest_path.parent / "images/val" / record["file_name"]
    if digest(image_path) != record["sha256"]:
        raise ValueError("Image SHA256 differs from the frozen manifest")
    image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (record["height"], record["width"]):
        raise ValueError("Image decode/size check failed")
    coco = json.loads((ROOT / config["annotations"]).read_text(encoding="utf-8"))
    annotations = sorted((a for a in coco["annotations"] if a["image_id"] == record["image_id"]), key=lambda a: a["id"])
    if any(a.get("iscrowd", 0) for a in annotations):
        raise ValueError("This lesson's simple matcher supports non-crowd images only; use sample_index=0")
    mapping = {r["coco_category_id"]: r for r in manifest["category_mapping"]}
    ground_truths = []
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        category = mapping[annotation["category_id"]]
        ground_truths.append({"gt_id": annotation["id"], "class_id": category["yolo_class_id"],
                             "name": category["name"], "xyxy": [x, y, x + width, y + height],
                             "coco_category_id": annotation["category_id"]})
    # Independently verify that the existing YOLO conversion describes the same boxes.
    label_path = manifest_path.parent / "labels/val" / Path(record["file_name"]).with_suffix(".txt")
    labels = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(labels) != len(ground_truths):
        raise ValueError("COCO and YOLO ground-truth counts differ")
    for label, gt in zip(labels, ground_truths):
        x1, y1, x2, y2 = gt["xyxy"]
        expected = [(x1 + x2) / (2 * record["width"]), (y1 + y2) / (2 * record["height"]),
                    (x2 - x1) / record["width"], (y2 - y1) / record["height"]]
        if int(label[0]) != gt["class_id"] or not np.allclose(list(map(float, label[1:])), expected, atol=1e-8, rtol=0):
            raise ValueError("COCO and YOLO ground-truth boxes/classes differ")
    return record, image_path, image, ground_truths, manifest


def draw_box(canvas, xyxy, text: str, color, scale: float, occupied: list) -> None:
    x1, y1, x2, y2 = [int(round(x * scale)) for x in xyxy]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    font_scale = 0.44
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    left = min(max(0, x1), max(0, canvas.shape[1] - tw - 6))
    top = min(canvas.shape[0] - baseline - 1, max(th + 6, y1))
    for offset in (0, -18, 18, -36, 36, -54, 54):
        candidate = min(canvas.shape[0] - baseline - 1, max(th + 6, y1 + offset))
        rect = (left, candidate - th - 5, left + tw + 5, candidate + baseline)
        if not any(rect[0] < other[2] and rect[2] > other[0] and rect[1] < other[3] and rect[3] > other[1] for other in occupied):
            top = candidate
            break
    occupied.append((left, top - th - 5, left + tw + 5, top + baseline))
    cv2.rectangle(canvas, (left, top - th - 5), (left + tw + 5, top + baseline), (20, 20, 20), -1)
    cv2.putText(canvas, text, (left + 2, top - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)


def save_visualization(image, ground_truths, comparison, destination: Path) -> None:
    scale = 1.5
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    left, right = cv2.resize(image, size), cv2.resize(image, size)
    matched = {m["gt_id"] for m in comparison["matches"]}
    gt_labels, pred_labels = [], []
    for index, gt in enumerate(ground_truths, 1):
        color = (255, 235, 30) if gt["gt_id"] in matched else (40, 150, 255)
        draw_box(left, gt["xyxy"], f"G{index} {gt['name']}", color, scale, gt_labels)
    for pred in comparison["predictions"]:
        is_tp = pred["matched_gt_id"] is not None
        color = (60, 230, 60) if is_tp else (60, 60, 255)
        label = f"P{pred['pred_id']} {pred['name']} {pred['confidence']:.2f} {'TP' if is_tp else 'FP'}"
        draw_box(right, pred["xyxy"], label, color, scale, pred_labels)
    header, footer, gap = 57, 38, 14
    output = np.full((size[1] + header + footer, 2 * size[0] + gap, 3), 248, np.uint8)
    output[header:header + size[1], :size[0]] = left
    output[header:header + size[1], size[0] + gap:] = right
    for text, pos in [("GROUND TRUTH: cyan=matched, orange=missed", (8, 20)),
                      ("YOLO11n: green=TP, red=FP", (size[0] + gap + 8, 20)),
                      (f"Class + IoU >= {comparison['iou_threshold']:.2f} + one-to-one matching", (8, 44))]:
        cv2.putText(output, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .48, (25, 25, 25), 1, cv2.LINE_AA)
    metrics = comparison["metrics"]
    text = f"TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}  |  Single-image illustration; not dataset mAP"
    cv2.putText(output, text, (8, output.shape[0] - 13), cv2.FONT_HERSHEY_SIMPLEX, .5, (25, 25, 25), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", output)
    if not ok:
        raise RuntimeError("Comparison preview could not be encoded")
    destination.write_bytes(encoded.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/first_image.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    record, image_path, image, ground_truths, manifest = load_sample(config)
    weights = ROOT / config["weights"]
    obtain_weights(weights, config["weights_url"])
    model = YOLO(str(weights), task="detect")
    for category in manifest["category_mapping"]:
        if model.names[category["yolo_class_id"]] != category["name"]:
            raise ValueError("Model classes differ from the dataset mapping")
    started = time.perf_counter()
    result = predict_checked(model, image_ids=[record["image_id"]], source=image, imgsz=config["imgsz"], conf=config["confidence"],
                           iou=config["nms_iou"], max_det=config["max_det"], device=config["device"],
                           quantize=config["quantize"], rect=config["rect"], agnostic_nms=False,
                           save=False, verbose=True)[0]
    call_ms = (time.perf_counter() - started) * 1000
    assert tuple(result.orig_shape) == (record["height"], record["width"])
    boxes = result.boxes.xyxy.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    classes = result.boxes.cls.int().cpu().tolist()
    raw = sorted(zip(boxes, scores, classes), key=lambda item: -item[1])
    predictions = [{"pred_id": i, "class_id": cls, "name": model.names[cls],
                    "confidence": score, "xyxy": box} for i, (box, score, cls) in enumerate(raw, 1)]
    comparison = compare_detections(ground_truths, predictions, iou_threshold=config["match_iou"])
    report = {
        "image": record, "image_path": str(image_path), "config": config,
        "weights_sha256": digest(weights), "image_sha256": digest(image_path),
        "config_sha256": digest(args.config), "annotations_sha256": digest(ROOT / config["annotations"]),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "ultralytics", "opencv-python")},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ground_truths": ground_truths, "predictions": predictions, "comparison": comparison,
        "ultralytics_speed_ms": result.speed, "first_predict_call_ms": call_ms,
        "timing_note": "First call includes setup/warmup; these timings are not a performance benchmark.",
        "scope": "One non-crowd image, fixed confidence and a single matching IoU. No dataset mAP or COCOeval.",
    }
    write_json(output / "result.json", report)
    write_json(output / "predictions.json", predictions)
    (output / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pred_id", "class_id", "name", "confidence", "x1", "y1", "x2", "y2", "matched_gt_id", "iou", "best_same_class_iou", "reason"])
        for prediction in comparison["predictions"]:
            writer.writerow([prediction["pred_id"], prediction["class_id"], prediction["name"], prediction["confidence"],
                             *prediction["xyxy"], prediction["matched_gt_id"], prediction["iou"],
                             prediction["best_same_class_iou"], prediction["reason"]])
    save_visualization(image, ground_truths, comparison, output / "comparison.jpg")
    print(json.dumps({"image": record["file_name"], "ground_truth_count": len(ground_truths),
                      "prediction_count": len(predictions), "metrics": comparison["metrics"],
                      "missed_gt_ids": [g["gt_id"] for g in comparison["unmatched_ground_truths"]],
                      "false_positives": comparison["unmatched_predictions"], "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
