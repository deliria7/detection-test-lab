"""Measure confidence-threshold effects on one frozen image, with fresh inference per threshold."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
from pathlib import Path

from run_first_inference import ROOT, digest, load_sample, obtain_weights, save_visualization, write_json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch
from ultralytics import YOLO
import yaml
from detection_eval import compare_detections
from detection_eval.inference import predict_checked


def plot_results(rows: list[dict], destination: Path) -> None:
    thresholds = [row["confidence"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    for name in ("tp", "fp", "fn"):
        axes[0].plot(thresholds, [row[name] for row in rows], marker="o", label=name.upper())
    axes[0].set(title="Single-image detection counts", xlabel="Confidence threshold", ylabel="Count")
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylim(bottom=0)
    for name in ("precision", "recall", "f1"):
        axes[1].plot(thresholds, [row[name] for row in rows], marker="o", label=name.capitalize())
    axes[1].set(title="Single-image metrics at matching IoU 0.50", xlabel="Confidence threshold", ylabel="Score", ylim=(-.03, 1.06))
    for ax in axes:
        ax.set_xticks(thresholds)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=.2)
        ax.legend()
    figure.suptitle("YOLO11n confidence sweep | fixed image / weights / NMS / matching rules", fontsize=11)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/confidence_sweep.yaml")
    parser.add_argument("--thresholds", nargs="+", type=float, help="Optional confidence thresholds; overrides the sweep YAML only")
    parser.add_argument("--output", type=Path, help="Separate report directory, relative to the project root")
    args = parser.parse_args()
    sweep = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    thresholds = sorted(args.thresholds if args.thresholds is not None else sweep["thresholds"])
    if not thresholds or len(set(thresholds)) != len(thresholds) or any(not math.isfinite(t) or not 0 < t < 1 for t in thresholds):
        parser.error("thresholds must be unique finite numbers between 0 and 1")
    base_path = ROOT / sweep["base_config"]
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    record, image_path, image, ground_truths, manifest = load_sample(base)
    weights = ROOT / base["weights"]
    obtain_weights(weights, base["weights_url"])
    output = ROOT / (args.output if args.output is not None else sweep["output"])
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights), task="detect")
    for category in manifest["category_mapping"]:
        if model.names[category["yolo_class_id"]] != category["name"]:
            raise ValueError("Model classes differ from the dataset mapping")
    rows = []
    print(" conf | predictions | TP FP FN | precision recall    F1", flush=True)
    for index, threshold in enumerate(thresholds, 1):
        case_dir = output / f"{index:02d}_conf_{threshold:g}"
        case_dir.mkdir(exist_ok=True)
        config = {**base, "confidence": threshold, "output": str(case_dir.relative_to(ROOT))}
        result = predict_checked(model, image_ids=[record["image_id"]], source=image, imgsz=config["imgsz"], conf=threshold,
                               iou=config["nms_iou"], max_det=config["max_det"], device=config["device"],
                               quantize=config["quantize"], rect=config["rect"], agnostic_nms=False,
                               save=False, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        raw = sorted(zip(boxes, scores, classes), key=lambda item: -item[1])
        predictions = [{"pred_id": i, "class_id": cls, "name": model.names[cls],
                        "confidence": score, "xyxy": box} for i, (box, score, cls) in enumerate(raw, 1)]
        comparison = compare_detections(ground_truths, predictions, iou_threshold=config["match_iou"])
        write_json(case_dir / "predictions.json", predictions)
        write_json(case_dir / "comparison.json", {"ground_truths": ground_truths, **comparison})
        (case_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        save_visualization(image, ground_truths, comparison, case_dir / "comparison.jpg")
        row = {"confidence": threshold, "predictions": len(predictions), **comparison["metrics"],
               "case_directory": str(case_dir.relative_to(ROOT))}
        rows.append(row)
        print(f" {threshold:.2f} | {len(predictions):11d} | {row['tp']:2d} {row['fp']:2d} {row['fn']:2d} | "
              f"{row['precision']:9.4f} {row['recall']:6.4f} {row['f1']:6.4f}", flush=True)
    summary = {
        "image": record, "image_path": str(image_path), "base_config": base,
        "thresholds": thresholds, "base_config_sha256": digest(base_path),
        "weights_sha256": digest(weights), "image_sha256": digest(image_path),
        "annotations_sha256": digest(ROOT / base["annotations"]),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "ultralytics", "opencv-python")},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "method": "Fresh model.predict per threshold; fixed NMS and class-aware, confidence-ordered, one-to-one matching.",
        "zero_division_policy": "Precision is reported as 0.0 when there are no predictions.",
        "scope": "One non-crowd image at one matching IoU; no dataset mAP or threshold optimization claim.",
        "results": rows,
    }
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, output / "threshold_effect.png")
    print(f"Reports: {output}", flush=True)


if __name__ == "__main__":
    main()
