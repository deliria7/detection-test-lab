"""Run fixed image-only corruptions against a fresh same-subset clean control."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache" / "ultralytics")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

import cv2
import yaml
from detection_eval.robustness import derived_seed, image_id, make_transform, metric_delta, select_records


def save_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main():
    from detection_eval.evaluation import load_config, load_dataset, run_inference, evaluate_predictions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/robustness.yaml")
    parser.add_argument("--sample-size", type=int, help="Override before running; always recorded")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.sample_size is not None:
        settings["sample_size"] = args.sample_size
    scenarios = settings["scenarios"]
    if not scenarios or scenarios[0] != "clean" or len(set(scenarios)) != len(scenarios):
        raise ValueError("scenarios must be unique and start with clean")
    if not set(scenarios) <= {"clean", "brightness", "noise", "blur"}:
        raise ValueError("unknown corruption scenario")
    config_path = Path(settings["evaluation_config"])
    config = load_config(config_path if config_path.is_absolute() else ROOT / config_path)
    dataset = load_dataset(config)
    records = select_records(dataset["records"], settings["sample_size"])
    ids = [image_id(record) for record in records]
    output = args.output or Path(settings["output"])
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "robustness_config.json", settings)
    samples = [{"image_id": image_id(record), "file_name": record["file_name"],
                "source_sha256": record.get("sha256"),
                "noise_seed": derived_seed(settings["seed"], image_id(record))} for record in records]
    selection = {"selection": "ascending image_id, first N of the original fixed manifest",
                 "source_size": len(dataset["records"]), "sample_size": len(records),
                 "seed": settings["seed"], "samples": samples,
                 "image_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    save_json(output / "samples.json", selection)
    summaries, rows = {}, []
    for scenario in scenarios:
        scenario_dir = output / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        transform = make_transform(scenario, settings)
        inference = run_inference(config, records=records, transform=transform, output_dir=scenario_dir)
        actual_ids = [image_id(record) for record in inference["images"]]
        if sorted(actual_ids) != ids:
            raise ValueError(f"inference image scope differs in {scenario}")
        metrics = evaluate_predictions(dataset["coco"], inference["predictions"], image_ids=ids,
                                       confidence=float(config.get("operating_confidence", .25)),
                                       match_iou=float(config.get("match_iou", .5)),
                                       max_det=int(config.get("max_det", 100)))
        metrics["config"] = inference["config"]
        metrics["provenance"] = inference["provenance"]
        metrics["robustness"] = {"scenario": scenario, "settings": settings, "selection": selection}
        save_json(scenario_dir / "metrics.json", metrics)
        summaries[scenario] = metrics
        delta = metric_delta(summaries["clean"], metrics)
        for section in ("coco", "operating_point"):
            for key, value in metrics[section].items():
                if isinstance(value, (int, float)) and key in delta[section]:
                    rows.append({"scenario": scenario, "metric": f"{section}.{key}",
                                 "value": value, "delta_from_clean": delta[section][key]})
        examples = scenario_dir / "examples"
        examples.mkdir(exist_ok=True)
        for record in records[:settings.get("example_count", 3)]:
            image_path = dataset["image_dir"] / record["file_name"]
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"cannot read {image_path}")
            corrupted = transform(image, record)
            if not cv2.imwrite(str(examples / record["file_name"]), corrupted):
                raise OSError(f"cannot save example {record['file_name']}")
        print(f"{scenario}: {len(records)} images, mAP={metrics['coco']['map']:.6f}", flush=True)
    summary = {"selection": selection, "settings": settings,
               "scenarios": {name: {"coco": metrics["coco"], "operating_point": metrics["operating_point"],
                                    "delta_from_clean": metric_delta(summaries["clean"], metrics)}
                             for name, metrics in summaries.items()}}
    save_json(output / "summary.json", summary)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scenario", "metric", "value", "delta_from_clean"])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Robustness evaluation", "", f"Fixed {len(records)}-image subset, seed {settings['seed']}; original pixel coordinates preserved.",
             "Fresh clean control and all corruptions use exactly the same image IDs, model and metric settings.", "",
             "| Scenario | mAP | Delta mAP | Recall | Delta recall |", "|---|---:|---:|---:|---:|"]
    for name, item in summary["scenarios"].items():
        lines.append(f"| {name} | {item['coco']['map']:.6f} | {item['delta_from_clean']['coco']['map']:+.6f} | "
                     f"{item['operating_point']['recall']:.6f} | {item['delta_from_clean']['operating_point']['recall']:+.6f} |")
    lines.extend(["", "These deterministic corruptions measure the configured stress cases on this subset; they do not establish robustness to every real-world condition."])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "summary.md")


if __name__ == "__main__":
    main()
