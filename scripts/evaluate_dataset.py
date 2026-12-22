"""Batch inference and official COCO evaluation of the frozen validation set."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT / ".cache/matplotlib"))
sys.path.insert(0,str(ROOT / "src"))

from detection_eval.evaluation import load_config, load_dataset, run_inference, evaluate_predictions, resolve, write_evaluation_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT / "configs/evaluation.yaml")
    parser.add_argument("--limit",type=int,help="Smoke run only; not the 500-image baseline")
    parser.add_argument("--output",type=str,help="Override output directory (absolute or project-relative)")
    parser.add_argument("--weights",type=str,help="Override local weights (absolute or project-relative)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output:
        config["output"] = args.output
    if args.weights:
        config["weights"] = args.weights
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    dataset = load_dataset(config)
    records = dataset["records"] if args.limit is None else dataset["records"][:args.limit]
    output = resolve(config,"output")
    if args.limit is not None:
        output = output / f"smoke_{args.limit}"
    inference = run_inference(config,records=records,output_dir=output)
    metrics = evaluate_predictions(dataset["coco"],inference["predictions"],
                                   image_ids=[r["image_id"] for r in records],confidence=config["operating_confidence"])
    write_evaluation_outputs(output,metrics,inference,dataset)
    print(json.dumps(dict(coco=metrics["coco"],operating_point=metrics["operating_point"],scope=metrics["scope"],output=str(output)),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
