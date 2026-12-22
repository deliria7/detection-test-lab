"""Read one frozen sample and explain its YOLO labels without running a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    data = ROOT / "data" / "coco_val500"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    images = manifest["images"]
    if not 0 <= args.index < len(images):
        parser.error(f"--index must be between 0 and {len(images) - 1}")
    image = images[args.index]
    mapping = {row["yolo_class_id"]: row for row in manifest["category_mapping"]}
    labels_path = data / "labels" / "val" / (Path(image["file_name"]).stem + ".txt")
    lines = labels_path.read_text(encoding="utf-8").splitlines()
    examples = []
    for line in lines[:5]:
        fields = line.split()
        class_id = int(fields[0])
        coords = [float(value) for value in fields[1:]]
        examples.append({"raw_yolo_line": line, "yolo_class_id": class_id,
                         "coco_category_id": mapping[class_id]["coco_category_id"],
                         "name": mapping[class_id]["name"],
                         "normalized_center_x_center_y_width_height": coords})
    print(json.dumps({"sample_index": args.index, "image": image,
                      "image_path": str(data / "images" / "val" / image["file_name"]),
                      "label_path": str(labels_path), "label_count": len(lines),
                      "first_five_labels": examples}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
