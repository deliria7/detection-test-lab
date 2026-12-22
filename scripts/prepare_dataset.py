"""Freeze and audit a COCO validation subset; this script does no model work."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from urllib.request import Request, urlopen

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGE_BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
BBOX_EPSILON_PX = 0.05


class DatasetError(ValueError):
    """An actionable dataset integrity or preparation failure."""


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_images(images: list[dict], size: int, seed: int) -> list[dict]:
    if not 1 <= size <= len(images):
        raise DatasetError(f"样本数 size={size} 必须在 1 到 {len(images)} 之间。")
    ordered = sorted(images, key=lambda image: image["id"])
    return sorted(random.Random(seed).sample(ordered, size), key=lambda image: image["id"])


def build_category_mapping(categories: list[dict]) -> list[dict]:
    ids = [category["id"] for category in categories]
    if len(ids) != len(set(ids)) or not ids:
        raise DatasetError("类别 ID 必须唯一且不能为空。")
    return [
        {"coco_category_id": category["id"], "yolo_class_id": index, "name": category["name"]}
        for index, category in enumerate(sorted(categories, key=lambda item: item["id"]))
    ]


def bbox_to_yolo(bbox: list, width: int, height: int,
                 epsilon: float = BBOX_EPSILON_PX) -> tuple[tuple[float, ...], bool]:
    """Reject invalid boxes; explicitly flag corrections within rounding tolerance."""
    if len(bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox):
        raise DatasetError(f"bbox 必须是四个有限数值，实际为 {bbox!r}。")
    x, y, box_width, box_height = map(float, bbox)
    if width <= 0 or height <= 0 or box_width <= 0 or box_height <= 0:
        raise DatasetError(f"图像尺寸和 bbox 宽高必须为正，实际 bbox={bbox!r}。")
    right, bottom = x + box_width, y + box_height
    if x < -epsilon or y < -epsilon or right > width + epsilon or bottom > height + epsilon:
        raise DatasetError(f"bbox={bbox!r} 超出图像 {width}x{height}，容差 {epsilon} 像素。")
    corrected = x < 0 or y < 0 or right > width or bottom > height
    x, y, right, bottom = max(0.0, x), max(0.0, y), min(float(width), right), min(float(height), bottom)
    if right <= x or bottom <= y:
        raise DatasetError("bbox 在容差修正后没有有效面积。")
    return (((x + right) / (2 * width), (y + bottom) / (2 * height),
             (right - x) / width, (bottom - y) / height), corrected)


def validate_metadata(coco: dict) -> tuple[list[dict], dict[int, list[dict]]]:
    images, annotations, categories = coco["images"], coco["annotations"], coco["categories"]
    image_ids = [image["id"] for image in images]
    file_names = [image["file_name"] for image in images]
    if len(image_ids) != len(set(image_ids)) or len(file_names) != len(set(file_names)):
        raise DatasetError("COCO images 中存在重复 image id 或文件名。")
    for image in images:
        name = image["file_name"]
        if Path(name).name != name or "/" in name or "\\" in name or not name.lower().endswith(".jpg"):
            raise DatasetError(f"非法图像文件名：{name!r}。")
        if not all(isinstance(image[key], int) and image[key] > 0 for key in ("width", "height")):
            raise DatasetError(f"图像 {image['id']} 的宽高必须为正整数。")
    mapping = build_category_mapping(categories)
    category_ids = {row["coco_category_id"] for row in mapping}
    by_image: dict[int, list[dict]] = {image_id: [] for image_id in image_ids}
    annotation_ids, annotation_signatures = set(), set()
    for annotation in annotations:
        annotation_id = annotation["id"]
        if annotation_id in annotation_ids:
            raise DatasetError(f"重复 annotation id：{annotation_id}。")
        annotation_ids.add(annotation_id)
        if annotation["image_id"] not in by_image:
            raise DatasetError(f"annotation {annotation_id} 引用了未知 image id。")
        if annotation["category_id"] not in category_ids:
            raise DatasetError(f"annotation {annotation_id} 引用了未知 category id。")
        if annotation.get("iscrowd", 0) not in (0, 1):
            raise DatasetError(f"annotation {annotation_id} 的 iscrowd 必须为 0 或 1。")
        signature = (annotation["image_id"], annotation["category_id"],
                     tuple(annotation["bbox"]), annotation.get("iscrowd", 0))
        if signature in annotation_signatures:
            raise DatasetError(f"重复图像/类别/bbox/crowd 标注：annotation {annotation_id}。")
        annotation_signatures.add(signature)
        by_image[annotation["image_id"]].append(annotation)
    return mapping, by_image


def decoded_image(path: Path, expected: dict) -> np.ndarray:
    try:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as exc:
        raise DatasetError(f"图像无法读取：{path.name}，{exc}") from exc
    if image is None:
        raise DatasetError(f"图像解码失败：{path.name}。")
    actual = (image.shape[1], image.shape[0])
    expected_size = (expected["width"], expected["height"])
    if actual != expected_size:
        raise DatasetError(f"{path.name} 实际尺寸 {actual} 与标注 {expected_size} 不一致。")
    return image


def obtain_image(metadata: dict, destination: Path, image_dir: Path | None) -> dict:
    file_name = metadata["file_name"]
    url = IMAGE_BASE_URL + file_name
    was_valid, repaired = False, False
    if destination.exists():
        try:
            decoded_image(destination, metadata)
            was_valid = True
        except DatasetError:
            repaired = True
    if not was_valid:
        temp = destination.with_suffix(".jpg.part")
        try:
            if image_dir is not None:
                shutil.copyfile(image_dir / file_name, temp)
                decoded_image(temp, metadata)
                temp.replace(destination)
            else:
                last_error = None
                for attempt in range(3):
                    try:
                        request = Request(url, headers={"User-Agent": "coco-validation-dataset-preparation/1.0"})
                        with urlopen(request, timeout=30) as response, temp.open("wb") as handle:
                            if response.status != 200:
                                raise DatasetError(f"HTTP {response.status}: {url}")
                            shutil.copyfileobj(response, handle)
                        decoded_image(temp, metadata)
                        temp.replace(destination)
                        last_error = None
                        break
                    except (OSError, DatasetError, cv2.error) as exc:
                        last_error = exc
                        if attempt < 2:
                            time.sleep(attempt + 1)
                if last_error is not None:
                    raise DatasetError(f"{file_name} 下载/校验失败（已尝试3次）：{last_error}")
        finally:
            temp.unlink(missing_ok=True)
    return {"image_id": metadata["id"], "file_name": file_name, "width": metadata["width"],
            "height": metadata["height"], "sha256": sha256(destination), "source_url": url,
            "reused_existing": was_valid, "repaired_corrupt_existing": repaired}


def make_preview(selected: list[dict], by_image: dict, images_dir: Path, output: Path) -> None:
    tiles = []
    for metadata in selected[:6]:
        image = decoded_image(images_dir / metadata["file_name"], metadata)
        scale = min(320 / image.shape[1], 220 / image.shape[0])
        resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
        tile = np.full((250, 340, 3), 245, dtype=np.uint8)
        tile[25:25 + resized.shape[0], 10:10 + resized.shape[1]] = resized
        cv2.putText(tile, metadata["file_name"], (10, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1)
        for annotation in by_image[metadata["id"]]:
            if annotation.get("iscrowd", 0):
                continue
            box, _ = bbox_to_yolo(annotation["bbox"], metadata["width"], metadata["height"])
            cx, cy, bw, bh = box
            left, top = round((cx - bw / 2) * resized.shape[1]) + 10, round((cy - bh / 2) * resized.shape[0]) + 25
            right, bottom = round((cx + bw / 2) * resized.shape[1]) + 10, round((cy + bh / 2) * resized.shape[0]) + 25
            cv2.rectangle(tile, (left, top), (right, bottom), (30, 160, 20), 1)
            cv2.putText(tile, str(annotation["category_id"]), (left, max(30, top)),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, (10, 80, 5), 1)
        tiles.append(tile)
    while len(tiles) < 6:
        tiles.append(np.full((250, 340, 3), 245, dtype=np.uint8))
    canvas = np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:6])))
    success, encoded = cv2.imencode(".jpg", canvas)
    if not success:
        raise DatasetError("缩略图编码失败。")
    output.write_bytes(encoded.tobytes())


def prepare(args: argparse.Namespace) -> dict:
    output, report_dir = Path(args.output).resolve(), Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    audit = {"passed": False, "errors": [], "warnings": [], "seed": args.seed,
             "requested_images": args.size, "bbox_epsilon_px": BBOX_EPSILON_PX,
             "scope": "dataset preparation only; no training, inference or model evaluation",
             "split_policy": "Validation only. train is null; do not train on this subset, and do not claim an independent train/val split.",
             "label_policy": "YOLO labels exclude iscrowd=1; original COCO annotations preserve crowd and area. YOLO metrics are not equivalent to COCOeval."}
    try:
        annotations_path = Path(args.annotations).resolve()
        coco = json.loads(annotations_path.read_text(encoding="utf-8"))
        mapping, by_image = validate_metadata(coco)
        selected = select_images(coco["images"], args.size, args.seed)
        source_hash = sha256(annotations_path)
        selection = {"size": args.size, "seed": args.seed, "annotation_sha256": source_hash,
                     "image_ids": [image["id"] for image in selected], "category_mapping": mapping}
        output.mkdir(parents=True, exist_ok=True)
        selection_path = output / "selection.json"
        if selection_path.exists() and json.loads(selection_path.read_text(encoding="utf-8")) != selection:
            raise DatasetError("已有 selection.json 与本次 size/seed/标注来源/类别不一致。请保留固定样本，或用 --output 指定新目录。")
        if not selection_path.exists() and (output / "manifest.json").exists():
            raise DatasetError("已有 manifest.json 但缺少 selection.json，无法安全确认固定样本；请使用新输出目录。")
        write_json(selection_path, selection)
        class_map = {row["coco_category_id"]: row["yolo_class_id"] for row in mapping}
        label_texts, selected_annotations = {}, []
        counts = {"coco_annotations": 0, "yolo_annotations": 0, "crowd_annotations_excluded_from_yolo": 0,
                  "bbox_within_tolerance_corrected_for_yolo": 0, "images_without_yolo_objects": 0}
        tolerance_examples, covered, yolo_covered = [], set(), set()
        for metadata in selected:
            lines = []
            for annotation in sorted(by_image[metadata["id"]], key=lambda item: item["id"]):
                try:
                    box, corrected = bbox_to_yolo(annotation["bbox"], metadata["width"], metadata["height"])
                except DatasetError as exc:
                    raise DatasetError(f"annotation {annotation['id']}：{exc}") from exc
                selected_annotations.append(annotation)
                counts["coco_annotations"] += 1
                covered.add(annotation["category_id"])
                if annotation.get("iscrowd", 0):
                    counts["crowd_annotations_excluded_from_yolo"] += 1
                    continue
                if corrected:
                    counts["bbox_within_tolerance_corrected_for_yolo"] += 1
                    if len(tolerance_examples) < 20:
                        tolerance_examples.append({"annotation_id": annotation["id"], "bbox": annotation["bbox"],
                                                   "image_width": metadata["width"], "image_height": metadata["height"]})
                lines.append(str(class_map[annotation["category_id"]]) + " " + " ".join(f"{value:.10f}" for value in box))
                yolo_covered.add(annotation["category_id"])
                counts["yolo_annotations"] += 1
            counts["images_without_yolo_objects"] += not lines
            label_texts[Path(metadata["file_name"]).stem + ".txt"] = "\n".join(lines) + ("\n" if lines else "")
        audit.update(counts)
        audit.update({"defined_category_count": len(mapping), "covered_coco_category_count": len(covered),
                      "covered_yolo_category_count": len(yolo_covered), "covered_coco_category_ids": sorted(covered),
                      "covered_yolo_category_ids": sorted(yolo_covered), "category_mapping": mapping,
                      "tolerance_correction_examples": tolerance_examples})
        if counts["bbox_within_tolerance_corrected_for_yolo"]:
            audit["warnings"].append("存在容差内边界修正，仅 YOLO 标签修正；COCO 原始 bbox/area 保留，详见计数与样例。")
        images_dir, labels_dir = output / "images/val", output / "labels/val"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        expected_images = {image["file_name"] for image in selected}
        extras = sorted(path.name for path in images_dir.iterdir() if path.is_file() and path.name not in expected_images)
        expected_labels = set(label_texts)
        extra_labels = sorted(path.name for path in labels_dir.iterdir() if path.is_file() and path.name not in expected_labels)
        if extras or extra_labels:
            raise DatasetError(f"输出目录包含不属于固定样本的文件：images={extras[:5]}，labels={extra_labels[:5]}。请使用干净目录。")
        records, failures = [], []
        image_dir = Path(args.image_dir).resolve() if args.image_dir else None
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(obtain_image, image, images_dir / image["file_name"], image_dir): image for image in selected}
            for completed, future in enumerate(as_completed(futures), start=1):
                try:
                    records.append(future.result())
                except Exception as exc:
                    failures.append(f"{futures[future]['file_name']}: {exc}")
                if completed % 50 == 0 or completed == len(selected):
                    print(f"图片准备 {completed}/{len(selected)}：成功 {len(records)}，失败 {len(failures)}", flush=True)
        audit["validated_image_count"] = len(records)
        if failures:
            audit["errors"].extend(sorted(failures))
            raise DatasetError(f"{len(failures)} 张图片准备失败；未认定数据集完成。")
        for name, text in label_texts.items():
            (labels_dir / name).write_text(text, encoding="utf-8")
        subset = {key: coco[key] for key in ("info", "licenses") if key in coco}
        subset.update({"images": selected, "annotations": selected_annotations, "categories": coco["categories"]})
        subset_path = output / f"annotations/instances_val{args.size}.json"
        write_json(subset_path, subset)
        names = {row["yolo_class_id"]: row["name"] for row in mapping}
        yaml_text = ("# Validation only: no training and no train/val split claim.\n"
                     "# Ultralytics requires the train key; null means there is no training data.\n"
                     "# YOLO excludes crowd; metrics do not equal original COCOeval.\n"
                     f"path: {json.dumps(output.as_posix(), ensure_ascii=False)}\ntrain: null\nval: images/val\n"
                     f"names: {json.dumps(names, ensure_ascii=False)}\n")
        (output / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
        records.sort(key=lambda row: row["image_id"])
        audit.update({"validated_label_file_count": len(label_texts), "unique_image_ids": len(expected_images),
                      "invalid_bbox_count": 0, "unknown_image_or_category_reference_count": 0,
                      "duplicate_image_or_annotation_count": 0,
                      "reused_existing_images": sum(row["reused_existing"] for row in records),
                      "repaired_corrupt_existing_images": sum(row["repaired_corrupt_existing"] for row in records)})
        make_preview(selected, by_image, images_dir, report_dir / "dataset_preview.jpg")
        audit["passed"] = True
        write_json(output / "manifest.json", {**selection, "annotation_source_url": ANNOTATIONS_URL,
                   "annotation_source_file": str(annotations_path), "image_source_base_url": IMAGE_BASE_URL,
                   "local_image_source": str(image_dir) if image_dir else None,
                   "images": records, "subset_annotations_sha256": sha256(subset_path),
                   "audit": audit})
    except (DatasetError, OSError, KeyError, TypeError, ValueError, cv2.error) as exc:
        audit["passed"] = False
        audit["errors"].append(str(exc))
    write_json(report_dir / "dataset_audit.json", audit)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=PROJECT_ROOT / "data/raw/instances_val2017.json",
                        help="官方 COCO instances JSON，本脚本不下载大型标注压缩包。")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/coco_val500")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-dir", type=Path, help="从本地目录复制图片（离线验证时使用，不联网）。")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须为正整数")
    audit = prepare(args)
    print(json.dumps({key: audit.get(key) for key in ("passed", "validated_image_count", "yolo_annotations", "errors", "warnings")}, ensure_ascii=False, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
