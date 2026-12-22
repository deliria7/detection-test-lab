"""Frozen-dataset inference and official COCO bbox evaluation.

AP uses all retained scores; the operating point and error records use the
same COCOeval matches/ignore flags at IoU .50, all areas, maxDets=100.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
import copy
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from .inference import NMS_BACKEND, predict_checked

ROOT = Path(__file__).resolve().parents[2]
EVALUATION_PROTOCOL = "coco-bbox-v1:iou=.50:.95/101recall/maxDets=1,10,100;op=.50/all/100;crowd=official"
DEFAULTS = dict(manifest="data/coco_val500/manifest.json",
                annotations="data/coco_val500/annotations/instances_val500.json",
                weights="weights/yolo11n.pt", imgsz=640, inference_confidence=.001,
                operating_confidence=.25, nms_iou=.70, match_iou=.50, max_det=100,
                device=0, quantize=32, rect=False, batch_size=8, output="reports/baseline")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resolve(config, key):
    path = Path(config[key])
    return path if path.is_absolute() else Path(config.get("_root", ROOT)) / path


def load_config(path):
    path = Path(path).resolve()
    config = {**DEFAULTS, **yaml.safe_load(path.read_text(encoding="utf-8"))}
    config.update(_config_path=str(path), _config_sha256=digest(path), _root=str(ROOT))
    if not 0 <= config["inference_confidence"] <= config["operating_confidence"] <= 1:
        raise ValueError("inference_confidence <= operating_confidence, both in [0,1], required")
    if config["match_iou"] != .50 or config["max_det"] != 100:
        raise ValueError("Official operating point is fixed at match_iou=.50 and max_det=100")
    if config["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    return config


def _read_image(path, record):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Frozen image SHA256 mismatch: {path}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (record["height"], record["width"]):
        raise ValueError(f"Frozen image decode/dimensions mismatch: {path}")
    return image


def load_dataset(config):
    manifest_path, annotations_path = resolve(config, "manifest"), resolve(config, "annotations")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    if digest(annotations_path) != manifest["subset_annotations_sha256"]:
        raise ValueError("Frozen annotation SHA256 mismatch")
    records = manifest["images"]
    ids = [r["image_id"] for r in records]
    if ids != manifest["image_ids"] or len(ids) != len(set(ids)) or len(ids) != manifest["size"]:
        raise ValueError("Manifest image IDs/count are inconsistent")
    by_id = {r["id"]: r for r in coco["images"]}
    if set(ids) != set(by_id):
        raise ValueError("Manifest/COCO image IDs differ")
    mapping = manifest["category_mapping"]
    categories = {r["id"]: r["name"] for r in coco["categories"]}
    if {r["coco_category_id"]: r["name"] for r in mapping} != categories:
        raise ValueError("Manifest/COCO categories differ")
    if sorted(r["yolo_class_id"] for r in mapping) != list(range(len(categories))):
        raise ValueError("YOLO class IDs must be unique and contiguous")
    image_dir = manifest_path.parent / "images/val"
    for record in records:
        row = by_id[record["image_id"]]
        if any(record[k] != row[k] for k in ("file_name", "width", "height")):
            raise ValueError("Manifest/COCO image metadata differ")
        _read_image(image_dir / record["file_name"], record)
    return dict(manifest=manifest, coco=coco, records=records, image_dir=image_dir, category_mapping=mapping)


def run_inference(config, records=None, transform=None, output_dir=None):
    """Infer local weights only; transform(image_bgr, record) must retain shape."""
    import torch
    from ultralytics import YOLO
    dataset = load_dataset(config)
    chosen = dataset["records"] if records is None else list(records)
    frozen = {r["image_id"]: r for r in dataset["records"]}
    ids = [r["image_id"] for r in chosen]
    if len(ids) != len(set(ids)) or any(r != frozen.get(r["image_id"]) for r in chosen):
        raise ValueError("Inference records must be unique frozen manifest records")
    weights = resolve(config, "weights")
    if not weights.is_file():
        raise FileNotFoundError(f"Local weights required; no implicit download: {weights}")
    model = YOLO(str(weights), task="detect")
    mapping = {r["yolo_class_id"]: r for r in dataset["category_mapping"]}
    if any(model.names[k] != r["name"] for k, r in mapping.items()):
        raise ValueError("Model class names differ from frozen category mapping")
    predictions, batch_timings = [], []
    started = time.perf_counter()
    for offset in range(0, len(chosen), config["batch_size"]):
        batch = chosen[offset:offset + config["batch_size"]]
        images = []
        for record in batch:
            image = _read_image(dataset["image_dir"] / record["file_name"], record)
            if transform is not None:
                changed = transform(image.copy(), record)
                if not isinstance(changed, np.ndarray) or changed.shape != image.shape or changed.dtype != np.uint8:
                    raise ValueError("transform must return uint8 BGR with unchanged dimensions")
                image = changed
            images.append(image)
        batch_start = time.perf_counter()
        results = predict_checked(model, image_ids=[r["image_id"] for r in batch], source=images, imgsz=config["imgsz"], conf=config["inference_confidence"],
                                iou=config["nms_iou"], max_det=config["max_det"], device=config["device"],
                                quantize=config["quantize"], rect=config["rect"], agnostic_nms=False,
                                save=False, verbose=False)
        batch_timings.append((time.perf_counter() - batch_start) * 1000)
        if len(results) != len(batch):
            raise ValueError("Model returned wrong number of image results")
        for result, record in zip(results, batch):
            if tuple(result.orig_shape) != (record["height"], record["width"]):
                raise ValueError("Prediction original shape mismatch")
            for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.int().cpu().tolist()):
                x1, y1, x2, y2 = box
                predictions.append(dict(image_id=record["image_id"], category_id=mapping[cls]["coco_category_id"],
                                        bbox=[x1, y1, x2-x1, y2-y1], score=score))
        if (offset // config["batch_size"]) % 4 == 0 or offset+len(batch) == len(chosen):
            print(f"Inference {min(offset + len(batch), len(chosen))}/{len(chosen)}", flush=True)
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    provenance = dict(weights=str(weights), weights_sha256=digest(weights), evaluation_protocol=EVALUATION_PROTOCOL,
                      manifest_sha256=digest(resolve(config, "manifest")),
                      annotations_sha256=digest(resolve(config, "annotations")),
                      effective_config_sha256=hashlib.sha256(canonical).hexdigest(),
                      versions={p: importlib.metadata.version(p) for p in ("torch", "torchvision", "ultralytics", "opencv-python", "pycocotools")},
                      nms_backend=NMS_BACKEND,
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      image_ids=ids, transform_applied=transform is not None,
                      elapsed_seconds=time.perf_counter()-started, batch_call_ms=batch_timings,
                      timing_note="Includes setup/warmup and Python overhead; not a service performance benchmark.")
    report = dict(predictions=predictions, images=chosen, provenance=provenance, config=config)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "predictions.json", predictions)
        write_json(output / "inference.json", {k:v for k,v in report.items() if k != "predictions"})
        write_json(output / "provenance.json", provenance)
        (output / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        if config.get("_config_path"):
            (output / "config.original.yaml").write_bytes(Path(config["_config_path"]).read_bytes())
    return report


def _mean_valid(values):
    values = np.asarray(values)
    values = values[values > -1]
    return float(np.mean(values)) if values.size else None


def _counts(tp, fp, fn, ignored=0):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), ignored_predictions=int(ignored),
                precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)


def _iou_xywh(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    intersection = max(0, min(ax+aw, bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return intersection/(aw*ah+bw*bh-intersection) if aw*ah+bw*bh-intersection else 0.


def _error_hint(annotation, others, kind):
    """Geometry only; lack of annotated overlap never proves no real object."""
    overlaps = [(a, _iou_xywh(annotation["bbox"], a["bbox"])) for a in others if not a.get("iscrowd", 0)]
    same = [v for a,v in overlaps if a["category_id"] == annotation["category_id"]]
    other = [v for a,v in overlaps if a["category_id"] != annotation["category_id"]]
    best_same, best_other = max(same, default=0.), max(other, default=0.)
    if best_same >= .50:
        hint = "duplicate_or_competing_detection" if kind == "FP" else "same_class_candidate_present"
    elif best_other >= .50:
        hint = "class_confusion_overlap"
    elif best_same > 0:
        hint = "localization_overlap"
    else:
        hint = "no_annotated_overlap" if kind == "FP" else "no_same_class_overlap"
    return hint, best_same, best_other


def evaluate_predictions(coco_dict, predictions, image_ids=None, confidence=.25, match_iou=.50, max_det=100):
    """Return official COCO metrics and exact thresholded COCOeval error rows."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0,1]")
    if match_iou != .50 or max_det != 100:
        raise ValueError("This protocol fixes the operating point at match_iou=.50/max_det=100")
    selected = sorted({r["id"] for r in coco_dict["images"]} if image_ids is None else set(image_ids))
    selected_set = set(selected)
    all_ids = {r["id"] for r in coco_dict["images"]}
    category_ids = {c["id"] for c in coco_dict["categories"]}
    if not set(selected) <= all_ids or not selected:
        raise ValueError("image_ids must select at least one known image")
    retained = []
    for pred in predictions:
        if pred["image_id"] not in all_ids or pred["category_id"] not in category_ids:
            raise ValueError("Prediction references unknown image/category")
        if len(pred["bbox"]) != 4 or not np.isfinite([*pred["bbox"], pred["score"]]).all() or min(pred["bbox"][2:]) <= 0 or not 0 <= pred["score"] <= 1:
            raise ValueError("Predictions require finite positive xywh and scores in [0,1]")
        if pred["image_id"] in selected_set:
            retained.append(copy.deepcopy(pred))
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(coco_dict)
        gt.createIndex()
        if retained:
            dt = gt.loadRes(retained)
        else:
            dt = COCO()
            dt.dataset = dict(images=copy.deepcopy(coco_dict["images"]), categories=copy.deepcopy(coco_dict["categories"]), annotations=[])
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = selected
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    metric_names = {"map":0,"map50":1,"map75":2,"map_small":3,"map_medium":4,"map_large":5,"ar100":8}
    coco = {k: float(stats[i]) if stats[i] >= 0 else None for k,i in metric_names.items()}
    names = {r["id"]:r["name"] for r in coco_dict["categories"]}
    images = {r["id"]:r for r in coco_dict["images"]}
    gts_by_image, dts_by_image = defaultdict(list), defaultdict(list)
    for ann in gt.anns.values():
        gts_by_image[ann["image_id"]].append(ann)
    for ann in dt.anns.values():
        if ann["score"] >= confidence:
            dts_by_image[ann["image_id"]].append(ann)
    counters = defaultdict(lambda:[0,0,0,0])
    errors = []
    t = int(np.where(np.isclose(evaluator.params.iouThrs, .50))[0][0])
    for row in evaluator.evalImgs:
        if row is None or row["aRng"] != evaluator.params.areaRng[0] or row["maxDet"] != 100:
            continue
        image_id, category_id = int(row["image_id"]), int(row["category_id"])
        active = {d for d,s in zip(row["dtIds"],row["dtScores"]) if s >= confidence}
        for i,d in enumerate(row["dtIds"]):
            d = int(d)
            if d not in active:
                continue
            if row["dtIgnore"][t,i]:
                counters[category_id][3] += 1
            elif row["dtMatches"][t,i] > 0:
                counters[category_id][0] += 1
            else:
                counters[category_id][1] += 1
                ann = dt.anns[d]
                hint,same,other = _error_hint(ann,gts_by_image[image_id],"FP")
                errors.append(dict(kind="FP", image_id=image_id, file_name=images[image_id]["file_name"],
                                   category_id=category_id, name=names[category_id], detection_id=d, gt_id=None,
                                   score=ann["score"], bbox=ann["bbox"], hint=hint, best_same_class_iou=same, best_other_class_iou=other))
        for i,g in enumerate(row["gtIds"]):
            g = int(g)
            if not row["gtIgnore"][i] and row["gtMatches"][t,i] not in active:
                counters[category_id][2] += 1
                ann = gt.anns[g]
                hint,same,other = _error_hint(ann,dts_by_image[image_id],"FN")
                errors.append(dict(kind="FN", image_id=image_id, file_name=images[image_id]["file_name"],
                                   category_id=category_id, name=names[category_id], detection_id=None, gt_id=g,
                                   score=None, bbox=ann["bbox"], hint=hint, best_same_class_iou=same, best_other_class_iou=other))
    precision = evaluator.eval["precision"]
    per_class = []
    for k, category_id in enumerate(evaluator.params.catIds):
        category_id = int(category_id)
        support = sum(a["image_id"] in selected_set and not a.get("iscrowd",0) and a["category_id"] == category_id for a in coco_dict["annotations"])
        per_class.append(dict(category_id=category_id, name=names[category_id], gt_count=support,
                              map=_mean_valid(precision[:,:,k,0,2]), map50=_mean_valid(precision[t,:,k,0,2]),
                              **_counts(*counters[category_id])))
    total = np.asarray(list(counters.values()),dtype=np.int64).sum(axis=0) if counters else [0,0,0,0]
    operating = dict(confidence=confidence, iou=.50, max_dets=100, **_counts(*map(int,total)))
    return dict(coco=coco, operating_point=operating, per_class=per_class, bad_cases=errors,
                scope=dict(evaluator="pycocotools.COCOeval bbox", evaluation_protocol=EVALUATION_PROTOCOL, images=len(selected),
                           categories=len(category_ids), categories_with_non_crowd_gt=sum(r["gt_count"]>0 for r in per_class),
                           ap="IoU .50:.95, 101 recall points; absent-GT entries (-1) excluded from averages",
                           operating_point="COCOeval IoU=.50, area=all, maxDets=100; score>=confidence; official crowd/ignore flags",
                           bad_case_hints="Geometry hints only. no_annotated_overlap does not establish absence of a real object."))


def write_evaluation_outputs(output, metrics, inference, dataset, visual_limit=12):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", {**metrics, "provenance":inference["provenance"], "config":inference["config"]})
    for name, rows in (("per_class",metrics["per_class"]),("bad_cases",metrics["bad_cases"])):
        fields = list(rows[0]) if rows else ["kind","image_id","category_id","bbox","hint"]
        with (output / f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})
    grouped = defaultdict(list)
    for row in metrics["bad_cases"]:
        grouped[row["image_id"]].append(row)
    visual = output / "bad_case_previews"
    visual.mkdir(exist_ok=True)
    index = []
    for image_id, rows in list(grouped.items())[:visual_limit]:
        image = cv2.imdecode(np.frombuffer((dataset["image_dir"] / rows[0]["file_name"]).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        for row in rows:
            x,y,w,h = row["bbox"]
            x1,y1,x2,y2 = map(round,(x,y,x+w,y+h))
            color = (40,40,240) if row["kind"] == "FP" else (0,180,255)
            cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
            cv2.putText(image,f"{row['kind']} {row['name']}",(max(0,x1),max(12,y1)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Bad-case preview encoding failed")
        file = f"{image_id:012d}.jpg"
        (visual / file).write_bytes(encoded.tobytes())
        index.append(dict(image_id=image_id,file=file,errors=len(rows)))
    write_json(visual / "index.json", index)
