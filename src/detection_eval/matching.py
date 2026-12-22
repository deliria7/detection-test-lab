"""Single-threshold, class-aware matching for ordinary (non-crowd) boxes.

This is a lightweight single-image matcher for per-box evidence analysis, not full COCOeval or a mAP calculator.
Coordinates use continuous xyxy geometry: area = (x2 - x1) * (y2 - y1).
The caller must map both inputs into the same class-ID space and remove crowd
annotations; passing an iscrowd=True ground truth raises ValueError.
"""

from math import isfinite
from numbers import Integral, Real
from typing import Any, Sequence


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _box(box: Sequence[float]) -> list[float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("xyxy must contain four coordinates")
    result = [_finite_number(value, "coordinate") for value in box]
    x1, y1, x2, y2 = result
    if x2 <= x1 or y2 <= y1:
        raise ValueError("xyxy must have positive width and height")
    return result


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Return continuous-coordinate IoU; reject nonfinite or zero-area boxes."""
    return _iou(_box(box_a), _box(box_b))


def _prepare(items: list[dict], *, prediction: bool) -> list[dict]:
    id_key = "pred_id" if prediction else "gt_id"
    prepared = []
    seen_ids = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each detection must be a dictionary")
        required = [id_key, "class_id", "xyxy"]
        if prediction:
            required.append("confidence")
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"missing required keys: {missing}")
        identifier = item[id_key]
        if isinstance(identifier, bool) or not isinstance(identifier, (str, Integral)):
            raise ValueError(f"{id_key} must be a string or integer")
        if identifier in seen_ids:
            raise ValueError(f"duplicate {id_key}: {identifier!r}")
        seen_ids.add(identifier)
        class_id = item["class_id"]
        if isinstance(class_id, bool) or not isinstance(class_id, Integral) or class_id < 0:
            raise ValueError("class_id must be a nonnegative integer")
        if not prediction and item.get("iscrowd", False):
            raise ValueError("remove crowd ground truths before matching")
        normalized = {**item, "class_id": int(class_id), "xyxy": _box(item["xyxy"])}
        if prediction:
            confidence = _finite_number(item["confidence"], "confidence")
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be between 0 and 1")
            normalized["confidence"] = confidence
        prepared.append(normalized)
    return prepared


def compare_detections(
    ground_truths: list[dict], predictions: list[dict], iou_threshold: float = 0.5
) -> dict:
    """Greedily match predictions, in stable descending confidence order.

    GT fields: gt_id, class_id, xyxy. Prediction fields: pred_id, class_id,
    confidence, xyxy. IDs must be unique within their respective input list.
    Each prediction takes the highest-IoU unoccupied same-class GT at or above
    the threshold. Equal IoUs prefer GT input order; equal confidence preserves
    prediction input order. Inputs are not mutated.

    Unmatched reasons, in exclusive priority order:
    duplicate (a same-class GT meets the threshold but is already occupied),
    class_error (an other-class GT meets the threshold), localization (some
    same-class overlap exists below threshold), background (otherwise).
    These reasons are geometric hints, not a causal diagnosis of a model.

    predictions contains a record for every prediction, including the best
    same-class GT across ALL GTs, even occupied ones. With no same-class GT,
    best_same_class_gt_id is None and best_same_class_iou is 0.0. Unmatched
    records have matched_gt_id=None and iou=None; matched reason is "matched".
    precision, recall and f1 are 0.0 whenever their denominator is zero.
    """
    threshold = _finite_number(iou_threshold, "iou_threshold")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    gts = _prepare(ground_truths, prediction=False)
    preds = sorted(_prepare(predictions, prediction=True), key=lambda p: -p["confidence"])
    occupied = set()
    matches = []
    records = []

    for pred in preds:
        overlaps = [_iou(pred["xyxy"], gt["xyxy"]) for gt in gts]
        same_class = [i for i, gt in enumerate(gts) if gt["class_id"] == pred["class_id"]]
        best = max(same_class, key=lambda i: overlaps[i], default=None)
        candidates = [i for i in same_class if i not in occupied and overlaps[i] >= threshold]
        matched = max(candidates, key=lambda i: overlaps[i], default=None)
        record = {
            **pred,
            "best_same_class_gt_id": None if best is None else gts[best]["gt_id"],
            "best_same_class_iou": 0.0 if best is None else overlaps[best],
            "matched_gt_id": None,
            "iou": None,
        }
        if matched is not None:
            occupied.add(matched)
            record.update(matched_gt_id=gts[matched]["gt_id"], iou=overlaps[matched], reason="matched")
            matches.append({
                "gt_id": gts[matched]["gt_id"], "pred_id": pred["pred_id"],
                "class_id": pred["class_id"], "iou": overlaps[matched],
                "confidence": pred["confidence"],
            })
        elif any(overlaps[i] >= threshold for i in same_class):
            record["reason"] = "duplicate"
        elif any(overlaps[i] >= threshold for i, gt in enumerate(gts)
                 if gt["class_id"] != pred["class_id"]):
            record["reason"] = "class_error"
        elif any(overlaps[i] > 0.0 for i in same_class):
            record["reason"] = "localization"
        else:
            record["reason"] = "background"
        records.append(record)

    unmatched_predictions = [record for record in records if record["matched_gt_id"] is None]
    unmatched_ground_truths = [gt for i, gt in enumerate(gts) if i not in occupied]
    tp, fp, fn = len(matches), len(unmatched_predictions), len(unmatched_ground_truths)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "iou_threshold": threshold,
        "matches": matches,
        "unmatched_predictions": unmatched_predictions,
        "unmatched_ground_truths": unmatched_ground_truths,
        "predictions": records,
        "metrics": {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1},
    }
