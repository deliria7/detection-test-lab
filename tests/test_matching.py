"""Hand-calculated matching cases, independent of a model or network."""

import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detection_eval import box_iou, compare_detections


def gt(identifier="g1", cls=0, box=(0, 0, 10, 10)):
    return {"gt_id": identifier, "class_id": cls, "xyxy": list(box)}


def pred(identifier="p1", cls=0, confidence=0.9, box=(0, 0, 10, 10)):
    return {"pred_id": identifier, "class_id": cls, "confidence": confidence, "xyxy": list(box)}


@pytest.mark.parametrize("a,b,expected", [
    ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
    ((0, 0, 10, 10), (5, 0, 15, 10), 1 / 3),
    ((0, 0, 10, 10), (0, 0, 5, 10), 0.5),
    ((0, 0, 10, 10), (10, 0, 20, 10), 0.0),
    ((0.5, 0.5, 1.5, 1.5), (1, 0.5, 2, 1.5), 1 / 3),
])
def test_iou_known_geometry(a, b, expected):
    assert box_iou(a, b) == pytest.approx(expected)
    assert box_iou(b, a) == pytest.approx(expected)


def test_class_mismatch_cannot_be_true_positive():
    result = compare_detections([gt(cls=3)], [pred(cls=4)])
    assert result["matches"] == []
    assert result["metrics"] == {"tp": 0, "fp": 1, "fn": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert result["predictions"][0]["reason"] == "class_error"
    assert result["predictions"][0]["best_same_class_gt_id"] is None


def test_confidence_priority_and_one_to_one_duplicate():
    # The low-confidence exact box appears first; the higher-confidence 0.6-IoU
    # box must claim the only GT. The later exact box cannot claim it again.
    result = compare_detections([gt()], [
        pred("low", confidence=0.2),
        pred("high", confidence=0.9, box=(0, 0, 6, 10)),
    ])
    assert [match["pred_id"] for match in result["matches"]] == ["high"]
    assert result["matches"][0]["iou"] == pytest.approx(0.6)
    duplicate = result["unmatched_predictions"][0]
    assert (duplicate["pred_id"], duplicate["reason"]) == ("low", "duplicate")
    assert duplicate["best_same_class_gt_id"] == "g1"
    assert duplicate["best_same_class_iou"] == 1.0
    assert result["metrics"]["precision"] == 0.5
    assert result["metrics"]["recall"] == 1.0
    assert result["metrics"]["f1"] == pytest.approx(2 / 3)


def test_equal_confidence_and_iou_ties_use_input_order():
    result = compare_detections([gt("first"), gt("second")], [pred("p2"), pred("p1")])
    assert [(m["pred_id"], m["gt_id"]) for m in result["matches"]] == [("p2", "first"), ("p1", "second")]


def test_occupied_best_does_not_hide_another_eligible_ground_truth():
    # For p2 the occupied g1 has IoU=1, but unoccupied g2 has IoU=0.6.
    result = compare_detections([gt("g1"), gt("g2", box=(0, 0, 6, 10))], [pred("p1"), pred("p2", confidence=0.8)])
    assert [(m["pred_id"], m["gt_id"]) for m in result["matches"]] == [("p1", "g1"), ("p2", "g2")]
    assert result["predictions"][1]["best_same_class_gt_id"] == "g1"


def test_exact_half_iou_is_included_and_just_below_is_not():
    assert compare_detections([gt()], [pred(box=(0, 0, 5, 10))])["metrics"]["tp"] == 1
    result = compare_detections([gt()], [pred(box=(0, 0, 4.999, 10))])
    assert result["metrics"]["tp"] == 0
    assert result["predictions"][0]["reason"] == "localization"


@pytest.mark.parametrize("gts,preds,counts", [([], [], (0, 0, 0)), ([gt()], [], (0, 0, 1)), ([], [pred()], (0, 1, 0))])
def test_empty_inputs_have_defined_rates(gts, preds, counts):
    result = compare_detections(gts, preds)
    assert tuple(result["metrics"][key] for key in ("tp", "fp", "fn")) == counts
    assert all(result["metrics"][key] == 0.0 for key in ("precision", "recall", "f1"))
    if preds:
        record = result["predictions"][0]
        assert (record["reason"], record["best_same_class_gt_id"], record["best_same_class_iou"]) == ("background", None, 0.0)


def test_background_and_error_reason_priority():
    result = compare_detections(
        [gt("same", box=(8, 0, 18, 10)), gt("other", cls=1)],
        [pred("wrong"), pred("far", box=(50, 50, 60, 60))],
    )
    assert [p["reason"] for p in result["predictions"]] == ["class_error", "background"]
    assert result["predictions"][0]["best_same_class_iou"] == pytest.approx(1 / 9)
    duplicate = compare_detections([gt(), gt("other", cls=1)], [pred("first"), pred("second")])
    assert duplicate["unmatched_predictions"][0]["reason"] == "duplicate"


@pytest.mark.parametrize("bad_box", [
    (0, 0, 0, 10), (0, 0, 10, 0), (10, 0, 0, 10),
    (0, 0, float("nan"), 10), (0, 0, 10, float("inf")),
    (0, 0, 10), (0, 0, "10", 10),
])
def test_invalid_boxes_rejected_for_both_inputs_and_iou(bad_box):
    with pytest.raises(ValueError):
        box_iou(bad_box, (0, 0, 10, 10))
    with pytest.raises(ValueError):
        compare_detections([gt(box=bad_box)], [])
    with pytest.raises(ValueError):
        compare_detections([], [pred(box=bad_box)])


@pytest.mark.parametrize("threshold", [0, -0.1, 1.01, float("nan"), float("inf")])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError):
        compare_detections([], [], threshold)


@pytest.mark.parametrize("confidence", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_confidence_rejected(confidence):
    with pytest.raises(ValueError):
        compare_detections([], [pred(confidence=confidence)])


def test_crowd_and_ambiguous_ids_rejected():
    with pytest.raises(ValueError, match="crowd"):
        compare_detections([{**gt(), "iscrowd": 1}], [])
    with pytest.raises(ValueError, match="duplicate gt_id"):
        compare_detections([gt(), gt()], [])
    with pytest.raises(ValueError, match="duplicate pred_id"):
        compare_detections([], [pred(), pred()])


def test_inputs_remain_unchanged():
    gts, preds = [gt()], [pred("low", confidence=0.1), pred("high")]
    original = copy.deepcopy((gts, preds))
    compare_detections(gts, preds)
    assert (gts, preds) == original
