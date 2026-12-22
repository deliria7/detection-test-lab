from copy import deepcopy
import json
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection_eval.regression import compare_runs, load_run, write_comparison


@pytest.fixture
def run():
    return {"config": {"weights": "weights/a.pt", "confidence": .25, "match_iou": .5,
                       "manifest": "data/manifest.json", "output": "reports/a"},
            "provenance": {"manifest_sha256": "abc", "annotations_sha256": "def", "weights_sha256": "111"},
            "images": [{"image_id": 1}, {"image_id": 2}],
            "predictions": [{"image_id": 1, "category_id": 1, "bbox": [1, 2, 3, 4], "score": .8}],
            "metrics": {"coco": {"map": .5}, "operating_point": {"recall": .7},
                        "scope": {"image_ids": [1, 2], "match_iou": .5, "confidence": .25}}}


def test_identical_is_labeled_consistency_check(run):
    result = compare_runs(run, deepcopy(run))
    assert result["status"] == "PASS"
    assert result["changed_image_count"] == 0
    assert "smoke" in result["interpretation"]


def test_allowed_model_comparison_and_output_paths(run):
    candidate = deepcopy(run)
    candidate["config"].update(weights="weights/b.pt", output="reports/b")
    candidate["provenance"]["weights_sha256"] = "222"
    candidate["predictions"][0]["score"] = .9
    candidate["metrics"]["coco"]["map"] = .495
    result = compare_runs(run, candidate, allow_config_changes=["weights"])
    assert result["status"] == "PASS"
    assert result["changed_image_count"] == 1
    assert result["config_changes"][0]["allowed"]
    assert compare_runs(run, candidate)["status"] == "NOT_COMPARABLE"


@pytest.mark.parametrize("section,key,value", [("coco", "map", .48), ("operating_point", "recall", .67)])
def test_metric_regression_fails_without_tuning(run, section, key, value):
    candidate = deepcopy(run)
    candidate["metrics"][section][key] = value
    assert compare_runs(run, candidate)["status"] == "FAIL"


@pytest.mark.parametrize("case", ["ids", "hash", "scope", "metric", "nonfinite", "provenance", "prediction", "empty_image", "config", "corruption", "provenance_ids", "image_count", "metric_threshold", "weight_hash", "protocol", "missing_predictions"])
def test_incomplete_or_mixed_evidence_rejected(run, case):
    candidate = deepcopy(run)
    if case == "ids": candidate["images"][1]["image_id"] = 3
    elif case == "hash": candidate["provenance"]["annotations_sha256"] = "other"
    elif case == "scope": candidate["metrics"]["scope"]["match_iou"] = .6
    elif case == "metric": del candidate["metrics"]["coco"]["map"]
    elif case == "nonfinite": candidate["metrics"]["coco"]["map"] = float("nan")
    elif case == "provenance": candidate["provenance"] = {}
    elif case == "prediction": candidate["predictions"][0]["image_id"] = 999
    elif case == "empty_image": candidate["images"] = []
    elif case == "config": candidate["config"]["confidence"] = .3
    elif case == "corruption": candidate["metrics"]["robustness"] = {"scenario": "noise"}
    elif case == "provenance_ids": candidate["provenance"]["image_ids"] = [1]
    elif case == "image_count": candidate["metrics"]["scope"]["images"] = 3
    elif case == "metric_threshold": candidate["metrics"]["operating_point"]["confidence"] = .3
    elif case == "weight_hash": candidate["provenance"]["weights_sha256"] = "222"
    elif case == "protocol": candidate["provenance"]["evaluation_protocol"] = "different"
    elif case == "missing_predictions": del candidate["predictions"]
    result = compare_runs(run, candidate)
    assert result["status"] == "NOT_COMPARABLE" and result["errors"]


def test_cannot_whitelist_metric_or_data_change(run):
    for name in ("confidence", "manifest", "evaluation.match_iou", "dataset.annotations"):
        with pytest.raises(ValueError):
            compare_runs(run, run, allow_config_changes=[name])


def test_report_files_and_load_real_run(tmp_path, run):
    folder = tmp_path / "run"
    folder.mkdir()
    for key in ("metrics", "predictions", "config", "provenance", "images"):
        (folder / f"{key}.json").write_text(json.dumps(run[key]), encoding="utf-8")
    actual = load_run(folder)
    result = compare_runs(actual, actual)
    write_comparison(result, tmp_path / "comparison")
    assert (tmp_path / "comparison/comparison.json").is_file()
    assert "PASS" in (tmp_path / "comparison/comparison.md").read_text(encoding="utf-8")
    assert (tmp_path / "comparison/metrics.csv").is_file()
    assert (tmp_path / "comparison/image_differences.csv").is_file()
