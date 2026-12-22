"""Small official-COCO fixtures; no model download or GPU required."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from detection_eval.evaluation import evaluate_predictions, write_evaluation_outputs


def fixture():
    return dict(images=[dict(id=1,file_name="one.jpg",width=100,height=100)],
                categories=[dict(id=1,name="one"),dict(id=3,name="absent")],
                annotations=[dict(id=1,image_id=1,category_id=1,bbox=[10,10,20,20],area=400,iscrowd=0)])


def prediction(category=1,score=.9,bbox=None):
    return dict(image_id=1,category_id=category,score=score,bbox=bbox or [10,10,20,20])


class EvaluationTests(unittest.TestCase):
    def test_perfect_and_absent_category_is_not_zero_ap(self):
        result = evaluate_predictions(fixture(),[prediction()])
        self.assertAlmostEqual(result["coco"]["map"],1.)
        self.assertEqual([result["operating_point"][x] for x in ("tp","fp","fn")],[1,0,0])
        self.assertIsNone(result["per_class"][1]["map"])
        self.assertEqual(result["scope"]["categories_with_non_crowd_gt"],1)

    def test_empty_predictions_and_error_rows(self):
        result = evaluate_predictions(fixture(),[])
        self.assertEqual(result["coco"]["map"],0.)
        self.assertEqual(result["operating_point"]["fn"],1)
        self.assertEqual([r["kind"] for r in result["bad_cases"]],["FN"])

    def test_miss_and_false_positive(self):
        result = evaluate_predictions(fixture(),[prediction(bbox=[70,70,10,10])])
        self.assertEqual([result["operating_point"][x] for x in ("tp","fp","fn")],[0,1,1])
        self.assertEqual({r["kind"] for r in result["bad_cases"]},{"FP","FN"})
        self.assertIn("no_annotated_overlap",[r["hint"] for r in result["bad_cases"]])

    def test_wrong_class_counts_as_fp_and_fn(self):
        result = evaluate_predictions(fixture(),[prediction(category=3)])
        self.assertEqual([result["operating_point"][x] for x in ("tp","fp","fn")],[0,1,1])
        self.assertTrue(all(r["hint"]=="class_confusion_overlap" for r in result["bad_cases"]))

    def test_crowd_containment_ignore_not_ordinary_iou(self):
        coco = fixture()
        coco["annotations"].append(dict(id=2,image_id=1,category_id=1,bbox=[50,50,50,50],area=2500,iscrowd=1))
        result = evaluate_predictions(coco,[prediction(),prediction(bbox=[60,60,5,5])])
        self.assertEqual([result["operating_point"][x] for x in ("tp","fp","fn","ignored_predictions")],[1,0,0,1])
        self.assertEqual(result["bad_cases"],[])

    def test_low_score_match_becomes_fn_at_operating_threshold_but_ap_is_one(self):
        result = evaluate_predictions(fixture(),[prediction(score=.1)],confidence=.25)
        self.assertAlmostEqual(result["coco"]["map"],1.)
        self.assertEqual(result["operating_point"]["f1"],0.)
        self.assertEqual(result["operating_point"]["fn"],1)

    def test_high_score_fp_decreases_ap_even_when_lower_score_tp_exists(self):
        result = evaluate_predictions(fixture(),[prediction(score=.8,bbox=[70,70,10,10]),prediction(score=.7)])
        self.assertAlmostEqual(result["coco"]["map50"],.5)
        self.assertAlmostEqual(result["operating_point"]["f1"],2/3)

    def test_score_boundary_is_inclusive_and_inputs_unchanged(self):
        coco, preds = fixture(),[prediction(score=.25)]
        originals = copy.deepcopy((coco,preds))
        result = evaluate_predictions(coco,preds,confidence=.25)
        self.assertEqual(result["operating_point"]["tp"],1)
        self.assertEqual((coco,preds),originals)

    def test_max_dets_100_truncates_per_class_before_counting(self):
        preds = [prediction(score=.99,bbox=[70,70,10,10]) for _ in range(100)]
        preds.append(prediction(score=.9))
        result = evaluate_predictions(fixture(),preds)
        self.assertEqual([result["operating_point"][x] for x in ("tp","fp","fn")],[0,100,1])

    def test_only_crowd_gt_is_ignored_and_ap_undefined(self):
        coco = fixture()
        coco["annotations"][0]["iscrowd"] = 1
        result = evaluate_predictions(coco,[prediction()])
        self.assertIsNone(result["coco"]["map"])
        self.assertEqual([result["operating_point"][x] for x in ("tp","fp","fn","ignored_predictions")],[0,0,0,1])

    def test_unselected_images_are_not_misses(self):
        coco = fixture()
        coco["images"].append(dict(id=2,file_name="two.jpg",width=100,height=100))
        coco["annotations"].append(dict(id=2,image_id=2,category_id=1,bbox=[10,10,20,20],area=400,iscrowd=0))
        result = evaluate_predictions(coco,[prediction()],image_ids=[1])
        self.assertEqual(result["operating_point"]["fn"],0)
        self.assertEqual(result["scope"]["images"],1)

    def test_invalid_prediction_references_and_nan_rejected(self):
        for change in ({"category_id":999},{"image_id":999},{"score":float("nan")},{"bbox":[1,1,0,1]}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                evaluate_predictions(fixture(),[{**prediction(),**change}])

    def test_complete_report_exports_cocoeval_numpy_ids_to_json_and_csv(self):
        result = evaluate_predictions(fixture(),[prediction(bbox=[70,70,10,10])])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_evaluation_outputs(root,result,dict(provenance={"fixture":True},config={}),
                                     dict(image_dir=root),visual_limit=0)
            saved = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["operating_point"]["fp"],1)
            self.assertEqual(saved["operating_point"]["fn"],1)
            self.assertEqual({r["kind"] for r in saved["bad_cases"]},{"FP","FN"})
            for row in saved["bad_cases"]:
                self.assertIs(type(row["image_id"]),int)
                self.assertIs(type(row["category_id"]),int)
                self.assertIs(type(row["detection_id"] if row["kind"] == "FP" else row["gt_id"]),int)
            for name,count in (("bad_cases",2),("per_class",2)):
                with (root / f"{name}.csv").open(encoding="utf-8-sig",newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows),count)
            self.assertEqual(json.loads((root / "bad_case_previews/index.json").read_text()),[])


if __name__ == "__main__":
    unittest.main()
