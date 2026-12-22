"""Offline integrity tests: synthetic COCO metadata and tiny JPEG fixtures only."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_dataset", SCRIPT)
dataset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dataset)


class DatasetTests(unittest.TestCase):
    def test_non_contiguous_coco_ids_map_in_sorted_order(self):
        mapping = dataset.build_category_mapping([
            {"id": 90, "name": "toothbrush"}, {"id": 1, "name": "person"}, {"id": 13, "name": "stop sign"}])
        self.assertEqual([(row["coco_category_id"], row["yolo_class_id"]) for row in mapping],
                         [(1, 0), (13, 1), (90, 2)])

    def test_sampling_is_independent_of_source_order_and_matches_contract(self):
        images = [{"id": image_id} for image_id in range(100, 120)]
        expected = sorted(random.Random(20261023).sample(range(100, 120), 5))
        actual = dataset.select_images(list(reversed(images)), 5, 20261023)
        self.assertEqual([image["id"] for image in actual], expected)
        self.assertEqual(actual, dataset.select_images(images, 5, 20261023))
        with self.assertRaises(dataset.DatasetError):
            dataset.select_images(images, 21, 1)

    def test_bbox_conversion_and_explicit_rounding_tolerance(self):
        box, corrected = dataset.bbox_to_yolo([10, 20, 40, 20], 100, 100)
        self.assertEqual(box, (.3, .3, .4, .2))
        self.assertFalse(corrected)
        box, corrected = dataset.bbox_to_yolo([90, 10, 10.01, 20], 100, 100)
        self.assertTrue(corrected)
        self.assertAlmostEqual(box[2], .1)
        for bbox in ([0, 0, 0, 10], [0, 0, -1, 10], [0, 0, float("nan"), 1],
                     [0, 0, float("inf"), 1], [-1, 0, 10, 10], [90, 0, 11, 10]):
            with self.subTest(bbox=bbox), self.assertRaises(dataset.DatasetError):
                dataset.bbox_to_yolo(bbox, 100, 100)

    def fixture(self, root):
        source = root / "source"
        source.mkdir()
        images = [{"id": 20, "file_name": "000000000020.jpg", "width": 32, "height": 24},
                  {"id": 10, "file_name": "000000000010.jpg", "width": 32, "height": 24}]
        for index, image in enumerate(images):
            pixels = np.full((24, 32, 3), 50 + index * 100, dtype=np.uint8)
            success, encoded = cv2.imencode(".jpg", pixels)
            self.assertTrue(success)
            (source / image["file_name"]).write_bytes(encoded.tobytes())
        coco = {"images": images, "categories": [{"id": 90, "name": "toothbrush"}, {"id": 1, "name": "person"}],
                "annotations": [
                    {"id": 1, "image_id": 10, "category_id": 90, "bbox": [8, 6, 16, 12], "area": 191.5, "iscrowd": 0},
                    {"id": 2, "image_id": 10, "category_id": 1, "bbox": [0, 0, 4, 4], "area": 15.5, "iscrowd": 1}]}
        annotations = root / "instances.json"
        annotations.write_text(json.dumps(coco), encoding="utf-8")
        args = argparse.Namespace(annotations=annotations, output=root / "out", report_dir=root / "reports",
                                  size=2, seed=20261023, workers=2, image_dir=source)
        return coco, args

    def test_offline_pipeline_crowd_original_area_hashes_and_corrupt_file_repair(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(dataset, "urlopen", side_effect=AssertionError("network forbidden")):
            root = Path(directory)
            coco, args = self.fixture(root)
            result = dataset.prepare(args)
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual(result["coco_annotations"], 2)
            self.assertEqual(result["yolo_annotations"], 1)
            self.assertEqual(result["crowd_annotations_excluded_from_yolo"], 1)
            self.assertEqual(result["images_without_yolo_objects"], 1)
            self.assertEqual(result["covered_coco_category_count"], 2)
            self.assertEqual(result["covered_yolo_category_count"], 1)
            self.assertEqual((args.output / "labels/val/000000000010.txt").read_text().split(),
                             ["1", "0.5000000000", "0.5000000000", "0.5000000000", "0.5000000000"])
            self.assertEqual((args.output / "labels/val/000000000020.txt").read_text(), "")
            subset = json.loads((args.output / "annotations/instances_val2.json").read_text(encoding="utf-8"))
            self.assertEqual(subset["annotations"], coco["annotations"])
            manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
            for record in manifest["images"]:
                self.assertEqual(record["sha256"], dataset.sha256(args.output / "images/val" / record["file_name"]))
            self.assertTrue((args.report_dir / "dataset_preview.jpg").is_file())
            yaml_text = (args.output / "dataset.yaml").read_text(encoding="utf-8")
            self.assertIn("train: null", yaml_text)
            self.assertIn("no training data", yaml_text)
            broken = args.output / "images/val/000000000010.jpg"
            broken.write_bytes(b"not a JPEG")
            repaired = dataset.prepare(args)
            self.assertTrue(repaired["passed"], repaired["errors"])
            self.assertEqual(repaired["repaired_corrupt_existing_images"], 1)
            self.assertEqual(repaired["reused_existing_images"], 1)
            dataset.decoded_image(broken, {"width": 32, "height": 24})

    def test_existing_selection_refuses_different_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            _, args = self.fixture(Path(directory))
            self.assertTrue(dataset.prepare(args)["passed"])
            original_selection = (args.output / "selection.json").read_bytes()
            args.seed += 1
            result = dataset.prepare(args)
            self.assertFalse(result["passed"])
            self.assertIn("selection.json", result["errors"][-1])
            self.assertEqual(original_selection, (args.output / "selection.json").read_bytes())

    def test_unknown_references_and_duplicates_are_rejected(self):
        for mutation in ("unknown image", "unknown category", "duplicate image", "duplicate annotation", "duplicate box"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                coco, _ = self.fixture(Path(directory))
                if mutation == "unknown image":
                    coco["annotations"][0]["image_id"] = 999
                elif mutation == "unknown category":
                    coco["annotations"][0]["category_id"] = 999
                elif mutation == "duplicate image":
                    coco["images"].append(coco["images"][0].copy())
                elif mutation == "duplicate annotation":
                    coco["annotations"].append(coco["annotations"][0].copy())
                else:
                    coco["annotations"].append({**coco["annotations"][0], "id": 999})
                with self.assertRaises(dataset.DatasetError):
                    dataset.validate_metadata(coco)

    def test_missing_local_image_fails_without_fabricating_success(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(dataset, "urlopen", side_effect=AssertionError("network forbidden")):
            _, args = self.fixture(Path(directory))
            (args.image_dir / "000000000010.jpg").unlink()
            result = dataset.prepare(args)
            self.assertFalse(result["passed"])
            self.assertEqual(result["validated_image_count"], 1)
            self.assertFalse((args.output / "manifest.json").exists())
            self.assertTrue(json.loads((args.report_dir / "dataset_audit.json").read_text(encoding="utf-8"))["errors"])


if __name__ == "__main__":
    unittest.main()
