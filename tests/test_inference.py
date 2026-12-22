"""CPU checks for compiled-NMS inference and rejection of truncated results."""
from pathlib import Path
import os
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".cache" / "ultralytics"))
from ultralytics.utils import LOGGER

from detection_eval.inference import predict_checked


class PredictCheckedTests(unittest.TestCase):
    def setUp(self):
        self.original_handlers = tuple(LOGGER.handlers)
        self.addCleanup(self._remove_leaked_test_handlers)

    def _remove_leaked_test_handlers(self):
        # Keep a failed cleanup assertion from contaminating subsequent tests.
        for handler in tuple(LOGGER.handlers):
            if handler not in self.original_handlers:
                LOGGER.removeHandler(handler)

    @staticmethod
    def empty_results(count):
        # An upstream timeout can preserve result count using empty placeholders.
        # The same empty boxes are also legitimate when prediction finishes.
        return [SimpleNamespace(boxes=[]) for _ in range(count)]

    def test_nms_timeout_rejects_equal_length_empty_placeholders(self):
        placeholders = self.empty_results(2)

        def timed_out(**kwargs):
            LOGGER.warning("WARNING NMS time limit 2.400s exceeded")
            return placeholders

        model = SimpleNamespace(predict=Mock(side_effect=timed_out))
        with self.assertRaises(RuntimeError) as caught:
            predict_checked(model, image_ids=[101, 102], source=[object(), object()])

        # A result-count-only check would incorrectly accept these two results.
        self.assertEqual(len(placeholders), 2)
        self.assertIn("101", str(caught.exception))
        self.assertIn("102", str(caught.exception))

    def test_completed_prediction_allows_legitimate_empty_results(self):
        results = self.empty_results(2)
        model = SimpleNamespace(predict=Mock(return_value=results))

        actual = predict_checked(model, image_ids=[201, 202], source=[object(), object()])

        self.assertIs(actual, results)
        self.assertTrue(all(result.boxes == [] for result in actual))

    def test_unrelated_warning_does_not_fail_prediction(self):
        results = self.empty_results(1)

        def ordinary_warning(**kwargs):
            LOGGER.warning("WARNING ordinary predictor diagnostic; evaluation may continue")
            return results

        model = SimpleNamespace(predict=Mock(side_effect=ordinary_warning))

        actual = predict_checked(model, image_ids=[301], source=[object()])

        self.assertIs(actual, results)

    def test_handler_removed_after_exception_or_timeout_and_next_call_is_clean(self):
        for failure in ("model_exception", "nms_timeout"):
            with self.subTest(failure=failure):
                before = tuple(LOGGER.handlers)

                def failing_prediction(**kwargs):
                    if failure == "model_exception":
                        raise RuntimeError("fake model failure")
                    LOGGER.warning("WARNING NMS time limit 2.050s exceeded")
                    return self.empty_results(1)

                model = SimpleNamespace(predict=Mock(side_effect=failing_prediction))
                with self.assertRaises(RuntimeError):
                    predict_checked(model, image_ids=[401], source=[object()])

                self.assertTupleEqual(tuple(LOGGER.handlers), before)

                next_results = self.empty_results(1)
                next_model = SimpleNamespace(predict=Mock(return_value=next_results))
                actual = predict_checked(next_model, image_ids=[402], source=[object()])

                self.assertIs(actual, next_results)
                self.assertTupleEqual(tuple(LOGGER.handlers), before)


def test_timeout_prevents_complete_inference_report(tmp_path, monkeypatch):
    import ultralytics
    from detection_eval import evaluation

    records = [dict(image_id=i, file_name=f"{i}.jpg", width=10, height=10)
               for i in (501, 502)]
    dataset = dict(records=records, image_dir=tmp_path,
                   category_mapping=[dict(yolo_class_id=0, coco_category_id=1, name="person")])
    monkeypatch.setattr(evaluation, "load_dataset", lambda config: dataset)
    monkeypatch.setattr(evaluation, "_read_image", lambda path, record: np.zeros((10, 10, 3), dtype=np.uint8))
    weights = tmp_path / "weights" / "yolo11n.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"fixture; fake model handles loading")

    def truncated(**kwargs):
        LOGGER.warning("NMS time limit 2.100s exceeded")
        return PredictCheckedTests.empty_results(2)

    fake_model = SimpleNamespace(names={0: "person"}, predict=truncated)
    monkeypatch.setattr(ultralytics, "YOLO", lambda *args, **kwargs: fake_model)
    config = dict(evaluation.DEFAULTS, _root=str(tmp_path), batch_size=2)
    output = tmp_path / "reports" / "new_run"
    with pytest.raises(RuntimeError, match="NMS timed out"):
        evaluation.run_inference(config, output_dir=output)
    assert not (output / "predictions.json").exists()
    assert not (output / "inference.json").exists()


if __name__ == "__main__":
    unittest.main()
