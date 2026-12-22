import numpy as np
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection_eval.robustness import corrupt_image, derived_seed, make_transform, metric_delta, select_records


@pytest.mark.parametrize("scenario", ["clean", "brightness", "noise", "blur"])
def test_transforms_preserve_geometry_input_and_repeat(scenario):
    image = np.random.default_rng(1).integers(0, 256, (35, 47, 3), dtype=np.uint8)
    original = image.copy()
    record = {"image_id": 100, "bbox": [4, 5, 7, 8]}
    transform = make_transform(scenario, {"seed": 42})
    first, second = transform(image, record), transform(image, record)
    assert first.shape == image.shape and first.dtype == image.dtype
    assert np.array_equal(first, second) and np.array_equal(image, original)
    assert not np.shares_memory(first, image)
    assert record == {"image_id": 100, "bbox": [4, 5, 7, 8]}


def test_noise_uses_per_image_seed_and_does_not_change_global_rng():
    image = np.full((30, 30, 3), 128, dtype=np.uint8)
    np.random.seed(4)
    expected = np.random.random()
    np.random.seed(4)
    a = corrupt_image(image, "noise", seed=5, image_identifier=1)
    assert np.random.random() == expected
    assert not np.array_equal(a, corrupt_image(image, "noise", seed=6, image_identifier=1))
    assert not np.array_equal(a, corrupt_image(image, "noise", seed=5, image_identifier=2))
    assert derived_seed(5, 1) == derived_seed(5, 1)


def test_selection_is_id_based_and_rejects_bad_size_or_duplicates():
    rows = [{"image_id": 9}, {"image_id": 1}, {"image_id": 5}]
    assert select_records(rows, 2) == [{"image_id": 1}, {"image_id": 5}]
    assert rows[0]["image_id"] == 9
    for size in (0, 4, True):
        with pytest.raises(ValueError):
            select_records(rows, size)
    with pytest.raises(ValueError):
        select_records([{"id": 1}, {"id": 1}], 1)


def test_brightness_and_delta_have_correct_values():
    image = np.full((3, 3, 3), 100, np.uint8)
    assert np.all(corrupt_image(image, "brightness") == 60)
    delta = metric_delta({"coco": {"map": .5}, "operating_point": {"recall": .8}},
                         {"coco": {"map": .4}, "operating_point": {"recall": .6}})
    assert delta["coco"]["map"] == pytest.approx(-.1)
    assert delta["operating_point"]["recall"] == pytest.approx(-.2)


@pytest.mark.parametrize("kwargs", [{"scenario": "oops"}, {"scenario": "blur", "blur_kernel": 4},
                                  {"scenario": "noise", "noise_sigma": -1},
                                  {"scenario": "brightness", "brightness_factor": 0}])
def test_bad_corruption_rejected(kwargs):
    with pytest.raises(ValueError):
        corrupt_image(np.zeros((2, 2, 3), np.uint8), **kwargs)
