from pathlib import Path
import hashlib
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detection_eval.platform_media import resolve_run_image


@pytest.fixture
def data(tmp_path):
    base = tmp_path / "data/coco_val500"
    images = base / "images/val"
    images.mkdir(parents=True)
    payload = b"frozen-image-bytes"
    (images / "one.jpg").write_bytes(payload)
    manifest = {"images": [{"image_id": 1, "file_name": "one.jpg", "sha256": hashlib.sha256(payload).hexdigest()}]}
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, base, manifest


def test_only_image_from_evaluated_run_is_served(data):
    root, base, _ = data
    assert resolve_run_image(root, 1, [1]) == base / "images/val/one.jpg"
    with pytest.raises(KeyError):
        resolve_run_image(root, 1, [2])


def test_unknown_or_boolean_id_is_rejected(data):
    root, _, _ = data
    with pytest.raises(KeyError):
        resolve_run_image(root, 9, [9])
    with pytest.raises(KeyError):
        resolve_run_image(root, True, [1])


def test_changed_image_is_not_shown_as_frozen_evidence(data):
    root, base, _ = data
    (base / "images/val/one.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        resolve_run_image(root, 1, [1])


def test_manifest_cannot_escape_dataset_image_directory(data):
    root, base, manifest = data
    manifest["images"][0]["file_name"] = "../../../../outside.jpg"
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="path"):
        resolve_run_image(root, 1, [1])


def test_missing_image_reports_not_found(data):
    root, base, _ = data
    (base / "images/val/one.jpg").unlink()
    with pytest.raises(KeyError):
        resolve_run_image(root, 1, [1])
