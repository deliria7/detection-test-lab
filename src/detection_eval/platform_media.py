"""Resolve an evaluated image for the local error browser, without accepting paths."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def resolve_run_image(project_root: Path, image_id: int, allowed_image_ids: Iterable[int]) -> Path:
    """Only serve a frozen image that actually belongs to the selected run."""
    if isinstance(image_id, bool) or image_id not in set(allowed_image_ids):
        raise KeyError("Image is not part of this evaluation")
    data = Path(project_root) / "data/coco_val500"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    records = {row["image_id"]: row for row in manifest["images"]}
    if image_id not in records:
        raise KeyError("Image is not part of the frozen manifest")
    record = records[image_id]
    image_dir = (data / "images/val").resolve()
    path = (image_dir / record["file_name"]).resolve()
    if not path.is_relative_to(image_dir):
        raise ValueError("Invalid frozen image path")
    if not path.is_file():
        raise KeyError("Image file is missing")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Image content differs from the frozen evaluation data")
    return path
