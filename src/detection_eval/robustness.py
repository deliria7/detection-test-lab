"""Deterministic image-only corruptions; annotations remain in original pixels."""
from __future__ import annotations

import hashlib
from typing import Callable

import cv2
import numpy as np


def image_id(record: dict) -> int:
    return int(record["image_id"] if "image_id" in record else record["id"])


def select_records(records: list[dict], sample_size: int = 100) -> list[dict]:
    """Use ascending COCO IDs, fixed before inspecting any prediction."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or not 0 < sample_size <= len(records):
        raise ValueError("sample_size must be a positive integer within the source dataset")
    if len({image_id(record) for record in records}) != len(records):
        raise ValueError("duplicate source image IDs")
    return sorted(records, key=image_id)[:sample_size]


def derived_seed(seed: int, identifier: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{identifier}".encode()).digest()[:8], "big")


def corrupt_image(image: np.ndarray, scenario: str, *, seed: int = 42,
                  image_identifier: int = 0, brightness_factor: float = 0.6,
                  noise_sigma: float = 15.0, blur_kernel: int = 5,
                  blur_sigma: float = 1.5) -> np.ndarray:
    """Return independent uint8 BGR pixels without resizing or mutating input."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected uint8 HxWx3 BGR image")
    if scenario == "clean":
        return image.copy()
    if scenario == "brightness":
        if not 0 < brightness_factor <= 1:
            raise ValueError("brightness_factor must be in (0, 1]")
        return np.clip(image.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)
    if scenario == "noise":
        if not np.isfinite(noise_sigma) or noise_sigma < 0:
            raise ValueError("noise_sigma must be finite and nonnegative")
        rng = np.random.default_rng(derived_seed(seed, image_identifier))
        noise = rng.normal(0, noise_sigma, image.shape)
        return np.clip(np.rint(image.astype(np.float32) + noise), 0, 255).astype(np.uint8)
    if scenario == "blur":
        if blur_kernel < 1 or blur_kernel % 2 != 1 or not np.isfinite(blur_sigma) or blur_sigma <= 0:
            raise ValueError("blur needs an odd positive kernel and positive sigma")
        return cv2.GaussianBlur(image, (blur_kernel, blur_kernel), blur_sigma)
    raise ValueError(f"unknown scenario: {scenario}")


def make_transform(scenario: str, settings: dict) -> Callable:
    params = {key: settings[key] for key in
              ("seed", "brightness_factor", "noise_sigma", "blur_kernel", "blur_sigma")
              if key in settings}
    def transform(image: np.ndarray, record: dict) -> np.ndarray:
        return corrupt_image(image, scenario, image_identifier=image_id(record), **params)
    return transform


def metric_delta(clean: dict, corrupted: dict) -> dict:
    return {section: {key: float(value) - float(clean[section][key])
                      for key, value in corrupted[section].items()
                      if isinstance(value, (int, float)) and isinstance(clean[section].get(key), (int, float))}
            for section in ("coco", "operating_point")}
