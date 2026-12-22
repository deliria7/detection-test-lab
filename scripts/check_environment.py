"""Verify the runtime used for this project without downloading model weights."""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for cache_dir in (ROOT / ".cache" / "ultralytics", ROOT / ".cache" / "matplotlib"):
    cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))


def main() -> int:
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "inherits_base_site_packages": "include-system-site-packages = true" in
            (Path(sys.prefix) / "pyvenv.cfg").read_text(encoding="utf-8"),
        "platform": platform.platform(),
        "packages": {},
        "checks": {},
        "errors": [],
    }
    dependencies = {
        "torch": "torch", "torchvision": "torchvision", "ultralytics": "ultralytics",
        "opencv-python": "cv2", "numpy": "numpy", "pandas": "pandas",
        "PyYAML": "yaml", "Pillow": "PIL", "pytest": "pytest",
        "pycocotools": "pycocotools", "requests": "requests",
    }
    imported = {}
    for distribution, module_name in dependencies.items():
        try:
            module = importlib.import_module(module_name)
            imported[module_name] = module
            report["packages"][distribution] = {
                "distribution_version": importlib.metadata.version(distribution),
                "module_version": getattr(module, "__version__", None),
                "module_path": getattr(module, "__file__", None),
            }
        except Exception as exc:
            report["errors"].append(f"{distribution}: {type(exc).__name__}: {exc}")
    if "torch" in imported and "torchvision" in imported:
        torch = imported["torch"]
        report["cuda"] = {
            "build": torch.version.cuda,
            "available": torch.cuda.is_available(),
            "compiled_architectures": torch.cuda.get_arch_list(),
        }
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device != "cpu":
            properties = torch.cuda.get_device_properties(0)
            report["cuda"].update({"name": properties.name, "memory_bytes": properties.total_memory})
        try:
            a = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
            expected = a.cpu() @ a.cpu().T
            actual = a @ a.T
            assert torch.allclose(actual.cpu(), expected)
            boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device=device)
            scores = torch.tensor([0.9, 0.8], device=device)
            keep = imported["torchvision"].ops.nms(boxes, scores, 0.5)
            assert keep.cpu().tolist() == [0]
            report["checks"].update({"device": device, "tensor_math": True, "torchvision_nms": True})
        except Exception as exc:
            report["errors"].append(f"tensor/NMS: {type(exc).__name__}: {exc}")
    if "cv2" in imported and "numpy" in imported:
        try:
            cv2, np = imported["cv2"], imported["numpy"]
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            ok, encoded = cv2.imencode(".jpg", image)
            assert ok
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            assert decoded.shape == image.shape
            report["checks"]["jpeg_roundtrip"] = True
        except Exception as exc:
            report["errors"].append(f"OpenCV JPEG: {type(exc).__name__}: {exc}")
    report["passed"] = not report["errors"]
    report["scope"] = "Environment imports, tensor/NMS and image I/O only; no model evaluation or training."
    destination = ROOT / "reports" / "environment.json"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "python": report["python"],
                      "gpu": report.get("cuda", {}).get("name"),
                      "checks": report["checks"], "errors": report["errors"],
                      "report": str(destination)}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
