"""Start a single-worker localhost model service. POST raw image bytes to /predict."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import uvicorn
import yaml
import psutil
from detection_eval.service import YoloPredictor, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/performance.yaml")
    parser.add_argument("--port", type=int)
    parser.add_argument("--parent-pid", type=int, help="Stop this dedicated service when its launcher exits")
    parser.add_argument("--batch-size", type=int, default=1, help="大于 1 时启用 Dynamic Batching 动态微批推理")
    parser.add_argument("--max-wait-ms", type=float, default=10.0, help="动态微批最大攒批等待毫秒数")
    args = parser.parse_args()
    try:
        owner = psutil.Process(args.parent_pid) if args.parent_pid is not None else None
    except psutil.NoSuchProcess:
        print("Launcher already exited; service will not start.", flush=True)
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    weights = ROOT / config["weights"]
    if not weights.is_file():
        raise FileNotFoundError(f"Required local weights not found: {weights}")
    app = create_app(
        predictor_factory=lambda: YoloPredictor(weights, config),
        max_body_bytes=config.get("max_body_bytes", 10485760),
        batch_size=args.batch_size,
        max_wait_ms=args.max_wait_ms,
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port or config["port"], workers=1, access_log=False))
    if owner is not None:
        def watch_owner():
            owner.wait()
            print("Launcher exited; shutting down its dedicated service.", flush=True)
            server.should_exit = True
        threading.Thread(target=watch_owner, daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
