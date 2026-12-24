"""Launch the evaluation workbench (defaults to http://127.0.0.1:8787)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动目标检测算法评测与回归平台")
    parser.add_argument(
        "--host",
        default=os.environ.get("PLATFORM_HOST", "127.0.0.1"),
        help="监听地址（本地默认 127.0.0.1，容器内使用 0.0.0.0）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PLATFORM_PORT", "8787")),
        help="监听端口（默认 8787）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Check before create_app opens/reconciles the persistent task database.
    with socket.socket() as probe:
        try:
            probe.bind((args.host, args.port))
        except OSError as exc:
            raise SystemExit(
                f"Port {args.port} on {args.host} is already in use. Open the existing workbench or stop it first."
            ) from exc
    import uvicorn
    from detection_eval.platform_api import create_app

    app = create_app(ROOT)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, workers=1))
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    server.run()


if __name__ == "__main__":
    main()
