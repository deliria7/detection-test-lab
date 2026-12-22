"""Launch the local evaluation workbench at http://127.0.0.1:8787."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import socket
    # Check before create_app opens/reconciles the persistent task database.
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 8787))
        except OSError as exc:
            raise SystemExit("Port 8787 is already in use. Open the existing workbench or stop it first.") from exc
    import uvicorn
    from detection_eval.platform_api import create_app
    app = create_app(ROOT)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8787, workers=1))
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    server.run()


if __name__ == "__main__":
    main()
