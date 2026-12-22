"""Local-only HTTP API and static UI for the detection evaluation workbench."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detection_eval.platform_jobs import JobManager, RunRepository, artifact_path, read_json


def create_app(root=None, manager=None, start_worker=True):
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    manager = manager or JobManager(root)
    runs = manager.runs

    @asynccontextmanager
    async def lifespan(app):
        if start_worker:
            manager.start()
        try:
            yield
        finally:
            if start_worker:
                manager.shutdown()

    app = FastAPI(title="Detection evaluation workbench", lifespan=lifespan)
    app.state.manager = manager

    @app.get("/api/health")
    def health():
        return {"service": "cv-detection-platform", "ready": True}

    @app.post("/api/shutdown")
    def shutdown():
        callback = getattr(app.state, "request_shutdown", None)
        if callback is None:
            raise HTTPException(503, "Server shutdown callback is not configured")
        callback()
        return {"stopping": True}

    @app.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        # Reject cross-origin browser writes to the unauthenticated local launcher.
        origin = request.headers.get("origin")
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
            from urllib.parse import urlparse
            parsed = urlparse(origin)
            if parsed.netloc != request.headers.get("host") or parsed.scheme not in {"http", "https"}:
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": "Cross-origin writes are not allowed"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(exc.args[0])}, status_code=404)

    @app.get("/api/overview")
    def overview():
        manifest = read_json(root / "data/coco_val500/manifest.json", {})
        jobs = manager.list_jobs()
        counts = {state: sum(j["status"] == state for j in jobs) for state in ("queued", "running", "succeeded", "failed", "cancelled", "interrupted")}
        counts["total"] = len(jobs)
        existing = {r["id"]: r for r in runs.list_runs()}
        return {"dataset": {"available": bool(manifest), "size": manifest.get("size", 0),
                            "audit": read_json(root / "reports/dataset_audit.json")},
                "models": [{"id": m, "name": f"YOLO11{m}", "available": (root / f"weights/yolo11{m}.pt").is_file()} for m in ("n", "s")],
                "jobs": counts, "baseline": existing.get("baseline"), "candidate": existing.get("candidate_yolo11s"),
                "reports": {kind: runs.report(kind)["summary"] for kind in ("robustness", "regression", "performance", "tests")}}

    @app.get("/api/runs")
    def list_runs():
        return {"items": runs.list_runs()}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        return runs.detail(run_id)

    @app.get("/api/runs/{run_id}/bad-cases")
    def bad_cases(run_id: str, kind: str = "", hint: str = "", category: str = "",
                  page: int = Query(1, ge=1), page_size: int = Query(30, ge=1, le=100)):
        return runs.bad_cases(run_id, kind, hint, category, page, page_size)

    @app.get("/api/runs/{run_id}/images/{image_id}")
    def run_image(run_id: str, image_id: int):
        from detection_eval.platform_media import resolve_run_image
        directory = runs.directory(run_id)
        inference = read_json(directory / "inference.json", {})
        try:
            path = resolve_run_image(root, image_id, [r["image_id"] for r in inference.get("images", [])])
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/jobs")
    def list_jobs():
        return {"items": manager.list_jobs()}

    @app.post("/api/jobs", status_code=201)
    def submit_job(params: dict = Body(...)):
        try:
            return manager.submit(params)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return manager.get_job(job_id)

    @app.get("/api/jobs/{job_id}/logs")
    def logs(job_id: str, offset: int = Query(0, ge=0)):
        return manager.logs(job_id, offset)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        try:
            return manager.cancel(job_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/reports/{kind}")
    def report(kind: str):
        return runs.report(kind)

    @app.get("/artifacts/{path:path}")
    def artifact(path: str):
        try:
            target = artifact_path(root, path)
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise HTTPException(404, "Report file not found") from exc
        return FileResponse(target)

    web = root / "web"
    if web.is_dir():
        app.mount("/static", StaticFiles(directory=web), name="static")
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
