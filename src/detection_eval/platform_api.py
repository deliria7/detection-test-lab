"""Local-only HTTP API and static UI for the detection evaluation workbench."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detection_eval.platform_jobs import JobManager, RunRepository, artifact_path, read_json
from detection_eval.triage_agent import TriageAgent
from detection_eval.triage_eval import run_triage_eval
from detection_eval.triage_tools import list_triage_runs


def create_app(root=None, manager=None, start_worker=True, readonly_demo=None):
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    if readonly_demo is None:
        readonly_demo = os.environ.get("PLATFORM_READONLY_DEMO", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    manager = manager or JobManager(root)
    runs = manager.runs

    @asynccontextmanager
    async def lifespan(app):
        if start_worker and not readonly_demo:
            manager.start()
        try:
            yield
        finally:
            if start_worker and not readonly_demo:
                manager.shutdown()

    app = FastAPI(title="Detection evaluation workbench", lifespan=lifespan)
    app.state.manager = manager
    app.state.readonly_demo = readonly_demo

    @app.get("/api/health")
    def health():
        return {
            "service": "cv-detection-platform",
            "ready": True,
            "readonly_demo": readonly_demo,
        }

    @app.post("/api/shutdown")
    def shutdown():
        if readonly_demo:
            raise HTTPException(403, "在线只读演示模式已禁用远程关机接口")
        callback = getattr(app.state, "request_shutdown", None)
        if callback is None:
            raise HTTPException(503, "Server shutdown callback is not configured")
        callback()
        return {"stopping": True}

    @app.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        # Reject cross-origin browser writes; also honor reverse-proxy X-Forwarded-Host (e.g. HF Spaces).
        origin = request.headers.get("origin")
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and origin:
            from urllib.parse import urlparse
            parsed = urlparse(origin)
            allowed_hosts = {
                h.strip()
                for raw in (
                    request.headers.get("host", ""),
                    request.headers.get("x-forwarded-host", ""),
                )
                for h in raw.split(",")
                if h.strip()
            }
            if parsed.netloc not in allowed_hosts or parsed.scheme not in {"http", "https"}:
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
                "readonly_demo": readonly_demo,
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
        if readonly_demo:
            raise HTTPException(403, "公网只读演示模式暂不支持新建本地推理/压测任务，请通过 Docker 启动完整版体验")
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
        if readonly_demo:
            raise HTTPException(403, "公网只读演示模式暂不支持取消任务")
        try:
            return manager.cancel(job_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/reports/{kind}")
    def report(kind: str):
        return runs.report(kind)

    @app.get("/api/triage/scenarios")
    def triage_scenarios():
        discovered = list_triage_runs(root / "reports")
        openai_ready = bool(os.environ.get("TRIAGE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        return {
            **discovered,
            "openai_configured": openai_ready,
            "default_provider": "openai_compatible" if openai_ready else "deterministic",
            "presets": [
                {
                    "id": "fail_8img",
                    "label": "8图门禁FAIL深挖",
                    "question": "分析这次模型回归为什么触发门禁失败，并定位主要漏检类别。",
                    "run_id": "20261023-165336-08d265e7f0",
                    "jmeter_run_id": "20261103-134816",
                },
                {
                    "id": "pass_500img",
                    "label": "500图主回归体检",
                    "question": "请检查 500 图主回归版本对比是否通过门禁。",
                    "run_id": "default",
                    "jmeter_run_id": "20261103-134816",
                },
                {
                    "id": "robustness_noise",
                    "label": "噪声鲁棒性诊断",
                    "question": "排查亮度、噪声和模糊扰动鲁棒性报告，找出退化最严重的场景。",
                    "run_id": "default",
                    "jmeter_run_id": "20261103-134816",
                },
                {
                    "id": "jmeter_c64",
                    "label": "JMeter 64并发瓶颈",
                    "question": "分析 JMeter 压测报告中的高并发延迟瓶颈与恢复表现。",
                    "run_id": "default",
                    "jmeter_run_id": "20261103-134816",
                },
            ],
        }

    @app.post("/api/triage/diagnose")
    def triage_diagnose(params: dict = Body(...)):
        question = params.get("question")
        if not isinstance(question, str) or not question.strip():
            raise HTTPException(422, "question 必须为非空字符串")
        if len(question) > 500:
            raise HTTPException(422, "question 长度不能超过 500 字符")
        run_id = params.get("run_id", "default")
        jmeter_run_id = params.get("jmeter_run_id", "20261103-134816")
        provider_mode = params.get("provider_mode", "deterministic")
        if not isinstance(run_id, str) or not isinstance(jmeter_run_id, str):
            raise HTTPException(422, "run_id 与 jmeter_run_id 必须为字符串")
        if provider_mode not in {"auto", "deterministic", "openai"}:
            raise HTTPException(422, "provider_mode 仅支持 auto、deterministic 或 openai")
        try:
            if params.get("rag") is True:
                if readonly_demo:
                    raise HTTPException(403, "本地 RAG 仅在本机平台启用")
                if provider_mode != "deterministic":
                    raise HTTPException(422, "本地 RAG 使用确定性工具规划与本地 Qwen 生成")
                try:
                    from detection_eval.triage_rag import CACHE, diagnose_with_rag
                except ImportError as exc:
                    raise HTTPException(503, "请安装 requirements-rag.txt") from exc
                if not all((CACHE / file).is_file() for file in (
                    "qwen/model.safetensors", "qwen/config.json", "qwen/tokenizer.json",
                    "qwen/tokenizer_config.json", "bge-small-zh-v1.5/model_quantized.onnx",
                    "bge-small-zh-v1.5/tokenizer.json",
                )):
                    raise HTTPException(503, "请先运行 scripts/prepare_triage_models.py")
                return diagnose_with_rag(question.strip(), run_id, jmeter_run_id, root)
            agent = TriageAgent(reports_dir=root / "reports")
            return agent.diagnose(
                question=question.strip(),
                run_id=run_id,
                jmeter_run_id=jmeter_run_id,
                provider_mode=provider_mode,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/triage/eval")
    def get_triage_eval():
        summary = read_json(root / "reports/triage_eval/summary.json")
        artifacts = []
        for rel, label in (
            ("triage_eval/summary.json", "评测汇总 JSON"),
            ("triage_eval/report.md", "评测报告 Markdown"),
        ):
            if (root / "reports" / rel).is_file():
                artifacts.append({"name": label, "url": f"/artifacts/{rel}"})
        return {"summary": summary, "artifacts": artifacts}

    @app.post("/api/triage/eval")
    def trigger_triage_eval():
        out_dir = None if readonly_demo else root / "reports/triage_eval"
        summary = run_triage_eval(
            reports_dir=root / "reports",
            output_dir=out_dir,
        )
        artifacts = []
        for rel, label in (
            ("triage_eval/summary.json", "评测汇总 JSON"),
            ("triage_eval/report.md", "评测报告 Markdown"),
        ):
            if (root / "reports" / rel).is_file():
                artifacts.append({"name": label, "url": f"/artifacts/{rel}"})
        return {"summary": summary, "artifacts": artifacts}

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
