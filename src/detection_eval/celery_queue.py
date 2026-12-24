"""基于 Redis + Celery 的多 Worker 分布式任务调度层。

支持两种部署形态无缝切换：
1. 本地单机模式（默认）：未配置 CELERY_BROKER_URL 时使用进程内单 Worker；
2. 团队多机并发模式：配置 CELERY_BROKER_URL=redis://... 后，FastAPI 将评测/回归任务
   投递至 Redis 队列，由多台 GPU/CPU 测试机上的 Celery Worker 并行认领执行并回写共享数据库。
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import socket
from typing import Any, Callable
import uuid

from celery import Celery

from .storage import DistributedJobStore, resolve_database_url

DEFAULT_BROKER = "redis://127.0.0.1:6379/0"
DEFAULT_BACKEND = "redis://127.0.0.1:6379/1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_celery_app(
    broker_url: str | None = None,
    result_backend: str | None = None,
    always_eager: bool = False,
) -> Celery:
    broker = broker_url or os.environ.get("CELERY_BROKER_URL") or DEFAULT_BROKER
    backend = result_backend or os.environ.get("CELERY_RESULT_BACKEND") or DEFAULT_BACKEND
    app = Celery("detection_eval", broker=broker, backend=backend)
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        # 防止测试机 Worker 意外宕机丢失长耗时评测任务
        task_acks_late=True,
        # 每次只预取 1 个重型评测任务，避免多台 Worker 负载倾斜
        worker_prefetch_multiplier=1,
        task_always_eager=always_eager,
        task_eager_propagates=always_eager,
    )
    return app


celery_app = create_celery_app()


def execute_distributed_job(
    job_id: str,
    kind: str,
    params: dict[str, Any],
    database_url: str,
    root_dir: str,
    runner: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """实际执行单个分布式任务并维护共享数据库状态机（queued -> running -> succeeded/failed）。"""
    store = DistributedJobStore(root=Path(root_dir), database_url=database_url)
    worker_name = socket.gethostname()
    store.update_job(job_id, status="running", worker_node=worker_name, started_at=_utc_now())
    try:
        if runner is not None:
            result = runner(kind, params, Path(root_dir))
        else:
            result = _default_worker_runner(kind, params, Path(root_dir))
        return store.update_job(
            job_id,
            status="succeeded",
            result=result,
            finished_at=_utc_now(),
        )
    except Exception as exc:
        store.update_job(
            job_id,
            status="failed",
            error=str(exc),
            finished_at=_utc_now(),
        )
        raise
    finally:
        store.dispose()


def _default_worker_runner(kind: str, params: dict[str, Any], root: Path) -> dict[str, Any]:
    """默认 Worker 任务处理器：覆盖 AI 归因评测与平台子任务调用。"""
    if kind == "triage_eval":
        from .triage_eval import run_triage_eval

        summary = run_triage_eval(reports_dir=root / "reports", output_dir=None)
        return {"status": summary["status"], "metrics": summary["metrics"]}

    from .platform_jobs import JobManager

    manager = JobManager(root)
    job = manager.submit({"kind": kind, **params})
    manager.start()
    try:
        import time

        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            cur = manager.get_job(job["id"])
            if cur["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
                if cur["status"] != "succeeded":
                    raise RuntimeError(cur.get("error") or f"Job ended with status={cur['status']}")
                return {"platform_job_id": job["id"], "result": cur.get("result") or {}}
            time.sleep(0.5)
        raise TimeoutError(f"Distributed job {job['id']} exceeded timeout")
    finally:
        manager.shutdown()


@celery_app.task(bind=True, name="detection_eval.execute_job")
def celery_execute_job_task(
    self,
    job_id: str,
    kind: str,
    params: dict[str, Any],
    database_url: str,
    root_dir: str,
) -> dict[str, Any]:
    del self
    return execute_distributed_job(
        job_id=job_id,
        kind=kind,
        params=params,
        database_url=database_url,
        root_dir=root_dir,
    )


class CeleryRedisDispatcher:
    """面向多 Worker 集群的任务派发器：落库 -> 投递 Redis/Celery -> 支持异步撤回。"""

    def __init__(
        self,
        root: Path,
        database_url: str | None = None,
        app: Celery | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.database_url = resolve_database_url(root=self.root, database_url=database_url)
        self.store = DistributedJobStore(root=self.root, database_url=self.database_url)
        self.app = app or celery_app

    def submit(self, kind: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10]
        payload = dict(params or {})
        self.store.create_job(job_id=job_id, kind=kind, params=payload, dispatcher="celery")

        task = self.app.tasks["detection_eval.execute_job"]
        async_result = task.apply_async(
            args=[job_id, kind, payload, self.database_url, str(self.root)]
        )
        return self.store.update_job(job_id, celery_task_id=str(async_result.id))

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.store.get_job(job_id)

    def revoke(self, job_id: str, terminate: bool = True) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if job["celery_task_id"]:
            self.app.control.revoke(job["celery_task_id"], terminate=terminate)
        return self.store.update_job(job_id, status="cancelled", finished_at=_utc_now())

    def close(self) -> None:
        self.store.dispose()
