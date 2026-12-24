"""基于 SQLAlchemy 2.0 的多数据库（PostgreSQL / MySQL / SQLite）索引存储层。

将错例明细落入带复合索引 (run_id, kind, category_name, hint) 的关系型表，
替代全量扫描 CSV 文件，支持通过 DATABASE_URL 环境变量零代码切换 PostgreSQL / MySQL。
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from sqlalchemy import (
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    func,
    insert,
    or_,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class BadCaseRow(Base):
    __tablename__ = "bad_cases"
    __table_args__ = (
        # 核心联合索引：覆盖按运行编号、错例类型、类别与归因线索的毫秒级筛选分页
        Index("ix_bad_cases_run_kind_cat_hint", "run_id", "kind", "category_name", "hint"),
        Index("ix_bad_cases_run_cat_id", "run_id", "category_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    image_id: Mapped[int] = mapped_column(Integer, nullable=False)
    file_name: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    category_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    category_name: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    score: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    hint: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    best_same_class_iou: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    best_other_class_iou: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    image_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int | None] = mapped_column(Integer, nullable=True)


class BadCaseSyncMeta(Base):
    __tablename__ = "bad_case_sync_meta"

    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_mtime_ns: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)


class DistributedJobRow(Base):
    """支持 PostgreSQL / MySQL / SQLite 的跨 Worker 共享任务状态表。"""

    __tablename__ = "distributed_jobs"
    __table_args__ = (Index("ix_distributed_jobs_status_created", "status", "created_at"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    dispatcher: Mapped[str] = mapped_column(String(32), nullable=False, default="local")
    worker_node: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    celery_task_id: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    params_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    result_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    error: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    finished_at: Mapped[str] = mapped_column(String(64), nullable=False, default="")


def resolve_database_url(root: Path | None = None, database_url: str | None = None) -> str:
    url = (database_url or os.environ.get("DATABASE_URL") or "").strip()
    if url:
        return url
    base = Path(root or Path(__file__).resolve().parents[2]).resolve()
    state_dir = base / ".platform"
    state_dir.mkdir(parents=True, exist_ok=True)
    db_file = (state_dir / "platform.db").as_posix()
    return f"sqlite:///{db_file}"


def create_storage_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False, "timeout": 15} if database_url.startswith("sqlite") else {}
    engine = create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)
    Base.metadata.create_all(engine)
    return engine


class BadCaseStore:
    """带联合索引的错例持久化存储与毫秒级分页查询器。"""

    def __init__(self, root: Path | None = None, database_url: str | None = None) -> None:
        self.database_url = resolve_database_url(root=root, database_url=database_url)
        self.engine = create_storage_engine(self.database_url)

    @property
    def dialect_name(self) -> str:
        return self.engine.dialect.name

    def ensure_synced(
        self,
        run_id: str,
        csv_path: Path,
        image_meta: dict[str, dict[str, Any]] | None = None,
    ) -> int:
        """将 bad_cases.csv 幂等同步至数据库索引表；若文件未变化则直接跳过重导。"""
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            return 0

        stat = csv_path.stat()
        mtime_ns = int(stat.st_mtime_ns)
        size = int(stat.st_size)

        with Session(self.engine) as session:
            meta = session.get(BadCaseSyncMeta, run_id)
            if (
                meta is not None
                and meta.source_path == str(csv_path.resolve())
                and meta.file_mtime_ns == mtime_ns
                and meta.file_size == size
            ):
                return int(meta.row_count)

            images = image_meta or {}
            records: list[dict[str, Any]] = []
            with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    img_id_str = str(row.get("image_id", "0"))
                    img_info = images.get(img_id_str, {})
                    records.append(
                        {
                            "run_id": run_id,
                            "kind": str(row.get("kind", "")),
                            "image_id": int(img_id_str) if img_id_str.isdigit() else 0,
                            "file_name": str(row.get("file_name", "")),
                            "category_id": str(row.get("category_id", "")),
                            "category_name": str(row.get("name", "")),
                            "score": str(row.get("score", "")),
                            "hint": str(row.get("hint", "")),
                            "bbox_json": str(row.get("bbox", "[]")),
                            "best_same_class_iou": str(row.get("best_same_class_iou", "")),
                            "best_other_class_iou": str(row.get("best_other_class_iou", "")),
                            "image_width": img_info.get("width"),
                            "image_height": img_info.get("height"),
                        }
                    )

            session.execute(delete(BadCaseRow).where(BadCaseRow.run_id == run_id))
            if records:
                # 分批批量插入，防止百万级导入单次语句过大
                chunk_size = 5000
                for start in range(0, len(records), chunk_size):
                    session.execute(insert(BadCaseRow), records[start : start + chunk_size])

            session.merge(
                BadCaseSyncMeta(
                    run_id=run_id,
                    source_path=str(csv_path.resolve()),
                    file_mtime_ns=mtime_ns,
                    file_size=size,
                    row_count=len(records),
                )
            )
            session.commit()
            return len(records)

    def ingest_rows(self, run_id: str, rows: list[dict[str, Any]]) -> int:
        """直接批量写入结构化错例记录（供程序化压测与多后端评测直写使用）。"""
        with Session(self.engine) as session:
            session.execute(delete(BadCaseRow).where(BadCaseRow.run_id == run_id))
            if rows:
                normalized = [
                    {
                        "run_id": run_id,
                        "kind": str(r.get("kind", "")),
                        "image_id": int(r.get("image_id", 0)),
                        "file_name": str(r.get("file_name", "")),
                        "category_id": str(r.get("category_id", "")),
                        "category_name": str(r.get("category_name", r.get("name", ""))),
                        "score": str(r.get("score", "")),
                        "hint": str(r.get("hint", "")),
                        "bbox_json": r.get("bbox_json")
                        if isinstance(r.get("bbox_json"), str)
                        else json.dumps(r.get("bbox", [])),
                        "best_same_class_iou": str(r.get("best_same_class_iou", "")),
                        "best_other_class_iou": str(r.get("best_other_class_iou", "")),
                        "image_width": r.get("image_width"),
                        "image_height": r.get("image_height"),
                    }
                    for r in rows
                ]
                for start in range(0, len(normalized), 5000):
                    session.execute(insert(BadCaseRow), normalized[start : start + 5000])
            session.commit()
            return len(rows)

    def query(
        self,
        run_id: str,
        kind: str = "",
        hint: str = "",
        category: str = "",
        page: int = 1,
        page_size: int = 30,
    ) -> dict[str, Any]:
        """走联合索引执行过滤计数与 LIMIT/OFFSET 分页查询。"""
        filters = [BadCaseRow.run_id == run_id]
        if kind:
            filters.append(BadCaseRow.kind == kind)
        if hint:
            filters.append(BadCaseRow.hint == hint)
        if category:
            filters.append(
                or_(BadCaseRow.category_name == category, BadCaseRow.category_id == category)
            )

        with Session(self.engine) as session:
            total = int(session.scalar(select(func.count(BadCaseRow.id)).where(*filters)) or 0)
            offset = (page - 1) * page_size
            rows = session.scalars(
                select(BadCaseRow)
                .where(*filters)
                .order_by(BadCaseRow.id.asc())
                .limit(page_size)
                .offset(offset)
            ).all()

            categories = sorted(
                c
                for c in session.scalars(
                    select(BadCaseRow.category_name).where(BadCaseRow.run_id == run_id).distinct()
                ).all()
                if c
            )
            hints = sorted(
                h
                for h in session.scalars(
                    select(BadCaseRow.hint).where(BadCaseRow.run_id == run_id).distinct()
                ).all()
                if h
            )

        items = [
            {
                "kind": r.kind,
                "image_id": str(r.image_id),
                "file_name": r.file_name,
                "category_id": r.category_id,
                "name": r.category_name,
                "score": r.score,
                "hint": r.hint,
                "bbox": r.bbox_json,
                "best_same_class_iou": r.best_same_class_iou,
                "best_other_class_iou": r.best_other_class_iou,
                "image_url": f"/api/runs/{quote(run_id, safe='')}/images/{r.image_id}",
                "image_width": r.image_width,
                "image_height": r.image_height,
            }
            for r in rows
        ]
        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "categories": categories,
            "hints": hints,
            "storage_backend": self.dialect_name,
        }

    def explain_query_plan(
        self,
        run_id: str,
        kind: str = "FN",
        category_name: str = "person",
        hint: str = "no_same_class_overlap",
    ) -> list[str]:
        """返回数据库执行计划文本，用于自动化测试验证联合索引命中。"""
        with self.engine.connect() as conn:
            if self.dialect_name == "sqlite":
                rows = conn.execute(
                    text(
                        "EXPLAIN QUERY PLAN "
                        "SELECT id FROM bad_cases "
                        "WHERE run_id = :r AND kind = :k AND category_name = :c AND hint = :h "
                        "LIMIT 30 OFFSET 0"
                    ),
                    {"r": run_id, "k": kind, "c": category_name, "h": hint},
                ).fetchall()
                return [str(tuple(row)) for row in rows]
            rows = conn.execute(
                text(
                    "EXPLAIN SELECT id FROM bad_cases "
                    "WHERE run_id = :r AND kind = :k AND category_name = :c AND hint = :h "
                    "LIMIT 30 OFFSET 0"
                ),
                {"r": run_id, "k": kind, "c": category_name, "h": hint},
            ).fetchall()
            return [str(tuple(row)) for row in rows]

    def dispose(self) -> None:
        self.engine.dispose()


class DistributedJobStore:
    """供 FastAPI 与 Celery 多 Worker 共享的任务状态仓库。"""

    def __init__(self, root: Path | None = None, database_url: str | None = None) -> None:
        self.database_url = resolve_database_url(root=root, database_url=database_url)
        self.engine = create_storage_engine(self.database_url)

    def create_job(
        self,
        job_id: str,
        kind: str,
        params: dict[str, Any],
        dispatcher: str = "celery",
    ) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        row = DistributedJobRow(
            id=job_id,
            kind=kind,
            status="queued",
            dispatcher=dispatcher,
            params_json=json.dumps(params, ensure_ascii=False),
            created_at=ts,
        )
        with Session(self.engine) as session:
            session.add(row)
            session.commit()
        return self.get_job(job_id)

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with Session(self.engine) as session:
            row = session.get(DistributedJobRow, job_id)
            if row is None:
                raise KeyError(f"Distributed job not found: {job_id}")
            for key, val in fields.items():
                if key == "result" and isinstance(val, dict):
                    row.result_json = json.dumps(val, ensure_ascii=False)
                elif hasattr(row, key):
                    setattr(row, key, val)
            session.commit()
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any]:
        with Session(self.engine) as session:
            row = session.get(DistributedJobRow, job_id)
            if row is None:
                raise KeyError(f"Distributed job not found: {job_id}")
            return {
                "id": row.id,
                "kind": row.kind,
                "status": row.status,
                "dispatcher": row.dispatcher,
                "worker_node": row.worker_node,
                "celery_task_id": row.celery_task_id,
                "params": json.loads(row.params_json or "{}"),
                "result": json.loads(row.result_json or "{}"),
                "error": row.error,
                "created_at": row.created_at,
                "started_at": row.started_at,
                "finished_at": row.finished_at,
            }

    def dispose(self) -> None:
        self.engine.dispose()
