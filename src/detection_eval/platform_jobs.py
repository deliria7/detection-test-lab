"""Persistent single-worker jobs wrapping the project's existing command-line tools."""
from __future__ import annotations

import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Callable
from urllib.parse import quote
import uuid
import xml.etree.ElementTree as ET

import yaml


KINDS = {"evaluation", "robustness", "regression", "performance", "tests", "pipeline"}
TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    if not Path(path).exists():
        return default
    return json.loads(Path(path).read_text(encoding="utf-8"))


def artifact_path(root: Path, relative: str):
    base = (root / "reports").resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise FileNotFoundError("Report file not found")
    return target


def artifacts(root, directory):
    if not directory.exists():
        return []
    return [{"name": p.relative_to(directory).as_posix(),
             "url": "/artifacts/" + quote(p.relative_to(root / "reports").as_posix(), safe="/")}
            for p in sorted(directory.rglob("*")) if p.is_file() and p.resolve().is_relative_to((root / "reports").resolve())]


def validate_params(value):
    allowed = {"kind", "model", "sample_size", "baseline_run_id", "candidate_run_id",
               "allow_weights_change", "requests_per_level", "concurrency"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("Unknown job parameters")
    p = {"model": "n", "sample_size": 500, "allow_weights_change": False,
         "requests_per_level": 50, "concurrency": [1, 4, 8], **value}
    if p.get("kind") not in KINDS or p["model"] not in {"n", "s"}:
        raise ValueError("Choose a supported job kind and model n/s")
    if type(p["sample_size"]) is not int or not 1 <= p["sample_size"] <= 500:
        raise ValueError("sample_size must be an integer from 1 to 500")
    if p["kind"] in {"robustness", "pipeline"} and 100 < p["sample_size"] < 500:
        raise ValueError("Robustness sample_size must be 1..100 or 500")
    if type(p["requests_per_level"]) is not int or not 10 <= p["requests_per_level"] <= 200:
        raise ValueError("requests_per_level must be 10..200")
    if not isinstance(p["concurrency"], list) or not p["concurrency"] or any(type(v) is not int or v not in {1, 4, 8} for v in p["concurrency"]) or len(set(p["concurrency"])) != len(p["concurrency"]):
        raise ValueError("concurrency must be a unique nonempty subset of [1,4,8]")
    if type(p["allow_weights_change"]) is not bool:
        raise ValueError("allow_weights_change must be boolean")
    if p["kind"] == "regression" and any(not isinstance(p.get(k), str) or not p[k] for k in ("baseline_run_id", "candidate_run_id")):
        raise ValueError("Select two completed evaluation runs")
    return p


class RunRepository:
    def __init__(self, root: Path, manager=None):
        self.root = Path(root).resolve()
        self.manager = manager
        self._bad_case_store = None

    def _get_bad_case_store(self):
        if self._bad_case_store is None:
            from .storage import BadCaseStore

            self._bad_case_store = BadCaseStore(root=self.root)
        return self._bad_case_store

    def directories(self):
        found = {name: self.root / "reports" / name for name in ("baseline", "candidate_yolo11s")}
        if self.manager:
            for job in self.manager.list_jobs():
                if job["kind"] not in {"evaluation", "pipeline"}:
                    continue
                if job["status"] != "succeeded" and not (job["kind"] == "pipeline" and job["status"] == "failed"):
                    continue
                base = self.manager.directory(job["id"])
                stages = [base / "evaluation"] if job["kind"] == "evaluation" else [base / "evaluation_n", base / "evaluation_s"]
                for index, stage in enumerate(stages):
                    if job["kind"] == "pipeline" and job["progress"].get("current", 0) < index + 1:
                        continue
                    metrics = sorted(stage.rglob("metrics.json")) if stage.exists() else []
                    if metrics and all((metrics[0].parent / name).is_file() for name in ("inference.json", "predictions.json")):
                        run_id = job["id"] if job["kind"] == "evaluation" else job["id"] + (":n" if stage.name.endswith("_n") else ":s")
                        found[run_id] = metrics[0].parent
        return {k: v for k, v in found.items() if (v / "metrics.json").is_file()}

    def directory(self, run_id):
        try:
            return self.directories()[run_id]
        except KeyError:
            raise KeyError("Evaluation run not found") from None

    def detail(self, run_id, full=True):
        directory = self.directory(run_id)
        m = read_json(directory / "metrics.json")
        config = m.get("config", {})
        weight = str(config.get("weights", ""))
        result = {"id": run_id, "model": "s" if "11s" in weight or run_id == "candidate_yolo11s" else "n",
                  "sample_size": m.get("scope", {}).get("images"), "coco": m.get("coco", {}),
                  "operating_point": m.get("operating_point", {}), "scope": m.get("scope", {}),
                  "source": directory.relative_to(self.root).as_posix(),
                  "created_at": datetime.fromtimestamp((directory / "metrics.json").stat().st_mtime, timezone.utc).isoformat()}
        if full:
            result.update(metrics=m, per_class=m.get("per_class", []), artifacts=artifacts(self.root, directory))
        return result

    def list_runs(self):
        return [self.detail(k, full=False) for k in self.directories()]

    def bad_cases(self, run_id, kind="", hint="", category="", page=1, page_size=30):
        directory = self.directory(run_id)
        images = {str(r["image_id"]): r for r in read_json(directory / "inference.json", {}).get("images", [])}
        path = directory / "bad_cases.csv"
        if not path.exists():
            return {"items": [], "total": 0, "page": page, "page_size": page_size, "categories": [], "hints": []}
        try:
            store = self._get_bad_case_store()
            store.ensure_synced(run_id=run_id, csv_path=path, image_meta=images)
            return store.query(
                run_id=run_id,
                kind=kind,
                hint=hint,
                category=category,
                page=page,
                page_size=page_size,
            )
        except ImportError:
            rows = []
            categories, hints = set(), set()
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    categories.add(row["name"])
                    hints.add(row["hint"])
                    if kind and row["kind"] != kind:
                        continue
                    if hint and row.get("hint") != hint:
                        continue
                    if category and category not in {row.get("category_id"), row.get("name")}:
                        continue
                    image = images.get(str(row["image_id"]), {})
                    row["image_url"] = f"/api/runs/{quote(run_id, safe='')}/images/{row['image_id']}"
                    row["image_width"], row["image_height"] = image.get("width"), image.get("height")
                    rows.append(row)
            start = (page - 1) * page_size
            return {"items": rows[start:start + page_size], "total": len(rows), "page": page, "page_size": page_size,
                    "categories": sorted(categories), "hints": sorted(hints)}

    def report(self, kind):
        folders = {"robustness": "robustness_yolo11n", "regression": "regression", "performance": "performance", "tests": "tests"}
        if kind not in folders:
            raise KeyError("Report kind not found")
        directory = self.root / "reports" / folders[kind]
        return {"kind": kind, "summary": self.report_summary(kind, directory), "artifacts": artifacts(self.root, directory)}

    @staticmethod
    def report_summary(kind, directory):
        if kind == "tests":
            path = directory / "junit.xml"
            if not path.exists():
                return None
            tree = ET.parse(path).getroot()
            suites = [tree] if tree.tag == "testsuite" else list(tree.findall("testsuite"))
            return {key: sum(float(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped", "time")}
        return read_json(directory / ("comparison.json" if kind == "regression" else "summary.json"))


class JobManager:
    def __init__(self, root: Path, executor: Callable | None = None):
        self.root = Path(root).resolve()
        self.state_dir = self.root / ".platform"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "platform.db"
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._worker = None
        self._active_id = None
        self.executor = executor or self._execute
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, status TEXT, params TEXT, created_at TEXT, started_at TEXT, finished_at TEXT, progress TEXT, error TEXT, returncode INTEGER)")
            db.execute("UPDATE jobs SET status='interrupted', finished_at=?, error='Platform stopped before this task finished' WHERE status='running'", (now(),))
        self.runs = RunRepository(self.root, self)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.db_path, timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    def directory(self, job_id):
        return self.root / "reports" / "platform_runs" / job_id

    def start(self):
        if self._worker and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._work, name="platform-single-worker", daemon=True)
        self._worker.start()

    def shutdown(self):
        self._stop.set()
        self._cancel.set()
        self._wake.set()
        if self._worker:
            self._worker.join(timeout=25)
            if self._worker.is_alive():
                raise RuntimeError("Task worker did not stop")

    def submit(self, params):
        params = validate_params(params)
        if params["kind"] == "regression":
            self.runs.directory(params["baseline_run_id"])
            self.runs.directory(params["candidate_run_id"])
        job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10]
        directory = self.directory(job_id)
        directory.mkdir(parents=True)
        (directory / "request.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
        (directory / "job.log").touch()
        with self._lock, self._db() as db:
            db.execute("INSERT INTO jobs(id,kind,status,params,created_at,progress) VALUES(?,?,'queued',?,?,?)",
                       (job_id, params["kind"], json.dumps(params), now(), json.dumps({"stage": "queued", "current": 0, "total": 1})))
        self._wake.set()
        return self.get_job(job_id)

    def _row(self, row):
        keys = ["id", "kind", "status", "params", "created_at", "started_at", "finished_at", "progress", "error", "returncode"]
        job = dict(zip(keys, row))
        job["params"], job["progress"] = json.loads(job["params"]), json.loads(job["progress"])
        directory = self.directory(job["id"])
        job["artifacts"] = artifacts(self.root, directory)
        job["result"] = read_json(directory / "result.json")
        return job

    def list_jobs(self):
        with self._lock, self._db() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
        return [self._row(row) for row in rows]

    def get_job(self, job_id):
        with self._lock, self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError("Task not found")
        return self._row(row)

    def _update(self, job_id, **changes):
        with self._lock, self._db() as db:
            db.execute("UPDATE jobs SET " + ",".join(k + "=?" for k in changes) + " WHERE id=?", (*[json.dumps(v) if k == "progress" else v for k, v in changes.items()], job_id))

    def logs(self, job_id, offset=0):
        self.get_job(job_id)
        path = self.directory(job_id) / "job.log"
        with path.open("rb") as stream:
            stream.seek(min(offset, path.stat().st_size))
            data = stream.read(256 * 1024)
            return {"text": data.decode("utf-8", errors="replace"), "next_offset": stream.tell()}

    def cancel(self, job_id):
        with self._lock:
            job = self.get_job(job_id)
            if job["status"] == "queued":
                self._update(job_id, status="cancelled", finished_at=now())
            elif job["status"] == "running" and self._active_id == job_id:
                self._cancel.set()
            elif job["status"] not in TERMINAL:
                raise ValueError("Task state is changing; retry cancellation")
        return self.get_job(job_id)

    def _yaml(self, directory, name, config):
        path = directory / name
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path

    def commands(self, job):
        p, directory = job["params"], self.directory(job["id"])
        model = p["model"]
        stages = []
        def script(name, *args):
            return [sys.executable, "-u", str(self.root / "scripts" / name), *map(str, args)]
        def evaluation(m, stage):
            args = ["--config", self.root / "configs/evaluation.yaml", "--weights", f"weights/yolo11{m}.pt", "--output", directory / stage]
            if p["sample_size"] != 500:
                args += ["--limit", p["sample_size"]]
            stages.append((stage, script("evaluate_dataset.py", *args)))
            out = directory / stage
            return out if p["sample_size"] == 500 else out / f"smoke_{p['sample_size']}"
        def robustness():
            evaluation_config = yaml.safe_load((self.root / "configs/evaluation.yaml").read_text(encoding="utf-8"))
            evaluation_config["weights"] = f"weights/yolo11{model}.pt"
            eval_path = self._yaml(directory, "robustness_evaluation.yaml", evaluation_config)
            config = yaml.safe_load((self.root / "configs/robustness.yaml").read_text(encoding="utf-8"))
            config["evaluation_config"] = str(eval_path)
            config_path = self._yaml(directory, "robustness.yaml", config)
            stages.append(("robustness", script("evaluate_robustness.py", "--config", config_path, "--sample-size", p["sample_size"], "--output", directory / "robustness")))
        def regression(a, b, allow=False):
            args = [a, b, "--config", self.root / "configs/regression.yaml", "--output", directory / "regression"]
            if allow:
                args += ["--allow-config-change", "weights"]
            stages.append(("regression", script("compare_runs.py", *args)))
        def performance():
            config = yaml.safe_load((self.root / "configs/performance.yaml").read_text(encoding="utf-8"))
            config.update(weights=f"weights/yolo11{model}.pt", output=str(directory / "performance"), concurrency=p["concurrency"], requests_per_level=p["requests_per_level"])
            stages.append(("performance", script("benchmark_performance.py", "--config", self._yaml(directory, "performance.yaml", config))))
        def tests():
            out = directory / "tests"
            out.mkdir(exist_ok=True)
            stages.append(("tests", [sys.executable, "-u", "-m", "pytest", str(self.root / "tests"), "-q", f"--junitxml={out / 'junit.xml'}"]))
        kind = job["kind"]
        if kind == "evaluation": evaluation(model, "evaluation")
        elif kind == "robustness": robustness()
        elif kind == "regression": regression(self.runs.directory(p["baseline_run_id"]), self.runs.directory(p["candidate_run_id"]), p["allow_weights_change"])
        elif kind == "performance": performance()
        elif kind == "tests": tests()
        elif kind == "pipeline":
            a, b = evaluation("n", "evaluation_n"), evaluation("s", "evaluation_s")
            robustness()
            regression(a, b, True)
            performance()
            tests()
        return stages

    def _work(self):
        while not self._stop.is_set():
            with self._lock, self._db() as db:
                row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
                if row:
                    self._active_id = row[0]
                    self._cancel.clear()
                    db.execute("UPDATE jobs SET status='running',started_at=? WHERE id=?", (now(), row[0]))
            if not row:
                self._wake.wait(.5)
                self._wake.clear()
                continue
            job_id = row[0]
            try:
                job = self.get_job(job_id)
                stages = self.commands(job)
                quality_gate_failed = False
                for i, (stage, command) in enumerate(stages):
                    if self._cancel.is_set():
                        break
                    self._update(job_id, progress={"stage": stage, "current": i, "total": len(stages)})
                    with (self.directory(job_id) / "job.log").open("a", encoding="utf-8") as log:
                        log.write(f"\n[{now()}] Starting {stage}\n")
                        log.flush()
                        code = self.executor(job, command, log, self._cancel)
                    self._update(job_id, returncode=code)
                    if self._cancel.is_set():
                        break
                    comparison = read_json(self.directory(job_id) / "regression/comparison.json") if stage == "regression" and code == 1 else None
                    gate_failure = (stage == "regression" and code == 1 and isinstance(comparison, dict)
                                    and comparison.get("status") == "FAIL" and comparison.get("comparable") is True
                                    and comparison.get("passed") is False)
                    if gate_failure:
                        quality_gate_failed = True
                        with (self.directory(job_id) / "job.log").open("a", encoding="utf-8") as log:
                            log.write(f"[{now()}] 回归效果门禁未通过；保留FAIL并继续收集后续阶段证据。\n")
                    elif code != 0:
                        raise RuntimeError(f"{stage} exited with status {code}; inspect the task log")
                    stage_dir = self.directory(job_id) / stage
                    if stage.startswith("evaluation"):
                        if job["params"]["sample_size"] != 500:
                            stage_dir /= f"smoke_{job['params']['sample_size']}"
                        expected = ["metrics.json", "inference.json", "predictions.json"]
                    else:
                        expected = {"robustness": ["summary.json"], "regression": ["comparison.json"],
                                    "performance": ["summary.json"], "tests": ["junit.xml"]}[stage]
                    if any(not (stage_dir / name).is_file() for name in expected):
                        raise RuntimeError(f"{stage} exited without its required report files")
                    self._update(job_id, progress={"stage": stage, "current": i + 1, "total": len(stages)})
                if self._cancel.is_set():
                    self._update(job_id, status="interrupted" if self._stop.is_set() else "cancelled", finished_at=now())
                else:
                    result = self._results(job)
                    (self.directory(job_id) / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                    if quality_gate_failed:
                        self._update(job_id, status="failed", finished_at=now(), returncode=1,
                                     error="回归效果门禁未通过，其他阶段完成")
                    else:
                        self._update(job_id, status="succeeded", finished_at=now())
            except Exception as exc:
                try:
                    (self.directory(job_id) / "result.json").write_text(json.dumps(self._results(self.get_job(job_id)), ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass  # Preserve the original execution failure, even if an incomplete report cannot be read.
                self._update(job_id, status="failed", finished_at=now(), error=f"{type(exc).__name__}: {exc}")
            finally:
                with self._lock:
                    self._active_id = None

    def _results(self, job):
        directory = self.directory(job["id"])
        result = {}
        for kind in ("robustness", "regression", "performance", "tests"):
            if (directory / kind).exists():
                result[kind] = self.runs.report_summary(kind, directory / kind)
        for stage in ("evaluation", "evaluation_n", "evaluation_s"):
            paths = list((directory / stage).rglob("metrics.json")) if (directory / stage).exists() else []
            if paths:
                m = read_json(paths[0])
                result[stage] = {k: m.get(k) for k in ("coco", "operating_point", "scope")}
        return result

    def _execute(self, job, command, log, cancel):
        import os
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = str(self.root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        process = subprocess.Popen(command, cwd=self.root, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while process.poll() is None:
                if cancel.wait(.15):
                    self._terminate_tree(process)
                    break
            return process.wait()
        finally:
            if process.poll() is None:
                self._terminate_tree(process)

    @staticmethod
    def _terminate_tree(process):
        import psutil
        try:
            parent = psutil.Process(process.pid)
            targets = parent.children(recursive=True) + [parent]
        except psutil.NoSuchProcess:
            return
        for child in targets:
            try: child.terminate()
            except psutil.NoSuchProcess: pass
        _, alive = psutil.wait_procs(targets, timeout=5)
        for child in alive:
            try: child.kill()
            except psutil.NoSuchProcess: pass
        psutil.wait_procs(alive, timeout=5)
