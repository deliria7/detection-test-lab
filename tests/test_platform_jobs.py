import json
from pathlib import Path
import threading
import time
import subprocess
import sys

import pytest

from detection_eval.platform_jobs import JobManager, RunRepository, artifact_path, validate_params


def wait_status(manager, job_id, status, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get_job(job_id)
        if job["status"] in status:
            return job
        time.sleep(.01)
    raise AssertionError(manager.get_job(job_id))


def junit_executor(job, command, log, cancel):
    log.write("real captured fake-runner output\n")
    target = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--junitxml=")))
    target.write_text('<testsuites><testsuite tests="3" failures="0" errors="0" skipped="0" time="0.1"/></testsuites>', encoding="utf-8")
    return 0


def write_run(root, name="baseline", images=8):
    directory = root / "reports" / name
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps({"scope": {"images": images}, "coco": {"map": .4}, "operating_point": {"precision": .75}, "per_class": [{"name": "person", "map": .3}], "config": {"weights": "weights/yolo11n.pt"}}), encoding="utf-8")
    (directory / "inference.json").write_text('{"images": []}', encoding="utf-8")
    (directory / "predictions.json").write_text('[]', encoding="utf-8")
    return directory


@pytest.mark.parametrize("params", [
    {"kind": "eval"}, {"kind": "evaluation", "sample_size": 0},
    {"kind": "evaluation", "sample_size": 501}, {"kind": "evaluation", "sample_size": True},
    {"kind": "evaluation", "model": "../../x"}, {"kind": "tests", "command": "anything"},
    {"kind": "performance", "requests_per_level": 201}, {"kind": "performance", "requests_per_level": 9},
    {"kind": "performance", "concurrency": [2]}, {"kind": "performance", "concurrency": [1, 1]},
    {"kind": "performance", "concurrency": []}, {"kind": "robustness", "sample_size": 101},
    {"kind": "regression"}, {"kind": "regression", "baseline_run_id": "a", "candidate_run_id": 4},
    {"kind": "evaluation", "allow_weights_change": "false"},
])
def test_rejects_unsupported_parameters(params):
    with pytest.raises(ValueError):
        validate_params(params)


def test_restart_keeps_queued_and_marks_active_interrupted(tmp_path):
    first = JobManager(tmp_path)
    queued = first.submit({"kind": "tests"})
    active = first.submit({"kind": "tests"})
    first._update(active["id"], status="running")
    restarted = JobManager(tmp_path, junit_executor)
    assert restarted.get_job(active["id"])["status"] == "interrupted"
    assert restarted.get_job(queued["id"])["status"] == "queued"
    restarted.start()
    try:
        assert wait_status(restarted, queued["id"], {"succeeded", "failed"})["status"] == "succeeded"
    finally:
        restarted.shutdown()


def test_single_worker_serializes_tasks_and_persists_logs(tmp_path):
    active, maximum = 0, 0
    lock = threading.Lock()
    def execute(job, command, log, cancel):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(.03)
        result = junit_executor(job, command, log, cancel)
        with lock:
            active -= 1
        return result
    manager = JobManager(tmp_path, execute)
    ids = [manager.submit({"kind": "tests"})["id"] for _ in range(3)]
    manager.start()
    try:
        for job_id in ids:
            assert wait_status(manager, job_id, {"succeeded", "failed"})["status"] == "succeeded"
        assert maximum == 1
        log = manager.logs(ids[0])
        assert "fake-runner output" in log["text"]
        assert manager.logs(ids[0], log["next_offset"])["text"] == ""
        assert manager.get_job(ids[0])["result"]["tests"]["tests"] == 3
    finally:
        manager.shutdown()


def test_nonzero_exit_records_failure_without_fake_success(tmp_path):
    manager = JobManager(tmp_path, lambda *args: 17)
    job = manager.submit({"kind": "tests"})
    manager.start()
    try:
        result = wait_status(manager, job["id"], {"failed", "succeeded"})
        assert result["status"] == "failed"
        assert result["returncode"] == 17
        assert "17" in result["error"]
    finally:
        manager.shutdown()


def test_zero_exit_without_artifacts_is_not_success(tmp_path):
    manager = JobManager(tmp_path, lambda *args: 0)
    job = manager.submit({"kind": "tests"})
    manager.start()
    try:
        assert wait_status(manager, job["id"], {"failed", "succeeded"})["status"] == "failed"
    finally:
        manager.shutdown()


def test_cancels_queued_and_active_without_running_queued_task(tmp_path):
    entered = threading.Event()
    def execute(job, command, log, cancel):
        entered.set()
        assert cancel.wait(4)
        return -15
    manager = JobManager(tmp_path, execute)
    first = manager.submit({"kind": "tests"})
    queued = manager.submit({"kind": "tests"})
    assert manager.cancel(queued["id"])["status"] == "cancelled"
    manager.start()
    try:
        assert entered.wait(2)
        manager.cancel(first["id"])
        assert wait_status(manager, first["id"], {"cancelled"})["returncode"] == -15
        assert manager.get_job(queued["id"])["started_at"] is None
    finally:
        manager.shutdown()


def test_shutdown_interrupts_active_and_leaves_queue_for_restart(tmp_path):
    entered = threading.Event()
    def execute(job, command, log, cancel):
        entered.set()
        cancel.wait(4)
        return -15
    manager = JobManager(tmp_path, execute)
    active = manager.submit({"kind": "tests"})
    queued = manager.submit({"kind": "tests"})
    manager.start()
    assert entered.wait(2)
    manager.shutdown()
    assert manager.get_job(active["id"])["status"] == "interrupted"
    assert manager.get_job(queued["id"])["status"] == "queued"


def test_historical_scope_and_badcase_pagination_are_not_inflated(tmp_path):
    directory = write_run(tmp_path)
    (directory / "inference.json").write_text(json.dumps({"images": [{"image_id": 1, "width": 100, "height": 80}]}), encoding="utf-8")
    (directory / "bad_cases.csv").write_text("kind,image_id,file_name,category_id,name,hint,bbox\nFP,1,1.jpg,1,person,localization_overlap,[]\nFN,1,1.jpg,1,person,no_overlap,[]\nFP,1,1.jpg,2,bicycle,no_overlap,[]\n", encoding="utf-8")
    runs = RunRepository(tmp_path)
    assert runs.list_runs()[0]["sample_size"] == 8
    result = runs.bad_cases("baseline", kind="FP", page=2, page_size=1)
    assert result["total"] == 2 and result["items"][0]["name"] == "bicycle"
    assert result["items"][0]["image_width"] == 100
    assert runs.bad_cases("baseline", category="person")["total"] == 2
    assert runs.bad_cases("baseline", category="person")["categories"] == ["bicycle", "person"]


def test_artifacts_reject_path_escape_and_external_symlink(tmp_path):
    directory = write_run(tmp_path)
    outside = tmp_path / "private.txt"
    outside.write_text("secret")
    assert artifact_path(tmp_path, "baseline/metrics.json") == (directory / "metrics.json").resolve()
    with pytest.raises(FileNotFoundError):
        artifact_path(tmp_path, "../private.txt")
    with pytest.raises(FileNotFoundError):
        artifact_path(tmp_path, str(outside.resolve()))


def test_cli_destinations_are_private_and_smoke_size_is_explicit(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/evaluation.yaml").write_text("weights: weights/yolo11n.pt\noutput: reports/baseline\n")
    manager = JobManager(tmp_path)
    job = manager.submit({"kind": "evaluation", "model": "s", "sample_size": 8})
    _, command = manager.commands(job)[0]
    assert command[command.index("--limit") + 1] == "8"
    assert command[command.index("--weights") + 1] == "weights/yolo11s.pt"
    assert Path(command[command.index("--output") + 1]).is_relative_to(manager.directory(job["id"]))
    assert not (tmp_path / "reports/baseline").exists()


def test_only_completed_new_evaluations_are_browsable(tmp_path):
    manager = JobManager(tmp_path)
    job = manager.submit({"kind": "evaluation", "sample_size": 8})
    write_run(tmp_path, f"platform_runs/{job['id']}/evaluation/smoke_8", 8)
    assert manager.runs.list_runs() == []
    manager._update(job["id"], status="succeeded")
    assert manager.runs.list_runs()[0]["sample_size"] == 8
    assert manager.runs.list_runs()[0]["id"] == job["id"]


def test_real_subprocess_cancel_kills_only_this_job_tree(tmp_path):
    import psutil
    pid_file = tmp_path / "child_pids.json"
    script = ("import subprocess,sys,json,time,os; "
              "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
              "tmp=sys.argv[1]+'.tmp'; f=open(tmp,'w'); f.write(json.dumps([os.getpid(),child.pid])); f.close(); "
              "os.replace(tmp,sys.argv[1]); time.sleep(60)")
    class ProcessManager(JobManager):
        def commands(self, job):
            return [("tests", [sys.executable, "-u", "-c", script, str(pid_file)])]
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    manager = ProcessManager(tmp_path)
    job = manager.submit({"kind": "tests"})
    manager.start()
    try:
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert pid_file.exists()
        pids = json.loads(pid_file.read_text())
        manager.cancel(job["id"])
        assert wait_status(manager, job["id"], {"cancelled"}, timeout=15)["status"] == "cancelled"
        assert all(not psutil.pid_exists(pid) for pid in pids)
        assert unrelated.poll() is None
    finally:
        manager.shutdown()
        unrelated.terminate()
        unrelated.wait(timeout=5)


def pipeline_manager(tmp_path, failure_stage=None, failure_code=1):
    stages = ["evaluation_n", "evaluation_s", "robustness", "regression", "performance", "tests"]
    calls = []
    class PipelineManager(JobManager):
        def commands(self, job):
            return [(stage, [stage]) for stage in stages]
    def execute(job, command, log, cancel):
        stage = command[0]
        calls.append(stage)
        directory = tmp_path / "reports/platform_runs" / job["id"] / stage
        directory.mkdir(parents=True, exist_ok=True)
        if stage.startswith("evaluation"):
            write_run(tmp_path, f"platform_runs/{job['id']}/{stage}/smoke_8", 8)
        elif stage == "robustness":
            (directory / "summary.json").write_text('{"scenarios": {"clean": {}}}')
        elif stage == "regression":
            (directory / "comparison.json").write_text(json.dumps({"status": "FAIL", "passed": False, "comparable": True, "metrics": [{"metric": "recall", "delta": -.073, "max_drop": .02, "pass": False}]}))
        elif stage == "performance":
            (directory / "summary.json").write_text('{"complete": true, "total_requests": 30}')
        elif stage == "tests":
            (directory / "junit.xml").write_text('<testsuite tests="3" failures="0" errors="0"/>')
        return failure_code if stage == failure_stage else 1 if stage == "regression" else 0
    return PipelineManager(tmp_path, execute), calls


def test_pipeline_quality_gate_failure_collects_all_remaining_evidence(tmp_path):
    manager, calls = pipeline_manager(tmp_path)
    job = manager.submit({"kind": "pipeline", "sample_size": 8})
    manager.start()
    try:
        result = wait_status(manager, job["id"], {"failed", "succeeded"})
        assert result["status"] == "failed" and result["returncode"] == 1
        assert result["error"] == "回归效果门禁未通过，其他阶段完成"
        assert calls == ["evaluation_n", "evaluation_s", "robustness", "regression", "performance", "tests"]
        assert result["progress"]["current"] == result["progress"]["total"] == 6
        assert set(result["result"]) == set(calls)
        assert result["result"]["regression"]["status"] == "FAIL"
        assert result["result"]["performance"]["complete"] is True
        assert result["result"]["tests"]["tests"] == 3
        assert {run["id"] for run in manager.runs.list_runs()} == {job["id"] + ":n", job["id"] + ":s"}
    finally:
        manager.shutdown()


@pytest.mark.parametrize("stage,code,expected", [
    ("evaluation_s", 17, ["evaluation_n", "evaluation_s"]),
    ("regression", 2, ["evaluation_n", "evaluation_s", "robustness", "regression"]),
])
def test_pipeline_execution_error_or_incomparable_stops_remaining_stages(tmp_path, stage, code, expected):
    manager, calls = pipeline_manager(tmp_path, stage, code)
    job = manager.submit({"kind": "pipeline", "sample_size": 8})
    manager.start()
    try:
        result = wait_status(manager, job["id"], {"failed", "succeeded"})
        assert result["status"] == "failed" and result["returncode"] == code
        assert calls == expected
        assert "performance" not in result["result"] and "tests" not in result["result"]
        if stage == "evaluation_s":
            assert [r["id"] for r in manager.runs.list_runs()] == [job["id"] + ":n"]
    finally:
        manager.shutdown()


def test_failed_pipeline_does_not_import_unconfirmed_or_incomplete_evaluation(tmp_path):
    manager = JobManager(tmp_path)
    job = manager.submit({"kind": "pipeline", "sample_size": 8})
    n = write_run(tmp_path, f"platform_runs/{job['id']}/evaluation_n/smoke_8", 8)
    write_run(tmp_path, f"platform_runs/{job['id']}/evaluation_s/smoke_8", 8)
    manager._update(job["id"], status="failed", progress={"stage": "evaluation_s", "current": 1, "total": 6})
    assert [r["id"] for r in manager.runs.list_runs()] == [job["id"] + ":n"]
    (n / "predictions.json").unlink()
    assert manager.runs.list_runs() == []
