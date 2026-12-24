import json

from fastapi.testclient import TestClient

from detection_eval.platform_api import create_app
from detection_eval.platform_jobs import JobManager


def make_client(tmp_path):
    directory = tmp_path / "reports/baseline"
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps({"scope": {"images": 8}, "coco": {"map": .2}, "operating_point": {}, "per_class": [{"name": "person", "map": .2}]}))
    (directory / "bad_cases.csv").write_text("kind,image_id,file_name,category_id,name,hint,bbox\nFP,1,1.jpg,1,person,test,[]\nFN,1,1.jpg,1,person,test,[]\n")
    manager = JobManager(tmp_path)
    return TestClient(create_app(tmp_path, manager, start_worker=False)), manager


def test_overview_runs_report_and_job_contract(tmp_path):
    client, manager = make_client(tmp_path)
    with client:
        assert client.get("/api/health").json() == {"service": "cv-detection-platform", "ready": True, "readonly_demo": False}
        overview = client.get("/api/overview").json()
        assert overview["baseline"]["sample_size"] == 8
        assert overview["dataset"]["available"] is False
        assert overview["jobs"]["total"] == 0
        assert client.get("/api/runs").json()["items"][0]["id"] == "baseline"
        assert client.get("/api/runs/baseline").json()["per_class"][0]["name"] == "person"
        response = client.post("/api/jobs", json={"kind": "evaluation", "sample_size": 8})
        assert response.status_code == 201
        job = response.json()
        assert job["status"] == "queued" and job["progress"]["current"] == 0
        assert client.get("/api/jobs").json()["items"][0]["id"] == job["id"]
        assert client.get(f"/api/jobs/{job['id']}/logs").json() == {"text": "", "next_offset": 0}
        assert client.post(f"/api/jobs/{job['id']}/cancel").json()["status"] == "cancelled"
        assert client.get("/api/reports/performance").json()["summary"] is None


def test_invalid_parameters_missing_ids_and_pagination(tmp_path):
    client, _ = make_client(tmp_path)
    with client:
        assert client.post("/api/jobs", json={"kind": "evaluation", "weights": "external.pt"}).status_code == 422
        assert client.post("/api/jobs", json={"kind": "regression", "baseline_run_id": "unknown", "candidate_run_id": "baseline"}).status_code == 404
        assert client.get("/api/jobs/unknown").status_code == 404
        assert client.get("/api/runs/unknown").status_code == 404
        assert client.get("/api/reports/unknown").status_code == 404
        assert client.get("/api/runs/baseline/bad-cases?page=0").status_code == 422
        assert client.get("/api/runs/baseline/bad-cases?page_size=101").status_code == 422
        body = client.get("/api/runs/baseline/bad-cases?page_size=1&page=2").json()
        assert body["total"] == 2 and body["items"][0]["kind"] == "FN"
        assert client.get("/api/runs/baseline/bad-cases?kind=FP").json()["total"] == 1


def test_download_is_limited_to_reports_and_cross_origin_writes_rejected(tmp_path):
    client, _ = make_client(tmp_path)
    (tmp_path / "private.txt").write_text("secret")
    with client:
        assert client.get("/artifacts/baseline/metrics.json").status_code == 200
        assert client.get("/artifacts/%2e%2e/private.txt").status_code == 404
        assert client.get("/artifacts/baseline/missing.json").status_code == 404
        assert client.post("/api/jobs", json={"kind": "tests"}, headers={"Origin": "https://outside.example"}).status_code == 403
        assert client.post("/api/jobs", json={"kind": "tests"}, headers={"Origin": "http://testserver"}).status_code == 201


def test_static_ui_and_shutdown_callback(tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web/index.html").write_text("<title>Workbench</title>")
    (tmp_path / "web/app.js").write_text("window.ready = true;")
    app = create_app(tmp_path, start_worker=False)
    calls = []
    app.state.request_shutdown = lambda: calls.append(True)
    with TestClient(app) as client:
        assert "Workbench" in client.get("/").text
        assert client.get("/static/app.js").text == "window.ready = true;"
        assert client.post("/api/shutdown").json() == {"stopping": True}
        assert calls == [True]


def test_triage_api_scenarios_diagnose_and_validation(tmp_path):
    reg_dir = tmp_path / "reports/regression"
    reg_dir.mkdir(parents=True)
    (reg_dir / "comparison.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "comparable": True,
                "passed": True,
                "image_count": 8,
                "metrics": [
                    {"metric": "map", "baseline": 0.4, "candidate": 0.45, "delta": 0.05, "max_drop": 0.01, "pass": True},
                    {"metric": "recall", "baseline": 0.5, "candidate": 0.52, "delta": 0.02, "max_drop": 0.02, "pass": True},
                ],
                "config_changes": [],
            }
        ),
        encoding="utf-8",
    )
    client, _ = make_client(tmp_path)
    with client:
        sc = client.get("/api/triage/scenarios")
        assert sc.status_code == 200
        assert sc.json()["regression_runs"][0]["run_id"] == "default"

        assert client.post("/api/triage/diagnose", json={"question": "   "}).status_code == 422
        assert client.post("/api/triage/diagnose", json={"question": "test", "provider_mode": "invalid"}).status_code == 422

        ok = client.post(
            "/api/triage/diagnose",
            json={"question": "检查主回归门禁", "run_id": "default", "provider_mode": "deterministic"},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["verdict"] == "PASS"
        assert body["grounding_check"]["passed"] is True
        assert body["tool_trace"][0]["tool"] == "get_regression_summary"

        traversal = client.post(
            "/api/triage/diagnose",
            json={"question": "检查回归", "run_id": "../../etc/passwd", "provider_mode": "deterministic"},
        )
        assert traversal.status_code == 200
        assert traversal.json()["verdict"] == "INSUFFICIENT_EVIDENCE"
        assert traversal.json()["tool_trace"][0]["ok"] is False

        ev = client.get("/api/triage/eval")
        assert ev.status_code == 200
        assert ev.json()["summary"] is None


def test_readonly_demo_blocks_jobs_and_shutdown_but_allows_triage_and_proxy_origin(tmp_path):
    reg_dir = tmp_path / "reports/regression"
    reg_dir.mkdir(parents=True)
    (reg_dir / "comparison.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "comparable": True,
                "passed": True,
                "image_count": 8,
                "metrics": [
                    {"metric": "map", "baseline": 0.4, "candidate": 0.45, "delta": 0.05, "max_drop": 0.01, "pass": True},
                ],
                "config_changes": [],
            }
        ),
        encoding="utf-8",
    )
    app = create_app(tmp_path, start_worker=False, readonly_demo=True)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["readonly_demo"] is True
        assert client.get("/api/overview").json()["readonly_demo"] is True
        assert client.post("/api/jobs", json={"kind": "tests"}).status_code == 403
        assert client.post("/api/jobs/any/cancel").status_code == 403
        assert client.post("/api/shutdown").status_code == 403
        # 支持 Hugging Face Spaces 反代 X-Forwarded-Host 同源校验
        resp = client.post(
            "/api/triage/diagnose",
            json={"question": "检查主回归门禁", "run_id": "default", "provider_mode": "deterministic"},
            headers={
                "Origin": "https://demo-user-detection-test-lab.hf.space",
                "X-Forwarded-Host": "demo-user-detection-test-lab.hf.space",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["verdict"] == "PASS"
