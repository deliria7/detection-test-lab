"""四大架构升级综合测试：DetectorAdapter、Dynamic Batching、SQLAlchemy 复合索引 + Celery 队列、YAML 门禁与飞书/钉钉告警。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from detection_eval.adapters import (
    CallableAdapter,
    DetectionBox,
    HttpBlackboxAdapter,
    create_adapter,
    evaluate_adapter_on_images,
    list_registered_adapters,
)
from detection_eval.celery_queue import (
    CeleryRedisDispatcher,
    create_celery_app,
    execute_distributed_job,
)
from detection_eval.gate_notify import (
    evaluate_profile_rules,
    get_gate_profile,
    run_ci_gate_and_alert,
    sign_dingtalk_webhook,
)
from detection_eval.service import DynamicBatchInferenceService, create_app
from detection_eval.storage import BadCaseStore
from detection_eval.triage_eval import FAIL_8IMG_RUN_ID
from detection_eval.triage_tools import DEFAULT_REPORTS_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample_jpg_bytes() -> bytes:
    img = np.full((64, 96, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# ============================================================================
# 1. DetectorAdapter 统一协议与远程黑盒 HTTP 插件测试
# ============================================================================
def test_detector_adapter_registry_and_callable_batch(sample_jpg_bytes: bytes) -> None:
    registered = list_registered_adapters()
    assert {"callable", "yolo_local", "http_blackbox", "onnx_local"}.issubset(set(registered))

    batch_calls: list[int] = []

    def single_fn(img):
        return {"detections": [{"class_id": 0, "name": "person", "score": 0.91, "xyxy": [5, 6, 50, 60]}]}

    def batch_fn(imgs):
        batch_calls.append(len(imgs))
        return [single_fn(im) for im in imgs]

    adapter = create_adapter({"backend": "callable", "fn": single_fn, "batch_fn": batch_fn})
    assert isinstance(adapter, CallableAdapter)
    out = adapter.predict_bytes(sample_jpg_bytes)
    assert out.width == 96 and out.height == 64
    assert len(out.detections) == 1 and out.detections[0].name == "person"

    eval_res = evaluate_adapter_on_images(
        adapter,
        [(101, sample_jpg_bytes), (102, sample_jpg_bytes), (103, sample_jpg_bytes)],
        category_name_to_coco_id={"person": 1},
        batch_size=2,
    )
    assert batch_calls == [2, 1]
    assert eval_res["prediction_count"] == 3
    assert eval_res["predictions"][0]["category_id"] == 1
    assert eval_res["predictions"][0]["bbox"] == [5.0, 6.0, 45.0, 54.0]

    with pytest.raises(ValueError):
        DetectionBox(class_id=0, name="bad", score=1.5, xyxy=(0, 0, 10, 10))
    with pytest.raises(ValueError):
        DetectionBox(class_id=0, name="bad", score=0.5, xyxy=(10, 10, 5, 20))


def test_http_blackbox_adapter_retries_and_parses_xywh(sample_jpg_bytes: bytes) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ready": True})
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"detail": "transient busy"})
        return httpx.Response(
            200,
            json={
                "image": {"width": 96, "height": 64},
                "detections": [
                    {"category_id": 1, "label": "person", "score": 0.88, "bbox": [10, 12, 30, 40]}
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = HttpBlackboxAdapter(
            endpoint="http://blackbox.local/predict",
            box_format="xywh",
            retries=1,
            http_client=client,
        )
        assert adapter.health()["ready"] is True
        out = adapter.predict_bytes(sample_jpg_bytes)

    assert attempts["count"] == 2
    assert out.detections[0].xyxy == (10.0, 12.0, 40.0, 52.0)
    assert out.detections[0].name == "person"


# ============================================================================
# 2. Dynamic Batching 动态微批推理服务测试
# ============================================================================
def test_dynamic_batch_service_aggregates_concurrent_requests(sample_jpg_bytes: bytes) -> None:
    batch_sizes_seen: list[int] = []

    class FakeBatchPredictor:
        def __call__(self, image):
            return self.predict_batch([image])[0]

        def predict_batch(self, images):
            batch_sizes_seen.append(len(images))
            time.sleep(0.015)
            return [
                {
                    "detections": [{"class_id": 0, "name": "person", "score": 0.9, "xyxy": [1.0, 2.0, 30.0, 40.0]}],
                    "model_speed_ms": {"inference": 3.0},
                }
                for _ in images
            ]

    service = DynamicBatchInferenceService(FakeBatchPredictor(), max_batch_size=8, max_wait_ms=15.0)
    service.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(service.predict, [sample_jpg_bytes] * 16))
        assert len(responses) == 16
        assert max(batch_sizes_seen) > 1
        assert service.total_batches < 16
        assert service.total_requests == 16
        assert all(r["batch_size"] >= 1 and len(r["detections"]) == 1 for r in responses)
    finally:
        service.shutdown()


def test_dynamic_batch_fastapi_health_and_error_propagation(sample_jpg_bytes: bytes) -> None:
    class FailingBatchPredictor:
        def predict_batch(self, images):
            raise RuntimeError("cuda oom simulated")

    with TestClient(
        create_app(FailingBatchPredictor(), batch_size=4, max_wait_ms=5.0),
        raise_server_exceptions=False,
    ) as client:
        h = client.get("/health").json()
        assert h["ready"] is True and h["batch_mode"] == "dynamic" and h["max_batch_size"] == 4
        r = client.post("/predict", content=sample_jpg_bytes, headers={"Content-Type": "image/jpeg"})
        assert r.status_code == 500


# ============================================================================
# 3. SQLAlchemy 复合索引存储 + Redis/Celery 分布式任务调度测试
# ============================================================================
def test_bad_case_store_uses_composite_index_and_fast_pagination(tmp_path: Path) -> None:
    store = BadCaseStore(root=tmp_path)
    try:
        # 写入 20,000 条模拟错例，验证复合索引命中与毫秒级分页
        rows = [
            {
                "kind": "FN" if i % 2 == 0 else "FP",
                "image_id": i,
                "file_name": f"{i:06d}.jpg",
                "category_id": "1" if i % 5 == 0 else "3",
                "name": "person" if i % 5 == 0 else "car",
                "score": "" if i % 2 == 0 else "0.75",
                "hint": "no_same_class_overlap" if i % 4 == 0 else "localization_overlap",
                "bbox": [10, 10, 40, 40],
            }
            for i in range(20000)
        ]
        assert store.ingest_rows("scale_run", rows) == 20000

        plan = store.explain_query_plan("scale_run", "FN", "person", "no_same_class_overlap")
        assert any("ix_bad_cases_run_kind_cat_hint" in line for line in plan), f"未命中复合索引: {plan}"

        t0 = time.perf_counter()
        page_res = store.query(
            run_id="scale_run",
            kind="FN",
            category="person",
            hint="no_same_class_overlap",
            page=2,
            page_size=25,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert page_res["total"] == 1000
        assert len(page_res["items"]) == 25
        assert page_res["storage_backend"] == "sqlite"
        assert elapsed_ms < 250.0
    finally:
        store.dispose()


def test_celery_dispatcher_eager_execution_updates_shared_job_store(tmp_path: Path) -> None:
    from detection_eval.celery_queue import celery_app

    db_url = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    prev_eager = celery_app.conf.task_always_eager
    prev_prop = celery_app.conf.task_eager_propagates
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True
    dispatcher = CeleryRedisDispatcher(root=REPO_ROOT, database_url=db_url, app=celery_app)
    try:
        submitted = dispatcher.submit(kind="triage_eval", params={})
        final = dispatcher.get_job(submitted["id"])
        assert final["status"] == "succeeded"
        assert final["dispatcher"] == "celery"
        assert final["worker_node"] != ""
        assert final["celery_task_id"] != ""
        assert final["result"]["status"] == "PASS"
        assert final["result"]["metrics"]["passed_cases"] == 16
    finally:
        celery_app.conf.task_always_eager = prev_eager
        celery_app.conf.task_eager_propagates = prev_prop
        dispatcher.close()


# ============================================================================
# 4. 可配置 YAML 门禁 + 飞书/钉钉 Webhook 告警闭环测试
# ============================================================================
def test_configurable_yaml_gate_rules_and_dingtalk_signature() -> None:
    profile = get_gate_profile(REPO_ROOT / "configs/gate_profiles.yaml", "default_500_release")
    assert profile["dataset"] == "coco_val500_v1"

    base = {"coco": {"map": 0.42}, "operating_point": {"recall": 0.52, "precision": 0.74}}
    cand_ok = {"coco": {"map": 0.49}, "operating_point": {"recall": 0.56, "precision": 0.75}}
    res_ok = evaluate_profile_rules(base, cand_ok, profile)
    assert res_ok["passed"] is True and res_ok["status"] == "PASS"

    # 即使 delta=0，但 precision 低于 YAML 配置的 min_value=0.70 底线仍应拦截
    cand_floor_fail = {"coco": {"map": 0.42}, "operating_point": {"recall": 0.52, "precision": 0.65}}
    res_fail = evaluate_profile_rules(base, cand_floor_fail, profile)
    assert res_fail["passed"] is False and res_fail["failed_metrics"] == ["precision"]

    signed = sign_dingtalk_webhook("https://oapi.dingtalk.com/robot/send?access_token=abc", "SECtest", timestamp_ms=1700000000000)
    assert "timestamp=1700000000000" in signed and "&sign=" in signed


def test_ci_gate_fail_triggers_ai_triage_and_feishu_dingtalk_webhooks(tmp_path: Path, monkeypatch) -> None:
    sent_requests: list[tuple[str, dict]] = []

    def webhook_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_requests.append((str(request.url), body))
        if "feishu" in str(request.url):
            return httpx.Response(200, json={"code": 0, "msg": "success"})
        return httpx.Response(200, json={"errcode": 0, "errmsg": "ok"})

    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://open.feishu.cn/open-apis/bot/v2/hook/mock")
    monkeypatch.setenv("DINGTALK_WEBHOOK_URL", "https://oapi.dingtalk.com/robot/send?access_token=mock")
    monkeypatch.setenv("DINGTALK_WEBHOOK_SECRET", "SEC_MOCK_KEY")

    with httpx.Client(transport=httpx.MockTransport(webhook_handler)) as client:
        # 1. 8 图 FAIL 应自动触发 AI 归因并同时推送飞书卡片与钉钉加签 Markdown
        fail_res = run_ci_gate_and_alert(
            config_path=REPO_ROOT / "configs/gate_profiles.yaml",
            profile_name="smoke_8_negative",
            run_id=FAIL_8IMG_RUN_ID,
            reports_dir=DEFAULT_REPORTS_DIR,
            ci_url="https://github.com/deliria7/detection-test-lab/actions",
            dry_run=False,
            output_dir=tmp_path / "alerts",
            http_client=client,
        )
        assert fail_res["gate"]["status"] == "FAIL"
        assert fail_res["alert_triggered"] is True
        assert fail_res["triage"]["grounding_check"]["passed"] is True
        assert len(fail_res["alerts"]) == 2
        assert all(a["delivered"] is True for a in fail_res["alerts"])
        assert (tmp_path / "alerts" / "gate_alert_smoke_8_negative.json").is_file()

        # 校验飞书卡片 @责任研发 与钉钉加签参数
        feishu_url, feishu_body = sent_requests[0]
        ding_url, ding_body = sent_requests[1]
        assert feishu_body["msg_type"] == "interactive"
        assert feishu_body["card"]["header"]["template"] == "red"
        assert "ou_cv_owner" in json.dumps(feishu_body, ensure_ascii=False)
        assert "timestamp=" in ding_url and "sign=" in ding_url
        assert "13800138001" in ding_body["at"]["atMobiles"]

        # 2. 500 图 PASS 不应产生误告警
        pass_res = run_ci_gate_and_alert(
            config_path=REPO_ROOT / "configs/gate_profiles.yaml",
            profile_name="default_500_release",
            run_id="default",
            reports_dir=DEFAULT_REPORTS_DIR,
            dry_run=False,
            http_client=client,
        )
        assert pass_res["gate"]["status"] == "PASS"
        assert pass_res["alert_triggered"] is False
        assert pass_res["alerts"] == []
