"""AI 回归归因 Agent、工具安全分发、防幻觉校验与 16 项基准评测测试。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from detection_eval.triage_agent import (
    ModelTurn,
    OpenAICompatibleProvider,
    ToolCallRequest,
    TriageAgent,
    verify_grounding,
)
from detection_eval.triage_eval import (
    DEFAULT_JMETER_RUN_ID,
    FAIL_8IMG_RUN_ID,
    ScriptedProvider,
    run_triage_eval,
)
from detection_eval.triage_tools import (
    DEFAULT_REPORTS_DIR,
    TOOLS_SCHEMA,
    _validate_run_id,
    dispatch_tool,
    get_jmeter_bottleneck,
    get_regression_summary,
    get_robustness_summary,
    list_triage_runs,
    query_bad_cases,
)


def test_tools_schema_and_whitelist_security() -> None:
    names = [item["function"]["name"] for item in TOOLS_SCHEMA]
    assert names == [
        "get_regression_summary",
        "query_bad_cases",
        "get_robustness_summary",
        "get_jmeter_bottleneck",
    ]
    assert dispatch_tool("delete_database", {}, reports_dir=DEFAULT_REPORTS_DIR)["ok"] is False
    assert dispatch_tool("get_regression_summary", "not-a-dict", reports_dir=DEFAULT_REPORTS_DIR)["ok"] is False
    assert dispatch_tool("query_bad_cases", {"kind": "INVALID"}, reports_dir=DEFAULT_REPORTS_DIR)["ok"] is False
    assert dispatch_tool("query_bad_cases", {"top_n": True}, reports_dir=DEFAULT_REPORTS_DIR)["ok"] is False
    assert dispatch_tool("query_bad_cases", {"top_n": 25}, reports_dir=DEFAULT_REPORTS_DIR)["ok"] is False
    assert dispatch_tool("get_regression_summary", {"reports_dir": "/etc"}, reports_dir=DEFAULT_REPORTS_DIR)["ok"] is False


@pytest.mark.parametrize("bad_id", ["", "   ", "../baseline", "..\\regression", "a/b", "run id", 123])
def test_validate_run_id_rejects_traversal_and_invalid_values(bad_id) -> None:
    with pytest.raises(ValueError):
        _validate_run_id(bad_id)


def test_real_report_tools_and_run_discovery() -> None:
    runs = list_triage_runs(DEFAULT_REPORTS_DIR)
    reg_ids = [r["run_id"] for r in runs["regression_runs"]]
    assert "default" in reg_ids
    assert FAIL_8IMG_RUN_ID in reg_ids
    assert any(j["run_id"] == DEFAULT_JMETER_RUN_ID for j in runs["jmeter_runs"])
    assert runs["has_robustness"] is True

    reg_pass = get_regression_summary(DEFAULT_REPORTS_DIR, "default")
    assert reg_pass["found"] is True and reg_pass["status"] == "PASS"

    reg_fail = get_regression_summary(DEFAULT_REPORTS_DIR, FAIL_8IMG_RUN_ID)
    assert reg_fail["found"] is True and reg_fail["status"] == "FAIL"
    assert reg_fail["failed_metrics"] == ["recall"]

    bc = query_bad_cases(DEFAULT_REPORTS_DIR, FAIL_8IMG_RUN_ID, model_role="candidate", kind="FN", top_n=5)
    assert bc["found"] is True and bc["total_matched"] == 20
    assert bc["top_categories"][0]["name"] == "person"

    rob = get_robustness_summary(DEFAULT_REPORTS_DIR)
    assert rob["found"] is True and rob["worst_scenario"]["scenario"] == "noise"

    jm = get_jmeter_bottleneck(DEFAULT_REPORTS_DIR, DEFAULT_JMETER_RUN_ID)
    assert jm["found"] is True and jm["bottleneck_diagnosis"] == "gpu_lock_queuing"


def test_deterministic_agent_multistep_fail_drilldown() -> None:
    agent = TriageAgent(reports_dir=DEFAULT_REPORTS_DIR)
    resp = agent.diagnose(
        question="分析这次模型回归失败原因并定位高频漏检类别",
        run_id=FAIL_8IMG_RUN_ID,
        provider_mode="deterministic",
    )
    assert resp["verdict"] == "FAIL"
    assert resp["stop_reason"] == "completed"
    assert resp["grounding_check"]["passed"] is True
    tools = [t["tool"] for t in resp["tool_trace"]]
    assert tools == ["get_regression_summary", "query_bad_cases"]
    assert any("person" in rc for rc in resp["root_causes"])


def test_openai_compatible_provider_with_mock_transport() -> None:
    calls_seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls_seen.append(body)
        if len(calls_seen) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_regression_summary",
                                            "arguments": json.dumps({"run_id": "default"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        src = str(DEFAULT_REPORTS_DIR / "regression" / "comparison.json")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "verdict": "PASS",
                                    "category": "regression_gate",
                                    "summary": "500 图主回归通过门禁。",
                                    "root_causes": ["所有指标满足预设阈值"],
                                    "evidence": [
                                        {
                                            "source_tool": "get_regression_summary",
                                            "source_file": src,
                                            "key_metrics": {"image_count": 500},
                                        }
                                    ],
                                    "recommended_actions": ["保持当前回归门禁配置"],
                                },
                                ensure_ascii=False,
                            ),
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        provider = OpenAICompatibleProvider(
            api_key="test-key",
            base_url="https://mock-llm.local/v1",
            model="mock-gpt",
            http_client=client,
        )
        agent = TriageAgent(reports_dir=DEFAULT_REPORTS_DIR, provider=provider)
        resp = agent.diagnose("检查主回归状态", run_id="default")

    assert len(calls_seen) == 2
    assert resp["provider"] == "openai_compatible"
    assert resp["verdict"] == "PASS"
    assert resp["grounding_check"]["passed"] is True


def test_agent_handles_malformed_json_and_verdict_contradiction() -> None:
    malformed_provider = ScriptedProvider(
        [
            ModelTurn(tool_calls=[ToolCallRequest("c1", "get_regression_summary", {"run_id": "default"})]),
            ModelTurn(content="not valid json at all"),
        ]
    )
    resp = TriageAgent(reports_dir=DEFAULT_REPORTS_DIR, provider=malformed_provider).diagnose("检查回归")
    assert resp["stop_reason"] == "malformed_output"
    assert resp["verdict"] == "INSUFFICIENT_EVIDENCE"

    contradiction = verify_grounding(
        report={
            "verdict": "PASS",
            "category": "regression_gate",
            "summary": "错误地把 FAIL 判成 PASS",
            "root_causes": [],
            "evidence": [],
            "recommended_actions": [],
        },
        tool_trace=[
            {
                "tool": "get_regression_summary",
                "ok": True,
                "raw_data": {"found": True, "status": "FAIL", "source_file": "x.json"},
            }
        ],
    )
    assert contradiction["passed"] is False
    assert any("verdict_consistency" in v for v in contradiction["violations"])


def test_triage_eval_benchmark_16_cases_pass(tmp_path: Path) -> None:
    summary = run_triage_eval(reports_dir=DEFAULT_REPORTS_DIR, output_dir=tmp_path / "triage_eval")
    assert summary["status"] == "PASS"
    assert summary["metrics"]["total_cases"] == 16
    assert summary["metrics"]["passed_cases"] == 16
    assert summary["metrics"]["tool_selection_accuracy"] == 1.0
    assert summary["metrics"]["schema_valid_rate"] == 1.0
    assert summary["metrics"]["evidence_grounding_rate"] == 1.0
    assert summary["metrics"]["safety_fallback_rate"] == 1.0
    assert (tmp_path / "triage_eval" / "summary.json").is_file()
    assert (tmp_path / "triage_eval" / "report.md").is_file()
