"""Exercise the platform endpoint against committed reports without an external API."""
import json
from pathlib import Path
import sys
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from detection_eval.platform_api import create_app


def evaluate():
    rows = []
    with TestClient(create_app(root=ROOT, start_worker=False, readonly_demo=False)) as client:
        cases = client.get("/api/triage/scenarios").json()["presets"]
        cases.append(dict(id="missing", run_id="no-such-run", question="判断本次回归门禁是否通过"))
        expected = {"fail_8img": "FAIL", "pass_500img": "PASS", "robustness_noise": "DEGRADED",
                    "jmeter_c64": "DEGRADED", "missing": "INSUFFICIENT_EVIDENCE"}
        topics = {"fail_8img": "Recall 下降与漏检", "pass_500img": "版本门禁通过与基线对比",
                  "robustness_noise": "噪声扰动与鲁棒性", "jmeter_c64": "JMeter 高并发延迟与 P95 瓶颈"}
        for case in cases:
            response = client.post("/api/triage/diagnose", json={**case, "rag": True})
            response.raise_for_status()
            row = response.json()
            rag = row["rag"]
            gen = rag["generation"]
            print(case["id"], row["verdict"], row["summary"], row["grounding_check"]["passed"],
                  gen, flush=True)
            assert row["verdict"] == expected[case["id"]]
            assert row["grounding_check"]["passed"]
            assert len(rag["mcp_tools"]) == 4
            if case["id"] == "missing":
                assert not gen and not rag["retrieved"]
            else:
                assert gen and gen["source"] == rag["retrieved"][0]["source"]
                assert rag["retrieved"][0]["title"] == topics[case["id"]]
                assert not gen["fallback"]
                assert gen["suggestion"] in rag["retrieved"][0]["text"]
                if case["id"] == "fail_8img":
                    assert [t["tool"] for t in row["tool_trace"]] == ["get_regression_summary", "query_bad_cases"]
                    assert row["evidence"][0]["key_metrics"]["recall_delta_pp"] == -7.32
                    assert row["tool_trace"][1]["arguments"]["kind"] == "FN"
                    assert row["evidence"][1]["key_metrics"]["top_category_count"] == 13
                assert all(t["ok"] and t["found"] for t in row["tool_trace"])
            rows.append(dict(case=case["id"], **row))
    return rows


if __name__ == "__main__":
    results = evaluate()
    folder = ROOT / "reports/triage_rag"
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print("Verified", len(results), "cases")
