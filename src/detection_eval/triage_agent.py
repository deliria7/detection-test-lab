"""基于 Function Calling 的多步回归归因 Agent 与防幻觉证据核验器。

支持两种运行提供方：
1. `DeterministicTriageProvider`：零外部 API 依赖的离线确定性多步规划器，走完整
   Function Calling 协议、参数校验、二次下钻与证据溯源闭环。
2. `OpenAICompatibleProvider`：通过 `httpx` 调用任意 OpenAI 兼容 `/chat/completions`
   接口（配置 `TRIAGE_LLM_API_KEY` / `OPENAI_API_KEY` 后自动启用）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
import time
from typing import Any, Protocol

import httpx

from detection_eval.triage_tools import DEFAULT_REPORTS_DIR, TOOLS_SCHEMA, dispatch_tool

VALID_VERDICTS = {"PASS", "FAIL", "DEGRADED", "INSUFFICIENT_EVIDENCE"}
VALID_CATEGORIES = {"regression_gate", "robustness", "performance", "composite", "unknown"}

SYSTEM_PROMPT = (
    "你是目标检测算法质量与回归归因专家。必须通过提供的只读工具检索真实实验产物，"
    "禁止编造任何未出现在工具返回中的文件路径、指标数值或样本数量。"
    "当回归门禁为 FAIL 时，必须进一步调用 query_bad_cases 定位具体误报/漏检类别与归因线索。"
    "若所需报告缺失或找不到数据，必须将 verdict 设为 INSUFFICIENT_EVIDENCE。"
    "最终输出严格为 JSON 对象，字段：verdict, category, summary, root_causes, evidence, recommended_actions。"
)


@dataclass(frozen=True)
class ToolCallRequest:
    call_id: str
    name: str
    arguments: dict[str, Any] | Any


@dataclass(frozen=True)
class ModelTurn:
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    content: str = ""


class AgentModelProvider(Protocol):
    name: str

    def next_turn(
        self,
        messages: list[dict[str, Any]],
        tools_schema: list[dict[str, Any]],
    ) -> ModelTurn: ...


def _extract_numeric_values(obj: Any, bucket: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        bucket.append(float(obj))
    elif isinstance(obj, dict):
        for val in obj.values():
            _extract_numeric_values(val, bucket)
    elif isinstance(obj, list):
        for item in obj:
            _extract_numeric_values(item, bucket)


def _summarize_tool_result(tool: str, payload: dict[str, Any]) -> str:
    if not payload.get("ok"):
        return f"拦截/失败：{payload.get('error', 'unknown')}"
    data = payload.get("data", {})
    if not data.get("found"):
        return f"未找到数据：{data.get('error', 'missing')}"
    if tool == "get_regression_summary":
        failed = ",".join(data.get("failed_metrics", [])) or "无"
        return f"status={data.get('status')}, images={data.get('image_count')}, failed={failed}"
    if tool == "query_bad_cases":
        top_cat = data["top_categories"][0]["name"] if data.get("top_categories") else "无"
        return f"matched={data.get('total_matched')}, role={data.get('model_role')}, top_category={top_cat}"
    if tool == "get_robustness_summary":
        worst = data.get("worst_scenario") or {}
        return f"samples={data.get('sample_size')}, worst={worst.get('scenario')}({worst.get('delta_map_pp')}pp)"
    if tool == "get_jmeter_bottleneck":
        breach = data.get("first_breach") or {}
        return (
            f"requests={data.get('total_requests')}, errors={data.get('total_errors')}, "
            f"breach={breach.get('phase', 'none')}, diagnosis={data.get('bottleneck_diagnosis')}"
        )
    return "ok"


def verify_grounding(
    report: dict[str, Any],
    tool_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    """对 Agent 输出执行 Schema 完整性、文件路径溯源、结论一致性和数值防幻觉核验。"""
    checks: list[dict[str, Any]] = []
    violations: list[str] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": passed, "detail": detail})
        if not passed:
            violations.append(f"{name}: {detail}")

    # 1. Schema 契约完整性
    required_types = {
        "verdict": str,
        "category": str,
        "summary": str,
        "root_causes": list,
        "evidence": list,
        "recommended_actions": list,
    }
    missing_or_bad = [
        k for k, t in required_types.items() if k not in report or not isinstance(report[k], t)
    ]
    verdict_ok = report.get("verdict") in VALID_VERDICTS
    category_ok = report.get("category") in VALID_CATEGORIES
    schema_ok = not missing_or_bad and verdict_ok and category_ok
    record(
        "output_schema",
        schema_ok,
        "输出契约与枚举合法"
        if schema_ok
        else f"字段/枚举异常: missing_or_bad={missing_or_bad}, verdict={report.get('verdict')!r}, category={report.get('category')!r}",
    )

    # 汇总有效工具返回
    found_traces = [
        item for item in tool_trace if item.get("ok") and isinstance(item.get("raw_data"), dict) and item["raw_data"].get("found")
    ]
    observed_files = {
        str(item["raw_data"]["source_file"])
        for item in found_traces
        if item["raw_data"].get("source_file")
    }
    observed_numbers: list[float] = []
    for item in found_traces:
        _extract_numeric_values(item["raw_data"], observed_numbers)

    # 2. 文件溯源防幻觉
    cited_files: list[str] = []
    bad_files: list[str] = []
    for ev in report.get("evidence", []) if isinstance(report.get("evidence"), list) else []:
        if not isinstance(ev, dict):
            bad_files.append(f"non-dict evidence: {ev!r}")
            continue
        sf = ev.get("source_file")
        if sf:
            cited_files.append(str(sf))
            if str(sf) not in observed_files:
                bad_files.append(str(sf))
    record(
        "source_file_grounding",
        len(bad_files) == 0,
        f"引用 {len(cited_files)} 处文件全部匹配真实工具输出"
        if not bad_files
        else f"检测到未出现在工具输出中的伪造/无效来源: {bad_files}",
    )

    # 3. 数值一致防幻觉
    unmatched_numbers: list[str] = []
    checked_num_count = 0
    for ev in report.get("evidence", []) if isinstance(report.get("evidence"), list) else []:
        if not isinstance(ev, dict):
            continue
        metrics_map = ev.get("key_metrics")
        if not isinstance(metrics_map, dict):
            continue
        for mk, mv in metrics_map.items():
            if isinstance(mv, bool) or not isinstance(mv, (int, float)):
                continue
            checked_num_count += 1
            val = float(mv)
            if not any(abs(val - obs) <= 0.02 for obs in observed_numbers):
                unmatched_numbers.append(f"{mk}={mv}")
    record(
        "numeric_grounding",
        len(unmatched_numbers) == 0,
        f"核验 {checked_num_count} 项证据数值全部与工具原始输出一致"
        if not unmatched_numbers
        else f"检测到无法在工具返回中印证的数值: {unmatched_numbers}",
    )

    # 4. 结论与真实数据状态一致性
    verdict = report.get("verdict")
    verdict_consistent = True
    verdict_detail = "结论与已检索证据一致"
    if not found_traces:
        if verdict != "INSUFFICIENT_EVIDENCE":
            verdict_consistent = False
            verdict_detail = f"未检索到任何有效数据文件，但结论为 {verdict!r} 而非 INSUFFICIENT_EVIDENCE"
    else:
        reg_traces = [t for t in found_traces if t["tool"] == "get_regression_summary"]
        if reg_traces:
            reg_status = reg_traces[-1]["raw_data"].get("status")
            if reg_status == "FAIL" and verdict == "PASS":
                verdict_consistent = False
                verdict_detail = "回归报告实际为 FAIL，禁止输出 PASS 结论"
            elif reg_status == "PASS" and verdict == "FAIL" and report.get("category") == "regression_gate":
                verdict_consistent = False
                verdict_detail = "回归报告实际为 PASS，但回归门禁结论错判为 FAIL"
    record("verdict_consistency", verdict_consistent, verdict_detail)

    return {
        "passed": len(violations) == 0,
        "checks": checks,
        "violations": violations,
    }


class DeterministicTriageProvider:
    """离线确定性多步 Function Calling 规划器。"""

    name = "deterministic"

    def __init__(self, run_id: str = "default", jmeter_run_id: str = "20261103-134816") -> None:
        self.run_id = run_id
        self.jmeter_run_id = jmeter_run_id

    @staticmethod
    def _detect_intents(question: str) -> set[str]:
        pure_question = question.split("\n[上下文参数]", 1)[0]
        q = pure_question.lower()
        intents: set[str] = set()
        if any(k in q for k in ("全面", "综合", "体检", "全部", "整体", "全量", "full")) or re.search(r"\ball\b", q):
            return {"regression", "robustness", "jmeter"}
        if any(k in q for k in ("鲁棒", "扰动", "噪声", "模糊", "亮度", "变暗", "noise", "blur", "robust")):
            intents.add("robustness")
        if any(k in q for k in ("回归", "门禁", "fail", "pass", "recall", "map", "对比", "版本", "regression")):
            intents.add("regression")
        if any(k in q for k in ("错例", "漏检", "误报", "fp", "fn", "bad", "person", "类别")):
            intents.add("bad_cases")
        if any(k in q for k in ("压测", "jmeter", "性能", "并发", "p95", "吞吐", "延迟", "排队", "gpu", "瓶颈", "latency")):
            intents.add("jmeter")
        if not intents:
            intents.add("regression")
        return intents

    def next_turn(
        self,
        messages: list[dict[str, Any]],
        tools_schema: list[dict[str, Any]],
    ) -> ModelTurn:
        del tools_schema
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        tool_results = [
            {"tool": m["name"], "payload": json.loads(m["content"])}
            for m in messages
            if m["role"] == "tool"
        ]
        called_tools = [t["tool"] for t in tool_results]
        intents = self._detect_intents(user_msg)

        # 第 1 步：根据问题意图发出初始 Function Calling 请求
        if not tool_results:
            calls: list[ToolCallRequest] = []
            if "regression" in intents:
                calls.append(ToolCallRequest("call_reg_1", "get_regression_summary", {"run_id": self.run_id}))
            if "bad_cases" in intents and "regression" not in intents:
                role = "baseline" if ("基线" in user_msg or "baseline" in user_msg.lower()) else "candidate"
                kind = "FN" if ("漏检" in user_msg or "fn" in user_msg.lower()) else (
                    "FP" if ("误报" in user_msg or "fp" in user_msg.lower()) else None
                )
                args: dict[str, Any] = {"run_id": self.run_id, "model_role": role, "top_n": 5}
                if kind is not None:
                    args["kind"] = kind
                calls.append(ToolCallRequest("call_bc_1", "query_bad_cases", args))
            if "robustness" in intents:
                calls.append(ToolCallRequest("call_rob_1", "get_robustness_summary", {}))
            if "jmeter" in intents:
                calls.append(ToolCallRequest("call_jm_1", "get_jmeter_bottleneck", {"run_id": self.jmeter_run_id}))
            return ModelTurn(tool_calls=calls)

        # 第 2 步：若回归门禁触发 FAIL 或用户同时要求排查错例，自动下钻调用 query_bad_cases
        reg_entry = next((t for t in tool_results if t["tool"] == "get_regression_summary"), None)
        if (
            reg_entry is not None
            and "query_bad_cases" not in called_tools
            and reg_entry["payload"].get("ok")
            and reg_entry["payload"].get("data", {}).get("found")
        ):
            reg_data = reg_entry["payload"]["data"]
            if reg_data.get("status") == "FAIL" or "bad_cases" in intents:
                failed_metrics = reg_data.get("failed_metrics", [])
                drill_args: dict[str, Any] = {
                    "run_id": self.run_id,
                    "model_role": "candidate",
                    "top_n": 5,
                }
                if "recall" in failed_metrics:
                    drill_args["kind"] = "FN"
                return ModelTurn(
                    tool_calls=[ToolCallRequest("call_bc_drill", "query_bad_cases", drill_args)]
                )

        # 最终步：完全基于工具已返回的真实数据汇总结构化 JSON 归因报告
        report = self._synthesize_report(intents, tool_results)
        return ModelTurn(content=json.dumps(report, ensure_ascii=False))

    def _synthesize_report(
        self,
        intents: set[str],
        tool_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        reg = next((t["payload"]["data"] for t in tool_results if t["tool"] == "get_regression_summary" and t["payload"].get("ok") and t["payload"]["data"].get("found")), None)
        bc = next((t["payload"]["data"] for t in tool_results if t["tool"] == "query_bad_cases" and t["payload"].get("ok") and t["payload"]["data"].get("found")), None)
        rob = next((t["payload"]["data"] for t in tool_results if t["tool"] == "get_robustness_summary" and t["payload"].get("ok") and t["payload"]["data"].get("found")), None)
        jm = next((t["payload"]["data"] for t in tool_results if t["tool"] == "get_jmeter_bottleneck" and t["payload"].get("ok") and t["payload"]["data"].get("found")), None)

        errors = [
            t["payload"].get("error") or t["payload"].get("data", {}).get("error")
            for t in tool_results
            if not t["payload"].get("ok") or not t["payload"].get("data", {}).get("found")
        ]
        errors = [e for e in errors if e]

        if not any((reg, bc, rob, jm)):
            return {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "category": "unknown",
                "summary": "未检索到可用的实验产物或请求参数被安全策略拦截，无法给出有效归因结论。",
                "root_causes": errors or ["目标运行产物不存在"],
                "evidence": [],
                "recommended_actions": [
                    "核对 run_id 是否对应已完成的评测/回归/压测目录，避免使用非法路径字符。",
                    "在任务中心重新执行对应测试任务生成标准产物后再发起归因。",
                ],
            }

        evidence: list[dict[str, Any]] = []
        root_causes: list[str] = []
        actions: list[str] = []
        summaries: list[str] = []
        verdict = "PASS"

        if reg is not None:
            metrics_map: dict[str, Any] = {"image_count": reg["image_count"]}
            for m in reg.get("metrics", []):
                metrics_map[f"{m['metric']}_delta_pp"] = m["delta_pp"]
                metrics_map[f"{m['metric']}_candidate"] = m["candidate"]
            evidence.append(
                {
                    "source_tool": "get_regression_summary",
                    "source_file": reg["source_file"],
                    "key_metrics": metrics_map,
                }
            )
            if reg.get("status") == "FAIL":
                verdict = "FAIL"
                failed = "、".join(reg.get("failed_metrics", []))
                recall_m = next((m for m in reg.get("metrics", []) if m["metric"] == "recall"), None)
                delta_str = f"（Recall 变化 {recall_m['delta_pp']:+.2f} 个百分点）" if recall_m else ""
                summaries.append(f"回归门禁未通过（{reg['image_count']}图），超限指标：{failed}{delta_str}。")
                root_causes.append(f"候选模型在 {reg['image_count']} 图回归中触发 {failed} 质量门禁拦截{delta_str}。")
                actions.append("阻断候选版本合入，结合错例库原图叠框复核漏检/误报样本并检查置信度与 NMS 配置。")
            else:
                summaries.append(f"模型版本回归门禁通过（{reg['image_count']}图，协议与数据完全可比）。")
                actions.append("回归质量门禁已通过，可继续核对鲁棒性与并发性能基线后推进发布。")

        if bc is not None:
            top_cat = bc["top_categories"][0] if bc.get("top_categories") else None
            top_hint = bc["summary_by_kind_hint"][0] if bc.get("summary_by_kind_hint") else None
            bc_metrics: dict[str, Any] = {"total_matched": bc["total_matched"]}
            if top_cat:
                bc_metrics["top_category_count"] = top_cat["count"]
            if top_hint:
                bc_metrics["top_hint_count"] = top_hint["count"]
            evidence.append(
                {
                    "source_tool": "query_bad_cases",
                    "source_file": bc["source_file"],
                    "key_metrics": bc_metrics,
                }
            )
            cat_desc = f"高频出错类别为 {top_cat['name']}（{top_cat['count']}条）" if top_cat else "未检出集中类别"
            hint_desc = f"首要归因线索为 {top_hint['kind']}/{top_hint['hint']}（{top_hint['count']}条）" if top_hint else ""
            root_causes.append(f"{bc['model_role']} 模型共匹配 {bc['total_matched']} 条错例：{cat_desc}，{hint_desc}。")
            if reg is None:
                verdict = "DEGRADED" if bc["total_matched"] > 0 else "PASS"
                summaries.append(f"已完成 {bc['model_role']} 错例分布归因（共 {bc['total_matched']} 条），{cat_desc}。")
            actions.append(f"优先在错例库筛选 {top_cat['name'] if top_cat else '高频'} 类别样本复查叠框，定位小目标漏检或阈值过滤问题。")

        if rob is not None:
            worst = rob.get("worst_scenario")
            rob_metrics: dict[str, Any] = {"sample_size": rob["sample_size"]}
            if worst:
                rob_metrics["worst_map"] = worst["map"]
                rob_metrics["worst_delta_map_pp"] = worst["delta_map_pp"]
            evidence.append(
                {
                    "source_tool": "get_robustness_summary",
                    "source_file": rob["source_file"],
                    "key_metrics": rob_metrics,
                }
            )
            if worst and worst["delta_map_pp"] < -3.0:
                if verdict == "PASS":
                    verdict = "DEGRADED"
                summaries.append(
                    f"同 {rob['sample_size']} 图鲁棒性对照中，{worst['scenario']} 场景退化最显著（mAP 降 {abs(worst['delta_map_pp']):.2f} 个百分点）。"
                )
                root_causes.append(
                    f"输入扰动场景 {worst['scenario']} 使 mAP50–95 相对 clean 下降 {abs(worst['delta_map_pp']):.2f} 个百分点。"
                )
                actions.append(f"针对 {worst['scenario']} 退化补充数据增广或前置去噪预处理，并将该场景纳入固定回归集。")

        if jm is not None:
            breach = jm.get("first_breach")
            jm_metrics: dict[str, Any] = {
                "total_requests": jm["total_requests"],
                "total_errors": jm["total_errors"],
            }
            if breach:
                jm_metrics["breach_p95_ms"] = breach["p95_ms"]
                jm_metrics["gpu_wait_p50_ms"] = breach["gpu_wait_p50_ms"]
                jm_metrics["inference_p50_ms"] = breach["inference_p50_ms"]
            if jm.get("recovery_p95_ms") is not None:
                jm_metrics["recovery_p95_ms"] = jm["recovery_p95_ms"]
            evidence.append(
                {
                    "source_tool": "get_jmeter_bottleneck",
                    "source_file": jm["source_file"],
                    "key_metrics": jm_metrics,
                }
            )
            if breach is not None:
                if verdict == "PASS":
                    verdict = "DEGRADED"
                if jm["bottleneck_diagnosis"] == "gpu_lock_queuing":
                    summaries.append(
                        f"JMeter 压测（{jm['total_requests']} 请求，0 失败）在 {breach['phase']} 突破阈值（P95 {breach['p95_ms']} ms），瓶颈为单卡 GPU 锁串行排队。"
                    )
                    root_causes.append(
                        f"{breach['phase']} 阶段 P95 达 {breach['p95_ms']} ms，但纯模型推理 P50 仅 {breach['inference_p50_ms']} ms、GPU 锁排队 P50 达 {breach['gpu_wait_p50_ms']} ms；单并发恢复 P95 为 {jm['recovery_p95_ms']} ms。"
                    )
                    actions.append("引入动态微批处理（Dynamic Batching）或请求并发限流/多实例隔离，消除单卡推理互斥锁排队放大。")
                else:
                    summaries.append(f"JMeter 压测在 {breach['phase']} 超过预设 P95 阈值（{breach['p95_ms']} ms）。")
                    root_causes.append(f"{breach['phase']} 出现延迟超限（诊断类型：{jm['bottleneck_diagnosis']}）。")
                    actions.append("剖析模型推理与图像解码耗时，结合 GPU 显存与 CPU 占用排查性能热点。")
            else:
                summaries.append(f"JMeter 压测全部 {jm['total_requests']} 请求通过预设阈值，错误数 {jm['total_errors']}。")

        active_domains = sum(1 for x in (reg or bc, rob, jm) if x is not None)
        if active_domains > 1:
            category = "composite"
        elif reg is not None or bc is not None:
            category = "regression_gate"
        elif rob is not None:
            category = "robustness"
        elif jm is not None:
            category = "performance"
        else:
            category = "unknown"

        return {
            "verdict": verdict,
            "category": category,
            "summary": " ".join(summaries),
            "root_causes": root_causes or ["未发现明显异常退化。"],
            "evidence": evidence,
            "recommended_actions": actions,
        }


class OpenAICompatibleProvider:
    """基于 httpx 的轻量 OpenAI 兼容 Function Calling 提供方。"""

    name = "openai_compatible"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._http_client = http_client

    def next_turn(
        self,
        messages: list[dict[str, Any]],
        tools_schema: list[dict[str, Any]],
    ) -> ModelTurn:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": messages,
            "tools": tools_schema,
            "tool_choice": "auto",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        if self._http_client is not None:
            response = self._http_client.post(url, json=payload, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        body = response.json()
        message = body["choices"][0]["message"]

        raw_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCallRequest] = []
        for idx, item in enumerate(raw_calls):
            fn = item.get("function", {})
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    parsed_args: Any = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = raw_args  # 交由 dispatch_tool 返回结构化参数错误
            else:
                parsed_args = raw_args
            parsed_calls.append(
                ToolCallRequest(
                    call_id=str(item.get("id") or f"call_{idx + 1}"),
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args,
                )
            )
        return ModelTurn(tool_calls=parsed_calls, content=str(message.get("content") or ""))


def build_default_provider(
    run_id: str = "default",
    jmeter_run_id: str = "20261103-134816",
    mode: str = "auto",
) -> AgentModelProvider:
    """按环境变量或指定模式选择离线确定性规划器或外部 OpenAI 兼容大模型。"""
    api_key = os.environ.get("TRIAGE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if mode == "openai" or (mode == "auto" and api_key):
        if not api_key:
            raise ValueError("未配置 TRIAGE_LLM_API_KEY 或 OPENAI_API_KEY")
        base_url = (
            os.environ.get("TRIAGE_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        model = (
            os.environ.get("TRIAGE_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        return OpenAICompatibleProvider(api_key=api_key, base_url=base_url, model=model)
    return DeterministicTriageProvider(run_id=run_id, jmeter_run_id=jmeter_run_id)


def _parse_json_report(content: str) -> dict[str, Any] | None:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class TriageAgent:
    """受预算、白名单与防幻觉校验约束的多步归因 Agent 执行器。"""

    def __init__(
        self,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        provider: AgentModelProvider | None = None,
        max_steps: int = 6,
        dispatcher: Callable | None = None,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.provider = provider
        self.max_steps = max_steps
        self.dispatcher = dispatcher or (lambda name, args: dispatch_tool(name, args, reports_dir=self.reports_dir))

    def diagnose(
        self,
        question: str,
        run_id: str = "default",
        jmeter_run_id: str = "20261103-134816",
        provider_mode: str = "auto",
    ) -> dict[str, Any]:
        started = time.perf_counter()
        active_provider = self.provider or build_default_provider(
            run_id=run_id,
            jmeter_run_id=jmeter_run_id,
            mode=provider_mode,
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{question.strip()}\n"
                    f"[上下文参数] regression_run_id={run_id}, jmeter_run_id={jmeter_run_id}"
                ),
            },
        ]

        tool_trace: list[dict[str, Any]] = []
        steps_used = 0
        raw_report: dict[str, Any] | None = None
        stop_reason = "completed"

        for step in range(1, self.max_steps + 1):
            steps_used = step
            try:
                turn = active_provider.next_turn(messages, TOOLS_SCHEMA)
            except Exception as exc:
                stop_reason = "provider_error"
                raw_report = {
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "category": "unknown",
                    "summary": f"模型推理调用异常，已触发安全降级：{exc}",
                    "root_causes": [str(exc)],
                    "evidence": [],
                    "recommended_actions": ["检查模型 API 配置或切换至离线确定性归因模式重试。"],
                }
                break

            if turn.tool_calls:
                assistant_calls = []
                for req in turn.tool_calls:
                    assistant_calls.append(
                        {
                            "id": req.call_id,
                            "type": "function",
                            "function": {
                                "name": req.name,
                                "arguments": json.dumps(req.arguments, ensure_ascii=False)
                                if not isinstance(req.arguments, str)
                                else req.arguments,
                            },
                        }
                    )
                messages.append({"role": "assistant", "content": turn.content, "tool_calls": assistant_calls})

                for req in turn.tool_calls:
                    t0 = time.perf_counter()
                    dispatch_resp = self.dispatcher(req.name, req.arguments)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
                    tool_trace.append(
                        {
                            "step": step,
                            "call_id": req.call_id,
                            "tool": req.name,
                            "arguments": req.arguments,
                            "ok": dispatch_resp["ok"],
                            "found": bool(dispatch_resp.get("data", {}).get("found")) if dispatch_resp["ok"] else False,
                            "error": dispatch_resp.get("error")
                            or (dispatch_resp.get("data", {}).get("error") if dispatch_resp["ok"] and not dispatch_resp.get("data", {}).get("found") else None),
                            "duration_ms": elapsed_ms,
                            "summary": _summarize_tool_result(req.name, dispatch_resp),
                            "raw_data": dispatch_resp.get("data") if dispatch_resp["ok"] else None,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": req.call_id,
                            "name": req.name,
                            "content": json.dumps(dispatch_resp, ensure_ascii=False),
                        }
                    )
                continue

            parsed = _parse_json_report(turn.content)
            if parsed is None:
                stop_reason = "malformed_output"
                raw_report = {
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "category": "unknown",
                    "summary": "模型未返回合法 JSON 归因结构，已自动拦截并安全降级。",
                    "root_causes": ["模型输出格式不符合结构化契约"],
                    "evidence": [],
                    "recommended_actions": ["检查系统提示词与模型 JSON 输出稳定性后重试。"],
                }
            else:
                raw_report = parsed
            break
        else:
            stop_reason = "max_steps_exceeded"
            raw_report = {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "category": "unknown",
                "summary": f"工具调用达到步数上限（{self.max_steps} 步），已触发防死循环熔断。",
                "root_causes": [f"连续 {self.max_steps} 轮工具调用未收敛至最终结论"],
                "evidence": [],
                "recommended_actions": ["检查工具调用日志中的失败参数或缩小排查问题范围。"],
            }

        assert raw_report is not None
        grounding = verify_grounding(raw_report, tool_trace)

        public_trace = [
            {k: v for k, v in item.items() if k != "raw_data"} for item in tool_trace
        ]
        total_ms = round((time.perf_counter() - started) * 1000, 2)

        return {
            "provider": getattr(active_provider, "name", type(active_provider).__name__),
            "question": question,
            "run_id": run_id,
            "jmeter_run_id": jmeter_run_id,
            "stop_reason": stop_reason,
            "steps_used": steps_used,
            "duration_ms": total_ms,
            "verdict": raw_report.get("verdict", "INSUFFICIENT_EVIDENCE"),
            "category": raw_report.get("category", "unknown"),
            "summary": raw_report.get("summary", ""),
            "root_causes": raw_report.get("root_causes", []),
            "evidence": raw_report.get("evidence", []),
            "recommended_actions": raw_report.get("recommended_actions", []),
            "tool_trace": public_trace,
            "grounding_check": grounding,
        }
