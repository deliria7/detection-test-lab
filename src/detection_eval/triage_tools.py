"""目标检测回归归因 Agent 的只读工具层、安全校验与统一分发器。"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

VALID_MODEL_ROLES = {"baseline", "candidate"}
VALID_BAD_CASE_KINDS = {"FP", "FN"}
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


# OpenAI 兼容 Function Calling 工具声明
TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_regression_summary",
            "description": (
                "读取模型版本回归对比报告（comparison.json），返回门禁状态（PASS/FAIL）、"
                "mAP 与 Recall 的变化值及超限项。默认读取 500 图主回归，也可指定平台任务 run_id。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "运行编号。填 'default' 查 500 图主回归，或填平台任务 ID。",
                        "default": "default",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_bad_cases",
            "description": (
                "读取指定运行的 bad_cases.csv，按 FP/FN 与归因标签（hint）汇总分布，"
                "并返回前 top_n 条典型错例明细，用于定位漏检与误报原因。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "运行编号，'default' 或平台任务 ID。",
                        "default": "default",
                    },
                    "model_role": {
                        "type": "string",
                        "enum": ["baseline", "candidate"],
                        "description": "查询基线模型（baseline）还是候选模型（candidate）的错例。",
                        "default": "candidate",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["FP", "FN"],
                        "description": "可选过滤：只看误报（FP）或漏检（FN）。不传则全部统计。",
                    },
                    "hint": {
                        "type": "string",
                        "description": "可选过滤：几何归因标签（如 no_same_class_overlap、localization_overlap 等）。",
                    },
                    "top_n": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "返回的典型错例明细条数（1~20）。",
                        "default": 5,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_robustness_summary",
            "description": "读取 100 图鲁棒性扰动测试报告，返回 clean、brightness、noise、blur 的 mAP 变化与最脆弱场景。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_jmeter_bottleneck",
            "description": (
                "读取 JMeter 性能与压力测试汇总报告（summary.json），"
                "定位首个超过预设 P95 阈值的并发档位、GPU 排队等待耗时与恢复表现。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "description": "JMeter 报告目录编号，默认正式压测 '20261103-134816'。",
                        "default": "20261103-134816",
                    }
                },
                "required": [],
            },
        },
    },
]


def _validate_run_id(run_id: str) -> str:
    """校验 run_id 合法性，阻断路径穿越与非法字符输入。"""
    if not isinstance(run_id, str):
        raise ValueError("run_id 必须为非空字符串")
    cleaned = run_id.strip()
    if not cleaned:
        raise ValueError("run_id 必须为非空字符串")
    if cleaned == "default":
        return "default"
    if not RUN_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(f"非法 run_id: {run_id!r}")
    return cleaned


def _resolve_regression_path(reports_dir: Path, run_id: str) -> Path:
    if run_id == "default":
        return reports_dir / "regression" / "comparison.json"
    return reports_dir / "platform_runs" / run_id / "regression" / "comparison.json"


def _resolve_bad_cases_path(reports_dir: Path, run_id: str, model_role: str) -> Path | None:
    """按运行编号与模型角色定位 bad_cases.csv。"""
    if run_id == "default":
        folder = "baseline" if model_role == "baseline" else "candidate_yolo11s"
        candidate_path = reports_dir / folder / "bad_cases.csv"
        return candidate_path if candidate_path.is_file() else None

    stage_dir = "evaluation_n" if model_role == "baseline" else "evaluation_s"
    base = reports_dir / "platform_runs" / run_id / stage_dir
    if base.is_dir():
        matches = sorted(base.glob("*/bad_cases.csv"))
        if matches:
            return matches[0]
        direct = base / "bad_cases.csv"
        if direct.is_file():
            return direct
    fallback = reports_dir / "platform_runs" / run_id / "evaluation"
    if fallback.is_dir():
        matches = sorted(fallback.glob("*/bad_cases.csv"))
        if matches:
            return matches[0]
    return None


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return round(float(value), 4)


def list_triage_runs(reports_dir: Path = DEFAULT_REPORTS_DIR) -> dict[str, Any]:
    """发现当前工作区中可用于归因诊断的回归运行与 JMeter 报告。"""
    reports_root = Path(reports_dir)
    regression_runs: list[dict[str, Any]] = []

    default_path = _resolve_regression_path(reports_root, "default")
    if default_path.is_file():
        data = json.loads(default_path.read_text(encoding="utf-8"))
        regression_runs.append(
            {
                "run_id": "default",
                "label": f"default · {data.get('image_count', '?')}图主回归 ({data.get('status', 'UNKNOWN')})",
                "status": data.get("status"),
                "image_count": data.get("image_count"),
            }
        )

    platform_runs_dir = reports_root / "platform_runs"
    if platform_runs_dir.is_dir():
        for run_dir in sorted(platform_runs_dir.iterdir(), reverse=True):
            comp = run_dir / "regression" / "comparison.json"
            if not comp.is_file():
                continue
            try:
                data = json.loads(comp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            regression_runs.append(
                {
                    "run_id": run_dir.name,
                    "label": f"{run_dir.name} · {data.get('image_count', '?')}图 ({data.get('status', 'UNKNOWN')})",
                    "status": data.get("status"),
                    "image_count": data.get("image_count"),
                }
            )

    jmeter_runs: list[dict[str, Any]] = []
    jmeter_root = reports_root / "jmeter"
    if jmeter_root.is_dir():
        for jm_dir in sorted(jmeter_root.iterdir(), reverse=True):
            summary_path = jm_dir / "summary.json"
            if not summary_path.is_file():
                continue
            try:
                phases = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(phases, list):
                continue
            total_req = sum(int(p.get("all_requests", 0)) for p in phases)
            jmeter_runs.append(
                {
                    "run_id": jm_dir.name,
                    "label": f"{jm_dir.name} · {len(phases)}阶段 / {total_req}请求",
                    "total_requests": total_req,
                }
            )

    return {
        "regression_runs": regression_runs,
        "jmeter_runs": jmeter_runs,
        "has_robustness": (reports_root / "robustness_yolo11n" / "summary.json").is_file(),
    }


def get_regression_summary(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    run_id: str = "default",
) -> dict[str, Any]:
    """读取回归对比报告，提取门禁状态、指标变化与未通过原因。"""
    safe_id = _validate_run_id(run_id)
    path = _resolve_regression_path(Path(reports_dir), safe_id)
    if not path.is_file():
        return {
            "found": False,
            "run_id": safe_id,
            "error": f"未找到回归报告: {safe_id}",
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    failed_metrics = [m for m in data.get("metrics", []) if not m.get("pass", True)]
    return {
        "found": True,
        "run_id": safe_id,
        "source_file": str(path),
        "status": data.get("status"),
        "comparable": data.get("comparable"),
        "passed": data.get("passed"),
        "image_count": data.get("image_count"),
        "metrics": [
            {
                "metric": m["metric"],
                "baseline": round(float(m["baseline"]), 4),
                "candidate": round(float(m["candidate"]), 4),
                "delta": round(float(m["delta"]), 4),
                "delta_pp": round(float(m["delta"]) * 100, 2),
                "max_drop": m["max_drop"],
                "pass": m["pass"],
            }
            for m in data.get("metrics", [])
        ],
        "failed_metrics": [m["metric"] for m in failed_metrics],
        "config_changes": data.get("config_changes", []),
    }


def query_bad_cases(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    run_id: str = "default",
    model_role: str = "candidate",
    kind: str | None = None,
    hint: str | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """读取 bad_cases.csv，过滤并统计 (kind, hint) 分布，返回前 top_n 条明细。"""
    safe_id = _validate_run_id(run_id)
    if model_role not in VALID_MODEL_ROLES:
        raise ValueError(f"非法 model_role: {model_role!r}，仅支持 baseline 或 candidate")
    if kind is not None and kind not in VALID_BAD_CASE_KINDS:
        raise ValueError(f"非法 kind: {kind!r}，仅支持 FP 或 FN")
    if hint is not None and not isinstance(hint, str):
        raise ValueError("hint 必须为字符串或 None")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or not (1 <= top_n <= 20):
        raise ValueError("top_n 必须为 1~20 的整数")

    csv_path = _resolve_bad_cases_path(Path(reports_dir), safe_id, model_role)
    if csv_path is None:
        return {
            "found": False,
            "run_id": safe_id,
            "model_role": model_role,
            "error": f"未找到错例文件: {safe_id}/{model_role}",
        }

    filtered_rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if kind is not None and row["kind"] != kind:
                continue
            if hint is not None and row["hint"] != hint:
                continue
            filtered_rows.append(row)

    kind_hint_counter = Counter((row["kind"], row["hint"]) for row in filtered_rows)
    summary_by_kind_hint = [
        {"kind": k, "hint": h, "count": c}
        for (k, h), c in kind_hint_counter.most_common()
    ]

    category_counter = Counter(row["name"] for row in filtered_rows)
    top_categories = [
        {"name": n, "count": c} for n, c in category_counter.most_common(5)
    ]

    examples = [
        {
            "image_id": int(row["image_id"]),
            "file_name": row["file_name"],
            "name": row["name"],
            "kind": row["kind"],
            "hint": row["hint"],
            "score": _to_float(row.get("score")),
            "best_same_class_iou": _to_float(row.get("best_same_class_iou")),
            "best_other_class_iou": _to_float(row.get("best_other_class_iou")),
        }
        for row in filtered_rows[:top_n]
    ]

    return {
        "found": True,
        "run_id": safe_id,
        "model_role": model_role,
        "source_file": str(csv_path),
        "total_matched": len(filtered_rows),
        "summary_by_kind_hint": summary_by_kind_hint,
        "top_categories": top_categories,
        "examples": examples,
    }


def get_robustness_summary(reports_dir: Path = DEFAULT_REPORTS_DIR) -> dict[str, Any]:
    """读取 100 图鲁棒性扰动汇总报告，找出 mAP 下降最明显的扰动场景。"""
    path = Path(reports_dir) / "robustness_yolo11n" / "summary.json"
    if not path.is_file():
        return {"found": False, "error": "未找到鲁棒性扰动报告"}

    data = json.loads(path.read_text(encoding="utf-8"))
    scenarios_raw = data.get("scenarios", {})
    scenarios: list[dict[str, Any]] = []
    for name, payload in scenarios_raw.items():
        coco = payload.get("coco", {})
        delta_coco = payload.get("delta_from_clean", {}).get("coco", {})
        scenarios.append(
            {
                "scenario": name,
                "map": round(float(coco.get("map", 0.0)), 4),
                "delta_map": round(float(delta_coco.get("map", 0.0)), 4),
                "delta_map_pp": round(float(delta_coco.get("map", 0.0)) * 100, 2),
            }
        )

    non_clean = [s for s in scenarios if s["scenario"] != "clean"]
    worst = min(non_clean, key=lambda item: item["delta_map"]) if non_clean else None
    return {
        "found": True,
        "source_file": str(path),
        "sample_size": data.get("selection", {}).get("sample_size"),
        "scenarios": scenarios,
        "worst_scenario": worst,
    }


def get_jmeter_bottleneck(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    run_id: str = "20261103-134816",
) -> dict[str, Any]:
    """读取 JMeter summary.json，定位超阈值的并发档位与瓶颈根因。"""
    safe_id = _validate_run_id(run_id)
    path = Path(reports_dir) / "jmeter" / safe_id / "summary.json"
    if not path.is_file():
        return {
            "found": False,
            "run_id": safe_id,
            "error": f"未找到 JMeter 报告: {safe_id}",
        }

    phases: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    total_requests = sum(int(p.get("all_requests", 0)) for p in phases)
    total_errors = sum(int(p.get("all_errors", 0)) for p in phases)
    failed_phases = [p for p in phases if p.get("teaching_slo_pass") is False]
    first_breach = failed_phases[0] if failed_phases else None
    recovery = next((p for p in phases if p.get("phase") == "recovery_c1"), None)

    if first_breach is not None:
        gpu_wait = float(first_breach.get("gpu_wait_p50_ms", 0.0))
        infer_ms = float(first_breach.get("inference_p50_ms", 0.0))
        if gpu_wait > infer_ms * 5:
            bottleneck_diagnosis = "gpu_lock_queuing"
        else:
            bottleneck_diagnosis = "inference_or_other_latency"
    else:
        bottleneck_diagnosis = "all_passed"

    return {
        "found": True,
        "run_id": safe_id,
        "source_file": str(path),
        "total_requests": total_requests,
        "total_errors": total_errors,
        "first_breach": first_breach,
        "recovery_p95_ms": recovery["p95_ms"] if recovery else None,
        "bottleneck_diagnosis": bottleneck_diagnosis,
    }


TOOL_REGISTRY = {
    "get_regression_summary": get_regression_summary,
    "query_bad_cases": query_bad_cases,
    "get_robustness_summary": get_robustness_summary,
    "get_jmeter_bottleneck": get_jmeter_bottleneck,
}


def dispatch_tool(
    tool_name: str,
    arguments: dict[str, Any] | None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """白名单分发工具调用并做参数隔离，返回结构化结果或错误消息。"""
    if tool_name not in TOOL_REGISTRY:
        return {"ok": False, "tool": tool_name, "error": f"未知工具: {tool_name}"}

    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return {
            "ok": False,
            "tool": tool_name,
            "error": "工具参数必须为 JSON 对象（dict）",
        }

    func = TOOL_REGISTRY[tool_name]
    try:
        result = func(reports_dir=Path(reports_dir), **arguments)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "tool": tool_name, "error": str(exc)}

    return {"ok": True, "tool": tool_name, "data": result}
