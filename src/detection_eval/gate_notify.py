"""可配置 YAML 质量门禁、多测试集注册表与飞书/钉钉 Webhook 自动告警闭环。

当 CI 触发门禁 FAIL 时，自动联动 TriageAgent 执行多步 Function Calling 归因与防幻觉核验，
并组装标准飞书互动卡片（Interactive Card）或钉钉加签 Markdown 告警通知直接 @ 责任研发。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import quote_plus

import httpx
import yaml

from .triage_agent import TriageAgent
from .triage_tools import DEFAULT_REPORTS_DIR, get_regression_summary


def load_gate_registry(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "profiles" not in data:
        raise ValueError(f"门禁配置缺少 profiles 字段: {path}")
    return data


def get_gate_profile(config_path: str | Path, profile_name: str) -> dict[str, Any]:
    registry = load_gate_registry(config_path)
    profiles = registry.get("profiles", {})
    if profile_name not in profiles:
        raise KeyError(f"未找到门禁配置 {profile_name!r}，可选：{sorted(profiles.keys())}")
    profile = dict(profiles[profile_name])
    profile["name"] = profile_name
    dataset_name = profile.get("dataset")
    datasets = registry.get("datasets", {})
    if dataset_name and dataset_name in datasets:
        profile["dataset_meta"] = datasets[dataset_name]
    return profile


def evaluate_profile_rules(
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """按 YAML 声明的多指标规则（max_drop + min_value）评估候选模型是否通过门禁。"""
    rules = profile.get("rules") or []
    if not rules:
        raise ValueError(f"门禁配置 {profile.get('name')!r} 未定义任何 rules")

    evaluated: list[dict[str, Any]] = []
    for rule in rules:
        metric = str(rule["metric"])
        section = str(rule.get("section") or ("coco" if metric.startswith("map") else "operating_point"))
        if section not in baseline_metrics or metric not in baseline_metrics[section]:
            raise ValueError(f"基线报告缺少指标 {section}.{metric}")
        if section not in candidate_metrics or metric not in candidate_metrics[section]:
            raise ValueError(f"候选报告缺少指标 {section}.{metric}")

        base_val = float(baseline_metrics[section][metric])
        cand_val = float(candidate_metrics[section][metric])
        delta = cand_val - base_val

        max_drop = rule.get("max_drop")
        min_value = rule.get("min_value")
        drop_ok = True if max_drop is None else (delta >= -float(max_drop) - 1e-12)
        floor_ok = True if min_value is None else (cand_val >= float(min_value) - 1e-12)

        reasons: list[str] = []
        if not drop_ok:
            reasons.append(f"下降 {abs(delta) * 100:.2f} pp 超过上限 {float(max_drop) * 100:.2f} pp")
        if not floor_ok:
            reasons.append(f"绝对值 {cand_val * 100:.2f}% 低于底线 {float(min_value) * 100:.2f}%")

        evaluated.append(
            {
                "metric": metric,
                "section": section,
                "baseline": round(base_val, 4),
                "candidate": round(cand_val, 4),
                "delta": round(delta, 4),
                "delta_pp": round(delta * 100, 2),
                "max_drop": max_drop,
                "min_value": min_value,
                "pass": drop_ok and floor_ok,
                "reasons": reasons,
            }
        )

    passed = all(row["pass"] for row in evaluated)
    return {
        "profile": profile.get("name"),
        "project": profile.get("project", "detection-lab"),
        "dataset": profile.get("dataset"),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "metrics": evaluated,
        "failed_metrics": [row["metric"] for row in evaluated if not row["pass"]],
    }


def sign_dingtalk_webhook(
    webhook_url: str,
    secret: str,
    timestamp_ms: int | None = None,
) -> str:
    """按钉钉自定义机器人安全规范计算 HMAC-SHA256 加签 URL。"""
    ts = int(timestamp_ms if timestamp_ms is not None else round(time.time() * 1000))
    string_to_sign = f"{ts}\n{secret}".encode("utf-8")
    hmac_code = hmac.new(secret.encode("utf-8"), string_to_sign, digestmod=hashlib.sha256).digest()
    sign = quote_plus(base64.b64encode(hmac_code).decode("utf-8"))
    sep = "&" if "?" in webhook_url else "?"
    return f"{webhook_url}{sep}timestamp={ts}&sign={sign}"


def build_feishu_card(
    gate_result: dict[str, Any],
    triage_report: dict[str, Any] | None,
    profile: dict[str, Any],
    ci_url: str = "",
) -> dict[str, Any]:
    """构造飞书自定义机器人 interactive 消息卡片（支持 @责任研发 与 AI 归因摘要）。"""
    status = gate_result.get("status", "UNKNOWN")
    is_fail = status != "PASS"
    owners = profile.get("alert", {}).get("owners", [])
    at_tags = " ".join(
        f'<at id="{o["feishu_open_id"]}">{o.get("name", "研发")}</at>'
        for o in owners
        if o.get("feishu_open_id")
    )

    metric_lines = []
    for m in gate_result.get("metrics", []):
        flag = "✅" if m.get("pass") else "❌"
        delta_pp = m.get("delta_pp", round(float(m.get("delta", 0.0)) * 100, 2))
        metric_lines.append(
            f"- {flag} **{m['metric']}**: `{m['baseline'] * 100:.2f}% → {m['candidate'] * 100:.2f}%`（`{delta_pp:+.2f} pp`）"
        )

    elements: list[dict[str, Any]] = [
        {
            "tag": "div",
            "text": {
                "tag": "lark_md",
                "content": (
                    f"**项目**：`{profile.get('project', 'detection-core')}` · "
                    f"**门禁配置**：`{profile.get('name')}` · "
                    f"**测试集**：`{profile.get('dataset', 'default')}`\n"
                    f"**回归门禁状态**：`{status}`"
                    + (f"\n**责任人**：{at_tags}" if at_tags else "")
                ),
            },
        },
        {"tag": "hr"},
        {
            "tag": "div",
            "text": {
                "tag": "lark_md",
                "content": "**指标门禁明细**\n" + ("\n".join(metric_lines) or "- 无指标明细"),
            },
        },
    ]

    if triage_report is not None:
        grounding_ok = triage_report.get("grounding_check", {}).get("passed", False)
        causes = "\n".join(f"- {c}" for c in triage_report.get("root_causes", []))
        actions = "\n".join(f"- {a}" for a in triage_report.get("recommended_actions", []))
        elements.extend(
            [
                {"tag": "hr"},
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": (
                            f"**AI 归因诊断摘要**（防幻觉核验：`{'PASS' if grounding_ok else 'BLOCKED'}`）\n"
                            f"{triage_report.get('summary', '')}\n\n"
                            f"**定位根因**\n{causes}\n\n"
                            f"**建议动作**\n{actions}"
                        ),
                    },
                },
            ]
        )

    if ci_url:
        elements.append(
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "查看 CI 流水线与报告"},
                        "type": "primary",
                        "url": ci_url,
                    }
                ],
            }
        )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": "red" if is_fail else "green",
                "title": {
                    "tag": "plain_text",
                    "content": f"[算法质量门禁 {status}] {profile.get('project', 'detection-core')} · {profile.get('name')}",
                },
            },
            "elements": elements,
        },
    }


def build_dingtalk_markdown(
    gate_result: dict[str, Any],
    triage_report: dict[str, Any] | None,
    profile: dict[str, Any],
    ci_url: str = "",
) -> dict[str, Any]:
    """构造钉钉自定义机器人 Markdown 告警消息（支持按手机号 @ 责任研发）。"""
    status = gate_result.get("status", "UNKNOWN")
    owners = profile.get("alert", {}).get("owners", [])
    mobiles = [str(o["mobile"]) for o in owners if o.get("mobile")]
    at_text = " ".join(f"@{m}" for m in mobiles)

    lines = [
        f"### 算法质量门禁告警：{status}",
        f"- 项目：`{profile.get('project', 'detection-core')}` | 配置：`{profile.get('name')}`",
        f"- 测试集：`{profile.get('dataset', 'default')}`",
    ]
    for m in gate_result.get("metrics", []):
        flag = "PASS" if m.get("pass") else "FAIL"
        delta_pp = m.get("delta_pp", round(float(m.get("delta", 0.0)) * 100, 2))
        lines.append(
            f"- **{m['metric']}** [{flag}]: `{m['baseline'] * 100:.2f}% -> {m['candidate'] * 100:.2f}%` ({delta_pp:+.2f} pp)"
        )
    if triage_report is not None:
        lines.append("")
        lines.append(f"**AI 归因摘要**：{triage_report.get('summary', '')}")
        for cause in triage_report.get("root_causes", []):
            lines.append(f"- 根因：{cause}")
    if ci_url:
        lines.append(f"\n[点击查看 CI 运行详情]({ci_url})")
    if at_text:
        lines.append(f"\n请跟进处理：{at_text}")

    return {
        "msg_type": "markdown",
        "msgtype": "markdown",
        "markdown": {
            "title": f"算法质量门禁 {status} - {profile.get('name')}",
            "text": "\n".join(lines),
        },
        "at": {"atMobiles": mobiles, "isAtAll": False},
    }


def dispatch_webhook_alert(
    channel: str,
    payload: dict[str, Any],
    webhook_url: str = "",
    secret: str = "",
    dry_run: bool = False,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """发送飞书/钉钉 Webhook 告警，或以 dry_run 模式仅产出可审计载荷。"""
    if dry_run or not webhook_url:
        return {
            "channel": channel,
            "delivered": False,
            "dry_run": True,
            "reason": "dry_run_enabled" if dry_run else "webhook_url_not_configured",
            "payload": payload,
        }

    target_url = (
        sign_dingtalk_webhook(webhook_url, secret)
        if channel == "dingtalk" and secret
        else webhook_url
    )
    if http_client is not None:
        resp = http_client.post(target_url, json=payload, timeout=10.0)
    else:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(target_url, json=payload)
    resp.raise_for_status()
    body = resp.json() if resp.content else {}

    # 飞书成功返回 code=0 / StatusCode=0，钉钉成功返回 errcode=0
    biz_ok = True
    if channel == "feishu" and body.get("code", body.get("StatusCode", 0)) != 0:
        biz_ok = False
    if channel == "dingtalk" and body.get("errcode", 0) != 0:
        biz_ok = False

    return {
        "channel": channel,
        "delivered": biz_ok,
        "dry_run": False,
        "status_code": resp.status_code,
        "response": body,
    }


def run_ci_gate_and_alert(
    config_path: str | Path,
    profile_name: str,
    run_id: str = "default",
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    ci_url: str = "",
    dry_run: bool = True,
    output_dir: Path | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """一站式执行门禁校验 -> 失败自动 AI 归因 -> 生成并推送飞书/钉钉告警。"""
    profile = get_gate_profile(config_path, profile_name)
    reg = get_regression_summary(reports_dir=reports_dir, run_id=run_id)
    if not reg.get("found"):
        gate_result = {
            "profile": profile_name,
            "run_id": run_id,
            "status": "NOT_COMPARABLE",
            "passed": False,
            "metrics": [],
            "failed_metrics": [],
            "error": reg.get("error"),
        }
    else:
        gate_result = {
            "profile": profile_name,
            "run_id": run_id,
            "status": reg["status"],
            "passed": bool(reg["passed"]),
            "metrics": reg["metrics"],
            "failed_metrics": reg["failed_metrics"],
        }

    notify_on = set(profile.get("alert", {}).get("notify_on", ["FAIL", "NOT_COMPARABLE"]))
    should_alert = gate_result["status"] in notify_on

    triage_report = None
    alerts: list[dict[str, Any]] = []
    if should_alert:
        agent = TriageAgent(reports_dir=reports_dir)
        triage_report = agent.diagnose(
            question="分析这次模型回归为什么触发门禁失败，并定位主要漏检类别。",
            run_id=run_id,
            provider_mode="deterministic",
        )
        channels = profile.get("alert", {}).get("channels", ["feishu"])
        for ch in channels:
            if ch == "feishu":
                payload = build_feishu_card(gate_result, triage_report, profile, ci_url=ci_url)
                url = os.environ.get("FEISHU_WEBHOOK_URL", "")
                alerts.append(
                    dispatch_webhook_alert("feishu", payload, webhook_url=url, dry_run=dry_run, http_client=http_client)
                )
            elif ch == "dingtalk":
                payload = build_dingtalk_markdown(gate_result, triage_report, profile, ci_url=ci_url)
                url = os.environ.get("DINGTALK_WEBHOOK_URL", "")
                secret = os.environ.get("DINGTALK_WEBHOOK_SECRET", "")
                alerts.append(
                    dispatch_webhook_alert(
                        "dingtalk", payload, webhook_url=url, secret=secret, dry_run=dry_run, http_client=http_client
                    )
                )

    bundle = {
        "profile": profile_name,
        "run_id": run_id,
        "gate": gate_result,
        "alert_triggered": should_alert,
        "triage": triage_report,
        "alerts": alerts,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"gate_alert_{profile_name}.json").write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return bundle
