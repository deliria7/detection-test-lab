"""CI 质量门禁 + AI 自动归因 + 飞书/钉钉 Webhook 告警联动命令行入口。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection_eval.gate_notify import run_ci_gate_and_alert  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="执行可配置门禁并在失败时联动 AI 归因与 Webhook 告警")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gate_profiles.yaml")
    parser.add_argument("--profile", default="smoke_8_negative", help="门禁配置名称")
    parser.add_argument("--run-id", default="20261023-165336-08d265e7f0", help="回归运行编号")
    parser.add_argument("--ci-url", default=os.environ.get("GITHUB_RUN_URL", ""), help="CI 详情链接")
    parser.add_argument("--dry-run", action="store_true", help="仅生成告警卡片 JSON，不对外发 HTTP 请求")
    parser.add_argument("--allow-fail-exit-zero", action="store_true", help="用于 CI 演示模式：归档 FAIL 告警但返回 0")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/gate_alerts")
    args = parser.parse_args()

    result = run_ci_gate_and_alert(
        config_path=args.config,
        profile_name=args.profile,
        run_id=args.run_id,
        reports_dir=ROOT / "reports",
        ci_url=args.ci_url,
        dry_run=args.dry_run,
        output_dir=args.output,
    )
    print(
        json.dumps(
            {
                "profile": result["profile"],
                "run_id": result["run_id"],
                "status": result["gate"]["status"],
                "alert_triggered": result["alert_triggered"],
                "channels": [a["channel"] for a in result["alerts"]],
                "triage_grounding_pass": (
                    result["triage"]["grounding_check"]["passed"] if result["triage"] else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.allow_fail_exit_zero:
        return 0
    return 0 if result["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
