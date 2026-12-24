"""命令行运行 AI 回归归因 Agent 诊断或执行 16 项自动化评测门禁。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection_eval.triage_agent import TriageAgent  # noqa: E402
from detection_eval.triage_eval import run_triage_eval  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="目标检测 AI 回归归因 Agent 与评测工具")
    sub = parser.add_subparsers(dest="command", required=True)

    diag = sub.add_parser("diagnose", help="对指定回归/压测产物执行一次多步 AI 归因")
    diag.add_argument("--question", default="分析回归门禁与错例根因", help="诊断问题")
    diag.add_argument("--run-id", default="default", help="回归运行编号（default 或平台任务 ID）")
    diag.add_argument("--jmeter-run-id", default="20261103-134816", help="JMeter 报告编号")
    diag.add_argument("--provider", choices=("auto", "deterministic", "openai"), default="auto")

    ev = sub.add_parser("eval", help="运行 16 项 Agent 自动化评测基准并生成报告")
    ev.add_argument("--output", default=str(ROOT / "reports" / "triage_eval"), help="评测报告输出目录")

    args = parser.parse_args()
    reports_dir = ROOT / "reports"

    if args.command == "diagnose":
        agent = TriageAgent(reports_dir=reports_dir)
        result = agent.diagnose(
            question=args.question,
            run_id=args.run_id,
            jmeter_run_id=args.jmeter_run_id,
            provider_mode=args.provider,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["grounding_check"]["passed"] else 1

    summary = run_triage_eval(reports_dir=reports_dir, output_dir=Path(args.output))
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print(f"Gate status: {summary['status']} -> {args.output}")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
