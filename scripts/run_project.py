"""Run the prepared dataset's complete evaluation and testing workflow."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
STAGES = {
    "tests": ["-m", "pytest", "tests", "-q", "--junitxml=reports/tests/junit.xml"],
    "baseline": ["scripts/evaluate_dataset.py", "--config", "configs/evaluation.yaml"],
    "candidate": ["scripts/evaluate_dataset.py", "--config", "configs/candidate_yolo11s.yaml"],
    "robustness": ["scripts/evaluate_robustness.py", "--config", "configs/robustness.yaml"],
    "regression": ["scripts/compare_runs.py", "reports/baseline", "reports/candidate_yolo11s",
                   "--allow-config-change", "weights", "--output", "reports/regression"],
    "performance": ["scripts/benchmark_performance.py"],
    "report": ["scripts/build_report.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES),
                        help="Run selected stages in dependency order; prepared data and local weights are required")
    args = parser.parse_args()
    report = ROOT / "reports/pipeline.json"
    report.parent.mkdir(exist_ok=True)
    record = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "complete": False,
              "scope": "Prepared dataset/weights; evaluation, tests and reports; no training or implicit download.", "stages": []}
    gate_failed = False
    for name in STAGES:
        if name not in args.stages:
            continue
        command = [PYTHON, *STAGES[name]]
        print(f"\n[{name}]", flush=True)
        started = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT)
        row = {"name": name, "command": command, "seconds": time.perf_counter() - started,
               "exit_code": result.returncode, "status": "passed" if result.returncode == 0 else "failed"}
        if name == "regression" and result.returncode == 1:
            row["status"] = "model_gate_failed"
            gate_failed = True
        record["stages"].append(row)
        report.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        if row["status"] == "failed":
            raise SystemExit(result.returncode)
    record.update(complete=True, model_gate_failed=gate_failed)
    report.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWorkflow completed. Report: {ROOT / 'reports/project_summary.md'}", flush=True)
    raise SystemExit(1 if gate_failed else 0)


if __name__ == "__main__":
    main()
