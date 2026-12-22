"""Compare actual saved runs; exits 1 for FAIL and 2 for NOT_COMPARABLE."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from detection_eval.regression import compare_runs, load_run, write_comparison


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/regression.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/regression")
    parser.add_argument("--allow-config-change", action="append", default=[])
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = compare_runs(load_run(args.baseline), load_run(args.candidate),
                          max_map_drop=config["max_map_drop"], max_recall_drop=config["max_recall_drop"],
                          allow_config_changes=config.get("allow_config_changes", []) + args.allow_config_change)
    write_comparison(result, args.output)
    print(f"{result['status']}: {args.output / 'comparison.md'}")
    return 0 if result["passed"] else 1 if result["comparable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
