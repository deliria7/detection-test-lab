"""Stage the Gradio Space and publish a normal commit, preserving remote history."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
# Only the same public report subset as the original Space.
REPORTS = (
    "dataset_audit.json",
    "baseline/metrics.json", "baseline/per_class.csv", "baseline/bad_cases.csv",
    "candidate_yolo11s/metrics.json", "candidate_yolo11s/per_class.csv", "candidate_yolo11s/bad_cases.csv",
    "regression/comparison.json", "robustness_yolo11n/summary.json",
    "performance/summary.json", "tests/junit.xml", "jmeter/20261103-134816/summary.json",
    "platform_runs/20261023-165336-08d265e7f0/regression/comparison.json",
    "platform_runs/20261023-165336-08d265e7f0/evaluation_s/smoke_8/bad_cases.csv",
    "triage_eval/summary.json",
)


def stage_hf_bundle(target_dir: Path) -> list[str]:
    files = {name: ROOT / "deploy/hf_space" / name for name in ("app.py", "README.md", "requirements.txt")}
    for name in ("__init__", "matching", "triage_tools", "triage_agent", "triage_eval", "triage_mcp", "triage_rag"):
        rel = f"src/detection_eval/{name}.py"
        files[rel] = ROOT / rel
    for rel in ("scripts/prepare_triage_models.py", "docs/回归诊断手册.md"):
        files[rel] = ROOT / rel
    for rel, src in files.items():
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    with ZipFile(target_dir / "demo_reports.zip", "w") as archive:
        for rel in REPORTS:
            archive.writestr(ZipInfo(rel), (ROOT / "reports" / rel).read_bytes(), compress_type=ZIP_DEFLATED)
    return [*files, "demo_reports.zip"]


def main():
    parser = argparse.ArgumentParser(description="Publish the Gradio regression diagnosis demo")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--space-id", default=os.environ.get("HF_SPACE_ID"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        names = stage_hf_bundle(folder)
        print(f"Prepared {len(names)} files, including {len(REPORTS)} reports.")
        if args.dry_run:
            print(*names, sep="\n")
            return
        if not args.space_id:
            parser.error("Provide --space-id or HF_SPACE_ID")
        from huggingface_hub import HfApi
        api = HfApi(token=True)
        parent = api.space_info(args.space_id).sha
        commit = api.upload_folder(repo_id=args.space_id, repo_type="space", folder_path=folder,
                                   parent_commit=parent, commit_message="Update public regression diagnosis demo")
        print(commit.commit_url)


if __name__ == "__main__":
    main()
