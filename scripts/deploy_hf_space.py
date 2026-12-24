"""组装 Hugging Face Spaces 干净部署包并可选推送至指定 Space 仓库。

用法示例：
  # 仅本地校验打包目录（无需 Token）
  python scripts/deploy_hf_space.py --dry-run

  # 推送到 Hugging Face Spaces（需设置 HF_TOKEN 环境变量）
  $env:HF_TOKEN="hf_xxxxxxxx"
  python scripts/deploy_hf_space.py --space-id <你的HF用户名>/detection-test-lab
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def _tracked_files_under(rel_dir: str) -> list[Path]:
    out = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", rel_dir],
        text=True,
        encoding="utf-8",
    )
    files: list[Path] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        p = ROOT / line
        if p.is_file():
            files.append(p)
    return files


def stage_hf_bundle(target_dir: Path) -> list[str]:
    """按 Hugging Face Spaces Docker SDK 规范组装最小纯净部署目录。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    def copy_file(src: Path, dst_rel: str) -> None:
        dst = target_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst_rel)

    # Space 必需根文件：带 YAML Frontmatter 的 README.md + 轻量 Dockerfile + 依赖
    copy_file(ROOT / "deploy/hf_space/README.md", "README.md")
    copy_file(ROOT / "Dockerfile.hf", "Dockerfile")
    copy_file(ROOT / "requirements-hf.txt", "requirements-hf.txt")

    # 仅拷贝 Git 跟踪的运行所需目录，绝不带入本地临时文件、权重或大体积原始数据
    for folder in ("src", "scripts", "web", "configs", "reports"):
        for src in _tracked_files_under(folder):
            rel = src.relative_to(ROOT).as_posix()
            # 跳过仅限 GitHub 的部署脚本本身及无用大文件
            if rel.startswith("reports/platform_acceptance/"):
                continue
            copy_file(src, rel)

    return sorted(copied)


def push_to_hf_space(bundle_dir: Path, space_id: str, token: str) -> None:
    if "/" not in space_id:
        raise ValueError(f"space_id 格式应为 '<username>/<space_name>'，收到: {space_id!r}")
    username = space_id.split("/", 1)[0]
    remote_url = f"https://{username}:{token}@huggingface.co/spaces/{space_id}"

    def run_git(*args: str) -> None:
        subprocess.check_call(
            ["git", "-c", "http.proxy=", "-c", "https.proxy=", *args],
            cwd=str(bundle_dir),
        )

    run_git("init", "-b", "main")
    run_git("config", "user.name", "detection-test-lab-deploy")
    run_git("config", "user.email", "deploy@users.noreply.github.com")
    run_git("add", "-A")
    run_git("commit", "-m", "deploy: sync detection-test-lab demo to Hugging Face Space")
    run_git("push", "--force", remote_url, "main")


def main() -> int:
    parser = argparse.ArgumentParser(description="打包并部署 detection-test-lab 至 Hugging Face Spaces")
    parser.add_argument("--space-id", default=os.environ.get("HF_SPACE_ID", ""), help="如 username/detection-test-lab")
    parser.add_argument("--dry-run", action="store_true", help="仅验证打包清单，不执行远程推送")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="hf_space_bundle_") as tmp:
        bundle_dir = Path(tmp)
        files = stage_hf_bundle(bundle_dir)
        total_kb = sum((bundle_dir / f).stat().st_size for f in files) / 1024
        print(f"Prepared HF Space bundle: {len(files)} files ({total_kb:.1f} KiB)")

        if args.dry_run:
            for item in files[:12]:
                print("  +", item)
            if len(files) > 12:
                print(f"  ... ({len(files) - 12} more files)")
            return 0

        token = os.environ.get("HF_TOKEN", "").strip()
        if not args.space_id or not token:
            raise SystemExit("缺少 --space-id（或 HF_SPACE_ID）与 HF_TOKEN 环境变量，无法推送。")

        push_to_hf_space(bundle_dir, args.space_id.strip(), token)
        print(f"Deployed successfully -> https://huggingface.co/spaces/{args.space_id.strip()}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
