"""Playwright E2E 测试基础设施：隔离沙箱服务启动、浏览器自动探测与失败自动留存 Trace/截图。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import socket
import threading
import time
from typing import Iterator

import cv2
import numpy as np
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright
import pytest
import uvicorn

from detection_eval.platform_api import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "reports" / "e2e_artifacts"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _seed_isolated_workspace(workspace: Path) -> None:
    """将静态前端与真实汇总报告复制到临时隔离工作区，避免 E2E 污染生产任务库。"""
    shutil.copytree(REPO_ROOT / "web", workspace / "web")

    # 准备一张真实本地图像与严格哈希清单，验证错例原图接口与 SVG 叠框渲染
    img_dir = workspace / "data" / "coco_val500" / "images" / "val"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / "000000000139.jpg"
    canvas = np.full((240, 320, 3), 210, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 50), (140, 170), (60, 130, 180), -1)
    cv2.imwrite(str(img_path), canvas)
    img_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

    (workspace / "data" / "coco_val500" / "manifest.json").write_text(
        json.dumps(
            {
                "size": 500,
                "images": [
                    {
                        "image_id": 139,
                        "file_name": "000000000139.jpg",
                        "sha256": img_sha,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    reports_dst = workspace / "reports"
    reports_dst.mkdir(parents=True, exist_ok=True)

    # 复制轻量 JSON/CSV 报告产物（不复制重型预渲染图片目录，确保测试极速启动）
    small_files = [
        "dataset_audit.json",
        "baseline/metrics.json",
        "baseline/per_class.csv",
        "candidate_yolo11s/metrics.json",
        "candidate_yolo11s/bad_cases.csv",
        "candidate_yolo11s/per_class.csv",
        "regression/comparison.json",
        "robustness_yolo11n/summary.json",
        "performance/summary.json",
        "tests/junit.xml",
        "jmeter/20261103-134816/summary.json",
        "platform_runs/20261023-165336-08d265e7f0/regression/comparison.json",
    ]
    for rel in small_files:
        src = REPO_ROOT / "reports" / rel
        if src.is_file():
            dst = reports_dst / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 复制 8 图失败回归对应的 candidate bad_cases.csv（支撑 16 项 Agent 评测基准）
    fail_bc_root = REPO_ROOT / "reports" / "platform_runs" / "20261023-165336-08d265e7f0" / "evaluation_s"
    if fail_bc_root.is_dir():
        for bc in fail_bc_root.glob("*/bad_cases.csv"):
            rel = bc.relative_to(REPO_ROOT / "reports")
            dst = reports_dst / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bc, dst)

    # 覆盖 baseline 的 inference.json 与 bad_cases.csv，使其与隔离图像 image_id=139 完全一致
    (reports_dst / "baseline" / "inference.json").write_text(
        json.dumps({"images": [{"image_id": 139, "file_name": "000000000139.jpg"}]}),
        encoding="utf-8",
    )
    (reports_dst / "baseline" / "bad_cases.csv").write_text(
        "kind,image_id,file_name,category_id,name,score,hint,bbox,best_same_class_iou,best_other_class_iou\n"
        'FP,139,000000000139.jpg,1,person,0.812,localization_overlap,"[40, 50, 100, 120]",0.35,0.0\n'
        'FN,139,000000000139.jpg,1,person,,no_same_class_overlap,"[160, 60, 90, 110]",0.0,0.0\n',
        encoding="utf-8",
    )


def _launch_chromium(playwright) -> Browser:
    """优先启动 Playwright 内置 Chromium，缺失时自动回退至本机 Chrome / Edge。"""
    attempts = [
        {"headless": True},
        {"channel": "chrome", "headless": True},
        {"channel": "msedge", "headless": True},
    ]
    last_exc: Exception | None = None
    for kwargs in attempts:
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"无法启动 Chromium/Chrome/Edge 浏览器: {last_exc}")


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)


@pytest.fixture(scope="session")
def live_server_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    workspace = tmp_path_factory.mktemp("workbench_e2e")
    _seed_isolated_workspace(workspace)

    port = _find_free_port()
    app = create_app(root=workspace, start_worker=False)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.1)
    else:
        raise RuntimeError("测试平台本地 Uvicorn 服务未能在 15 秒内启动")

    try:
        yield url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    with sync_playwright() as p:
        b = _launch_chromium(p)
        try:
            yield b
        finally:
            b.close()


@pytest.fixture()
def e2e_context(browser: Browser, request: pytest.FixtureRequest) -> Iterator[tuple[BrowserContext, Page, list[str]]]:
    """为每条用例创建隔离浏览器上下文，自动录制 Trace，失败时保存截图与 Trace 包。"""
    context = browser.new_context(viewport={"width": 1366, "height": 900})
    context.tracing.start(screenshots=True, snapshots=True, sources=True)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
    page.on(
        "console",
        lambda msg: errors.append(f"console.error: {msg.text}") if msg.type == "error" else None,
    )

    try:
        yield context, page, errors
    finally:
        failed = getattr(request.node, "rep_call", None)
        if failed is not None and failed.failed:
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in request.node.name)
            page.screenshot(path=str(ARTIFACTS_DIR / f"{safe_name}.png"), full_page=True)
            context.tracing.stop(path=str(ARTIFACTS_DIR / f"{safe_name}_trace.zip"))
        else:
            context.tracing.stop()
        context.close()
