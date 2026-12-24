"""实测对比串行单图推理 (batch=1) 与 Dynamic Batching 动态微批 (batch=8, wait=10ms) 的并发延迟与吞吐。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any

import httpx
import uvicorn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection_eval.service import YoloPredictor, create_app  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _load_sample_payloads(limit: int = 50) -> list[bytes]:
    img_dir = ROOT / "data" / "coco_val500" / "images" / "val"
    files = sorted(img_dir.glob("*.jpg"))[:limit]
    if not files:
        raise FileNotFoundError(f"未找到固定评测图像目录: {img_dir}")
    return [f.read_bytes() for f in files]


def run_mode_benchmark(
    mode_name: str,
    predictor: YoloPredictor,
    payloads: list[bytes],
    concurrency_levels: list[int],
    requests_per_level: int,
    batch_size: int,
    max_wait_ms: float,
) -> dict[str, Any]:
    port = _free_port()
    app = create_app(predictor=predictor, batch_size=batch_size, max_wait_ms=max_wait_ms)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, workers=1, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        raise RuntimeError(f"{mode_name} 服务启动超时")

    phases: list[dict[str, Any]] = []
    try:
        # 预热 16 次，排除首次 CUDA kernel 缓存抖动
        with httpx.Client(timeout=30.0) as warm_client:
            for i in range(16):
                resp = warm_client.post(
                    f"{base_url}/predict",
                    content=payloads[i % len(payloads)],
                    headers={"Content-Type": "image/jpeg"},
                )
                resp.raise_for_status()

        for conc in concurrency_levels:
            latencies: list[float] = []
            queue_waits: list[float] = []
            batch_sizes: list[int] = []
            errors = 0

            def send_one(idx: int) -> tuple[float, float, int, bool]:
                t0 = time.perf_counter()
                try:
                    with httpx.Client(timeout=60.0) as client:
                        resp = client.post(
                            f"{base_url}/predict",
                            content=payloads[idx % len(payloads)],
                            headers={"Content-Type": "image/jpeg"},
                        )
                    elapsed = (time.perf_counter() - t0) * 1000
                    if resp.status_code != 200:
                        return elapsed, 0.0, 1, False
                    body = resp.json()
                    q_wait = float(body.get("timing_ms", {}).get("gpu_lock_wait", 0.0))
                    bs = int(body.get("batch_size", 1))
                    return elapsed, q_wait, bs, True
                except Exception:
                    return (time.perf_counter() - t0) * 1000, 0.0, 1, False

            t_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as pool:
                for elapsed, q_wait, bs, ok in pool.map(send_one, range(requests_per_level)):
                    if ok:
                        latencies.append(elapsed)
                        queue_waits.append(q_wait)
                        batch_sizes.append(bs)
                    else:
                        errors += 1
            wall_s = time.perf_counter() - t_start

            phases.append(
                {
                    "concurrency": conc,
                    "requests": requests_per_level,
                    "successful": len(latencies),
                    "errors": errors,
                    "wall_s": round(wall_s, 3),
                    "throughput_rps": round(len(latencies) / wall_s, 2) if wall_s > 0 else 0.0,
                    "p50_ms": _percentile(latencies, 50),
                    "p95_ms": _percentile(latencies, 95),
                    "p99_ms": _percentile(latencies, 99),
                    "queue_wait_p50_ms": _percentile(queue_waits, 50),
                    "avg_batch_size": round(sum(batch_sizes) / len(batch_sizes), 2) if batch_sizes else 1.0,
                }
            )
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)

    return {
        "mode": mode_name,
        "max_batch_size": batch_size,
        "max_wait_ms": max_wait_ms,
        "phases": phases,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 动态微批（Dynamic Batching）vs 串行单图推理实测对照报告",
        "",
        f"- 评测设备：`{summary['device']}` · 权重：`{summary['weights']}`",
        f"- 固定样本：`{summary['sample_images']}` 张 COCO 图像 · 每并发档计量请求：`{summary['requests_per_level']}` 次",
        "",
        "| 并发档位 | 串行 P95 (ms) | 动态微批 P95 (ms) | P95 降幅 | 串行吞吐 (req/s) | 动态微批吞吐 (req/s) | 吞吐增幅 | 平均批大小 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["comparison"]:
        lines.append(
            f"| {row['concurrency']} | {row['serial_p95_ms']:.2f} | {row['dynamic_p95_ms']:.2f} | "
            f"**{row['p95_change_pct']:+.1f}%** | {row['serial_rps']:.2f} | {row['dynamic_rps']:.2f} | "
            f"**{row['rps_change_pct']:+.1f}%** | {row['avg_batch_size']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="对比串行与动态微批推理在高并发下的真实性能差异")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/performance.yaml")
    parser.add_argument("--requests", type=int, default=160, help="每个并发档的计量请求数")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-wait-ms", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/dynamic_batch_benchmark")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    weights = ROOT / cfg["weights"]
    payloads = _load_sample_payloads(50)
    predictor = YoloPredictor(weights, cfg)

    levels = [1, 16, 32, 64]
    serial = run_mode_benchmark("serial", predictor, payloads, levels, args.requests, batch_size=1, max_wait_ms=0.0)
    dynamic = run_mode_benchmark(
        "dynamic_batch", predictor, payloads, levels, args.requests, batch_size=args.batch_size, max_wait_ms=args.max_wait_ms
    )

    comparison = []
    for sp, dp in zip(serial["phases"], dynamic["phases"]):
        p95_pct = ((dp["p95_ms"] - sp["p95_ms"]) / sp["p95_ms"] * 100.0) if sp["p95_ms"] > 0 else 0.0
        rps_pct = ((dp["throughput_rps"] - sp["throughput_rps"]) / sp["throughput_rps"] * 100.0) if sp["throughput_rps"] > 0 else 0.0
        comparison.append(
            {
                "concurrency": sp["concurrency"],
                "serial_p95_ms": sp["p95_ms"],
                "dynamic_p95_ms": dp["p95_ms"],
                "p95_change_pct": round(p95_pct, 2),
                "serial_rps": sp["throughput_rps"],
                "dynamic_rps": dp["throughput_rps"],
                "rps_change_pct": round(rps_pct, 2),
                "serial_errors": sp["errors"],
                "dynamic_errors": dp["errors"],
                "avg_batch_size": dp["avg_batch_size"],
            }
        )

    gpu_name = (
        predictor.torch.cuda.get_device_name(0)
        if predictor.torch.cuda.is_available() and str(cfg["device"]) != "cpu"
        else "CPU"
    )
    summary = {
        "device": gpu_name,
        "weights": str(cfg["weights"]),
        "sample_images": len(payloads),
        "requests_per_level": args.requests,
        "serial": serial,
        "dynamic_batch": dynamic,
        "comparison": comparison,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "report.md").write_text(render_markdown(summary), encoding="utf-8")
    print(render_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
