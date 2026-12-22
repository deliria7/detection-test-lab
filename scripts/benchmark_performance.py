"""Measure a short real localhost HTTP workload and its server-side pipeline stages."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event, Thread
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx
import psutil
import yaml
from detection_eval.performance import summarize_requests


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nvidia_snapshot():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Unavailable: {type(exc).__name__}"


def monitor_resources(pid, stop, rows, concurrency, interval):
    process = psutil.Process(pid)
    process.cpu_percent(None)
    psutil.cpu_percent(None)
    started = time.perf_counter()
    while not stop.wait(interval):
        try:
            rows.append({"concurrency": concurrency, "seconds_from_phase_start": time.perf_counter() - started,
                         "service_cpu_percent": process.cpu_percent(None),
                         "system_cpu_percent": psutil.cpu_percent(None),
                         "service_rss_mib": process.memory_info().rss / 2**20})
        except psutil.NoSuchProcess:
            break


def request_one(client, url, request_id, concurrency, sample):
    record, payload = sample
    row = {"concurrency": concurrency, "request_id": request_id, "image_id": record["image_id"],
           "success": False, "status_code": None, "error": "", "latency_ms": None,
           "detections": None, "decode_ms": None, "gpu_lock_wait_ms": None,
           "predict_call_ms": None, "local_pipeline_ms": None,
           "model_preprocess_ms": None, "model_inference_ms": None, "model_postprocess_ms": None,
           "gpu_allocated_mib": None, "gpu_reserved_mib": None}
    started = time.perf_counter()
    try:
        response = client.post(url + "/predict", content=payload, headers={"content-type": "image/jpeg"})
        row["latency_ms"] = (time.perf_counter() - started) * 1000
        row["status_code"] = response.status_code
        response.raise_for_status()
        body = response.json()
        if body["image"] != {"width": record["width"], "height": record["height"]}:
            raise ValueError("Response dimensions differ from manifest")
        if body["coordinate_system"] != "original_image_pixels_xyxy" or not isinstance(body["detections"], list):
            raise ValueError("Invalid prediction response contract")
        row["detections"] = len(body["detections"])
        timings, speeds = body["timing_ms"], body["model_speed_ms"]
        for name in ("decode", "gpu_lock_wait", "predict_call"):
            row[name + "_ms"] = timings[name]
        row["local_pipeline_ms"] = timings["local_pipeline_excluding_queue"]
        for name in ("preprocess", "inference", "postprocess"):
            row["model_" + name + "_ms"] = speeds.get(name)
        row["gpu_allocated_mib"] = body["gpu_memory"].get("allocated_mib")
        row["gpu_reserved_mib"] = body["gpu_memory"].get("reserved_mib")
        row["success"] = True
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    if row["latency_ms"] is None:
        row["latency_ms"] = (time.perf_counter() - started) * 1000
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/performance.yaml")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    count = int(config["requests_per_level"])
    levels = list(config["concurrency"])
    if count < 1 or not levels or any(level < 1 for level in levels) or config["image_count"] < 1:
        raise ValueError("Request, image, and concurrency counts must be positive")
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / config["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = []
    for record in manifest["images"][:config["image_count"]]:
        payload = (manifest_path.parent / "images/val" / record["file_name"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise ValueError(f"Frozen image checksum failed: {record['file_name']}")
        samples.append((record, payload))
    if not samples:
        raise ValueError("No images in manifest")
    weights = ROOT / config["weights"]
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "images": [{"image_id": r["image_id"], "sha256": r["sha256"]} for r, _ in samples],
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "logical_cpu_count": psutil.cpu_count(), "ram_gib": psutil.virtual_memory().total / 2**30,
                     "nvidia_smi_before": nvidia_snapshot()},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "torchvision", "ultralytics", "opencv-python", "fastapi", "uvicorn", "httpx", "psutil")},
        "method": {
            "workload": "Short closed-loop thread workload, fixed count per level, same frozen images cycled in manifest order; not maximum capacity or sustained stability.",
            "concurrency": "HTTP clients are concurrent; one server worker and a threading lock serialize all GPU model calls. GPU queue time is measured separately.",
            "http_latency": "Client request start to full response body; localhost HTTP including serialization/network/queue. Client-side executor waiting before request start is excluded.",
            "model_forward": "Ultralytics result.speed['inference'] per image, its profiled forward stage; excludes preprocess, NMS, decode and HTTP.",
            "local_pipeline": "Server-measured decode plus synchronous predict call including preprocess/forward/NMS/result extraction, excludes GPU lock wait and HTTP; same loaded model as HTTP requests.",
            "resources": "CPU/RSS sampled on service process; CPU may exceed 100% across cores. Per-request GPU memory is torch allocator allocated/reserved, not total device memory. nvidia-smi snapshots include other GPU processes.",
            "warmup": "Model startup and configured warmup requests excluded from timed phases; image bytes preloaded, file I/O excluded.",
            "throughput": "Successful responses divided by phase wall time including executor dispatch/completion; failures/timeouts retained in raw CSV.",
            "percentiles": "Linear interpolation; 50 requests per level provides only a small-sample P99 estimate.",
        },
    }
    write_json(output / "metadata.json", metadata)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", config["port"]))
    url = f"http://127.0.0.1:{config['port']}"
    all_rows, resource_rows, summaries = [], [], []
    startup_started = time.perf_counter()
    with (output / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(ROOT / "scripts/serve_model.py"),
                                    "--config", str(config_path)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with httpx.Client(timeout=config["timeout_seconds"], trust_env=False,
                              limits=httpx.Limits(max_connections=max(levels), max_keepalive_connections=max(levels))) as client:
                deadline = time.perf_counter() + config["startup_timeout_seconds"]
                while True:
                    if process.poll() is not None:
                        raise RuntimeError("Service exited during startup; see server.log")
                    try:
                        if client.get(url + "/health", timeout=1).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("Service startup timed out; see server.log")
                    time.sleep(0.25)
                metadata["startup_seconds_excluded"] = time.perf_counter() - startup_started
                warmup = [request_one(client, url, i, 1, samples[i % len(samples)])
                          for i in range(config["warmup_requests"])]
                write_csv(output / "warmup_requests.csv", warmup)
                if not all(row["success"] for row in warmup):
                    raise RuntimeError("Warmup request failed; see warmup_requests.csv")
                for level in levels:
                    stop = Event()
                    monitor = Thread(target=monitor_resources, args=(process.pid, stop, resource_rows, level,
                                     config["resource_interval_seconds"]), daemon=True)
                    monitor.start()
                    started = time.perf_counter()
                    try:
                        with ThreadPoolExecutor(max_workers=level) as executor:
                            futures = [executor.submit(request_one, client, url, i, level, samples[i % len(samples)])
                                       for i in range(count)]
                            rows = [future.result() for future in futures]
                        elapsed = time.perf_counter() - started
                    finally:
                        stop.set()
                        monitor.join()
                    all_rows.extend(rows)
                    summary = {"concurrency": level, **summarize_requests(rows, elapsed)}
                    summaries.append(summary)
                    write_csv(output / "requests.csv", all_rows)
                    write_csv(output / "resources.csv", resource_rows)
                    write_json(output / "summary.json", {"phases": summaries, "complete": False})
                    print(json.dumps(summary, ensure_ascii=False), flush=True)
            metadata["hardware"]["nvidia_smi_after"] = nvidia_snapshot()
            write_json(output / "metadata.json", metadata)
            report = {"phases": summaries, "complete": True,
                      "total_requests": len(all_rows), "total_failed": sum(not r["success"] for r in all_rows),
                      "peak_sampled_service_rss_mib": max((r["service_rss_mib"] for r in resource_rows), default=None),
                      "peak_observed_gpu_allocated_mib": max((r["gpu_allocated_mib"] for r in all_rows if r["gpu_allocated_mib"] is not None), default=None),
                      "peak_observed_gpu_reserved_mib": max((r["gpu_reserved_mib"] for r in all_rows if r["gpu_reserved_mib"] is not None), default=None)}
            write_json(output / "summary.json", report)
            if report["total_failed"]:
                raise SystemExit("Benchmark completed with failed requests; inspect requests.csv")
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
