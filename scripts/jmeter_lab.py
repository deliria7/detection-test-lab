"""Reproducible local JMeter lesson: raw-image API, closed-loop load and recovery."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime

import httpx
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "configs/jmeter"
JAVA = Path(r"D:\PyCharm 2025.2.3\jbr\bin\java.exe")
JAR = ROOT / "tools/apache-jmeter-5.6.3/bin/ApacheJMeter.jar"
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
EXTRA = "image_id,decode_ms,gpu_lock_wait_ms,predict_call_ms,handler_ms,inference_ms,gpu_allocated_mib,gpu_reserved_mib"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare():
    LAB.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "data/coco_val500/manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))["images"][:50]
    corpus = []
    for r in records:
        path = manifest.parent / "images/val" / r["file_name"]
        assert sha(path) == r["sha256"], path
        corpus.append({"image_path": path.as_posix(), "image_id": r["image_id"],
                       "width": r["width"], "height": r["height"], "sha256": r["sha256"]})
    with (LAB / "images.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "image_id", "width", "height"])
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in corpus)
    dump(LAB / "corpus.json", corpus)

    def prop(parent, tag, name, text):
        ET.SubElement(parent, tag, name=name).text = str(text)

    def component(parent, tag, gui, name):
        element = ET.SubElement(parent, tag, guiclass=gui, testclass=tag, testname=name, enabled="true")
        return element, ET.SubElement(parent, "hashTree")

    doc = ET.Element("jmeterTestPlan", version="1.2", properties="5.0", jmeter="5.6.3")
    tree = ET.SubElement(doc, "hashTree")
    plan, children = component(tree, "TestPlan", "TestPlanGui", "YOLO 本地推理性能与压力测试")
    prop(plan, "boolProp", "TestPlan.functional_mode", "false")
    prop(plan, "boolProp", "TestPlan.serialize_threadgroups", "false")
    args = ET.SubElement(plan, "elementProp", name="TestPlan.user_defined_variables", elementType="Arguments", guiclass="ArgumentsPanel", testclass="Arguments", testname="Variables", enabled="true")
    ET.SubElement(args, "collectionProp", name="Arguments.arguments")
    tg, tc = component(children, "ThreadGroup", "ThreadGroupGui", "并发用户（默认仅 1 次调试请求）")
    prop(tg, "stringProp", "ThreadGroup.on_sample_error", "continue")
    loop = ET.SubElement(tg, "elementProp", name="ThreadGroup.main_controller", elementType="LoopController", guiclass="LoopControlPanel", testclass="LoopController", testname="Loop Controller", enabled="true")
    prop(loop, "boolProp", "LoopController.continue_forever", "false")
    prop(loop, "stringProp", "LoopController.loops", "${__P(loops,1)}")
    for name, value in {"num_threads": "${__P(users,1)}", "ramp_time": "${__P(ramp,1)}", "duration": "${__P(duration,40)}", "delay": "0"}.items():
        prop(tg, "stringProp", "ThreadGroup." + name, value)
    prop(tg, "stringProp", "ThreadGroup.scheduler", "${__P(scheduled,false)}")
    prop(tg, "boolProp", "ThreadGroup.same_user_on_next_iteration", "true")
    ds, _ = component(tc, "CSVDataSet", "TestBeanGUI", "固定 50 图及期望尺寸")
    for name, value in {"filename": (LAB / "images.csv").as_posix(), "fileEncoding": "UTF-8", "variableNames": "", "delimiter": ",", "shareMode": "shareMode.all"}.items():
        prop(ds, "stringProp", name, value)
    for name, value in {"ignoreFirstLine": "false", "quotedData": "true", "recycle": "true", "stopThread": "false"}.items():
        prop(ds, "boolProp", name, value)
    sampler, sc = component(tc, "HTTPSamplerProxy", "HttpTestSampleGui", "${__P(phase,debug)}")
    args = ET.SubElement(sampler, "elementProp", name="HTTPsampler.Arguments", elementType="Arguments", guiclass="HTTPArgumentsPanel", testclass="Arguments", testname="Arguments", enabled="true")
    ET.SubElement(args, "collectionProp", name="Arguments.arguments")
    for name, value in {"domain": "127.0.0.1", "port": "${__P(port,8765)}", "protocol": "http", "path": "/predict", "method": "POST", "implementation": "HttpClient4", "connect_timeout": "5000", "response_timeout": "10000"}.items():
        prop(sampler, "stringProp", "HTTPSampler." + name, value)
    for name, value in {"follow_redirects": "false", "auto_redirects": "false", "use_keepalive": "true", "DO_MULTIPART_POST": "false"}.items():
        prop(sampler, "boolProp", "HTTPSampler." + name, value)
    files = ET.SubElement(sampler, "elementProp", name="HTTPsampler.Files", elementType="HTTPFileArgs")
    collection = ET.SubElement(files, "collectionProp", name="HTTPFileArgs.files")
    file = ET.SubElement(collection, "elementProp", name="${image_path}", elementType="HTTPFileArg")
    for name, value in {"path": "${image_path}", "paramname": "", "mimetype": "image/jpeg"}.items():
        prop(file, "stringProp", "File." + name, value)
    assertion, _ = component(sc, "JSR223Assertion", "TestBeanGUI", "校验 HTTP 与图像契约；提取服务端耗时")
    for name, value in {"scriptLanguage": "groovy", "cacheKey": "true", "filename": "", "parameters": ""}.items():
        prop(assertion, "stringProp", name, value)
    script = '''import groovy.json.JsonSlurper
def keys = ['decode_ms','gpu_lock_wait_ms','predict_call_ms','handler_ms','inference_ms','gpu_allocated_mib','gpu_reserved_mib']
keys.each { vars.put(it, '') }
try {
    assert prev.getResponseCode() == '200' : 'HTTP ' + prev.getResponseCode()
    def body = new JsonSlurper().parseText(prev.getResponseDataAsString())
    assert body.image.width == vars.get('width').toInteger() : 'width mismatch'
    assert body.image.height == vars.get('height').toInteger() : 'height mismatch'
    assert body.coordinate_system == 'original_image_pixels_xyxy' : 'coordinates mismatch'
    assert body.detections instanceof List : 'detections missing'
    assert body.detections.every { d -> d.class_id instanceof Number && d.score instanceof Number && d.xyxy instanceof List && d.xyxy.size() == 4 } : 'detection schema mismatch'
    def t = body.timing_ms
    def metrics = [decode_ms:t.decode, gpu_lock_wait_ms:t.gpu_lock_wait, predict_call_ms:t.predict_call, handler_ms:t.handler_including_gpu_queue, inference_ms:body.model_speed_ms.inference, gpu_allocated_mib:body.gpu_memory.allocated_mib, gpu_reserved_mib:body.gpu_memory.reserved_mib]
    metrics.each { k,v -> assert v instanceof Number && v >= 0 : k + ' invalid'; vars.put(k, v.toString()) }
} catch (Throwable e) {
    AssertionResult.setFailure(true)
    AssertionResult.setFailureMessage(e.toString())
}
'''
    prop(assertion, "stringProp", "script", script)
    listener, _ = component(tc, "ResultCollector", "ViewResultsFullVisualizer", "查看结果树（仅单请求调试；压测保持禁用）")
    listener.set("enabled", "false")
    prop(listener, "boolProp", "ResultCollector.error_logging", "false")
    prop(listener, "stringProp", "filename", "")
    ET.indent(doc)
    ET.ElementTree(doc).write(LAB / "detection_load.jmx", encoding="UTF-8", xml_declaration=True)
    (LAB / "user.properties").write_text("\n".join([
        "sample_variables=" + EXTRA,
        "jmeter.save.saveservice.output_format=csv",
        "jmeter.save.saveservice.timestamp_format=ms",
        "jmeter.save.saveservice.print_field_names=true",
        "jmeter.save.saveservice.assertion_results_failure_message=true",
        "jmeter.save.saveservice.response_data=false",
        "jmeter.save.saveservice.response_data.on_error=false",
        "jmeter.save.saveservice.thread_counts=true",
        "httpclient4.retrycount=0", "summariser.interval=10", "" 
    ]), encoding="utf-8")
    return corpus


def jmeter_command():
    return [str(JAVA), "-Xms256m", "-Xmx1024m", "-Dfile.encoding=UTF-8", "-jar", str(JAR), "-q", str(LAB / "user.properties")]


def monitor(stop, out, phase, server, client):
    roots = {"server": psutil.Process(server.pid), "jmeter": psutil.Process(client.pid)}
    tracked = {}
    fields = ["timestamp_ms", "phase", "system_cpu_pct", "available_ram_mib", "server_cpu_pct_one_core", "server_rss_mib", "jmeter_cpu_pct_one_core", "jmeter_rss_mib", "gpu_util_pct", "gpu_used_mib", "gpu_total_mib", "gpu_temp_c"]
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        while not stop.is_set():
            row = {"timestamp_ms": int(time.time() * 1000), "phase": phase, "system_cpu_pct": psutil.cpu_percent(), "available_ram_mib": psutil.virtual_memory().available / 2**20}
            for key, root in roots.items():
                try:
                    processes = [root] + root.children(recursive=True)
                    cpu, rss = 0.0, 0.0
                    for process in processes:
                        if process.pid not in tracked:
                            tracked[process.pid] = process
                            process.cpu_percent()
                        p = tracked[process.pid]
                        cpu += p.cpu_percent()
                        rss += p.memory_info().rss / 2**20
                    row[key + "_cpu_pct_one_core"] = cpu
                    row[key + "_rss_mib"] = rss
                except psutil.Error:
                    pass
            try:
                s = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], creationflags=HIDDEN, timeout=5, text=True)
                values = [float(v.strip()) for v in s.splitlines()[0].split(",")]
                row.update(dict(zip(fields[-4:], values)))
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            w.writerow(row)
            f.flush()
            if row.get("gpu_temp_c", 0) >= 85 or row["available_ram_mib"] < 1024:
                stop.set()
                client.terminate()
                (out.parent / "RESOURCE_STOP.txt").write_text(str(row), encoding="utf-8")
                break
            stop.wait(1)


def summarize(jtl, phase, users, duration, discard):
    with jtl.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    if not all_rows:
        raise RuntimeError("JMeter produced no samples: " + str(jtl))
    first = min(int(r["timeStamp"]) for r in all_rows)
    low, high = first + discard * 1000, first + duration * 1000
    rows = [r for r in all_rows if low <= int(r["timeStamp"]) + int(r["elapsed"]) < high]
    if len(rows) < 10:
        raise RuntimeError("Too few steady-state samples")
    def percentile(field, q):
        data = [float(r[field]) for r in rows if r.get(field, "") != ""]
        return round(float(np.percentile(data, q)), 3) if data else None
    errors = sum(r["success"].lower() != "true" for r in rows)
    result = {"phase": phase, "users": users, "all_requests": len(all_rows),
              "all_errors": sum(r["success"].lower() != "true" for r in all_rows),
              "steady_requests": len(rows), "steady_errors": errors, "steady_seconds": duration-discard,
              "window_start_ms": low, "window_end_ms": high,
              "error_pct": round(errors / len(rows) * 100, 3),
              "throughput_rps": round(len(rows) / (duration-discard), 3),
              "p50_ms": percentile("elapsed", 50), "p95_ms": percentile("elapsed", 95), "p99_ms": percentile("elapsed", 99),
              "gpu_wait_p50_ms": percentile("gpu_lock_wait_ms", 50),
              "predict_p50_ms": percentile("predict_call_ms", 50),
              "inference_p50_ms": percentile("inference_ms", 50),
              "image_count": len({r["image_id"] for r in rows})}
    result["slo_pass"] = result["p95_ms"] <= 500 and result["error_pct"] < 1
    with (jtl.parent / "image_counts.json").open("w", encoding="utf-8") as f:
        from collections import Counter
        json.dump(dict(Counter(r["image_id"] for r in rows)), f, indent=2)
    dump(jtl.parent / "summary.json", result)
    return result


def stop_owned(process):
    if process.poll() is None:
        # Windows venv python.exe may only be a redirector. Close its owned children too.
        root = psutil.Process(process.pid)
        owned = root.children(recursive=True) + [root]
        for p in owned:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(owned, timeout=10)
        for p in alive:
            p.kill()
        psutil.wait_procs(alive, timeout=5)
        process.wait(timeout=5)


def run(args):
    port = args.port
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    except OSError as exc:
        if exc.errno in (48, 98, 10048) or getattr(exc, "winerror", None) == 10048:
            print(f"端口 {port} 已被使用。请先关闭之前打开的 JMeter 和对应启动器，再重新启动。\n"
                  "如果这是需要保留的其他服务，可通过 --port 8766 指定其他端口；正式压测请避免同时运行多个模型服务。", flush=True)
            raise SystemExit(1) from None
        raise
    corpus = prepare()
    out = ROOT / "reports/jmeter" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    for name in ["detection_load.jmx", "images.csv", "corpus.json", "user.properties"]:
        (out / name).write_bytes((LAB / name).read_bytes())
    print("REPORT=" + str(out), flush=True)
    meta = {"started": datetime.now().isoformat(), "mode": args.mode, "port": port,
            "weights_sha256": sha(ROOT / "weights/yolo11n.pt"), "config_sha256": sha(ROOT / "configs/performance.yaml"),
            "service_sha256": sha(ROOT / "src/detection_eval/service.py"), "inference_sha256": sha(ROOT / "src/detection_eval/inference.py"),
            "jmx_sha256": sha(LAB / "detection_load.jmx"), "jmeter": "5.6.3", "java": str(JAVA),
            "runner_sha256": sha(Path(__file__)), "resource_process_scope": "owned service/client process trees; CPU summed, RSS summed (shared pages may be counted twice)",
            "levels": args.levels, "duration_s": args.duration, "ramp_s": 5, "discard_s": 10,
            "preset_slo": {"p95_ms_max": 500, "error_pct_less_than": 1},
            "workload": "50 fixed images, CSV shared across threads, closed loop, no think time, HTTP keep-alive, no retries, one raw JPEG per request",
            "scope": "localhost single-worker single-GPU serialized inference; client and server share hardware; not production capacity or endurance",
            "warmup_images": 50, "cpu_logical_cores": psutil.cpu_count()}
    meta["config_text"] = (ROOT / "configs/performance.yaml").read_text(encoding="utf-8")
    meta["java_version"] = subprocess.run([str(JAVA), "-version"], capture_output=True, text=True, creationflags=HIDDEN).stderr
    meta["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True, creationflags=HIDDEN).strip()
    dump(out / "metadata.json", meta)
    server_log = (out / "server.log").open("w", encoding="utf-8")
    server = subprocess.Popen([sys.executable, str(ROOT / "scripts/serve_model.py"), "--port", str(port), "--parent-pid", str(os.getpid())], cwd=ROOT, stdout=server_log, stderr=subprocess.STDOUT, creationflags=HIDDEN)
    dump(out / "processes.json", {"server_pid": server.pid, "runner_pid": os.getpid()})
    summaries = []
    client = None
    try:
        with httpx.Client(timeout=30, trust_env=False) as http:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Service exited; inspect server.log")
                try:
                    if http.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Service startup timed out")
            dump(out / "processes.json", {"server_launcher_pid": server.pid, "runner_pid": os.getpid(),
                "server_processes": [{"pid": p.pid, "name": p.name()} for p in [psutil.Process(server.pid)] + psutil.Process(server.pid).children(recursive=True)]})
            warmup = []
            for row in corpus:
                response = http.post(f"http://127.0.0.1:{port}/predict", content=Path(row["image_path"]).read_bytes(), headers={"Content-Type": "image/jpeg"})
                response.raise_for_status()
                body = response.json()
                assert body["image"] == {"width": row["width"], "height": row["height"]}
                warmup.append({"image_id": row["image_id"], "timing_ms": body["timing_ms"]})
            dump(out / "warmup_excluded.json", warmup)
        print("50-image service warmup passed (excluded)", flush=True)
        if args.mode == "gui":
            print("GUI: enable View Results Tree, then Start for ONE request. Close JMeter to stop this owned service.", flush=True)
            client = subprocess.Popen(jmeter_command() + ["-t", str(LAB / "detection_load.jmx"), f"-Jport={port}", "-j", str(out / "gui.log")], cwd=ROOT)
            if client.wait() != 0:
                raise RuntimeError("JMeter GUI exited abnormally; inspect gui.log")
            return
        phases = [("smoke", 1)] if args.mode == "smoke" else [(f"load_c{n}", n) for n in args.levels] + [("recovery_c1", 1)]
        for phase, users in phases:
            folder = out / phase
            folder.mkdir()
            command = jmeter_command() + ["-n", "-t", str(LAB / "detection_load.jmx"), "-l", str(folder / "samples.jtl"), "-j", str(folder / "jmeter.log"), f"-Jport={port}", f"-Jusers={users}", f"-Jphase={phase}"]
            if args.mode != "smoke":
                command += ["-Jloops=-1", "-Jscheduled=true", "-Jramp=5", f"-Jduration={args.duration}"]
            (folder / "command.json").write_text(json.dumps(command, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"START {phase}: users={users}", flush=True)
            with (folder / "console.log").open("w", encoding="utf-8") as console:
                client = subprocess.Popen(command, cwd=ROOT, stdout=console, stderr=subprocess.STDOUT, creationflags=HIDDEN)
                stop = threading.Event()
                watcher = threading.Thread(target=monitor, args=(stop, folder / "resources.csv", phase, server, client), daemon=True)
                watcher.start()
                try:
                    code = client.wait(timeout=args.duration + 90)
                finally:
                    stop.set()
                    watcher.join(timeout=10)
                if code != 0 or (folder / "RESOURCE_STOP.txt").exists():
                    raise RuntimeError(f"JMeter abnormal exit in {phase}; see logs")
            if args.mode == "smoke":
                with (folder / "samples.jtl").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                assert len(rows) == 1 and rows[0]["success"] == "true", rows
                print("SMOKE PASS: one HTTP 200 + JSON contract assertion", flush=True)
            else:
                summary = summarize(folder / "samples.jtl", phase, users, args.duration, 10)
                summaries.append(summary)
                dump(out / "summary.json", summaries)
                print(json.dumps(summary, ensure_ascii=False), flush=True)
                if summary["error_pct"] >= 5:
                    print("Stopping escalation: error rate >=5%; remaining high-load stages skipped", flush=True)
                    if phase != "recovery_c1":
                        phases[:] = phases[:phases.index((phase, users))+1] + [("recovery_c1", 1)]
            client = None
        # JMeter dashboard intentionally includes ramp/drain. Steady window is in summary.json.
        jtls = [out / p / "samples.jtl" for p, _ in phases if (out / p / "samples.jtl").exists()]
        with (out / "all_samples.jtl").open("w", encoding="utf-8", newline="") as target:
            writer = None
            for path in jtls:
                with path.open(encoding="utf-8-sig", newline="") as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
        with (out / "dashboard.log").open("w", encoding="utf-8") as log:
            subprocess.run(jmeter_command() + ["-g", str(out / "all_samples.jtl"), "-o", str(out / "dashboard"), "-j", str(out / "dashboard_jmeter.log")], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=HIDDEN, timeout=120, check=True)
        print("COMPLETE: " + str(out), flush=True)
    finally:
        if client is not None:
            stop_owned(client)
        stop_owned(server)
        server_log.close()
        meta["finished"] = datetime.now().isoformat()
        meta["owned_service_stopped"] = server.poll() is not None
        dump(out / "metadata.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "smoke", "run", "gui"], default="smoke")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--duration", type=int, default=40)
    options = parser.parse_args()
    if options.duration < 20 or any(n < 1 or n > 128 for n in options.levels):
        parser.error("duration must be >=20s; supported concurrency range is 1..128")
    if options.mode == "prepare":
        prepare()
        print(LAB / "detection_load.jmx")
    else:
        run(options)
