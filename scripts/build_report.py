"""Build the project report from persisted real evaluation/benchmark artifacts."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def pct(value):
    return "N/A" if value is None else f"{value * 100:.2f}%"


def main():
    baseline = read("reports/baseline/metrics.json")
    candidate = read("reports/candidate_yolo11s/metrics.json")
    robustness = read("reports/robustness_yolo11n/summary.json")
    regression = read("reports/regression/comparison.json")
    performance = read("reports/performance/summary.json")
    environment = read("reports/environment.json")
    suites = list(ET.parse(ROOT / "reports/tests/junit.xml").getroot().iter("testsuite"))
    tests = {key: sum(int(s.attrib.get(key, 0)) for s in suites)
             for key in ("tests", "failures", "errors", "skipped")}
    if tests["failures"] or tests["errors"] or not performance["complete"]:
        raise RuntimeError("Project artifacts contain test failures or an incomplete benchmark")
    assert baseline["scope"]["images"] == candidate["scope"]["images"] == 500
    assert baseline["provenance"]["manifest_sha256"] == candidate["provenance"]["manifest_sha256"]
    assert regression["comparable"], regression["errors"]
    for run in (baseline, candidate):
        counts = Counter(row["kind"] for row in run["bad_cases"])
        assert counts["FP"] == run["operating_point"]["fp"]
        assert counts["FN"] == run["operating_point"]["fn"]

    errors = pd.DataFrame(baseline["bad_cases"])
    grouped = errors.groupby(["kind", "hint"], dropna=False).size().reset_index(name="count")
    grouped.to_csv(ROOT / "reports/bad_case_summary.csv", index=False, encoding="utf-8-sig")
    rows = []
    for label, run in (("YOLO11n", baseline), ("YOLO11s", candidate)):
        op = run["operating_point"]
        rows.append({"model": label, **run["coco"], **{k: op[k] for k in
                    ("tp", "fp", "fn", "ignored_predictions", "precision", "recall", "f1")}})
    pd.DataFrame(rows).to_csv(ROOT / "reports/model_comparison.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    x = np.arange(4)
    labels = ["mAP50-95", "AP50", "Recall", "F1"]
    for offset, name, run in ((-.18, "YOLO11n", baseline), (.18, "YOLO11s", candidate)):
        values = [run["coco"]["map"], run["coco"]["map50"],
                  run["operating_point"]["recall"], run["operating_point"]["f1"]]
        bars = axes[0, 0].bar(x + offset, np.array(values) * 100, width=.35, label=name)
        axes[0, 0].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[0, 0].set(xticks=x, xticklabels=labels, ylim=(0, 90), ylabel="Percent",
                   title="Frozen 500-image model comparison")
    axes[0, 0].legend()
    scenarios = robustness["scenarios"]
    names = list(scenarios)
    bars = axes[0, 1].bar(names, [scenarios[n]["coco"]["map"] * 100 for n in names], color="#4185a9")
    axes[0, 1].bar_label(bars, fmt="%.1f", fontsize=9)
    axes[0, 1].set(ylabel="mAP50-95 (%)", title="YOLO11n: same 100 images, fixed corruptions", ylim=(0, 60))
    phases = performance["phases"]
    levels = [str(p["concurrency"]) for p in phases]
    for name in ("p50", "p95", "p99"):
        axes[1, 0].plot(levels, [p["successful_http_latency_ms"][name] for p in phases], marker="o", label=name.upper())
    axes[1, 0].set(xlabel="HTTP concurrency", ylabel="Client latency (ms)", title="Localhost HTTP: 50 requests per level")
    axes[1, 0].legend()
    counts = [baseline["operating_point"][key] for key in ("tp", "fp", "fn", "ignored_predictions")]
    bars = axes[1, 1].bar(["TP", "FP", "FN", "Ignored"], counts, color=["#439b67", "#cb6262", "#d7a444", "#8b96a5"])
    axes[1, 1].bar_label(bars, fontsize=9)
    axes[1, 1].set(ylabel="Count", title="YOLO11n operating point: conf .25 / IoU .50", ylim=(0, max(counts) * 1.18))
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("CV algorithm testing lab | actual machine results", fontsize=15)
    fig.tight_layout()
    fig.savefig(ROOT / "reports/project_overview.png")
    plt.close(fig)

    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "Assistant-assisted implementation and machine execution; not evidence of independent user reproduction.",
               "models": rows, "regression_status": regression["status"], "tests": tests,
               "robustness": robustness, "performance": performance,
               "bad_case_summary": grouped.to_dict(orient="records")}
    (ROOT / "reports/project_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# 目标检测算法评测与自动化回归平台：实测报告", "",
             "本报告基于项目评测、回归与性能实测产物自动生成。", "",
             "![项目实测总览](project_overview.png)", "", "## 数据与协议", "",
             "固定 COCO val2017 子集500图，seed=20261023；3699条原始标注含50条crowd、3649个普通目标，实际覆盖79类。",
             "YOLO11n/s 均使用640输入、FP32、同一GPU、NMS IoU=.70、最多输出100个框。AP保留conf≥.001候选，采用官方COCOeval IoU=.50:.95及maxDets100；工作点conf≥.25、IoU=.50，同样遵循crowd/ignore规则。",
             f"设备：{environment['cuda']['name']}；Torch {environment['packages']['torch']['distribution_version']}，Ultralytics {environment['packages']['ultralytics']['distribution_version']}。", "",
             "## 500图模型对照", "", "| 模型 | mAP50–95 | AP50 | Precision | Recall | F1 | TP / FP / FN | 忽略预测 |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in rows:
        lines.append(f"| {row['model']} | {pct(row['map'])} | {pct(row['map50'])} | {pct(row['precision'])} | {pct(row['recall'])} | {pct(row['f1'])} | {row['tp']} / {row['fp']} / {row['fn']} | {row['ignored_predictions']} |")
    delta = (candidate["coco"]["map"] - baseline["coco"]["map"]) * 100
    lines += ["", f"候选s的mAP提高{delta:.2f}个百分点；这是上游两个预训练模型的对照，不是本项目训练带来的提升。",
              f"回归结果：**{regression['status']}**。仅允许weights变化，核对相同数据、原始权重SHA和指标协议；预先规定mAP最多下降0.01、Recall最多下降0.02。通过只说明效果门禁，候选s未单独做服务性能验证，不能据此直接决定部署。",
              "", "## 错例与归因线索", "", f"n基准共有{len(baseline['bad_cases'])}条FP/FN记录，12张错例预览。", "",
              "| 类型 | 几何线索 | 数量 |", "|---|---|---:|"]
    for row in grouped.to_dict(orient="records"):
        lines.append(f"| {row['kind']} | {row['hint']} | {row['count']} |")
    lines += ["", "这些是基于框位置、类别与IoU的自动线索，需要人工复查图像；没有标注重叠不等同于图中不存在该物体。", "",
              "## 同100图鲁棒性对照", "", "| 场景 | mAP50–95 | 相对clean变化（百分点） | Recall |",
              "|---|---:|---:|---:|"]
    for name, item in scenarios.items():
        lines.append(f"| {name} | {pct(item['coco']['map'])} | {item['delta_from_clean']['coco']['map'] * 100:+.2f} | {pct(item['operating_point']['recall'])} |")
    lines += ["", "同一组100图、同一模型与标签；亮度×0.6、噪声sigma15、5×5高斯模糊sigma1.5，噪声按seed和image ID确定。该结果不能直接与500图clean基准相减。", "",
              "## 本地HTTP性能", "", "5次预热剔除，并发1/4/8各50个计量请求；单worker、GPU模型调用加锁串行。成功吞吐用成功数除以整段实际时长。", "",
              "| 并发 | 成功 / 请求 | P50 ms | P95 ms | P99 ms | 成功吞吐 req/s | 模型前向P50 ms | GPU排队P50 ms |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in phases:
        latency, timing = p["successful_http_latency_ms"], p["server_timings_ms"]
        lines.append(f"| {p['concurrency']} | {p['successful']} / {p['requests']} | {latency['p50']:.2f} | {latency['p95']:.2f} | {latency['p99']:.2f} | {p['successful_rps']:.2f} | {timing['model_inference_ms']['p50']:.2f} | {timing['gpu_lock_wait_ms']['p50']:.2f} |")
    lines += ["", "HTTP端到端包含排队、序列化与本机网络；模型前向取Ultralytics的inference阶段，不包含解码、预处理、NMS和HTTP。并发增大时，GPU锁等待明显增加。每档50次的小样本P99和短测吞吐不代表线上容量或长期稳定性。CPU/RSS为采样值，显存为Torch allocator观测值。", "",
              "## 自动化与证据", "", f"JUnit记录{tests['tests']}个检查结果（包含子测试），失败{tests['failures']}、错误{tests['errors']}、跳过{tests['skipped']}。终端项目测试与子测试分别计数，勿将两种口径重复相加。", "",
              "覆盖数据映射、损坏图、类别/IoU/重复框、crowd/空预测/导出、扰动确定性、回归可比性和门禁、HTTP输入边界与GPU锁、百分位及成功吞吐统计。", "",
              "- [基准指标](baseline/metrics.json) / [候选指标](candidate_yolo11s/metrics.json) / [模型比较CSV](model_comparison.csv)",
              "- [错例CSV](baseline/bad_cases.csv) / [错例聚合](bad_case_summary.csv) / [逐类指标](baseline/per_class.csv)",
              "- [鲁棒性报告](robustness_yolo11n/summary.md) / [回归报告](regression/comparison.md)",
              "- [HTTP原始请求](performance/requests.csv) / [性能方法与环境](performance/metadata.json) / [JUnit](tests/junit.xml)",
              "- [工程难点与落地记录](../docs/工程难点与落地记录.md)", "",
              "本项目完成固定数据的评测与测试工程，没有训练检测器、验证跨业务域泛化、做ONNX/TensorRT部署或长期线上压测。", "",
              "## 官方依据", "",
              "- [COCOeval实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)",
              "- [Ultralytics预测参数](https://docs.ultralytics.com/modes/predict/)",
              "- [YOLO11模型](https://docs.ultralytics.com/models/yolo11/)"]
    destination = ROOT / "reports/project_summary.md"
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
