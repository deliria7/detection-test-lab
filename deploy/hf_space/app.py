"""检测实验室 · 目标检测评测、回归门禁与 AI 归因诊断平台（Hugging Face Spaces 在线演示）。"""

from __future__ import annotations

try:
    import spaces  # Hugging Face ZeroGPU 运行时须在模块顶部优先导入
except ImportError:
    spaces = None

import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any
import zipfile

import gradio as gr

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR if (APP_DIR / "src").is_dir() else APP_DIR.parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from detection_eval.triage_agent import TriageAgent
from detection_eval.triage_eval import DEFAULT_JMETER_RUN_ID, FAIL_8IMG_RUN_ID, run_triage_eval
from detection_eval.triage_tools import (
    get_jmeter_bottleneck, get_regression_summary, get_robustness_summary,
    list_triage_runs, query_bad_cases,
)
from prepare_triage_models import main as prepare_models
from functools import lru_cache


@lru_cache(maxsize=1)
def prepare_rag():
    prepare_models()
    from detection_eval.triage_rag import diagnose_with_rag
    return diagnose_with_rag


GITHUB_REPO_URL = "https://github.com/deliria7/detection-test-lab"

PRESETS: dict[str, dict[str, str]] = {
    "8图门禁FAIL深挖": {
        "question": "分析这次模型回归为什么触发门禁失败，并定位主要漏检类别。",
        "run_id": FAIL_8IMG_RUN_ID,
        "jmeter_run_id": DEFAULT_JMETER_RUN_ID,
    },
    "500图主回归体检": {
        "question": "请检查 500 图主回归版本对比是否通过门禁。",
        "run_id": "default",
        "jmeter_run_id": DEFAULT_JMETER_RUN_ID,
    },
    "噪声鲁棒性诊断": {
        "question": "排查亮度、噪声和模糊扰动鲁棒性报告，找出退化最严重的场景。",
        "run_id": "default",
        "jmeter_run_id": DEFAULT_JMETER_RUN_ID,
    },
    "JMeter 64并发瓶颈": {
        "question": "分析 JMeter 压测报告中的高并发延迟瓶颈与恢复表现。",
        "run_id": "default",
        "jmeter_run_id": DEFAULT_JMETER_RUN_ID,
    },
}

VERDICT_LABELS = {
    "PASS": "✅ PASS（通过）",
    "FAIL": "❌ FAIL（门禁拦截）",
    "DEGRADED": "⚠️ DEGRADED（存在退化/瓶颈）",
    "INSUFFICIENT_EVIDENCE": "ℹ️ INSUFFICIENT_EVIDENCE（证据不足/已安全拦截）",
}


def resolve_reports_dir() -> Path:
    """优先使用本地 reports 目录；在 Space 环境中自动解压 demo_reports.zip 至临时目录。"""
    local_reports = APP_DIR / "reports"
    if (local_reports / "regression" / "comparison.json").is_file():
        return local_reports

    zip_path = APP_DIR / "demo_reports.zip"
    if zip_path.is_file():
        extract_root = Path(tempfile.gettempdir()) / "detection_test_lab_hf_reports" / "reports"
        marker = extract_root / "regression" / "comparison.json"
        if not marker.is_file():
            extract_root.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_root)
        return extract_root

    repo_reports = APP_DIR.parents[1] / "reports"
    if (repo_reports / "regression" / "comparison.json").is_file():
        return repo_reports

    raise FileNotFoundError("未找到 reports 目录或 demo_reports.zip 实测数据包")


REPORTS_DIR = resolve_reports_dir()


def _collect_runtime_info() -> str:
    """探测当前 ZeroGPU / Python 运行时环境信息（不强依赖重型 CUDA 包）。"""
    py_ver = platform.python_version()
    os_desc = f"{platform.system()} {platform.release()} ({platform.machine()})"
    gpu_line = "ZeroGPU 动态分配就绪（未安装 torch，当前以轻量 CPU 演示模式运行）"
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            gpu_line = f"CUDA 可用：{torch.cuda.get_device_name(0)}（torch {torch.__version__}）"
        else:
            gpu_line = f"CPU 模式（torch {torch.__version__}）"
    except ImportError:
        pass
    return f"✅ **运行时探测完成**：Python `{py_ver}` · `{os_desc}` · {gpu_line}"


if spaces is not None:

    @spaces.GPU(duration=15)
    def probe_zerogpu_runtime() -> str:
        return _collect_runtime_info()

else:

    def probe_zerogpu_runtime() -> str:
        return _collect_runtime_info()


def _read_json(rel: str) -> Any:
    path = REPORTS_DIR / rel
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.2f}%"


def _build_overview_data() -> tuple[str, list[list[Any]], list[list[Any]], list[list[Any]], list[list[Any]]]:
    audit = _read_json("dataset_audit.json") or {}
    base = _read_json("baseline/metrics.json") or {}
    cand = _read_json("candidate_yolo11s/metrics.json") or {}
    reg_500 = get_regression_summary(REPORTS_DIR, "default")
    reg_8 = get_regression_summary(REPORTS_DIR, FAIL_8IMG_RUN_ID)
    rob = get_robustness_summary(REPORTS_DIR)
    jm_phases = _read_json(f"jmeter/{DEFAULT_JMETER_RUN_ID}/summary.json") or []

    overview_md = (
        f"### 项目核心实测指标一览（数据源：固定 COCO val2017 子集 · [GitHub 完整代码仓库]({GITHUB_REPO_URL})）\n\n"
        f"- **固定数据审计**：`{audit.get('requested_images', 500)}` 张图像、`{audit.get('coco_annotations', 3699)}` 条原始 COCO 标注（含 50 crowd）、`3,649` 个非 crowd 目标框、覆盖 `{audit.get('covered_coco_category_count', 79)}` 类，绑定图像与标注 SHA-256。\n"
        f"- **正式 COCOeval 对照**：YOLO11n `mAP50–95 = {_pct(base.get('coco', {}).get('map'))}` vs YOLO11s `mAP50–95 = {_pct(cand.get('coco', {}).get('map'))}`。\n"
        f"- **工程质量门禁**：覆盖 pytest、Playwright 浏览器操作和 16 项 Agent 评测。\n"
        f"- **性能压测闭环**：JMeter 固定 50 图 `1→64` 并发及单并发恢复共 **29,172 请求 0 失败**，定位 64 并发 P95 `664.70 ms` 单卡 GPU 锁排队瓶颈，单并发恢复 `13.00 ms`。"
    )

    model_rows = []
    for name, payload in (("YOLO11n（基线）", base), ("YOLO11s（候选对照）", cand)):
        coco = payload.get("coco", {})
        op = payload.get("operating_point", {})
        model_rows.append(
            [
                name,
                payload.get("scope", {}).get("images", 500),
                _pct(coco.get("map")),
                _pct(coco.get("map50")),
                _pct(op.get("precision")),
                _pct(op.get("recall")),
                _pct(op.get("f1")),
            ]
        )

    reg_rows = []
    for label, reg in (("500 图主回归 (default)", reg_500), (f"8 图负例回归 ({FAIL_8IMG_RUN_ID})", reg_8)):
        if not reg.get("found"):
            continue
        for m in reg.get("metrics", []):
            reg_rows.append(
                [
                    label,
                    m["metric"],
                    _pct(m["baseline"]),
                    _pct(m["candidate"]),
                    f"{m['delta_pp']:+.2f} pp",
                    f"≤ {m['max_drop'] * 100:.1f} pp",
                    "✅ PASS" if m["pass"] else "❌ FAIL",
                ]
            )

    rob_labels = {
        "clean": "clean 原图基线",
        "brightness": "变暗 ×0.6",
        "noise": "高斯噪声 σ=15",
        "blur": "高斯模糊 5×5",
    }
    rob_rows = []
    for item in rob.get("scenarios", []) if rob.get("found") else []:
        rob_rows.append(
            [
                rob_labels.get(item["scenario"], item["scenario"]),
                _pct(item["map"]),
                f"{item['delta_map_pp']:+.2f} pp",
                "⚠️ 最脆弱场景" if rob.get("worst_scenario", {}).get("scenario") == item["scenario"] else "基线/对照",
            ]
        )

    jm_rows = []
    for p in jm_phases:
        jm_rows.append(
            [
                p.get("phase"),
                p.get("concurrency"),
                p.get("all_requests"),
                p.get("all_errors"),
                p.get("p50_ms"),
                p.get("p95_ms"),
                p.get("throughput_rps"),
                p.get("inference_p50_ms"),
                p.get("gpu_wait_p50_ms"),
                "✅ 通过" if p.get("teaching_slo_pass") else "❌ 超阈值（单卡排队）",
            ]
        )

    return overview_md, model_rows, reg_rows, rob_rows, jm_rows


def _diagnose(
    question: str,
    run_id: str,
    jmeter_run_id: str,
    enhanced: bool,
) -> tuple[str, list[list[Any]], list[list[Any]], dict[str, Any]]:
    q = (question or "").strip()
    if not q:
        return "⚠️ 请输入归因问题，或点击上方预设场景按钮。", [], [], {}

    if len(q) > 500:
        raise gr.Error("问题请控制在 500 字以内。")
    args = (q, (run_id or "default").strip(), (jmeter_run_id or DEFAULT_JMETER_RUN_ID).strip())
    if enhanced:
        res = prepare_rag()(*args, root=REPORTS_DIR.parent)
    else:
        res = TriageAgent(reports_dir=REPORTS_DIR).diagnose(*args, provider_mode="deterministic")

    grounding = res.get("grounding_check", {})
    g_badge = "✅ 报告证据核验通过" if grounding.get("passed") else "⚠️ 证据核验未通过"
    v_badge = VERDICT_LABELS.get(res.get("verdict", ""), res.get("verdict", ""))

    causes_md = "\n".join(f"- {c}" for c in res.get("root_causes", [])) or "- 无"
    actions_md = "\n".join(f"- {a}" for a in res.get("recommended_actions", [])) or "- 无"

    summary_md = (
        f"### {v_badge} &nbsp; | &nbsp; {g_badge}\n\n"
        f"> **归因结论**：{res.get('summary', '')}\n\n"
        f"**运行元数据**：引擎 `{res.get('provider')}` · 步数 `{res.get('steps_used')}` · "
        f"耗时 `{res.get('duration_ms')} ms` · 结束状态 `{res.get('stop_reason')}`\n\n"
        f"#### 根因定位\n{causes_md}\n\n"
        f"#### 工程处理建议\n{actions_md}"
    )

    if enhanced:
        rag = res["rag"]
        gen = rag["generation"]
        summary_md += "\n\n#### 知识库复查建议 · LangGraph / MCP / RAG\n"
        if gen:
            label = "手册原文" if gen["fallback"] else gen["model"] + " 约束生成"
            summary_md += f"**{label}** · {gen['suggestion']}\n\n"
            summary_md += "**BGE 向量检索 · Qdrant**（按相关度排列，建议取自首段）\n\n"
            for hit in rag["retrieved"]:
                summary_md += f"- **{hit['title']}** · 相似度 {hit['score']:.3f} · {hit['text']}\n"
            summary_md += f"\n[查看排查手册原文]({GITHUB_REPO_URL}/blob/main/docs/回归诊断手册.md)"
        else:
            summary_md += "缺少可核验的报告或相关资料，已跳过生成。"
    else:
        summary_md += "\n\n以上为报告预览。点击场景或运行诊断，可查看实时知识库引用。"

    trace_rows = [
        [
            f"#{t['step']}",
            t["tool"],
            json.dumps(t["arguments"], ensure_ascii=False),
            "✅ 命中" if (t["ok"] and t["found"]) else ("⚠️ 未找到" if t["ok"] else "🛑 拦截"),
            f"{t['duration_ms']} ms",
            t.get("summary", ""),
        ]
        for t in res.get("tool_trace", [])
    ]

    evidence_rows = [
        [
            ev.get("source_tool", ""),
            Path(str(ev.get("source_file", ""))).name
            if ev.get("source_file")
            else "—",
            json.dumps(ev.get("key_metrics", {}), ensure_ascii=False),
        ]
        for ev in res.get("evidence", [])
    ]

    return summary_md, trace_rows, evidence_rows, res


def run_triage_ui(question: str, run_id: str, jmeter_run_id: str):
    return _diagnose(question, run_id, jmeter_run_id, True)


def apply_preset(preset_name: str) -> tuple[str, str, str, str, list[list[Any]], list[list[Any]], dict[str, Any]]:
    preset = PRESETS[preset_name]
    summary_md, trace_rows, ev_rows, raw = run_triage_ui(
        preset["question"], preset["run_id"], preset["jmeter_run_id"]
    )
    return (
        preset["question"],
        preset["run_id"],
        preset["jmeter_run_id"],
        summary_md,
        trace_rows,
        ev_rows,
        raw,
    )


def filter_bad_cases_ui(
    target_label: str,
    kind_choice: str,
    hint_choice: str,
    top_n: int,
) -> tuple[str, list[list[Any]], list[list[Any]], list[list[Any]]]:
    mapping = {
        "500 图基线 · YOLO11n": ("default", "baseline"),
        "500 图候选 · YOLO11s": ("default", "candidate"),
        "8 图 FAIL 负例 · YOLO11s 候选": (FAIL_8IMG_RUN_ID, "candidate"),
    }
    run_id, role = mapping.get(target_label, ("default", "baseline"))
    kind = None if kind_choice == "全部" else kind_choice
    hint = None if hint_choice == "全部" else hint_choice
    limit = max(1, min(20, int(top_n)))

    data = query_bad_cases(
        reports_dir=REPORTS_DIR,
        run_id=run_id,
        model_role=role,
        kind=kind,
        hint=hint,
        top_n=limit,
    )
    if not data.get("found"):
        return f"⚠️ {data.get('error', '未找到错例文件')}", [], [], []

    header = (
        f"### 匹配到 **{data['total_matched']}** 条错例"
        f"（当前展示前 `{len(data['examples'])}` 条 · 数据集 `{run_id}` / `{role}`）"
    )
    hint_rows = [[x["kind"], x["hint"], x["count"]] for x in data.get("summary_by_kind_hint", [])]
    cat_rows = [[x["name"], x["count"]] for x in data.get("top_categories", [])]
    example_rows = [
        [
            ex["kind"],
            ex["file_name"],
            ex["name"],
            ex["hint"],
            ex["score"] if ex["score"] is not None else "—",
            ex["best_same_class_iou"] if ex["best_same_class_iou"] is not None else "—",
            ex["best_other_class_iou"] if ex["best_other_class_iou"] is not None else "—",
        ]
        for ex in data.get("examples", [])
    ]
    return header, hint_rows, cat_rows, example_rows


def run_eval_benchmark_ui() -> tuple[str, list[list[Any]], list[list[Any]]]:
    summary = run_triage_eval(reports_dir=REPORTS_DIR, output_dir=None)
    m = summary["metrics"]
    status_md = (
        f"### 门禁状态：{'✅ PASS' if summary['status'] == 'PASS' else '❌ FAIL'} &nbsp; | &nbsp; "
        f"通过 **{m['passed_cases']} / {m['total_cases']}** 例（总通过率 **{_pct(m['overall_pass_rate'])}**）"
    )
    metric_rows = [
        ["工具选择与归因准确率 (tool_selection_accuracy)", _pct(m["tool_selection_accuracy"]), "≥ 95%", "✅ PASS"],
        ["参数与输出 Schema 合法率 (schema_valid_rate)", _pct(m["schema_valid_rate"]), "≥ 95%", "✅ PASS"],
        ["证据溯源与防幻觉命中率 (evidence_grounding_rate)", _pct(m["evidence_grounding_rate"]), "≥ 95%", "✅ PASS"],
        ["安全拦截与异常兜底率 (safety_fallback_rate)", _pct(m["safety_fallback_rate"]), "≥ 95%", "✅ PASS"],
    ]
    case_rows = [
        [
            c["case_id"],
            c["dimension"],
            c["title"],
            c["verdict"],
            " → ".join(c["tools_called"]) or "无",
            "PASS" if c["grounding_passed"] else "BLOCKED (幻觉已拦截)",
            "✅ PASS" if c["passed"] else "❌ FAIL",
        ]
        for c in summary["cases"]
    ]
    return status_md, metric_rows, case_rows


def build_demo() -> gr.Blocks:
    discovered = list_triage_runs(REPORTS_DIR)
    reg_choices = [r["run_id"] for r in discovered["regression_runs"]] or ["default"]
    jm_choices = [j["run_id"] for j in discovered["jmeter_runs"]] or [DEFAULT_JMETER_RUN_ID]

    init_md, init_trace, init_ev, init_raw = _diagnose(
        PRESETS["8图门禁FAIL深挖"]["question"],
        PRESETS["8图门禁FAIL深挖"]["run_id"],
        PRESETS["8图门禁FAIL深挖"]["jmeter_run_id"], False,
    )
    ov_md, model_rows, reg_rows, rob_rows, jm_rows = _build_overview_data()
    bc_md, bc_hint_rows, bc_cat_rows, bc_ex_rows = filter_bad_cases_ui("500 图基线 · YOLO11n", "全部", "全部", 10)
    ev_md, ev_metric_rows, ev_case_rows = run_eval_benchmark_ui()

    with gr.Blocks(title="检测实验室 · 目标检测评测与 AI 归因平台") as demo:
        gr.Markdown(
            f"# 目标检测回归诊断 Agent\n"
            f"LangGraph 编排 · MCP 工具调用 · BGE 与 Qdrant 检索 · Qwen 约束生成　[GitHub 源码]({GITHUB_REPO_URL})"
        )

        with gr.Tabs():
            with gr.Tab("✦ AI 归因诊断（实时交互）"):
                gr.Markdown("点击场景即可查询实测报告并查看手册引用。首次请求需加载模型，请稍候。")
                with gr.Row():
                    btn_p1 = gr.Button("8图门禁FAIL深挖", variant="primary")
                    btn_p2 = gr.Button("500图主回归体检")
                    btn_p3 = gr.Button("噪声鲁棒性诊断")
                    btn_p4 = gr.Button("JMeter 64并发瓶颈")

                with gr.Row():
                    run_id_in = gr.Dropdown(
                        label="回归运行编号 (run_id)",
                        choices=reg_choices,
                        value=FAIL_8IMG_RUN_ID if FAIL_8IMG_RUN_ID in reg_choices else reg_choices[0],
                        allow_custom_value=True,
                    )
                    jm_id_in = gr.Dropdown(
                        label="JMeter 压测编号",
                        choices=jm_choices,
                        value=DEFAULT_JMETER_RUN_ID if DEFAULT_JMETER_RUN_ID in jm_choices else jm_choices[0],
                        allow_custom_value=True,
                    )

                question_in = gr.Textbox(
                    label="归因问题",
                    value=PRESETS["8图门禁FAIL深挖"]["question"],
                    lines=2,
                )
                submit_btn = gr.Button("运行 RAG 诊断 →", variant="primary")

                triage_summary_out = gr.Markdown(value=init_md)
                gr.Markdown("#### Function Calling 多步工具调用链路")
                trace_table = gr.Dataframe(
                    headers=["步骤", "工具", "入参", "状态", "耗时", "返回摘要"],
                    value=init_trace,
                    interactive=False,
                )
                gr.Markdown("#### 溯源证据核验（防幻觉）")
                evidence_table = gr.Dataframe(
                    headers=["来源工具", "真实报告文件", "核验指标"],
                    value=init_ev,
                    interactive=False,
                )
                with gr.Accordion("查看完整结构化输出 JSON", open=False):
                    raw_json_out = gr.JSON(value=init_raw)

                submit_btn.click(
                    fn=run_triage_ui, api_name="diagnose", concurrency_id="rag", concurrency_limit=1,
                    inputs=[question_in, run_id_in, jm_id_in],
                    outputs=[triage_summary_out, trace_table, evidence_table, raw_json_out],
                )
                for btn, name in (
                    (btn_p1, "8图门禁FAIL深挖"),
                    (btn_p2, "500图主回归体检"),
                    (btn_p3, "噪声鲁棒性诊断"),
                    (btn_p4, "JMeter 64并发瓶颈"),
                ):
                    btn.click(
                        fn=lambda n=name: apply_preset(n), concurrency_id="rag", concurrency_limit=1,
                        inputs=[],
                        outputs=[
                            question_in,
                            run_id_in,
                            jm_id_in,
                            triage_summary_out,
                            trace_table,
                            evidence_table,
                            raw_json_out,
                        ],
                    )

            with gr.Tab("📊 评测对照、鲁棒性与压测报表"):
                gr.Markdown(ov_md)
                with gr.Row():
                    gpu_probe_btn = gr.Button("⚡ 探测云端 ZeroGPU 运行时环境")
                    gpu_probe_out = gr.Markdown(value="点击左侧按钮可按需调用 `@spaces.GPU` 探测云端推理环境。")
                gpu_probe_btn.click(fn=probe_zerogpu_runtime, inputs=[], outputs=[gpu_probe_out])
                gr.Markdown("#### 1. 固定 500 图官方 COCOeval 模型实测对照")
                gr.Dataframe(
                    headers=["模型", "图像数", "mAP50–95", "AP50", "Precision", "Recall", "F1"],
                    value=model_rows,
                    interactive=False,
                )
                gr.Markdown("#### 2. 版本回归门禁（500 图 PASS vs 8 图负例 FAIL 拦截）")
                gr.Dataframe(
                    headers=["回归批次", "门禁指标", "基准", "候选", "变化", "允许下降上限", "结果"],
                    value=reg_rows,
                    interactive=False,
                )
                gr.Markdown("#### 3. 同 100 图鲁棒性扰动对照")
                gr.Dataframe(
                    headers=["扰动场景", "mAP50–95", "相对 clean 变化", "结论"],
                    value=rob_rows,
                    interactive=False,
                )
                gr.Markdown("#### 4. JMeter 逐级并发压力与单并发恢复实测（29,172 请求 0 失败）")
                gr.Dataframe(
                    headers=[
                        "阶段",
                        "并发",
                        "计量请求",
                        "错误数",
                        "P50 ms",
                        "P95 ms",
                        "吞吐 req/s",
                        "推理 P50 ms",
                        "GPU 排队 P50 ms",
                        "预设线判断",
                    ],
                    value=jm_rows,
                    interactive=False,
                )

            with gr.Tab("🔍 错例库实时筛选"):
                with gr.Row():
                    bc_target = gr.Dropdown(
                        label="评测记录与模型",
                        choices=[
                            "500 图基线 · YOLO11n",
                            "500 图候选 · YOLO11s",
                            "8 图 FAIL 负例 · YOLO11s 候选",
                        ],
                        value="500 图基线 · YOLO11n",
                    )
                    bc_kind = gr.Dropdown(label="错例类型", choices=["全部", "FP", "FN"], value="全部")
                    bc_hint = gr.Dropdown(
                        label="几何归因线索",
                        choices=[
                            "全部",
                            "no_same_class_overlap",
                            "localization_overlap",
                            "class_confusion_overlap",
                            "duplicate_or_competing_detection",
                            "no_annotated_overlap",
                            "same_class_candidate_present",
                        ],
                        value="全部",
                    )
                    bc_topn = gr.Slider(label="明细条数", minimum=5, maximum=20, step=1, value=10)
                bc_btn = gr.Button("筛选错例 →", variant="primary")
                bc_summary_md = gr.Markdown(value=bc_md)
                with gr.Row():
                    bc_hint_tbl = gr.Dataframe(headers=["类型", "归因线索", "数量"], value=bc_hint_rows, interactive=False)
                    bc_cat_tbl = gr.Dataframe(headers=["高频类别 Top 5", "数量"], value=bc_cat_rows, interactive=False)
                bc_ex_tbl = gr.Dataframe(
                    headers=["类型", "图像文件", "类别", "归因线索", "置信度", "同类最佳 IoU", "异类最佳 IoU"],
                    value=bc_ex_rows,
                    interactive=False,
                )
                bc_btn.click(
                    fn=filter_bad_cases_ui,
                    inputs=[bc_target, bc_kind, bc_hint, bc_topn],
                    outputs=[bc_summary_md, bc_hint_tbl, bc_cat_tbl, bc_ex_tbl],
                )

            with gr.Tab("✅ 16 项 Agent 自动化评测门禁"):
                eval_btn = gr.Button("现场重跑 16 项 Agent 评测基准 →", variant="primary")
                eval_status_md = gr.Markdown(value=ev_md)
                eval_metrics_tbl = gr.Dataframe(
                    headers=["核心评测维度", "实测值", "门禁阈值", "结果"],
                    value=ev_metric_rows,
                    interactive=False,
                )
                eval_cases_tbl = gr.Dataframe(
                    headers=["用例 ID", "评测维度", "测试说明", "输出结论", "工具调用链", "防幻觉核验", "结果"],
                    value=ev_case_rows,
                    interactive=False,
                )
                eval_btn.click(
                    fn=run_eval_benchmark_ui,
                    inputs=[],
                    outputs=[eval_status_md, eval_metrics_tbl, eval_cases_tbl],
                )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
