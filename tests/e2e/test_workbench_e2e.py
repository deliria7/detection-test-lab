"""检测实验室可视化平台 Playwright 端到端（E2E）自动化测试套件。

覆盖：
- 全部 7 个视图导航切换与零 Console / PageError 检查
- 工作台指标卡片、评测对照搜索、错例库筛选与 SVG 叠框渲染
- 任务中心表单动态联动、前端校验、真实任务提交（SQLite）与取消闭环
- 鲁棒性与性能报告图表渲染
- AI 归因诊断（8 图 FAIL 多步下钻、500 图 PASS、JMeter 64 并发瓶颈、16 项基准评测）
- 390×844 移动端窄屏全视图零横向溢出验收
- Playwright Trace 失败诊断包生成能力核验
"""

from __future__ import annotations

from pathlib import Path
import zipfile

from playwright.sync_api import expect
import pytest

from pages.base_page import BaseWorkbenchPage
from pages.workbench_pages import (
    BadCasesPage,
    JobsPage,
    OverviewPage,
    ResultsPage,
    TriagePage,
)

pytestmark = pytest.mark.e2e


def test_e2e_all_seven_views_navigate_without_errors(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    base = BaseWorkbenchPage(page, live_server_url)
    base.open("overview")

    view_titles = [
        ("overview", "工作台"),
        ("jobs", "任务中心"),
        ("results", "评测与模型对照"),
        ("badcases", "错例库"),
        ("robustness", "鲁棒性测试"),
        ("performance", "性能报告"),
        ("triage", "AI 归因诊断"),
    ]
    for view_key, title in view_titles:
        base.goto_view(view_key, title)

    assert errors == [], f"导航过程中捕获前端异常: {errors}"


def test_e2e_overview_displays_real_metrics_and_quality_gates(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    overview = OverviewPage(page, live_server_url)
    overview.open("overview")

    expect(overview.stat_cards()).to_have_count(4)
    expect(page.locator("#overview-stats")).to_contain_text("500")
    expect(overview.model_rows()).to_have_count(2)
    expect(page.locator("#overview-models")).to_contain_text("YOLO11n")
    expect(page.locator("#overview-models")).to_contain_text("YOLO11s")
    expect(overview.quality_rows()).to_have_count(3)
    assert errors == []


def test_e2e_results_search_detail_and_regression_gate(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    results = ResultsPage(page, live_server_url)
    results.open("overview")
    results.open_results()

    expect(results.visible_run_rows()).to_have_count(2)
    results.search_runs("YOLO11s")
    expect(results.visible_run_rows()).to_have_count(1)
    results.search_runs("")
    results.open_run_detail("baseline")
    expect(page.locator("#per-class-table tbody tr").first).to_be_visible()
    expect(page.locator("#regression-report")).to_contain_text("通过")
    assert errors == []


def test_e2e_badcases_filter_and_svg_bbox_overlay(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    badcases = BadCasesPage(page, live_server_url)
    badcases.open("overview")
    badcases.open_badcases()

    # 筛选 FP 误报并验证红框 (#ff4f6a) 叠绘在原图之上
    badcases.filter_by_kind("FP")
    expect(page.locator("#bad-total")).to_contain_text("1条错例")
    badcases.preview_first_case()
    expect(page.locator("#preview-image svg rect")).to_have_attribute("stroke", "#ff4f6a")

    # 切换筛选 FN 漏检并验证黄框 (#f6bb35) 叠绘
    badcases.filter_by_kind("FN")
    expect(page.locator("#bad-total")).to_contain_text("1条错例")
    badcases.preview_first_case()
    expect(page.locator("#preview-image svg rect")).to_have_attribute("stroke", "#f6bb35")
    assert errors == []


def test_e2e_jobs_form_validation_submit_and_cancel_lifecycle(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    jobs = JobsPage(page, live_server_url)
    jobs.open("overview")
    jobs.open_jobs()

    # 验证任务类型切换后的表单动态联动与并发挡位客户端校验
    jobs.select_kind("performance")
    expect(page.locator('[data-job-field="performance"]')).to_be_visible()
    for checkbox in page.locator('input[name="concurrency"]').all():
        checkbox.uncheck()
    page.locator("#submit-job").click()
    expect(page.locator("#form-error")).to_contain_text("请至少选择一个并发档位")

    # 提交真实 evaluation 任务（落盘 SQLite）并在任务详情页执行取消闭环
    jobs.submit_evaluation_job(model="n", sample_size="8")
    expect(page.locator("#job-list tbody tr")).to_have_count(1)
    jobs.cancel_selected_job()
    assert errors == []


def test_e2e_robustness_and_performance_charts(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    base = BaseWorkbenchPage(page, live_server_url)
    base.open("overview")

    base.goto_view("robustness", "鲁棒性测试")
    expect(page.locator("#robustness-chart .bar-row")).to_have_count(4)
    expect(page.locator("#robustness-report")).to_contain_text("噪声 σ15")

    base.goto_view("performance", "性能报告")
    expect(page.locator("#performance-stats .stat")).to_have_count(4)
    expect(page.locator("#performance-chart .bar-row").first).to_be_visible()
    assert errors == []


def test_e2e_triage_8img_fail_preset_multistep_attribution(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    triage = TriagePage(page, live_server_url)
    triage.open("overview")
    triage.open_triage()

    triage.run_preset("8图门禁FAIL深挖")
    expect(page.locator("#triage-badges")).to_contain_text("未通过")
    expect(page.locator("#triage-badges")).to_contain_text("证据溯源核验通过")
    expect(page.locator("#triage-output")).to_contain_text("person")
    expect(page.locator("#triage-output")).to_contain_text("-7.32")
    # 确认多步 Function Calling 链路依次调用了 get_regression_summary 与 query_bad_cases
    trace_rows = page.locator("#triage-output table").first.locator("tbody tr")
    expect(trace_rows).to_have_count(2)
    expect(page.locator("#triage-output")).to_contain_text("get_regression_summary")
    expect(page.locator("#triage-output")).to_contain_text("query_bad_cases")
    assert errors == []


def test_e2e_triage_pass_and_jmeter_bottleneck_presets(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    triage = TriagePage(page, live_server_url)
    triage.open("triage")

    triage.run_preset("500图主回归体检")
    expect(page.locator("#triage-badges")).to_contain_text("通过")
    expect(page.locator("#triage-badges")).to_contain_text("证据溯源核验通过")

    triage.run_preset("JMeter 64并发瓶颈")
    expect(page.locator("#triage-badges")).to_contain_text("存在退化")
    expect(page.locator("#triage-output")).to_contain_text("load_c64")
    expect(page.locator("#triage-output")).to_contain_text("GPU")
    assert errors == []


def test_e2e_triage_empty_question_client_validation(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    triage = TriagePage(page, live_server_url)
    triage.open("triage")
    triage.submit_custom_question("   ")
    expect(page.locator("#triage-error")).to_be_visible()
    expect(page.locator("#triage-error")).to_contain_text("请输入归因问题")
    assert errors == []


def test_e2e_triage_eval_benchmark_16_cases_via_ui(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    triage = TriagePage(page, live_server_url)
    triage.open("triage")
    triage.trigger_eval_benchmark()

    expect(page.locator("#triage-eval-stats")).to_contain_text("100.00%")
    expect(page.locator("#triage-eval-stats")).to_contain_text("16 / 16")
    assert errors == []


def test_e2e_mobile_390px_zero_horizontal_overflow_across_all_views(live_server_url: str, e2e_context) -> None:
    _, page, errors = e2e_context
    page.set_viewport_size({"width": 390, "height": 844})
    base = BaseWorkbenchPage(page, live_server_url)
    base.open("overview")

    for view_key in ("overview", "jobs", "results", "badcases", "robustness", "performance", "triage"):
        base.goto_view(view_key)
        if view_key == "triage":
            triage = TriagePage(page, live_server_url)
            triage.run_preset("8图门禁FAIL深挖")
        overflow = base.horizontal_overflow_px()
        assert overflow == 0, f"移动端 390px 视图 #{view_key} 出现 {overflow}px 横向溢出"
    assert errors == []


def test_e2e_trace_artifact_export_is_valid_zip(live_server_url: str, browser, tmp_path: Path) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    context.tracing.start(screenshots=True, snapshots=True, sources=True)
    page = context.new_page()
    triage = TriagePage(page, live_server_url)
    triage.open("triage")
    triage.run_preset("8图门禁FAIL深挖")

    trace_zip = tmp_path / "triage_trace.zip"
    screenshot_png = tmp_path / "triage_page.png"
    page.screenshot(path=str(screenshot_png), full_page=True)
    context.tracing.stop(path=str(trace_zip))
    context.close()

    assert screenshot_png.is_file() and screenshot_png.stat().st_size > 1024
    assert trace_zip.is_file() and zipfile.is_zipfile(trace_zip)
