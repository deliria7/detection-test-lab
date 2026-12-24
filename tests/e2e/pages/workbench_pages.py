"""核心平台业务页面的 POM 封装：工作台、任务中心、评测对照、错例库与 AI 归因诊断。"""

from __future__ import annotations

from playwright.sync_api import Locator, expect

from .base_page import BaseWorkbenchPage


class OverviewPage(BaseWorkbenchPage):
    def stat_cards(self) -> Locator:
        return self.page.locator("#overview-stats .stat")

    def model_rows(self) -> Locator:
        return self.page.locator("#overview-models tbody tr")

    def quality_rows(self) -> Locator:
        return self.page.locator("#quality-list .quality-row")


class ResultsPage(BaseWorkbenchPage):
    def open_results(self) -> None:
        self.goto_view("results", "评测与模型对照")

    def search_runs(self, query: str) -> None:
        self.page.locator("#run-search").fill(query)

    def visible_run_rows(self) -> Locator:
        return self.page.locator("#runs-table tbody tr")

    def open_run_detail(self, run_id: str) -> None:
        btn = self.page.locator(f'button[data-run-id="{run_id}"]')
        expect(btn).to_be_visible()
        btn.click()
        expect(self.page.locator("#run-detail")).to_be_visible()


class BadCasesPage(BaseWorkbenchPage):
    def open_badcases(self) -> None:
        self.goto_view("badcases", "错例库")
        expect(self.page.locator("#bad-total")).to_contain_text("条错例")

    def filter_by_kind(self, kind: str) -> None:
        self.page.locator("#bad-kind").select_option(kind)
        self.page.locator('#bad-filter button[type="submit"]').click()
        expect(self.page.locator("#bad-list .loading")).to_have_count(0)

    def preview_first_case(self) -> None:
        btn = self.page.locator('button[data-case-index="0"]')
        expect(btn).to_be_visible()
        btn.click()
        expect(self.page.locator("#bad-preview")).to_be_visible()
        img = self.page.locator("#preview-image img")
        expect(img).to_be_visible()
        self.page.wait_for_function(
            "() => { const img = document.querySelector('#preview-image img'); return img && img.complete && img.naturalWidth > 0; }",
            timeout=10000,
        )
        expect(self.page.locator("#preview-image svg rect")).to_have_count(1)


class JobsPage(BaseWorkbenchPage):
    def open_jobs(self) -> None:
        self.goto_view("jobs", "任务中心")

    def select_kind(self, kind: str) -> None:
        self.page.locator("#job-kind").select_option(kind)

    def submit_evaluation_job(self, model: str = "n", sample_size: str = "8") -> None:
        self.select_kind("evaluation")
        self.page.locator("#job-model").select_option(model)
        self.page.locator("#job-size").select_option(sample_size)
        self.page.locator("#submit-job").click()
        expect(self.page.locator("#job-detail")).to_be_visible()
        expect(self.page.locator("#detail-status")).to_contain_text("排队中")

    def cancel_selected_job(self) -> None:
        btn = self.page.locator("#cancel-job")
        expect(btn).to_be_visible()
        btn.click()
        expect(self.page.locator("#detail-status")).to_contain_text("已取消")


class TriagePage(BaseWorkbenchPage):
    def open_triage(self) -> None:
        self.goto_view("triage", "AI 归因诊断")
        expect(self.page.locator("#triage-presets .chip-button")).to_have_count(4)

    def run_preset(self, label: str) -> None:
        chip = self.page.locator("#triage-presets .chip-button", has_text=label)
        expect(chip).to_be_visible()
        chip.click()
        expect(self.page.locator("#triage-summary-text")).to_be_visible(timeout=10000)

    def submit_custom_question(self, question: str) -> None:
        self.page.locator("#triage-question").fill(question)
        self.page.locator("#triage-submit").click()

    def trigger_eval_benchmark(self) -> None:
        self.page.locator("#run-triage-eval").click()
        expect(self.page.locator("#triage-eval-stats .stat")).to_have_count(4, timeout=15000)
        expect(self.page.locator("#triage-eval-table tbody tr")).to_have_count(16, timeout=15000)
