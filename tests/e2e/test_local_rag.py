"""Optional end-to-end coverage with prepared local models."""
from pathlib import Path
import pytest
from playwright.sync_api import expect
from pages.workbench_pages import TriagePage

pytestmark = pytest.mark.e2e


@pytest.mark.skipif(not (Path(__file__).resolve().parents[2] / ".cache/triage/qwen/model.safetensors").is_file(),
                    reason="optional local RAG weights not installed")
def test_local_rag_citation(live_server_url, e2e_context):
    _, page, errors = e2e_context
    triage = TriagePage(page, live_server_url)
    triage.open("triage")
    page.locator("#triage-rag").check()
    page.locator("#triage-presets .chip-button", has_text="8图门禁FAIL深挖").click()
    output = page.locator("#triage-output")
    expect(output).to_contain_text("Recall 下降与漏检", timeout=120000)
    expect(output).to_contain_text("person")
    output.locator("summary").click()
    expect(output.locator("details li")).to_have_count(2)
    assert not errors
