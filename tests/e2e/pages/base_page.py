"""所有平台视图共享的 POM 基类：统一自动等待、导航切换与布局溢出检测。"""

from __future__ import annotations

from playwright.sync_api import Page, expect


class BaseWorkbenchPage:
    def __init__(self, page: Page, base_url: str) -> None:
        self.page = page
        self.base_url = base_url.rstrip("/")

    def open(self, view: str = "overview") -> None:
        target = f"{self.base_url}/#{view}" if view else self.base_url
        self.page.goto(target, wait_until="domcontentloaded")
        self.wait_until_online()
        expect(self.page.locator(f"#view-{view}")).to_be_visible()

    def wait_until_online(self) -> None:
        conn = self.page.locator("#connection")
        expect(conn).to_contain_text("平台已连接", timeout=10000)
        expect(conn).to_have_class(r"connection online")

    def goto_view(self, view_key: str, expected_title: str | None = None) -> None:
        nav_link = self.page.locator(f'nav a[data-view="{view_key}"]')
        expect(nav_link).to_be_visible()
        nav_link.click()
        expect(self.page.locator(f"#view-{view_key}")).to_be_visible()
        if expected_title:
            expect(self.page.locator("#page-title")).to_have_text(expected_title)
            expect(self.page.locator("#breadcrumb")).to_have_text(expected_title)

    def horizontal_overflow_px(self) -> int:
        return int(
            self.page.evaluate(
                "() => Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth)"
            )
        )
