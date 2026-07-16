import os
from pathlib import Path

from playwright.sync_api import Page, sync_playwright


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "docs" / "assets"
CHROME_PATH = Path(
    os.getenv(
        "AI5G_CHROME_PATH",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    )
)


def select_tab(page: Page, label: str, anchor: str) -> None:
    tab = page.get_by_role("tab", name=label, exact=True)
    tab.scroll_into_view_if_needed()
    tab.click()
    page.get_by_text(anchor, exact=True).first.wait_for(timeout=60000)
    page.get_by_text("AI_5G 智能运维控制台", exact=True).wait_for(timeout=60000)
    page.get_by_text("运行状态", exact=True).wait_for(timeout=60000)
    page.wait_for_timeout(8000)


def capture(page: Page, name: str) -> None:
    page.screenshot(path=str(OUTPUT_DIR / name), full_page=False)


def main() -> None:
    if not CHROME_PATH.exists():
        raise FileNotFoundError(f"Chrome not found: {CHROME_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(CHROME_PATH),
            headless=True,
            args=["--hide-scrollbars"],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
        page.get_by_text("AI_5G 智能运维控制台", exact=True).wait_for(timeout=30000)
        page.add_style_tag(
            content=(
                "header[data-testid='stHeader'], #MainMenu, footer {display:none !important;}"
            )
        )
        page.wait_for_timeout(1500)
        capture(page, "dashboard_overview.png")

        select_tab(page, "模型 B1 评估", "ROC-AUC")
        capture(page, "model_b1_evaluation.png")

        select_tab(page, "设备接入", "KPI 接入")
        capture(page, "device_integration.png")

        select_tab(page, "视觉巡检", "启用 YOLO 目标检测")
        run_button = page.get_by_role("button", name="运行 OpenCV + YOLO 巡检")
        run_button.click()
        page.get_by_text("OpenCV 质量分", exact=True).wait_for(timeout=60000)
        page.wait_for_timeout(1500)
        capture(page, "vision_inspection.png")
        browser.close()


if __name__ == "__main__":
    main()
