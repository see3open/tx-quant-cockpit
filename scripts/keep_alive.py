"""Automated Keep-Alive & Auto-Wake script for Streamlit Community Cloud.

Visits the deployed Streamlit app with headless Chromium to:
  1. Keep an active WebSocket session briefly so Streamlit resets its 12-hour hibernation timer.
  2. Automatically detect and click 'Yes, get this app back up!' if the container went to sleep.
  3. Confirm the TX Quant Cockpit dashboard actually renders before exiting.
"""

from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import Frame, Page, sync_playwright

DEFAULT_APP_URL = "https://see3open-tx-quant-cockpit-app-3an1x4.streamlit.app/"
WAKE_BUTTON_PATTERNS = (
    "get this app back up",
    "wake this app",
    "yes, get this app back up",
)


def _find_wake_button(page: Page):
    """Search main document and child frames for Streamlit's hibernation wake-up button."""
    contexts: list[Page | Frame] = [page, *page.frames]
    for ctx in contexts:
        try:
            buttons = ctx.locator("button")
            count = buttons.count()
            for i in range(count):
                btn = buttons.nth(i)
                try:
                    txt = (btn.inner_text(timeout=1500) or "").strip().lower()
                except Exception:  # noqa: BLE001
                    continue
                if any(pat in txt for pat in WAKE_BUTTON_PATTERNS):
                    if btn.is_visible():
                        return btn, txt
        except Exception:  # noqa: BLE001
            continue
    return None, ""


def _is_dashboard_ready(page: Page) -> bool:
    """Return True when the Streamlit app view container or dashboard title is rendered."""
    contexts: list[Page | Frame] = [page, *page.frames]
    for ctx in contexts:
        try:
            if ctx.locator('[data-testid="stAppViewContainer"]').count() > 0:
                body_text = ctx.locator("body").inner_text(timeout=2000)
                if "TX Quant Cockpit" in body_text or "台指期" in body_text:
                    return True
        except Exception:  # noqa: BLE001
            continue
    return False


def main() -> int:
    app_url = (os.getenv("STREAMLIT_APP_URL") or DEFAULT_APP_URL).strip()
    print(f"[Keep-Alive] 目標網址：{app_url}")

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(
                channel="chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            print("[Keep-Alive] 使用系統預裝 Google Chrome (headless)")
        except Exception:  # noqa: BLE001
            browser = p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            print("[Keep-Alive] 使用 Playwright Chromium (headless)")

        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            locale="zh-TW",
        )
        page = context.new_page()

        try:
            resp = page.goto(app_url, wait_until="domcontentloaded", timeout=60_000)
            status_code = resp.status if resp else None
            print(f"[Keep-Alive] HTTP 回應碼：{status_code}")

            # Allow initial JS shell & Streamlit iframe / wake banner to render
            time.sleep(8)

            wake_btn, btn_text = _find_wake_button(page)
            woke_from_sleep = False
            if wake_btn is not None:
                print(f"[Keep-Alive] 偵測到休眠畫面，自動點擊喚醒按鈕：「{btn_text}」...")
                wake_btn.click()
                woke_from_sleep = True

            # Wait for the live dashboard (WebSocket + Streamlit UI) to finish rendering
            max_wait_sec = 120 if woke_from_sleep else 45
            deadline = time.time() + max_wait_sec
            ready = False
            while time.time() < deadline:
                if _is_dashboard_ready(page):
                    ready = True
                    break
                # Re-check wake button in case the interstitial rendered slightly late
                if not woke_from_sleep:
                    late_btn, late_txt = _find_wake_button(page)
                    if late_btn is not None:
                        print(f"[Keep-Alive] 偵測到延遲出現的休眠按鈕：「{late_txt}」，立即點擊喚醒...")
                        late_btn.click()
                        woke_from_sleep = True
                        deadline = max(deadline, time.time() + 120)
                time.sleep(3)

            if ready:
                # Hold WebSocket session briefly so Streamlit registers active visitor traffic
                time.sleep(5)
                if woke_from_sleep:
                    print("[Keep-Alive] ✅ 原本處於休眠狀態，已成功喚醒並確認 TX Quant Cockpit 主畫面載入完成！")
                else:
                    print("[Keep-Alive] ✅ 戰情室已在線運作，已建立完整連線並重置 12 小時休眠計時！")
                return 0

            # Capture diagnostic info if dashboard didn't confirm within timeout
            title = ""
            snippet = ""
            try:
                title = page.title()
                snippet = page.locator("body").inner_text(timeout=3000)[:300].replace("\n", " ")
            except Exception:  # noqa: BLE001
                pass
            print(f"[Keep-Alive] ⚠️ 等待逾時（{max_wait_sec}s），頁面標題='{title}'，內容摘要='{snippet}'")
            return 1
        finally:
            context.close()
            browser.close()


if __name__ == "__main__":
    raise SystemExit(main())
