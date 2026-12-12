"""Capture the demo UI screenshots used in the README.

Needs a warm server (``make api`` or ``uvicorn neuralsearch.api.main:app``) and
Playwright with Chromium. Writes PNGs into ``docs/screenshots/``.

    python scripts/capture_ui.py --base-url http://127.0.0.1:8000/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"

QUERY = "regular aspirin use reduces colorectal cancer risk"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/")
    parser.add_argument("--mode", default="hybrid", help="mode value sent by the page")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as play:
        browser = play.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 1000})
        page.goto(args.base_url)
        page.wait_for_selector("#answer-meta:not(:empty)", timeout=180_000)

        page.fill("#query", QUERY)
        page.select_option("#mode", args.mode)
        page.press("#query", "Enter")
        page.wait_for_function(
            "() => document.getElementById('status').innerText.includes('via ')"
            " && document.getElementById('status').innerText.includes('ms')",
            timeout=180_000,
        )
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "ui-answer.png"), full_page=True)

        page.click("#comm")
        page.wait_for_selector("#communities-section:not(.hidden)", timeout=180_000)
        page.wait_for_timeout(300)
        page.screenshot(path=str(OUT / "ui-communities.png"), full_page=True)
        browser.close()

    print(f"wrote {OUT / 'ui-answer.png'}")
    print(f"wrote {OUT / 'ui-communities.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
