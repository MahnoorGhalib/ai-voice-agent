"""Record assets/screenshot.png and assets/demo.gif from the REAL running Streamlit app with Playwright.

It starts `streamlit run app.py` with the offline demo model on a fresh demo calendar, then:
1. Text chat: books an appointment by typing as the caller.
2. Voice call: picks the German caller from the demo calls and processes it.

    pip install -e ".[ui,record]"
    python -m playwright install chromium
    python scripts/record_demo.py
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
UPLOAD = ROOT / "demo_data" / "calls" / "german_switch_01.wav"
PORT = 8602
URL = f"http://localhost:{PORT}"
CHAT = ["Hello, I'd like to book an appointment.", "My name is Jonas Fairbank.", "Tuesday at 10 in the morning."]


def wait_for_server(timeout: float = 60) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(URL, timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError("Streamlit did not start")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tmp = tempfile.TemporaryDirectory()
    env = {**os.environ, "LLM_PROVIDER": "demo", "DB_PATH": str(Path(tmp.name) / "practice.db"),
           "AGENT_NOW": "2027-01-11 09:00"}
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true",
         "--server.port", str(PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env)
    frames: list[tuple[Image.Image, int]] = []
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})

            def snap(ms: int) -> None:
                page.wait_for_timeout(500)
                frames.append((Image.open(io.BytesIO(page.screenshot())).convert("RGB"), ms))

            page.goto(URL)
            page.get_by_text("Call log", exact=True).wait_for(timeout=30000)
            snap(1500)

            # 1. text chat
            page.get_by_role("tab", name="💬 Text chat").click()
            page.wait_for_timeout(800)
            for message in CHAT:
                box = page.get_by_placeholder("Say something to the receptionist…")
                box.click()
                box.type(message, delay=30)
                box.press("Enter")
                page.get_by_text(message).last.wait_for(timeout=15000)
                page.wait_for_timeout(1200)
                snap(1800)
            confirmation = page.get_by_text("You're booked for Tuesday 12 January at 10:00")
            confirmation.wait_for(timeout=15000)
            page.mouse.wheel(0, 260)  # show the confirmation together with the conversation
            page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / "screenshot.png"))
            snap(2500)
            page.get_by_role("button", name="End call").click()
            page.get_by_text("Last call: booked").wait_for(timeout=15000)
            snap(2500)

            # 2. voice call: upload a demo WAV
            page.get_by_role("tab", name="📞 Voice call").click()
            page.wait_for_timeout(800)
            # pick the German caller from the demo list (works without a speech-to-text model)
            page.get_by_test_id("stSelectbox").first.click()
            page.get_by_role("option", name=UPLOAD.stem, exact=False).click()
            page.wait_for_timeout(1500)
            snap(1500)
            page.get_by_role("button", name="Process call").click()
            voice_tab = page.get_by_role("tabpanel").filter(has_text="Process call")
            voice_tab.get_by_text("Booked", exact=True).wait_for(timeout=30000)
            page.wait_for_timeout(1500)
            snap(2500)
            page.mouse.wheel(0, 700)
            snap(3000)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=20)
        tmp.cleanup()

    images = [f.resize((1152, int(f.height * 1152 / f.width))) for f, _ in frames]
    palette = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in images]
    palette[0].save(OUT / "demo.gif", save_all=True, append_images=palette[1:], duration=[ms for _, ms in frames],
                    loop=0, optimize=True)
    print(f"Saved {OUT / 'screenshot.png'} and {OUT / 'demo.gif'} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
