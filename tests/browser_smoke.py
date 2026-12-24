"""Open the page on a phone and a desktop size, and use every control."""

import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import sync_playwright


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def exercise(page, port, width, shot=None):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: msg.type == "error" and errors.append(msg.text))
    page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
    page.wait_for_function("document.querySelector('#t-enrolled').textContent !== '–'")
    assert page.locator("#students li").count() == 12
    assert "BBB, day 56" in page.inner_text("#list-title")
    assert not page.locator("#students .badge").first.is_visible()
    page.click("#reveal")
    assert page.locator("#students .badge").first.is_visible()
    page.click("#modules button[data-module='FFF']")
    page.fill("#day", "0")
    page.dispatch_event("#day", "input")
    assert "FFF, day 14" in page.inner_text("#list-title")
    assert page.evaluate("location.hash") == "#FFF/14/shown"
    assert page.locator("#hist rect").count() == 10
    assert page.locator("#auc polyline").count() == 3
    assert page.locator("#reach polyline").count() == 2
    assert page.locator("#fair tr").count() >= 14
    assert page.locator("#lead li").count() == 3
    # The photograph and the typefaces come from the site itself.
    assert page.evaluate("document.querySelector('.shot img').naturalWidth") > 0
    assert page.evaluate("document.fonts.check('600 40px Crimson')")
    page.goto(f"http://127.0.0.1:{port}/#DDD/112", wait_until="networkidle")
    page.wait_for_function("document.querySelector('#list-title').textContent.includes('DDD')")
    assert "day 112" in page.inner_text("#list-title")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    if shot:
        page.goto(f"http://127.0.0.1:{port}/#BBB/56/shown", wait_until="networkidle")
        page.wait_for_timeout(900)
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        page.wait_for_timeout(300)
        page.screenshot(path=shot)
    assert not errors, errors


if __name__ == "__main__":
    handler = partial(Quiet, directory="docs")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
            for width, height in ((390, 844), (1440, 1100)):
                tab = browser.new_page(
                    viewport={"width": width, "height": height}, device_scale_factor=1.25
                )
                shot = os.getenv("CAPTURE") and width > 1000 and "/tmp/madrasa-learn-screen.png"
                exercise(tab, http.server_port, width, shot)
                print("passed", width)
                tab.close()
            browser.close()
        http.shutdown()
