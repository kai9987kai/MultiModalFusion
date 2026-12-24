"""Check the two offline downloads, including a failed selection and a retry."""
import argparse
from hashlib import sha256
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
dist = root / "dist"
parser = argparse.ArgumentParser()
parser.add_argument("--chromium")
args = parser.parse_args()
parts = sorted(dist.glob("ObservatoryV5-Source.zip.00?"))
expected = {
    "ObservatoryV5-Source.zip": "59bf1c2c9b4ee595c0238e4070e6e801e6fb18e7fd0228daaf3cde4069f189e7",
    "ObservatoryV5.html": "9b6f6dd98f1cc4776a737d25463c9586a96931d83e10db0160f39b469de6e832",
}
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=args.chromium)
    page = browser.new_page(viewport={"width": 320, "height": 680})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((dist / "restore.html").as_uri())
    picker = page.locator("#parts")
    picker.set_input_files(parts[:3])
    assert page.locator("#links").is_hidden()
    assert "Select all four" in page.locator("#status").text_content()
    picker.set_input_files(parts[::-1])
    page.wait_for_function("!document.querySelector('#parts').disabled")
    assert page.locator("#links").is_visible(), page.locator("#status").text_content()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for name, digest in expected.items():
        with page.expect_download() as event:
            page.locator(f'a[download="{name}"]').click()
        assert event.value.suggested_filename == name
        assert sha256(event.value.path().read_bytes()).hexdigest() == digest
        print("PASS", name, digest)
    assert not errors, errors
    browser.close()
