"""Isolated tabular ML checks in Chromium. From the source bundle root, run

    python -m pip install playwright
    python -m playwright install chromium
    python tests/check_tabular.py

Use --chromium /path/to/chromium instead of downloading a browser.
The harness exercises the actual TensorFlow.js and preprocessing code on CPU.
It substitutes lightweight chart sinks, without loading the application's UI event handlers.
"""

import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def harness():
    src = ROOT / "src"
    html = (src / "shell.html").read_text(encoding="utf-8")
    scripts = "\n".join(
        f'<script src="{(ROOT / "vendor" / name).as_uri()}"></script>'
        for name in ("tf.js", "papa.js")
    )
    app = "\n".join((src / file).read_text(encoding="utf-8") for file in
                    ("helpers.js", "samples.js", "tabular.js"))
    app += "\n" + Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    return html.replace("<!--VENDOR-->", scripts).replace("/*APP*/", app)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=Path, help="Local Chromium executable")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as pw:
        fixture = Path(directory) / "tabular.html"
        fixture.write_text(harness(), encoding="utf-8")
        browser = pw.chromium.launch(
            executable_path=str(args.chromium.resolve()) if args.chromium else None,
            args=["--disable-webgl"],
        )
        page = browser.new_page()
        page.set_default_timeout(60000)
        page.on("pageerror", lambda error: print(error))
        page.goto(fixture.as_uri())
        page.wait_for_function("window.tabularChecks !== undefined")
        results = page.evaluate("window.tabularChecks")
        browser.close()
        print(json.dumps(results, indent=2))
        if "error" in results:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
