"""Exercise the in-browser language workflow. Use a clean Playwright browser context."""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright, expect


def language_smoke(page):
    page.set_default_timeout(60_000)
    errors, network = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def offline(route):
        network.append(route.request.url)
        route.abort()

    page.route("https://**", offline)
    page.route("http://**", offline)
    page.on("dialog", lambda dialog: dialog.accept())
    page.goto(html.resolve().as_uri())
    page.wait_for_function("""() => !!window.tf && !!tf.getBackend() &&
        document.querySelector('#lm-preset').options.length > 1 &&
        document.querySelector('#engine-name').textContent !== 'Starting'""")
    page.locator('[data-tab="language-section"]').click()
    page.locator("#lm-epochs").fill("1")
    page.locator("#lm-tokens").fill("4")
    page.locator("#lm-seed").fill("222")
    page.locator("#lm-preset").select_option(label="Night train")
    assert "last train" in page.locator("#language-corpus").input_value()
    page.locator("#text-input").fill("the last train")
    page.locator("#pretrain-btn").click()
    page.wait_for_function("() => !!window.languageModel")
    expect(page.locator("#generate-btn")).to_be_enabled(timeout=60_000)
    initial_size = page.evaluate("languageModel.outputs[0].shape[1]")
    # An opaque red square with a single contrasting corner, generated entirely in the page.
    page.evaluate("""async () => {
        const c = document.createElement('canvas'), ctx = c.getContext('2d');
        c.width = c.height = 16;
        ctx.fillStyle = '#f00';
        ctx.fillRect(0, 0, 16, 16);
        ctx.fillStyle = '#0ff';
        ctx.fillRect(0, 0, 4, 4);
        const blob = await new Promise(done => c.toBlob(done));
        const dt = new DataTransfer();
        dt.items.add(new File([blob], 'test.png', {type:'image/png'}));
        const file = document.querySelector('#image-input');
        file.files = dt.files;
        file.dispatchEvent(new Event('change', {bubbles:true}));
    }""")
    page.locator("#text-input").fill("the last train reaches quartzville")
    page.locator("#finetune-btn").click()
    page.wait_for_function("size => languageModel.outputs[0].shape[1] > size", arg=initial_size)
    page.locator("#text-input").fill("the last")

    def generate():
        page.locator("#generate-btn").click()
        page.locator("#lm-trace-step").wait_for()
        expect(page.locator("#generate-btn")).to_be_enabled(timeout=60_000)
        inspector = page.locator("#token-inspector").inner_text()
        assert "Image effect" in inspector and "Expert 4" in inspector
        return page.locator("#response").inner_text(), inspector

    before = generate()
    memory = page.evaluate("tf.memory().numTensors")
    assert before == generate(), "Seeded sampling diverged on identical inputs"
    assert page.evaluate("tf.memory().numTensors") == memory, "Tensor count grew"
    page.locator("#files-btn").click()
    page.locator("#save-language-btn").click()
    page.wait_for_function("() => document.querySelector('#logs').textContent.includes('vocabulary saved')")
    if page.locator("#files").is_visible():
        page.locator("#files [data-close]").click()
    page.locator("#rebuild-language-btn").click()
    page.wait_for_function("() => !window.languageModel")
    page.locator("#files-btn").click()
    page.locator("#load-language-btn").click()
    page.wait_for_function("() => !!window.languageModel")
    if page.locator("#files").is_visible():
        page.locator("#files [data-close]").click()
    assert generate() == before, "Saved / loaded model predictions changed"
    page.locator("#clear-image-btn").click()
    expect(page.locator("#image-preview")).to_be_hidden()
    assert not errors, errors
    assert not network, network
    print("PASS  pre-training, vocabulary growth, seeded generation, offline conditioning, expert routing, stable tensor count, save/load parity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("html", type=Path, help="Path to the built HTML")
    parser.add_argument("--chromium", help="Optional Chromium executable path")
    args = parser.parse_args()
    html = args.html
    with sync_playwright() as browser:
        chromium = browser.chromium.launch(executable_path=args.chromium, args=["--disable-webgl"])
        try:
            language_smoke(chromium.new_page(viewport={"width": 1440, "height": 980}))
        finally:
            chromium.close()
