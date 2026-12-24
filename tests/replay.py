"""Compare fresh CPU weights against the recorded model packed in the HTML."""
import argparse, json
from pathlib import Path
from playwright.sync_api import sync_playwright
parser=argparse.ArgumentParser()
parser.add_argument('--chromium')
args=parser.parse_args()
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=args.chromium,args=['--disable-webgl'])
    page=browser.new_page(viewport={'width':1440,'height':960})
    page.goto((Path(__file__).resolve().parents[1]/'dist/ObservatoryV5.html').as_uri())
    page.wait_for_selector('body[data-ready="true"]')
    ref=json.loads(page.locator('#reference').text_content())
    page.locator('#train-tabular-btn').click()
    page.wait_for_selector('body[data-busy="false"]',timeout=180000)
    assert page.locator('#run-count').text_content()=='1','Training did not finish'
    page.locator('#files-btn').click()
    with page.expect_download() as event:page.locator('#bundle-tabular').click()
    new=json.loads(event.value.path().read_text())
    assert new['meta']['tableHash']==ref['meta']['tableHash']
    a,b=ref['meta']['trainingHistory'],new['meta']['trainingHistory']
    assert len(a)==len(b)
    delta=max(abs(x[name]-y[name]) for x,y in zip(a,b) for name in ('loss','valLoss','trainMetric','valMetric'))
    print('Maximum absolute difference across recorded losses and metrics',delta)
    print('Exact weight bytes match',ref['weights']==new['weights'])
    print('Test accuracy',new['meta']['metrics']['score'])
    assert delta<1e-5 and ref['meta']['metrics']['matrix']==new['meta']['metrics']['matrix']
    print('PASS  Replayed all',len(b),'epochs and matched the confusion matrix')
    browser.close()
