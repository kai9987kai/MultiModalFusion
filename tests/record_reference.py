"""Train and record a genuine CPU model. Run build.py --fresh before and build.py afterwards."""
from pathlib import Path
import argparse, json
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--chromium',default=None)
parser.add_argument('--snapshot',action='store_true')
args=parser.parse_args()
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path=args.chromium,args=['--disable-webgl'])
 page=browser.new_page(viewport={'width':1440,'height':1000})
 page.on('pageerror',lambda e:print('PAGE ERROR',e,flush=True))
 page.on('console',lambda msg:print(msg.type,msg.text[:400],flush=True) if msg.type in ('error','warning') else None)
 page.on('crash',lambda *args:print('PAGE CRASH',flush=True))
 page.on('dialog',lambda d:d.accept())
 page.goto((root/'dist/ObservatoryV5.html').as_uri(),wait_until='load')
 print(page.locator('#logs').text_content(),page.locator('#toast').text_content(),flush=True)
 page.wait_for_selector('body[data-ready="true"]',timeout=15000)
 if args.snapshot:page.screenshot(path='before.png')
 assert not page.locator('#reference').count(),'Please use build.py --fresh before recording'
 page.locator('#train-tabular-btn').click()
 page.wait_for_selector('body[data-busy="false"]',timeout=120000)
 print(page.locator('#logs').inner_text()[-1000:],page.locator('#toast').text_content(),flush=True)
 print(page.locator('#evaluation-output').inner_text(),flush=True)
 if args.snapshot: page.screenshot(path='after.png')
 assert page.evaluate('!!window.tabularModel')
 page.locator('#files-btn').click()
 with page.expect_download() as download:
  page.locator('#bundle-tabular').click()
 download.value.save_as(root/'src/reference.json')
 data=json.loads((root/'src/reference.json').read_text())
 assert data['meta']['backend']=='cpu'
 print(data['meta']['metrics'])
 browser.close()
