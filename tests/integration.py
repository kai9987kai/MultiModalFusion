"""Exercise the assembled browser app from file:// with external network requests blocked."""
import argparse, json, tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--chromium')
parser.add_argument('--html',type=Path,default=root/'dist/ObservatoryV5.html')
args=parser.parse_args()

def test(page,tmp):
    errors=[];requests=[]
    def deny(route):
        requests.append(route.request.url)
        route.abort()
    page.route('http://**',deny)
    page.route('https://**',deny)
    page.on('dialog',lambda d:d.accept())
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.on('console',lambda msg: print('console',msg.text[:300]) if msg.type=='error' else None)
    page.set_default_timeout(30000)
    def el(name): return page.locator('#'+name)
    def wait(): page.wait_for_selector('body[data-ready="true"][data-busy="false"]')
    def click(name):
        el(name).click()
        wait()
    def tab(name): page.locator('[data-tab="'+name+'-section"]').click()
    def panel(name): page.locator('[data-panel="'+name+'"]').click()
    def save(name):
        with page.expect_download() as info:click(name)
        f=tmp/info.value.suggested_filename
        info.value.save_as(f)
        return f
    def package(kind):
        click('files-btn')
        return save('bundle-'+kind)
    def import_file(path):
        click('files-btn')
        el('model-input').set_input_files(path)
        wait()
    def logs():
        return el('logs').text_content()[-600:]+' | '+el('toast').text_content()
    page.goto(args.html.resolve().as_uri())
    wait()
    assert 'Reference run' in el('trace-status').inner_text(),logs()
    assert '93.52%' in el('evaluation-output').inner_text()
    assert page.evaluate('new Set([...document.querySelectorAll("[id]")].map(e=>e.id)).size===document.querySelectorAll("[id]").length')
    for w,h in [(320,680),(390,844),(768,1024),(1080,800),(1440,960)]:
        page.set_viewport_size({'width':w,'height':h})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),w
    for name in ['theme-btn','theme-btn','expand','zoom-in','zoom-out','orbit','reset-view','expand','view-table']: click(name)
    assert page.locator('#dataset-preview tbody tr').count()==30
    click('next-page')
    el('search-rows').fill('Class C')
    assert '1 / 8' in el('page-label').text_content()
    click('view-3d')
    click('axes-btn')
    el('color-mode').select_option('errors')
    click('axes-apply')
    assert 'Incorrect' in el('legend').inner_text(),logs()
    click('axes-btn')
    assert save('snapshot').read_bytes().startswith(b'\x89PNG')
    page.locator('#axes [data-close]').click()
    el('metric-view').select_option('all')
    assert page.locator('.chart-card:visible').count()==8
    print('PASS  Reference, responsive layouts, table pagination, filtering, prediction errors, PNG and eight charts',flush=True)
    panel('predict')
    click('predict-tabular-btn')
    before=el('predict-output').inner_text()
    assert 'Predicted class:' in before and 'dropout' in before.lower(),logs()
    click('sweep-btn')
    assert '41 evaluations' in el('sweep-note').inner_text(),logs()
    assert len(save('export-predictions-btn').read_text().splitlines())==721
    panel('explain')
    click('importance-btn')
    assert page.locator('#importance-output .bar-row').count()>=3,logs()
    click('inspect-tabular-btn')
    assert 'Parameters' in el('model-inspection').inner_text()
    panel('data')
    click('anomaly-btn')
    assert 'anomaly score' in el('quality-output').inner_text()
    pack=package('tabular')
    click('files-btn'); click('save-tabular-btn')
    assert 'IndexedDB' in logs()
    print('PASS  Prediction, MC dropout, sensitivity, full CSV export, permutation importance, inspector, anomalies',flush=True)
    click('sample-classification-btn')
    assert '18' in el('n-rows').inner_text()
    click('leak-warning')
    page.locator('#feature-choices input[value="color_hint"]').uncheck()
    click('advanced-done')
    assert not el('leak-warning').is_visible()
    click('smart-suggest-btn')
    el('epochs').fill('60')
    el('train-tabular-btn').click()
    el('pause').click()
    page.wait_for_function("document.querySelector('#run-title').textContent==='Paused'")
    el('pause').click()
    el('stop').click()
    wait()
    assert 'stopped' in logs().lower(),logs()
    assert page.evaluate('window.tabularModel.inputs[0].shape[1]')==4
    print('PASS  Detected label shortcut and verified exclusion from the model',flush=True)
    click('sample-regression-btn')
    el('epochs').fill('3')
    click('train-tabular-btn')
    panel('evaluation')
    assert 'Test MAE' in el('evaluation-output').inner_text(),logs()
    panel('predict');click('predict-tabular-btn')
    assert 'Predicted value' in el('predict-output').inner_text(),logs()
    tab('history')
    assert page.locator('#runs-list tbody tr').count()==2,logs()
    page.locator('#runs-list tbody tr').nth(1).locator('input').check()
    assert 'Different' in el('compare-note').inner_text()
    page.locator('#runs-list tbody tr').nth(1).locator('button').click()
    wait()
    assert el('source-name').text_content()=='Iris flowers'
    assert not page.locator('#feature-choices input[value="color_hint"]').is_checked()
    click('sample-helix-btn')
    import_file(pack);panel('predict');click('predict-tabular-btn')
    assert el('predict-output').inner_text()==before,logs()
    click('files-btn');click('load-tabular-btn');click('predict-tabular-btn')
    assert el('predict-output').inner_text()==before,logs()
    print('PASS  Pause, resume, stop, regression, run comparison, settings reuse, portable and IndexedDB prediction parity',flush=True)
    el('csv-input').set_input_files({'name':'quoted.csv','mimeType':'text/csv','buffer':b'value,tag,label\n1,"<b>red</b>",A\n3,"a,b",B\n2,y,A\n4,g,B\n2,b,A\n7,c,B\n'})
    wait()
    assert el('n-rows').inner_text()=='6',logs()
    click('view-table')
    assert page.locator('#dataset-preview b').count()==0 and 'a,b' in el('dataset-preview').inner_text()
    click('sample-helix-btn')
    tab('language')
    el('lm-epochs').fill('1');el('lm-tokens').fill('2')
    click('pretrain-btn')
    assert page.evaluate('!!window.languageModel'),logs()
    lang=package('language')
    click('rebuild-language-btn')
    import_file(lang)
    assert page.evaluate('!!window.languageModel'),logs()
    el('image-mode').select_option('mobilenet')
    el('image-input').set_input_files(tmp/'Observatory-plot.png')
    click('generate-btn')
    assert 'Image effect' in el('token-inspector').inner_text(),logs()
    assert 'MobileNet v2 · 1280' in logs(),logs()
    tab('logs');click('clear-all-btn')
    assert page.evaluate('tf.memory().numTensors')==0,el('diagnostics').text_content()
    assert not errors,errors
    assert not requests,requests
    print('PASS  Quoted CSV, markup escaping, portable language import, offline MobileNet inference, reset to 0 tensors, no external requests or page errors',flush=True)
    page.reload();wait();tab('history')
    assert page.locator('#runs-list tbody tr').count()==3
    print('PASS  Run history survived a reload',flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=args.chromium,args=['--disable-webgl'])
        try:
            test(browser.new_page(viewport={'width':1440,'height':960}),Path(tmp))
        finally:
            browser.close()
