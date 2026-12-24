"""Generate the offline site and its model scripts from the standalone build."""
import json
from pathlib import Path
from build import build

ROOT = Path(__file__).resolve().parent
MARKER = '<script type="application/json" id="mobilenet-v2">'
STEP = 6_500_000

def build_site():
    build()
    dist = ROOT / 'dist'
    model_dir = dist / 'model'
    model_dir.mkdir(exist_ok=True)
    app = (dist / 'ObservatoryV5.html').read_bytes().decode('utf-8')
    prefix, marker, tail = app.partition(MARKER)
    model, end, suffix = tail.partition('</script>')
    if not marker or not end or not json.loads(model).get('weightData'):
        raise ValueError('Missing embedded MobileNet assets')
    # Ordinary script elements also load from file://, including offline on Windows.
    tags = []
    for index, start in enumerate(range(0, len(model), STEP), 1):
        part = json.dumps(model[start:start + STEP], ensure_ascii=True)
        js = f'document.getElementById("mobilenet-v2").append({part});\n'
        path = model_dir / f'mobilenet-{index}.js'
        path.write_bytes(js.encode('ascii'))
        tags.append(f'<script src="dist/model/{path.name}"></script>')
    site = prefix + marker + end + ''.join(tags) + suffix
    (ROOT / 'index.html').write_bytes(site.encode('utf-8'))
    print('Built index.html and', len(tags), 'local MobileNet scripts')

if __name__ == '__main__':
    build_site()
