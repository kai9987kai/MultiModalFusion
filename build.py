"""Assemble a self-contained HTML file from local sources using only Python 3."""
from pathlib import Path
from src.icons import render
from base64 import b64encode
import json, re, sys
root=Path(__file__).resolve().parent
src=root/'src'
lib=root/'vendor'
def read(p): return p.read_text(encoding='utf-8')
def b64(b): return b64encode(b).decode('ascii')
def inline(code): return re.sub(r'</script',r'<\\/script',code,flags=re.I)
def build():
    shell=render(read(src/'shell.html'))
    desc=[('loss','Loss','overview'),('metric','Accuracy','overview'),('gap','Generalisation gap','dynamics'),('lr','Learning rate','dynamics'),('speed','Epoch speed','runtime'),('memory','Tensor memory','runtime'),('holdout','Validation probe','probe'),('drift','Relative weight drift','probe')]
    block=''
    for key,title,group in desc:
        hidden='' if group=='overview' else ' hidden'
        block+=f'<article class="card chart-card" data-group="{group}"{hidden}><div class="row spread"><h3 id="{key}-title">{title}</h3><div class="row chart-legend" id="{key}-legend"></div></div><div class="chart-box"><canvas id="{key}-chart" aria-labelledby="{key}-title"></canvas></div></article>\n'
    shell=shell.replace('<!--CHARTS-->',block)
    css=read(src/'style.css').replace('/*FONT*/',b64(next(lib.glob('*.woff2')).read_bytes()))
    shell=shell.replace('/*CSS*/',css)
    modules=['helpers','charts','samples','scatter','tabular','language','viewer','models','history','app']
    app='\n\n'.join(read(src/(m+'.js')) for m in modules)
    if '--check' in sys.argv:
        (root/'dist').mkdir(exist_ok=True)
        (root/'dist/check.js').write_text(app,encoding='utf-8')
    libs=''
    for name in ('tf','wasm','mobile','papa','chart'):
        js=re.sub(r'//# sourceMappingURL=.*','',read(lib/(name+'.js')))
        libs+='<script>'+inline(js)+'</script>\n'
    notices='\n'.join(p.name+'\n'+read(p) for p in sorted(lib.glob('*LICENSE*')))
    libs+='<script type="text/plain" id="third-party-notices">'+inline(notices)+'</script>\n'
    if (src/'reference.json').exists() and '--fresh' not in sys.argv:
        libs+='<script type="application/json" id="reference">'+inline(read(src/'reference.json'))+'</script>\n'
    for wasm in sorted((lib/'wasm').glob('*.wasm')):
        libs+=f'<script type="application/octet-stream" id="{wasm.name}">'+b64(wasm.read_bytes())+'</script>\n'
    net=lib/'mobilenet'
    model=json.loads(read(net/'mobile.json'))
    manifest=model.pop('weightsManifest')
    model['weightSpecs']=[spec for group in manifest for spec in group['weights']]
    model['weightData']=b64(b''.join((net/f).read_bytes() for group in manifest for f in group['paths']))
    libs+='<script type="application/json" id="mobilenet-v2">'+inline(json.dumps(model,separators=(',',':')))+'</script>\n'
    shell=shell.replace('/*APP*/',inline(app)).replace('<!--VENDOR-->',libs)
    out=root/'dist/ObservatoryV5.html'
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(shell.encode('utf-8'))
    print(out.name,len(shell.encode('utf-8')),'bytes')
if __name__=='__main__':build()
