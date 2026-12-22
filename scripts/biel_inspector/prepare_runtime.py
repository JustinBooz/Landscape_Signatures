"""Reuse verified teacher assets; privately adapt the device admission to local 5090."""
import json,sys
from pathlib import Path
from config import ASSETS,FIT,ROOT
from storage import read,save,sha

def prepare():
    rec=read(ASSETS/'assets.json'); dst=ROOT/'assets';dst.mkdir(exist_ok=True,parents=True)
    keep={n:e for n,e in rec['files'].items() if not n.startswith('runtime/')}
    for n,e in keep.items():
        p=ASSETS/n
        if not p.is_file():raise ValueError('Missing teacher asset: '+n)
        target=dst/n;target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():target.symlink_to(p.resolve())
        if target.resolve()!=p.resolve():raise ValueError('Preserving different asset: '+n)
    new=dict(rec,files=keep,parent_assets_sha256=sha(ASSETS/'assets.json'),runtime='existing attention_pass conda; archive not copied')
    save(dst/'assets.json',new)
    runtime=ROOT/'runtime';runtime.mkdir(exist_ok=True)
    manifest=read(FIT/'source_manifest.json')['files'];sources={}
    for n in ['teacher_engine.py','teacher_core.py','common.py']:
        original=FIT/'tools'/n
        assert sha(original)==manifest['tools/'+n]
        text=original.read_text()
        if n=='teacher_engine.py':
            old="if expected_gpu not in ('H100','L40S'):"
            assert text.count(old)==1
            text=text.replace(old,"if expected_gpu not in ('RTX 5090',):")
            text=text.replace("expected_gpu='H100'","expected_gpu='RTX 5090'")
            text=text.replace('cloud engine requires the explicitly selected GPU','local inspector requires the selected RTX 5090')
        p=runtime/n
        if p.exists() and p.read_text()!=text:raise ValueError('Runtime source changed: '+n)
        p.write_text(text);sources[n]=dict(original_sha256=sha(original),local_sha256=sha(p))
    save(ROOT/'runtime_binding.json',dict(sources=sources,assets_manifest_sha256=sha(dst/'assets.json'),adaptation='Only device admission/default: H100/L40S to RTX5090. Original measurement functions unchanged. Single-image batches.'))
    return dst,runtime
if __name__=='__main__':print(prepare())
