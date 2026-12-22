"""Materialize training tensors on fit-local disk, with resumable row checkpoints."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from common import sha,save_json,verified_manifest
from tensor_store import load_tensors,BIG


def stage(source,out,chunk=32):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    man=verified_manifest(source)
    if man.get('diagnostic'):raise ValueError('diagnostic bundle is not a production training population')
    binding=dict(manifest=sha(source/'manifest.json'),stager=sha(__file__),loader=sha(Path(__file__).with_name('tensor_store.py')))
    cp=out/'stage_state.json';state=json.loads(cp.read_text()) if cp.exists() else dict(binding=binding,rows=0)
    if state['binding']!=binding:raise ValueError('stale staging inputs/code')
    if (out/'manifest.json').exists():return verified_manifest(out)
    T=load_tensors(source);spec=json.loads((source/'tensors.json').read_text());n=man['rows'];maps={}
    needed=sum(np.asarray(T[k][0]).nbytes*n for k in BIG)
    if not state['rows'] and shutil.disk_usage(out).free<needed*1.1:raise ValueError('insufficient fit-local storage')
    for k in BIG:
        sample=T[k][0];name=k+'.npy'
        maps[k]=np.lib.format.open_memmap(out/name,mode='r+' if state['rows'] else 'w+',dtype=sample.dtype,shape=(n,*sample.shape))
        spec[k]=name
    for i in range(state['rows'],n,chunk):
        end=min(i+chunk,n)
        for k,m in maps.items():m[i:end]=T[k][slice(i,end)]
        if end%256==0 or end==n:
            for m in maps.values():m.flush()
            state['rows']=end;save_json(cp,state)
            print(json.dumps(dict(stage='local_tensors',rows=end,total=n)),flush=True)
    for folder in ('derived','metadata','source','configs'):shutil.copytree(source/folder,out/folder,dirs_exist_ok=True)
    save_json(out/'tensors.json',spec)
    files={str(p.relative_to(out)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','stage_state.json','verified_local.json')}
    save_json(out/'manifest.json',dict(man,files=files,parent_manifest_sha256=binding['manifest'],storage='fit_local_materialized'))
    return verified_manifest(out,full=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();stage(a.source,a.out)
