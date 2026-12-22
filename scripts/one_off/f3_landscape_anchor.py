#!/usr/bin/env python3
"""Three-family axes with a genuinely filtered ViT-L anchor; peers remain raw."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
import s32_axis_discovery as S
from interrogation import io as I
OUT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924'
SPEC=ROOT/'v2/f3_landscape_anchor_20260924.md'
TUNNEL_SPEC=ROOT/'v2/tunnel_atom_filter_amendment_20260924.md'
TUNNEL_OUT=GP/'outputs_v2_vitl_tunnel_filtered_20260924'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def identity(p):
    p=Path(p);s=p.stat();return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def save_receipt(p,d):
    def numpy_scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(f'Cannot serialize {type(x).__name__}')
    q=p.with_suffix('.tmp.json');q.write_text(json.dumps(d,indent=2,default=numpy_scalar)+'\n');q.replace(p)
def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'prepared.json').exists():verify();print('Prepared inputs verified',flush=True);return
    assert S.marker_valid(),'s32 certificate stale'
    attp=GP/'outputs_v2_vitl_iso/reconstruction/attestation.json';att=json.loads(attp.read_text())
    assert all(att[k] for k in ['ok','coverage_ok','contiguity_ok','uid_ok','zero_set_ok_all_arms'])
    tunnel_receipt=TUNNEL_OUT/'complete.json';tunnel=json.loads(tunnel_receipt.read_text())
    assert tunnel['complete'] and tunnel['rows']==att['covered'] and tunnel['sampled_exact']==257
    n=att['covered'];selector=GP/'outputs_v2_7b/axis_discovery/sample_rows_anchor.npy';rows=np.load(selector);assert len(np.unique(rows))==len(rows)
    alignp=GP/'outputs_v2_7b/cross_variant_alignment.parquet'
    align=pd.read_parquet(alignp,columns=['image_uid','global_index_7b_v2','global_index_aim_v2','global_index_vjepa2_v2','confident'])
    align=align[align.confident & align.global_index_7b_v2.isin(rows)].copy()
    for c in ['image_uid','global_index_7b_v2','global_index_aim_v2','global_index_vjepa2_v2']:assert align[c].is_unique
    align=align.set_index('global_index_7b_v2');rows=rows[np.isin(rows,align.index)];align=align.loc[rows].reset_index()
    ids={};arrays={};valid=np.ones(len(rows),bool)
    for arm in ['iso','rec','lo']:
        p=(TUNNEL_OUT/f'{arm}_embeddings_normed.mmap') if arm in ['iso','lo'] else GP/'outputs_v2_vitl_rec/embeddings_normed.mmap'
        ids[str(p)]=identity(p);assert p.stat().st_size==n*1024*2
        mm=np.memmap(p,dtype=np.float16,mode='r',shape=(n,1024));out=np.lib.format.open_memmap(OUT/f'{arm}.npy',mode='w+',dtype=np.float32,shape=(len(rows),1024))
        for start in range(0,len(rows),8192):out[start:start+8192]=mm[rows[start:start+8192]]
        out.flush();valid &= np.isfinite(out).all(1)&(np.linalg.norm(out,axis=1)>0);arrays[arm]=out
        print('Gathered',arm,out.shape,flush=True)
    for v in ['aim_v2','vjepa2_v2']:
        mm=I.embeddings_mmap(v);ids[str(mm.filename)]=identity(mm.filename);rr=align[f'global_index_{v}'].to_numpy(np.int64);assert (rr>=0).all() and (rr<len(mm)).all()
        out=np.lib.format.open_memmap(OUT/f'{v}.npy',mode='w+',dtype=np.float32,shape=(len(rows),mm.shape[1]))
        for start in range(0,len(rows),8192):out[start:start+8192]=mm[rr[start:start+8192]]
        out.flush();valid &= np.isfinite(out).all(1)&(np.linalg.norm(out,axis=1)>0);arrays[v]=out;print('Gathered',v,out.shape,flush=True)
    # Retain gathered row order and a common eligibility mask; fitting uses identical rows.
    xy=I.lv95('7b_v2')[rows];valid &= np.isfinite(xy).all(1)
    blocks=(np.floor(xy[:,0]/5000).astype(np.int64)<<32)|(np.floor(xy[:,1]/5000).astype(np.int64)&0xffffffff)
    np.save(OUT/'eligible.npy',valid);np.save(OUT/'blocks.npy',blocks);align.to_parquet(OUT/'alignment.parquet',index=False)
    for p,d in ids.items():assert identity(p)==d
    products={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.npy','.parquet']}
    save_receipt(OUT/'prepared.json',dict(complete=True,selector_rows=int(len(np.load(selector))),aligned=len(rows),eligible=int(valid.sum()),excluded_zero_nonfinite=int((~valid).sum()),products=products,large_inputs=ids,inputs={str(p):sha(p) for p in [attp,tunnel_receipt,selector,alignp,SPEC,TUNNEL_SPEC,Path(S.__file__),Path(__file__)]},peer_filtering='none; AIM and V-JEPA2 original scene embeddings',tunnel_filter='293 supported tunnel-evidence atoms excluded from primary; 138 excluded from landscape-only control'))
def verify():
    r=json.loads((OUT/'prepared.json').read_text());assert r['complete']
    for n,h in r['products'].items():assert sha(OUT/n)==h,n
    for p,h in r['inputs'].items():assert sha(p)==h,p
    for p,d in r['large_inputs'].items():assert identity(p)==d,p
    return r
def derive(arm):
    r=verify();assert S.marker_valid()
    import subprocess
    audit_path=OUT/'input_audit.json'
    auditor=ROOT/'scripts/one_off/audit_f3_landscape_inputs.py'
    if not audit_path.exists():subprocess.run([sys.executable,str(auditor)],check=True)
    audit=json.loads(audit_path.read_text())
    assert audit['ok'] and audit['prepared_sha256']==sha(OUT/'prepared.json') and audit['script_sha256']==sha(auditor)
    import s38_environment_axes as E
    certificate=json.loads(Path(E.MARKER).read_text())
    assert certificate.get('gpu_certified') and all(certificate.get(k)==v for k,v in E.module_shas().items())
    E.S32_DEVICE='cuda';E.use_gpu_null(True)
    dest=OUT/arm;dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        d=json.loads((dest/'complete.json').read_text());assert d['prepared_sha256']==sha(OUT/'prepared.json')
        for n,h in d['products'].items():assert sha(dest/n)==h
        print('Verified completed arm',arm,flush=True);return
    keep=np.load(OUT/'eligible.npy');blocks=np.load(OUT/'blocks.npy')[keep]
    names=[arm,'aim_v2','vjepa2_v2'];views=[np.load(OUT/f'{v}.npy',mmap_mode='r')[keep] for v in names]
    k,axes,report=S.discover(views,blocks,ranks=(128,256,512),n_perm=100,cos_bar=.8,pair_floor=.3,seed=20260824,max_k=128,progress=True)
    for v,x,a in zip(names,views,axes):np.savez(dest/f'{v}_axes.npz',basis=a,mean=x.mean(0,dtype=np.float64))
    report.update(frame='F3-L',anchor=arm,peers='unfiltered AIM/V-JEPA2',eligible=int(keep.sum()),null_backend='existing s38 certified strict-fp32 GPU implementation')
    save_receipt(dest/'discovery_report.json',report)
    save_receipt(dest/'complete.json',dict(complete=True,prepared_sha256=sha(OUT/'prepared.json'),products={p.name:sha(p) for p in dest.iterdir() if p.suffix in ['.npz','.json']}))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','derive']);ap.add_argument('--arm',choices=['iso','rec','lo'],default='iso');a=ap.parse_args()
    prepare() if a.stage=='prepare' else derive(a.arm)
