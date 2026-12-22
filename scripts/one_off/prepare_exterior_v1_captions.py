#!/usr/bin/env python3
"""Generate auditable retained-only rectangular caption views; never changes shared stores."""
import hashlib,io,json,math,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import build_exterior_mask_v1 as M
ROOT=M.ROOT; GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP))
from s37c_region_crop_select import square518
SRC=ROOT/'v2_data/caption_campaign'
OUT=ROOT/'v2_data/caption_campaign/targeted/exterior_v1'
SPEC=ROOT/'v2/exterior_v1_language_rerun_20260925.md'

def rectangle(bits):
    mask=((np.uint64(bits)>>np.arange(64,dtype=np.uint64))&1).reshape(8,8).astype(bool)
    best=(0,(0,0,0,0))
    for top in range(8):
        good=np.ones(8,bool)
        for bottom in range(top+1,9):
            good &= mask[bottom-1]
            start=0
            while start<8:
                if not good[start]:start+=1;continue
                end=start+1
                while end<8 and good[end]:end+=1
                box=(top,start,bottom,end);area=(bottom-top)*(end-start)
                if area>best[0] or (area==best[0] and box<best[1]):best=(area,box)
                start=end
    return best

def battery():
    assert rectangle(0)==(0,(0,0,0,0))
    assert rectangle(2**64-1)==(64,(0,0,8,8))
    assert rectangle(255)==(8,(0,0,1,8))
    for seed in range(20):
        q=np.random.default_rng(seed).random((8,8))>.4
        bits=sum(int(q.flat[i])<<i for i in range(64));area,(t,l,b,r)=rectangle(bits)
        assert q[t:b,l:r].all() and area==(b-t)*(r-l)
        brute=max([(bb-tt)*(rr-ll) for tt in range(8) for bb in range(tt+1,9) for ll in range(8) for rr in range(ll+1,9) if q[tt:bb,ll:rr].all()]+[0])
        assert area==brute
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=23,code_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC)))
    print('caption rectangle battery PASS 23',flush=True)

def crop(row):
    uid,g,bits,source,path=row
    area,(t,l,b,r)=rectangle(bits)
    if area<8:return dict(parent_uid=uid,global_index=int(g),status='fragmented',retained_rectangle_cells=area)
    path=Path(path)
    if not path.exists():return dict(parent_uid=uid,global_index=int(g),status='missing_source')
    cid=f'exv1_{uid}_{t}{l}{b}{r}';dest=OUT/'images'/f'{cid}.jpg'
    raw=path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        im=im.convert('RGB');unchanged=area==64 and im.width==im.height
        box=(math.ceil(l*518/8),math.ceil(t*518/8),math.floor(r*518/8),math.floor(b*518/8))
        if unchanged:data=raw
        else:
            buf=io.BytesIO();square518(im).crop(box).save(buf,format='JPEG',quality=95);data=buf.getvalue()
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)
    return dict(image_uid=cid,parent_uid=uid,global_index=int(g),source=source,status='ready',image_path=str(dest),
        retained_rectangle_cells=area,top=t,left=l,bottom=b,right=r,primary_bits_hex=f"{int(bits):016x}",unchanged=unchanged,
        source_sha256=hashlib.sha256(raw).hexdigest(),crop_sha256=hashlib.sha256(data).hexdigest())

def run():
    cert=json.loads((OUT/'battery.json').read_text());assert cert['code_sha256']==M.sha(__file__) and cert['spec_sha256']==M.sha(SPEC)
    validation=json.loads((M.OUT/'validation/mask_validation.json').read_text());assert validation['pass'] and validation['mask_complete_sha256']==M.sha(M.OUT/'complete.json')
    assert json.loads((SRC/'identity_check.json').read_text())['pass']
    frames=pd.read_parquet(SRC/'frames.parquet');im=pd.read_parquet(SRC/'images_manifest.parquet')
    a=frames[['image_uid','row','source']].merge(im[['image_uid','image_path','identity_ok']],on='image_uid',validate='one_to_one')
    assert len(a)==len(frames) and a.identity_ok.all()
    index=GP/'outputs_v2_7b/landscape_signal_index_20260923/metadata'
    blocks=sorted(set(a.row.to_numpy()//131072))
    meta=pd.concat([pd.read_parquet(index/f'{i:04d}.parquet',columns=['global_index','image_uid']) for i in blocks])
    match=a.merge(meta,left_on='row',right_on='global_index',validate='one_to_one',suffixes=('','_index'))
    assert len(match)==len(a) and (match.image_uid==match.image_uid_index).all()
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r');eligible=np.load(M.OUT/'eligible.npy',mmap_mode='r')
    a=a[eligible[a.row.to_numpy()]].copy()
    (OUT/'images').mkdir(exist_ok=True)
    jobs=[(r.image_uid,r.row,int(bits[r.row]),r.source,r.image_path) for r in a.itertuples()]
    results=[]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i,item in enumerate(ex.map(crop,jobs),1):
            results.append(item)
            if i%2000==0:print('caption crops',i,'/',len(jobs),flush=True)
    q=pd.DataFrame(results);q.to_parquet(OUT/'crop_ledger.parquet',index=False)
    ready=q[q.status=='ready'].copy();assert ready.image_uid.is_unique
    ready['unchanged']=ready['unchanged'].astype(bool)
    ready['campaign']='exterior_v1'
    ready.to_parquet(OUT/'sample.parquet',index=False);ready.to_parquet(OUT/'images_manifest.parquet',index=False)
    ready[['image_uid','source','campaign']].to_parquet(OUT/'frames.parquet',index=False)
    M.save(OUT/'extract_report.json',dict(sampled=len(q),on_disk=len(ready),missing=int((q.status=='missing_source').sum()),fragmented=int((q.status=='fragmented').sum())))
    M.save(OUT/'identity_check.json',dict(pass_=True,scope='Exact current UID-row join; inherited identity-audited originals and deterministic retained-only crop bytes'))
    # Expected driver key; explicitly transitive identity, not a fresh model re-encoding claim.
    ip=json.loads((OUT/'identity_check.json').read_text());ip['pass']=ip.pop('pass_');ip['parent_identity_sha256']=M.sha(SRC/'identity_check.json');M.save(OUT/'identity_check.json',ip)
    (OUT/'captions').mkdir(exist_ok=True)
    reuse=dict(zip(ready.loc[ready.unchanged,'parent_uid'],ready.loc[ready.unchanged,'image_uid']))
    records={}
    for fam in ['gemma4','molmo2']:
        origin=SRC/'captions'/f'arm-empty_{fam}.jsonl';dest=OUT/'captions'/origin.name
        assert not dest.exists(),'Do not overwrite caption lane outputs; inspect prepared receipt first'
        count=0
        with origin.open() as fi,dest.open('w') as fo:
            for line in fi:
                r=json.loads(line)
                if r.get('type')=='caption' and r.get('image_uid') in reuse:
                    r['parent_image_uid']=r['image_uid'];r['image_uid']=reuse[r['image_uid']];r['reuse_reason']='byte-identical whole view; all 64 mask cells retained'
                    fo.write(json.dumps(r)+'\n');count+=1
        records[fam]=dict(records=count,source_sha256=M.sha(origin),copied_sha256=M.sha(dest))
    M.save(OUT/'prepared.json',dict(complete=True,parents=len(frames),eligible=len(a),ready=len(ready),unchanged=int(ready.unchanged.sum()),new_views=int((~ready.unchanged).sum()),reuse=records,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC,M.OUT/'complete.json',M.OUT/'validation/mask_validation.json',SRC/'frames.parquet',SRC/'images_manifest.parquet']},
        products={str(p):M.sha(p) for p in [OUT/'crop_ledger.parquet',OUT/'frames.parquet',OUT/'sample.parquet']}))
    print('caption preparation complete',len(ready),'views',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='battery':battery()
    else:
        if (OUT/'prepared.json').exists():
            d=json.loads((OUT/'prepared.json').read_text())
            for p,h in d['inputs'].items():assert M.sha(p)==h
            for p,h in d['products'].items():assert M.sha(p)==h
            print('caption preparation checkpoint verified')
        else:run()
