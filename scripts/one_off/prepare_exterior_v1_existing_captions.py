#!/usr/bin/env python3
"""Freeze admissible caption evidence across all existing active stores."""
import json,hashlib,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import build_exterior_mask_v1 as M
ROOT=M.ROOT;SRC=ROOT/'v2_data/caption_campaign';OUT=SRC/'targeted/exterior_v1_existing'
SPEC=ROOT/'v2/exterior_v1_caption_inventory_amendment_20260925.md'
STORES=[SRC,*[SRC/'targeted'/x for x in ['fd_atoms','regional_atoms','fd_lineages','region_crops']]]

def prefix_records(path,size):
    with path.open('rb') as f:
        while f.tell()<size:
            line=f.readline();assert f.tell()<=size
            yield json.loads(line)
        assert f.tell()==size

def window(cell):
    r,c=divmod(int(cell),8)
    return sum(1<<(i*8+j) for i in range(max(0,r-1),min(8,r+2)) for j in range(max(0,c-1),min(8,c+2)))

def square(uid):
    for store in STORES[:-1]:
        p=store/'images'/f'{uid}.jpg'
        if p.exists():
            try:
                with Image.open(p) as im:
                    return uid,im.width==im.height,str(p),im.size
            except OSError:continue
    return uid,False,None,None

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists():
        d=json.loads((OUT/'prepared.json').read_text())
        for p,h in d['products'].items():assert M.sha(p)==h
        print('all-store snapshot already prepared');return
    val=json.loads((M.OUT/'validation/mask_validation.json').read_text());assert val['pass'] and val['mask_complete_sha256']==M.sha(M.OUT/'complete.json')
    snapshots=[];whole=set()
    for store in STORES:
        for p in sorted((store/'captions').glob('arm-empty_*.jsonl')):
            size=p.stat().st_size;sha=hashlib.sha256();last=set()
            with p.open('rb') as f:
                for line in f:
                    if f.tell()>size:break
                    sha.update(line);r=json.loads(line)
                    if r.get('type')=='caption':last.add(str(r['image_uid']))
            snapshots.append(dict(path=str(p),bytes=size,sha256=sha.hexdigest(),store=store.name,family=p.stem.removeprefix('arm-empty_')))
            if store.name!='region_crops':whole.update(last)
    crops=pd.read_parquet(STORES[-1]/'sample.parquet')
    assert crops.crop_id.is_unique and (crops.image_uid==crops.crop_id).all()
    wanted=whole|set(crops.frame_uid)
    index=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
    matches=[]
    for path in sorted(index.glob('*.parquet')):
        q=pd.read_parquet(path,columns=['global_index','image_uid','source']);matches.append(q[q.image_uid.isin(wanted)])
    meta=pd.concat(matches,ignore_index=True);assert meta.image_uid.is_unique
    uidrow=dict(zip(meta.image_uid,meta.global_index));bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r');eligible=np.load(M.OUT/'eligible.npy',mmap_mode='r')
    all_e=[u for u in whole if u in uidrow and int(bits[uidrow[u]])==2**64-1]
    print('whole-caption IDs',len(whole),'all-E candidates',len(all_e),flush=True)
    admissible={};views=[]
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i,(u,ok,path,shape) in enumerate(ex.map(square,sorted(all_e)),1):
            if ok:
                key='whole:'+u;cid='exev1_w_'+u;admissible[key]=cid
                views.append(dict(image_uid=cid,original_caption_uid=u,parent_uid=u,global_index=int(uidrow[u]),kind='whole',footprint_hex='ffffffffffffffff',source_path=path))
            if i%10000==0:print('whole-view footprint checks',i,'/',len(all_e),flush=True)
    parent_audit=json.loads((STORES[-1]/'frames_full/identity_check.json').read_text());crop_audit=json.loads((STORES[-1]/'crop_check.json').read_text());assert parent_audit['pass'] and crop_audit['pass']
    for r in crops.itertuples():
        if r.frame_uid not in uidrow:continue
        g=int(uidrow[r.frame_uid]);assert g==int(r.global_index) and int(r.cell)==int(r.cell_r)*8+int(r.cell_c)
        foot=window(r.cell)
        if eligible[g] and (int(bits[g])&foot)==foot:
            cid='exev1_c_'+r.crop_id;admissible['crop:'+r.crop_id]=cid
            views.append(dict(image_uid=cid,original_caption_uid=r.crop_id,parent_uid=r.frame_uid,global_index=g,kind='crop',footprint_hex=f'{foot:016x}',source_path=str(STORES[-1]/'images'/f'{r.crop_id}.jpg')))
    table=pd.DataFrame(views);assert table.image_uid.is_unique
    table.to_parquet(OUT/'views.parquet',index=False)
    (OUT/'captions').mkdir(exist_ok=True);counts={};used=set()
    # Fixed store order; later records of the same admissible view/family supersede earlier records.
    for family in sorted({s['family'] for s in snapshots}):
        last={}
        for sn in snapshots:
            if sn['family']!=family:continue
            kind='crop' if sn['store']=='region_crops' else 'whole'
            path=Path(sn['path']);digest=hashlib.sha256()
            for r in prefix_records(path,sn['bytes']):
                if r.get('type')!='caption':continue
                key=kind+':'+str(r['image_uid'])
                if key in admissible:
                    r['original_caption_uid']=r['image_uid'];r['image_uid']=admissible[key];r['exterior_evidence_store']=sn['store'];last[r['image_uid']]=r
            with path.open('rb') as f:
                remain=sn['bytes']
                while remain:
                    b=f.read(min(remain,8<<20));assert b;digest.update(b);remain-=len(b)
            assert digest.hexdigest()==sn['sha256'],'source caption prefix changed'
        dest=OUT/'captions'/f'arm-empty_{family}.jsonl'
        with dest.open('w') as f:
            for uid,r in sorted(last.items()):f.write(json.dumps(r)+'\n');used.add(uid)
        counts[family]=len(last);print('frozen',family,len(last),flush=True)
    M.save(OUT/'prepared.json',dict(complete=True,raw_snapshots=snapshots,whole_caption_ids=len(whole),all_E_candidates=len(all_e),admissible_views=len(table),captioned_views=len(used),by_kind=table.groupby('kind').size().astype(int).to_dict(),by_family=counts,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC,M.OUT/'complete.json',M.OUT/'validation/mask_validation.json',STORES[-1]/'sample.parquet',STORES[-1]/'frames_full/identity_check.json',STORES[-1]/'crop_check.json']},
        products={str(p):M.sha(p) for p in [OUT/'views.parquet',*sorted((OUT/'captions').glob('*.jsonl'))]}))
    print('all-store evidence snapshot ready',len(used),flush=True)
if __name__=='__main__':main()
