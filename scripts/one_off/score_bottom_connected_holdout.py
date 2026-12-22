#!/usr/bin/env python3
"""Pinned segmenter and unchanged apparatus cue on source-balanced holdout."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import probe_bottom_connected_apparatus as C
import probe_mixed_atom_segmenter as S

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/bottom_connected_holdout'
SEG = BASE / 'segmenter'
OUT = BASE / 'candidate'
SPEC = ROOT / 'v2/bottom_connected_holdout_audit_20260925.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


def battery():
    seg=np.zeros((224,224),np.uint8);seg[-30:]=55
    mask,coverage,supp,uncertain,parts=C.candidate(seg)
    assert len(parts)==1 and supp.sum()==8 and not uncertain.any()
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),Path(C.__file__))}))
    print('holdout apparatus scoring battery PASS 3')


def segment():
    assert json.loads((BASE/'render_complete.json').read_text())['complete']
    selected=pd.read_parquet(BASE/'selected.parquet')
    assert len(selected)==96 and selected.image_uid.is_unique
    rendered=json.loads((BASE/'render_complete.json').read_text())
    original={x['image_uid']:x for x in rendered['original_photo_provenance']}
    import torch
    import transformers
    from transformers import AutoImageProcessor,Mask2FormerForUniversalSegmentation
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    device='cuda:0'
    proc=AutoImageProcessor.from_pretrained(str(S.SNAPSHOT),local_files_only=True)
    model=Mask2FormerForUniversalSegmentation.from_pretrained(
        str(S.SNAPSHOT),local_files_only=True).eval().to(device)
    model_id=dict(snapshot=str(S.SNAPSHOT),
        config_sha256=sha(S.SNAPSHOT/'config.json'),
        processor_sha256=sha(S.SNAPSHOT/'preprocessor_config.json'),
        weights_sha256=sha(S.SNAPSHOT/'model.safetensors'),
        torch=torch.__version__,transformers=transformers.__version__)
    assert model_id==json.loads((S.OUT/'complete.json').read_text())['model']
    maps=SEG/'maps';receipts=SEG/'receipts'
    maps.mkdir(parents=True,exist_ok=True);receipts.mkdir(exist_ok=True)
    for row in selected.itertuples():
        img=BASE/'images'/f'{row.image_uid}.jpg'
        assert sha(img)==original[row.image_uid]['review_sha256']
        target=maps/f'{row.image_uid}.npy';receipt=receipts/f'{row.image_uid}.json'
        if receipt.exists():
            d=json.loads(receipt.read_text())
            assert d['image_sha256']==sha(img) and d['map_sha256']==sha(target)
            assert d['model']==model_id
            continue
        with Image.open(img) as im:picture=im.convert('RGB')
        with torch.inference_mode():
            inp=proc(images=[picture],return_tensors='pt').to(device)
            out=model(**inp)
            segmap=proc.post_process_semantic_segmentation(
                out,target_sizes=[(224,224)])[0].cpu().numpy().astype(np.uint8)
        assert segmap.shape==(224,224) and segmap.max()<65
        np.save(target,segmap)
        write_json(receipt,dict(image_uid=row.image_uid,
            global_index=int(row.global_index),image_sha256=sha(img),
            map_sha256=sha(target),model=model_id))
        print('holdout segmented',row.image_uid,flush=True)
    done=dict(complete=True,photos=96,model=model_id,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),BASE/'render_complete.json',
            BASE/'selected.parquet',S.OUT/'complete.json')},
        scope='Pinned imported segmenter maps on disjoint source-balanced photos')
    write_json(SEG/'complete.json',done)
    print('holdout segmentation complete',flush=True)


def evaluate():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__),Path(C.__file__))}
    assert json.loads((SEG/'complete.json').read_text())['complete']
    selected=pd.read_parquet(BASE/'selected.parquet')
    rows=[];products={}
    OUT.mkdir(exist_ok=True)
    for source,group in selected.groupby('source'):
        group=group.sort_values('hash_rank')
        canvas=Image.new('RGB',(4*224,3*246),'white')
        for j,row in enumerate(group.itertuples()):
            segmap=np.load(SEG/'maps'/f'{row.image_uid}.npy')
            mask,coverage,supp,uncertain,components=C.candidate(segmap)
            rows.append(dict(global_index=int(row.global_index),image_uid=row.image_uid,
                source=source,candidate_components=len(components),
                candidate_pixel_fraction=float(mask.mean()),
                suppressed_cells=int(supp.sum()),uncertain_cells=int(uncertain.sum()),
                coverage=coverage.astype(np.float16).tolist()))
            with Image.open(BASE/'images'/f'{row.image_uid}.jpg') as im:
                card=C.render(im,mask,supp,uncertain,row)
            canvas.paste(card,((j%4)*224,(j//4)*246))
        name=f'{source}.jpg';canvas.save(OUT/name,quality=94)
        products[name]=sha(OUT/name)
    d=pd.DataFrame(rows).sort_values(['source','global_index'])
    assert len(d)==96 and d.global_index.is_unique
    d.to_parquet(OUT/'per_image.parquet',index=False)
    summary=d.groupby('source').agg(n=('global_index','size'),
        candidate_photos=('candidate_components',lambda x:int((x>0).sum())),
        suppressed_cells=('suppressed_cells','sum'),
        uncertain_cells=('uncertain_cells','sum')).reset_index()
    assert summary.n.eq(12).all()
    summary.to_csv(OUT/'source_summary.csv',index=False)
    products.update({p:sha(OUT/p) for p in ('per_image.parquet','source_summary.csv')})
    done=dict(complete=True,photos=96,sources=8,
        candidate_photos=int(d.candidate_components.gt(0).sum()),
        suppressed_cells=int(d.suppressed_cells.sum()),
        uncertain_cells=int(d.uncertain_cells.sum()),
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),Path(C.__file__),
            BASE/'selected.parquet',SEG/'complete.json')},
        products=products,
        scope='Unreviewed disjoint source-balanced candidate masks; no adopted exclusion')
    write_json(OUT/'complete.json',done)
    print(json.dumps({k:v for k,v in done.items() if k not in ('inputs','products')},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','segment','evaluate')
    {'battery':battery,'segment':segment,'evaluate':evaluate}[sys.argv[1]]()
