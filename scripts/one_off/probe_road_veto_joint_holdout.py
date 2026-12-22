#!/usr/bin/env python3
"""Pinned semantic-road veto probe on exact joint-holdout photos."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
from probe_mixed_atom_segmenter import SNAPSHOT

BASE=ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
SCORES=BASE/'joint_nuisance_evaluation/cells.parquet'
OUT=BASE/'road_veto_probe'
SPEC=ROOT/'v2/road_veto_joint_holdout_probe_20260925.md'
IDS=(13,63,64)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


def fractions(seg):
    assert seg.shape==(224,224) and np.issubdtype(seg.dtype,np.integer)
    return np.stack([(seg==i).reshape(8,28,8,28).mean(axis=(1,3)).ravel()
                     for i in IDS],axis=1)


def battery():
    a=np.zeros((224,224),np.uint8)
    a[:28,:28]=13;a[-28:,-28:]=64
    v=fractions(a)
    assert v.shape==(64,3) and v[0,0]==1 and v[63,2]==1 and v[:,0].sum()==1
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('road veto probe battery PASS 3')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    scores_receipt=json.loads((BASE/'joint_nuisance_evaluation/complete.json').read_text())
    assert scores_receipt['complete'] and scores_receipt['products']['cells.parquet']==sha(SCORES)
    rendering=json.loads((BASE/'render_complete.json').read_text())
    assert rendering['complete'] and rendering['photos']==96
    proof={r['image_uid']:r for r in rendering['original_photo_provenance']}
    assert len(proof)==96
    import torch
    import transformers
    from transformers import AutoImageProcessor,Mask2FormerForUniversalSegmentation
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    model_id=dict(snapshot=str(SNAPSHOT),
        config_sha256=sha(SNAPSHOT/'config.json'),
        processor_sha256=sha(SNAPSHOT/'preprocessor_config.json'),
        weights_sha256=sha(SNAPSHOT/'model.safetensors'),
        torch=torch.__version__,transformers=transformers.__version__,use_fast=False)
    processor=AutoImageProcessor.from_pretrained(str(SNAPSHOT),local_files_only=True,
                                                 use_fast=False)
    model=Mask2FormerForUniversalSegmentation.from_pretrained(
        str(SNAPSHOT),local_files_only=True).eval().to('cuda:0')
    assert [model.config.id2label[i] for i in IDS]==['Road','Car Mount','Ego Vehicle']
    selected=pd.read_parquet(BASE/'selected.parquet')
    maps=OUT/'maps';maps.mkdir(exist_ok=True)
    receipts=OUT/'receipts';receipts.mkdir(exist_ok=True)
    for k,row in enumerate(selected.itertuples(),1):
        image=BASE/'images'/f'{row.image_uid}.jpg'
        assert sha(image)==proof[row.image_uid]['review_sha256']
        target=maps/f'{row.image_uid}.npy'
        receipt=receipts/f'{row.image_uid}.json'
        if receipt.exists():
            r=json.loads(receipt.read_text())
            assert r['image_sha256']==sha(image) and r['model']==model_id
            assert r['map_sha256']==sha(target)
            continue
        with Image.open(image) as im:picture=im.convert('RGB')
        with torch.inference_mode():
            inp=processor(images=[picture],return_tensors='pt').to('cuda:0')
            out=model(**inp)
            seg=processor.post_process_semantic_segmentation(
                out,target_sizes=[(224,224)])[0].cpu().numpy().astype(np.uint8)
        assert seg.shape==(224,224) and seg.max()<65
        np.save(target,seg)
        atomic_json(receipt,dict(global_index=int(row.global_index),image_uid=row.image_uid,
            image_sha256=sha(image),map_sha256=sha(target),model=model_id))
        if k%12==0:print('segmented',k,'/96',flush=True)
    d=pd.read_parquet(SCORES)
    parts=[]
    for row in selected.itertuples():
        seg=np.load(maps/f'{row.image_uid}.npy')
        fr=fractions(seg)
        parts.append(pd.DataFrame(dict(global_index=int(row.global_index),cell=np.arange(64),
            road_fraction=fr[:,0],car_mount_fraction=fr[:,1],ego_vehicle_fraction=fr[:,2])))
    f=pd.concat(parts,ignore_index=True)
    d=d.merge(f,on=['global_index','cell'],validate='one_to_one')
    assert len(d)==6144
    labels=d.groupby('global_index').visual_label.agg(lambda q:set(q))
    d['scene_type']=d.global_index.map(lambda g:'all_E' if labels[g]=={'E'} else
        ('no_E' if 'E' not in labels[g] else ('mixed' if 'C' in labels[g] else 'E_U')))
    proposal=d.joint_nuisance.ge(.20)&d.below_image_median_landscape
    curves=[]
    for veto in (0.,.5,.8):
        flag=proposal&d.road_fraction.lt(veto) if veto else proposal
        for (src,scene,label),q in d.assign(flag=flag).groupby(['source','scene_type','visual_label']):
            curves.append(dict(road_veto_threshold=veto,source=src,scene_type=scene,
                visual_label=label,cells=len(q),suppress=int(q.flag.sum())))
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT/'cells.parquet',index=False)
    pd.DataFrame(curves).to_csv(OUT/'curve.csv',index=False)
    result=dict(complete=True,photos=96,cells=6144,model=model_id,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),SCORES,
            BASE/'render_complete.json',BASE/'selected.parquet')},
        products={name:sha(OUT/name) for name in ('cells.parquet','curve.csv')},
        scope='Post-result imported-road-class preservation probe; road class is neither visual truth nor primary mask.')
    atomic_json(OUT/'complete.json',result)
    print(pd.DataFrame(curves).groupby(['road_veto_threshold','scene_type','visual_label'])
          [['suppress','cells']].sum().to_string())


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
