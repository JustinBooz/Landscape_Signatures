#!/usr/bin/env python3
"""Attach available frozen corpus-parent scores without claiming new-image pixel identity."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path('/home/jubooz/landscape_signatures')
REL=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
INV=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1'
OUT=Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/temporal_model_links')
OUT.mkdir(parents=True,exist_ok=True)
links=pd.read_parquet(INV/'endpoint_corpus_links.parquet');wanted=set(links.loc[links.corpus_parent_matched,'capture_id'].astype(int))
manifest=json.loads((REL/'release/scores.json').read_text());values={}
for f in manifest['capture_shards']:
 z=np.load(f);idx=np.flatnonzero(np.isin(z['capture_id'],list(wanted)))
 if len(idx):
  x=np.load(str(z['mean_path']),mmap_mode='r')
  for i in idx:values[int(z['capture_id'][i])]=np.array(x[i],copy=True)
ids=np.array(sorted(values));assert set(ids)==wanted
scores=np.stack([values[i] for i in ids]);assert scores.shape==(len(wanted),manifest['axes']) and np.isfinite(scores).all()
np.savez(OUT/'corpus_parent_scores.npz',capture_id=ids,scores=scores)
links['frozen_corpus_parent_score_available']=links.capture_id.isin(ids)
links['model_values_status']=np.where(links.frozen_corpus_parent_score_available,'frozen corpus-parent capture mean available; endpoint pixel revision remains unverified','requires canonical image processing and scoring')
links.to_parquet(OUT/'endpoint_model_links.parquet',index=False)
receipt={'model':manifest['model'],'scores_manifest_sha256':hashlib.sha256((REL/'release/scores.json').read_bytes()).hexdigest(),'matched_corpus_parents':len(ids),'axes':manifest['axes'],'endpoint_images_newly_scored':0,'temporal_change_scores_available':False,'qualification':'Exact parent/capture identity, not certified endpoint pixels. Neither nearest images nor geographic predictions substitute for missing 2026 visual scores.'}
(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
