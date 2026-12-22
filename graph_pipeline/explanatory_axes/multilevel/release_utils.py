"""Frozen instrument loading and resumable confirmation access."""
import json
from pathlib import Path
import numpy as np
import torch
from . import model as M
from .store import require

def bundle(store):
    receipt=store.verify('production_fit')
    require(receipt.get('extra',{}).get('claims_freeze_sha256'),'No frozen model/axis/claim bundle')
    return json.loads((store.out/'production'/'final.json').read_text())

def instrument(store,key,device='cpu'):
    item=bundle(store)['models'][key]
    state,_,_=M.load_checkpoint(item['axes']['state'],device=device)
    with np.load(item['axes']['axes']) as a:
        V=torch.as_tensor(a['scene_V'],dtype=torch.float64,device=device)
        mean=torch.as_tensor(a['scene_mean'],dtype=torch.float64,device=device)
        scale=np.array(a['scene_scale'])
    return state,V,mean,scale,item

def open_confirmation(store,block,stage):
    marker=store.test_read/f'{block}.json'
    if marker.exists():
        rec=json.loads(marker.read_text());frozen=store.verify('production_fit')['extra']['claims_freeze_sha256']
        require(rec['stage']==stage and rec['claims_freeze_sha256']==frozen,'Different confirmation already opened this block')
        return marker  # checkpoint continuation of the same frozen analysis, never a new selection
    return store.open_test_block(block,stage)
