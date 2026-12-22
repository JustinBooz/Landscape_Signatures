#!/usr/bin/env python3
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import sys,json,time
import numpy as np
import torch
from human_study_image_inventory_nominees_20261014 import ROOT,OUT,DATA,NAT,save,sha
sys.path.insert(0,str(ROOT/'graph_pipeline'))
from study_panel_selector_20261010 import instrument,geo_at
from human_study_reselection_context_20261013 import RELEASE,MODEL

def main():
 ids=np.array(json.loads((OUT/'REVIEWED_OPTION_IDS.json').read_text()));allids=np.load(DATA/'capture_id.npy');ix=np.searchsorted(allids,ids);assert np.array_equal(allids[ix],ids);xy=np.load(DATA/'xy.npy')[ix];cached=np.load(DATA/'geographic8.npy')[ix]
 final=json.loads((RELEASE/'production/final.json').read_text());item=final['models'][MODEL];state=item['axes']['state'];expected=item['two_component']['state_two_component']['sha256'];assert sha(state)==expected
 with np.load(NAT/'geo_basis.npz') as z:basis={k:z[k] for k in ['c','U']}
 torch.set_num_threads(2);torch.set_num_interop_threads(1);inst=instrument();values=[]
 with torch.no_grad():
  for start in range(0,len(ids),16):values.append(geo_at(xy[start:start+16],inst,basis))
 values=np.concatenate(values);error=float(np.max(abs(values-cached)));assert error<.002;np.save(DATA/'reviewed_geographic8_exact.npy',values)
 save(OUT/'REVIEWED_GEOGRAPHY.json',dict(complete=True,capture_ids=ids.tolist(),state_sha256=expected,exact_coordinates=True,max_cached_error=error,tolerance=.002,path=str(DATA/'reviewed_geographic8_exact.npy'),sha256=sha(DATA/'reviewed_geographic8_exact.npy'),model_fit=False,gpu=False))
if __name__=='__main__':main()
