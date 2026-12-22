#!/usr/bin/env python3
"""Render eight saved F3-L iso directions on genuinely unused caption images."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import render_common_axis_pilot as R
from common_caption_control_diagnostic import ROOT,P,sha
from score_f3_landscape_panel import BASE,identity,scores

SPEC=ROOT/'v2/f3_partial_external_photographs_20260924.md'

def main():
    fit=BASE/'iso';assert not (fit/'complete.json').exists()
    ext=fit/'partial_external_caption_preview';er=json.loads((ext/'preview.json').read_text())
    diag=fit/'partial_external_source_diagnostic';dr=json.loads((diag/'diagnostic.json').read_text())
    assert er['provisional'] and dr['provisional']
    for n,h in er['products'].items():assert sha(ext/n)==h
    for n,h in dr['products'].items():assert sha(diag/n)==h
    previous=pd.read_parquet(P/'pool.parquet');train=previous[previous.fold.isin([0,1])].copy()
    external=pd.read_parquet(ext/'panel.parquet');assert not set(train.image_uid)&set(external.image_uid)
    assert not set(previous.image_uid)&set(external.image_uid)
    source=ROOT/'graph_pipeline/outputs_v2_vitl_iso/embeddings_normed.mmap'
    prep=json.loads((BASE/'prepared.json').read_text());assert identity(source)==prep['large_inputs'][str(source)]
    with np.load(fit/'iso_axes.npz') as z:mu=z['mean'];basis=z['basis'][:,:8]
    mm=np.memmap(source,mode='r',dtype=np.float16,shape=(16576564,1024))
    rr=train.native_7b_row.to_numpy(np.int64);ts=np.empty((len(rr),8),np.float32)
    for start in range(0,len(rr),1024):
        sl=slice(start,start+1024);ts[sl]=scores(np.asarray(mm[rr[sl]],np.float32),mu,basis)
    es=np.load(diag/'scores.npy');assert len(es)==len(external) and np.isfinite(es).all()
    cells=np.load(ROOT/'v2/partition/frame_cell.npy',mmap_mode='r')
    external['native_7b_row']=external.global_index.astype(np.int64)
    external['fold']=2
    external['adaptive_cell']=np.asarray(cells[external.global_index.to_numpy(np.int64)],np.int64)
    assert (external.adaptive_cell>=0).all()
    pool=pd.concat([train[['image_uid','source','adaptive_cell','fold','native_7b_row']],
                    external[['image_uid','source','adaptive_cell','fold','native_7b_row']]],ignore_index=True)
    allscores=np.concatenate([ts,es],axis=0);assert np.isfinite(allscores).all()
    out=fit/'partial_external_photographs';stage=out/'inputs';stage.mkdir(exist_ok=True,parents=True)
    frame='F3L_partial_iso';pool_path=stage/'pool.parquet';score_path=stage/f'{frame}.npy'
    if pool_path.exists():assert pd.read_parquet(pool_path).equals(pool)
    else:pool.to_parquet(pool_path,index=False)
    if score_path.exists():assert np.array_equal(np.load(score_path),allscores)
    else:np.save(score_path,allscores)
    (stage/'complete.json').write_text(json.dumps(dict(products={n:sha(stage/n) for n in ['pool.parquet',f'{frame}.npy']},
                                                  external_preview_sha256=sha(ext/'preview.json'),source_diagnostic_sha256=sha(diag/'diagnostic.json'),
                                                  basis_sha256=sha(fit/'iso_axes.npz')),indent=2)+'\n')
    R.P=stage;R.OUT=out;R.CONFIG=[(frame,i) for i in range(8)];R.SPEC=SPEC
    R.INTRO='Provisional F3-L iso directions 1–8, saved before report serialization failed. Training thresholds come from older folds 0/1; all displayed photographs are external to F3-L discovery and prior review. Numeric checks do not certify landscape meaning.'
    sys.argv=['renderer']+(['--prepare-only'] if '--prepare-only' in sys.argv else [])
    R.main()
    if (out/'complete.json').exists():
        (out/'adapter_provenance.json').write_text(json.dumps(dict(provisional=True,
            renderer_sha256=sha(R.__file__),adapter_sha256=sha(__file__),spec_sha256=sha(SPEC),
            stage_sha256=sha(stage/'complete.json'),selection_sha256=sha(out/'selection.parquet'),
            external_panel_sha256=sha(ext/'panel.parquet')),indent=2)+'\n')

if __name__=='__main__':main()
