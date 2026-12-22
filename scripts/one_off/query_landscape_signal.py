#!/usr/bin/env python
"""Rank a region atom within explicit source/STL filters; keep one best image per place.

This is a review query, not a landscape-eligibility classifier or attention allow-list.
Works on verified completed shards of a partial or completed full-corpus index.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from index_landscape_signal import OUT, check_receipt, atomic_json


def rank_rows(rows,limit,per_place=True):
    rows=rows.sort_values(['activation','global_index'],ascending=[False,True],kind='stable')
    if per_place: rows=rows.drop_duplicates('cell_id')
    return rows.head(limit)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--index',type=Path,default=OUT)
    ap.add_argument('--atom',type=int,required=True);ap.add_argument('--source');ap.add_argument('--stl',type=int)
    ap.add_argument('--top',type=int,default=30);ap.add_argument('--allow-same-place',action='store_true')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert a.top>0
    fixture=pd.DataFrame({'global_index':[2,1,0],'activation':[2.,2.,1.],'cell_id':[648518400565313553,648518400565313553,792633673735209411]})
    assert rank_rows(fixture,2).global_index.tolist()==[1,0]
    catalog=pd.read_parquet(a.index/'region_catalog.parquet');c=catalog[catalog.atom==a.atom]
    assert len(c)==1 and c.iloc[0].localized_in_this_generation,'atom not localized in this generation'
    metadata=ds.dataset(a.index/'metadata',format='parquet')
    flt=None
    if a.source: flt=ds.field('source')==a.source
    if a.stl is not None:
        s=ds.field('stl_type')==a.stl;flt=s if flt is None else flt&s
    pop=metadata.to_table(columns=['global_index','cell_id'],filter=flt).to_pandas()
    all_rows=json.loads((a.index/'prepare.done.json').read_text())['frames']
    cell_by_row=np.full(all_rows,-1,np.int64)
    cell_by_row[pop.global_index.to_numpy()]=pop.cell_id.to_numpy()
    best=pd.DataFrame(columns=['global_index','cell_id','activation','peak','region_bits'])
    parts=[];covered=0
    for done in sorted((a.index/'parts').glob('*.done.json')):
        receipt=json.loads(done.read_text());check_receipt(done,receipt['key'])
        part=done.with_name(done.name.removesuffix('.done.json')+'.regions.npz')
        with np.load(part) as z:
            hit=z['atom']==a.atom;gi=z['global_index'];covered+=len(gi)
            ids=gi[z['frame'][hit]];keep=cell_by_row[ids]>=0
            ids=ids[keep]
            if len(ids):
                block=pd.DataFrame({'global_index':ids,'cell_id':cell_by_row[ids],
                    'activation':z['maximum'][hit][keep].astype(float),'peak':z['peak'][hit][keep],
                    'region_bits':z['region_bits'][hit][keep]})
                # At most top K places from previous shards can belong to the global top K.
                best=rank_rows(pd.concat([best,block],ignore_index=True),a.top,not a.allow_same_place)
        parts.append(str(done))
    if len(best):
        details=metadata.to_table(filter=ds.field('global_index').isin(best.global_index.astype(int).tolist())).to_pandas()
        best=best.merge(details,on=['global_index','cell_id'],validate='one_to_one')
        best=rank_rows(best,a.top,not a.allow_same_place)
        # Export bitsets as decimal strings so JSON consumers cannot lose uint64 precision.
        best['region_bits']=best.region_bits.map(lambda x:str(int(x)))
        best['cell_id']=best.cell_id.map(lambda x:str(int(x)))
    records=json.loads(best.to_json(orient='records'))
    words=list(c.iloc[0].ranked_terms)
    result={'status':'review candidates, not an attention selector','index_complete':(a.index/'complete.json').exists(),
            'indexed_frames_queried':covered,'region_config':'lattice8_vitl_m32768_k64_s0_conv',
            'region_atom':a.atom,'dinotxt_ranked_words':words,'source_filter':a.source,'stl_filter':a.stl,
            'one_per_place':not a.allow_same_place,'sort':'activation descending, native row ascending for ties',
            'records':records}
    atomic_json(a.output,result);print(json.dumps({'rows':len(records),'covered':covered,'output':str(a.output)}))

if __name__=='__main__':main()
