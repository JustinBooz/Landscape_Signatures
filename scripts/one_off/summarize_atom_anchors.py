#!/usr/bin/env python
"""Post-hoc diagnostics of frozen atom measurements, never semantic admission."""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import index_landscape_signal as I
import global_atom_landscape as G

ROOT=G.ROOT/'anchors'
OUT=ROOT/'diagnostic_review'

def provider(source):
    return 'mapillary' if source.startswith('mapillary') else source

def main():
    receipt=json.loads((ROOT/'complete.json').read_text())
    assert I.check_receipt(ROOT/'complete.json',receipt['key'])
    d=pd.read_parquet(ROOT/'atoms.parquet');meta=json.loads((ROOT/'place_pairs.json').read_text())
    with np.load(ROOT/'place_pairs.npz') as z:values=z['values']
    assert values.shape==(len(meta),3,I.M) and np.array_equal(d.atom,np.arange(I.M))
    summary={
        'status':'Post-hoc diagnostic of completed measurements; no new admission threshold or semantic labels',
        'atoms':len(d),
        'positive_stl_and_source_gain':int(((d.stl_gain_given_source>0)&(d.source_gain_given_stl>0)).sum()),
        'median_relative_stl_gain':float(d.stl_gain_given_source.median()),
        'median_relative_source_gain':float(d.source_gain_given_stl.median()),
        'positive_omitted_source_transfer':int((d.stl_transfer_mean>0).sum()),
        'positive_transfer_and_place_gap_all_three_folds':int(((d.stl_transfer_mean>0)&(d[[f'place_repeatability_gap_fold{i}' for i in range(3)]]>0).all(axis=1)).sum()),
        'sensitivity':'Mapillary source subgroups count as one provider family here. Different provider families still do not prove independent capture.',
        'different_provider_pair_counts_per_fold':[],
        'illustrative_atoms':{}}
    a=pd.DataFrame({'atom':d.atom})
    for fold in range(3):
        take=[i for i,m in enumerate(meta) if m['fold']==fold and provider(m['source_a'])!=provider(m['source_b'])]
        summary['different_provider_pair_counts_per_fold'].append(len(take));x=values[take,2,:]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            a[f'different_provider_gap_fold{fold}']=np.nanmedian(x,axis=0)
        a[f'different_provider_pairs_fold{fold}']=np.isfinite(x).sum(axis=0)
    for atom in [2615,3496,3077,2148,31096,13760,2985]:
        r=d.set_index('atom').loc[atom];s=a.set_index('atom').loc[atom]
        summary['illustrative_atoms'][str(atom)]={
            'stl_gain':float(r.stl_gain_given_source),'source_gain':float(r.source_gain_given_stl),
            'transfer':float(r.stl_transfer_mean),'original_place_gap_test':float(r.place_repeatability_gap_fold2),
            'original_supported_pairs_test':int(r.supported_source_pairs_fold2),
            'different_provider_gap_test':float(s.different_provider_gap_fold2) if np.isfinite(s.different_provider_gap_fold2) else None,
            'different_provider_supported_pairs_test':int(s.different_provider_pairs_fold2)}
    OUT.mkdir(exist_ok=True)
    existing=OUT/'summary.json'
    if existing.exists():assert json.loads(existing.read_text())==summary,'diagnostic reproduction changed'
    I.atomic_json(existing,summary)
    a.to_parquet(OUT/'different_provider_sensitivity.parquet',index=False)
    dependencies=[I.ident(__file__,True),I.ident(ROOT/'complete.json',True)]
    I.receipt(OUT/'numeric.done.json',I.digest(dependencies),[existing,OUT/'different_provider_sensitivity.parquet'],
              scope=summary['status'])
    print(json.dumps({'status':'PASS; exact diagnostic reproduction','atoms':len(d),'provider_pairs':summary['different_provider_pair_counts_per_fold']}))

if __name__=='__main__':main()
