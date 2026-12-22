#!/usr/bin/env python
"""Verify and assemble all eight completed full-dictionary support comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from replicate_atom_geography import identity, generation_key, atomic_json, verify_products, ROOT, SPEC, REPO

OUT=ROOT/'all_atom_support'
CODE=REPO/'scripts/one_off/audit_all_atom_geographic_support.py'
REG=REPO/'v2/atom_evidence_extension_prereg.md'
SEASONS=['DJF','MAM','JJA','SON']


def main():
    inputs=[identity(CODE),identity(REG),identity(__file__)]
    products=[];summary=[]
    for s,season in enumerate(SEASONS):
        fr=ROOT/f'fields/{season}.complete.json'
        for c in (1,3):
            tag=f's{s}-c{c}-b0'
            key_paths=[CODE,REG,ROOT/'metadata/complete.json',ROOT/'pairs/complete.json',fr,
                ROOT/f'scores/{tag}.complete.json',ROOT/'panel_support_audit/complete.json']
            key=generation_key(*key_paths)
            parts=[]
            for rp in sorted((OUT/'production'/tag).glob('*.complete.json')):
                r=verify_products(rp);assert r['key']==key,'Stale block '+str(rp)
                assert len(r['outputs'])==1
                d=pd.read_parquet(r['outputs'][0]['path'])
                assert np.array_equal(d.atom,np.arange(r['atom_start'],r['atom_stop']))
                assert d.season.eq(season).all() and d.minimum_creators_each_half.eq(c).all()
                parts.append(d);inputs.append(identity(rp))
            assert parts,'Missing '+tag
            full=pd.concat(parts,ignore_index=True).sort_values('atom').reset_index(drop=True)
            assert np.array_equal(full.atom,np.arange(32768)),'Incomplete/overlapping atoms '+tag
            path=OUT/f'{tag}.parquet';tmp=path.with_suffix('.tmp.parquet')
            full.to_parquet(tmp,index=False);tmp.replace(path);products.append(identity(path))
            for k in ('top_cell_incident_share','center_mass_concentration_index','endpoint_mass_concentration_index'):
                assert np.array_equal(full[k].isna(),full.absolute_mass.eq(0))
            assert (full.endpoint_active_both<=full.endpoint_cells).all()
            assert (full.endpoint_active_either+full.endpoint_observed_zero_both==full.endpoint_cells).all()
            item=dict(tag=tag,season=season,creators_each_half=c,atoms=len(full),
                comparison_cells=int(full.endpoint_cells.iloc[0]),
                atoms_with_defined_mass=int(full.absolute_mass.gt(0).sum()),
                top_cell_incident_share_quantiles={str(q):float(v) for q,v in full.top_cell_incident_share.quantile([0,.25,.5,.75,.9,1]).items()},
                standing='Descriptive support distribution, not landscape or significance counts.')
            summary.append(item);inputs.extend(identity(p) for p in key_paths)
    record=dict(complete=True,comparisons=8,atoms_per_comparison=32768,records=262144,
        summaries=summary,inputs=list({x['path']:x for x in inputs}.values()),outputs=products,
        scope='All atoms; all seasons; frozen 1–5km c>=1/c>=3 designs. No new selection or semantic admission.')
    atomic_json(OUT/'complete.json',record)
    print(json.dumps(dict(complete=True,comparisons=8,records=262144,output=str(OUT/'complete.json'))))


if __name__=='__main__':main()
