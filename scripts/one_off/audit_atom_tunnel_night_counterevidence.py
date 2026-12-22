#!/usr/bin/env python3
"""Whole-dictionary measured tunnel/night evidence without re-tiering atoms."""
import json,re
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import ROOT,sha

GP=ROOT/'graph_pipeline'
ATOMS=GP/'outputs_v2_7b/landscape_content_separation_20260923/evidence_synthesis/atoms.parquet'
TRACE=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso/partial_external_atom_trace'
SPEC=ROOT/'v2/atom_tunnel_night_counterevidence_20260924.md'
OUT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples'
FAMILIES={'tunnel':re.compile(r'\btunnels?\b'),
          'night':re.compile(r'\bnight(?:time|-time)?\b|\bdarkness\b')}
MODELS=['gemma4','molmo2'];ROUTES=['mapillary_expansion','mapillary_sequence']

def parse_terms(value):
    if value is None or (isinstance(value,float) and np.isnan(value)):return []
    rows=json.loads(value) if isinstance(value,str) else value
    assert isinstance(rows,list)
    out=[]
    for row in rows:
        assert len(row)>=5
        out.append(dict(term=str(row[0]).lower(),score=float(row[1]),images=int(row[3]),creators=int(row[4])))
    return out

def classify(row):
    records=[];flags={family:False for family in FAMILIES}
    for family,pattern in FAMILIES.items():
        for route in ROUTES:
            found={}
            for model in MODELS:
                col=f'terms_pos_{model}_{route}'
                hits=[x for x in parse_terms(row[col]) if pattern.search(x['term'])]
                supported=[x for x in hits if x['images']>=30 and x['creators']>=3]
                found[model]=supported
                records.append(dict(atom=int(row['atom']),tier=row['tier'],family=family,route=route,
                                    model=model,matching=len(hits),supported=len(supported),
                                    terms=json.dumps(supported,sort_keys=True)))
            flags[family] |= bool(found['gemma4'] and found['molmo2'])
    return flags,records

def battery():
    def pack(term,images=40,creators=4):return json.dumps([[term,.3,.2,images,creators]])
    blank={f'terms_pos_{m}_{r}':'[]' for m in MODELS for r in ROUTES}
    row=dict(atom=1,tier='landscape-consistent',**blank)
    row['terms_pos_gemma4_mapillary_expansion']=pack('tunnel ceiling')
    row['terms_pos_molmo2_mapillary_sequence']=pack('long dark tunnel')
    assert not classify(row)[0]['tunnel'] # Different routes cannot combine.
    row['terms_pos_molmo2_mapillary_expansion']=pack('long dark tunnel',29)
    assert not classify(row)[0]['tunnel']
    row['terms_pos_molmo2_mapillary_expansion']=pack('long dark tunnel',30,2)
    assert not classify(row)[0]['tunnel']
    row['terms_pos_molmo2_mapillary_expansion']=pack('long dark tunnel',30,3)
    flags,records=classify(row);assert flags['tunnel'] and not flags['night'] and len(records)==8
    row['terms_pos_gemma4_mapillary_expansion']=pack('night-time drive')
    row['terms_pos_molmo2_mapillary_expansion']=pack('nighttime')
    assert classify(row)[0]['night']
    assert parse_terms(None)==[] and parse_terms('[]')==[]
    d=np.array([1.,-2.,3.]);mask=np.array([True,True,False])
    assert d[mask].sum()==-1 and np.abs(d[mask]).sum()==3
    return dict(same_route='pass',both_models='pass',image_creator_support='pass',
                literal_phrases='pass',missing_lists='pass',signed_absolute='pass')

def main():
    checks=battery();df=pd.read_parquet(ATOMS).sort_values('atom').reset_index(drop=True)
    assert len(df)==32768 and np.array_equal(df.atom.to_numpy(),np.arange(32768))
    rows=[];flags=[]
    for row in df.to_dict('records'):
        f,r=classify(row);rows.extend(r);flags.append(dict(atom=int(row['atom']),tier=row['tier'],
                                                  tunnel_both_same_route=f['tunnel'],night_both_same_route=f['night']))
    flag=pd.DataFrame(flags);detail=pd.DataFrame(rows)
    assert flag.tier.equals(df.tier)
    OUT.mkdir(exist_ok=True,parents=True)
    flag.to_parquet(OUT/'atoms.parquet',index=False);detail.to_parquet(OUT/'terms.parquet',index=False)
    z=np.load(TRACE/'pole_atom_differences.npy');assert z.shape==(8,32768)
    trace=json.loads((TRACE/'report.json').read_text());assert trace['provisional']
    summaries=[]
    for axis,d in enumerate(z):
        for family in FAMILIES:
            mask=flag[f'{family}_both_same_route'].to_numpy(bool)
            summaries.append(dict(axis_0based=axis,family=family,flagged_atoms=int(mask.sum()),
                                  signed_contribution=float(d[mask].sum()),absolute_contribution=float(np.abs(d[mask]).sum()),
                                  total_signed=float(d.sum()),total_absolute=float(np.abs(d).sum()),
                                  landscape_tier_flagged=int((mask&flag.tier.eq('landscape-consistent').to_numpy()).sum())))
    pd.DataFrame(summaries).to_parquet(OUT/'selected_axis_contributions.parquet',index=False)
    counts=flag.groupby('tier')[['tunnel_both_same_route','night_both_same_route']].agg(['sum','count'])
    report=dict(complete=True,checks=checks,rows=len(df),
                tier_counts={str(k):{'n':int(len(g)),'tunnel':int(g.tunnel_both_same_route.sum()),
                                     'night':int(g.night_both_same_route.sum())} for k,g in flag.groupby('tier')},
                products={n:sha(OUT/n) for n in ['atoms.parquet','terms.parquet','selected_axis_contributions.parquet']},
                inputs={str(p):sha(p) for p in [ATOMS,TRACE/'report.json',TRACE/'pole_atom_differences.npy',SPEC,Path(__file__)]},
                scope='Descriptive all-atom caption counterevidence, top-10 truncated; no retiering, image classification or automatic exclusion.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['tier_counts'],indent=2),flush=True)

if __name__=='__main__':main()
