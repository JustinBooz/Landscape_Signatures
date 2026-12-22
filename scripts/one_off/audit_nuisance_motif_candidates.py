#!/usr/bin/env python3
"""Fixed literal caption-family candidate flags; no semantic re-tiering."""
import json,re
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import ROOT,sha
from audit_atom_tunnel_night_counterevidence import parse_terms

GP=ROOT/'graph_pipeline'
ATOMS=GP/'outputs_v2_7b/landscape_content_separation_20260923/evidence_synthesis/atoms.parquet'
TUNNEL=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/atoms.parquet'
SPEC=ROOT/'v2/nuisance_motif_candidate_audit_20260924.md'
OUT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/nuisance_motif_candidates'
MODELS=('gemma4','molmo2');ROUTES=('mapillary_expansion','mapillary_sequence')
WORDS={
    'dashboard':r'\bdashboards?\b',
    'windshield':r'\b(?:windshields?|windscreens?)\b',
    'wiper':r'\bwipers?\b',
    'helmet':r'\bhelmets?\b',
    'watermark':r'\bwatermarks?\b',
    'glare':r'\bglare\b|\blens flare\b',
    'reflection':r'\breflections?\b',
    'blur':r'\bblurs?\b|\bblurry\b',
    'fog':r'\bfog\b|\bfoggy\b|\bmist\b|\bmisty\b',
    'rain':r'\brain\b|\brainy\b|\braindrops?\b',
    'night':r'\bnight(?:time|-time)?\b|\bdarkness\b',
    'cloud':r'\bclouds?\b|\bcloudy\b|\bovercast\b',
    'snow':r'\bsnow\b|\bsnowy\b|\bsnowbank\b|\bwinter\b',
    'tunnel_control':r'\btunnels?\b',
}
PAT={k:re.compile(v) for k,v in WORDS.items()}

def flags_for_row(row):
    found=set();evidence=[]
    for route in ROUTES:
        by_model={}
        for model in MODELS:
            terms=[t for t in parse_terms(row[f'terms_pos_{model}_{route}']) if t['images']>=30 and t['creators']>=3]
            hit={family:[t for t in terms if pat.search(t['term'])] for family,pat in PAT.items()}
            by_model[model]={k for k,v in hit.items() if v}
            for k,v in hit.items():
                if v:evidence.append(dict(atom=int(row['atom']),tier=row['tier'],family=k,route=route,
                    model=model,terms=json.dumps(v,sort_keys=True)))
        found|=by_model['gemma4']&by_model['molmo2']
    return found,evidence

def battery():
    def p(t,n=40,c=4):return json.dumps([[t,.3,.2,n,c]])
    row={'atom':1,'tier':'landscape-consistent'}
    row.update({f'terms_pos_{m}_{r}':'[]' for m in MODELS for r in ROUTES})
    row['terms_pos_gemma4_mapillary_expansion']=p('dashboard and snowy road')
    row['terms_pos_molmo2_mapillary_sequence']=p('dashboard and snow')
    assert not flags_for_row(row)[0]
    row['terms_pos_molmo2_mapillary_expansion']=p('dashboard and snow',29)
    assert not flags_for_row(row)[0]
    row['terms_pos_molmo2_mapillary_expansion']=p('dashboard and snow')
    f,_=flags_for_row(row);assert {'dashboard','snow'}<=f and 'night' not in f
    row['terms_pos_gemma4_mapillary_expansion']=p('tunnel interior')
    row['terms_pos_molmo2_mapillary_expansion']=p('tunnel road')
    assert 'tunnel_control' in flags_for_row(row)[0]
    return dict(route_agreement='pass',model_agreement='pass',support_floor='pass',literal_families='pass',tunnel_positive_control='pass')

def main():
    checks=battery();a=pd.read_parquet(ATOMS).sort_values('atom').reset_index(drop=True)
    assert len(a)==32768 and np.array_equal(a.atom.to_numpy(),np.arange(32768))
    tunnel=pd.read_parquet(TUNNEL).sort_values('atom').reset_index(drop=True)
    assert np.array_equal(a.atom.to_numpy(),tunnel.atom.to_numpy())
    records=[];flags=[]
    for row in a.to_dict('records'):
        f,e=flags_for_row(row);records.extend(e)
        flags.append(dict(atom=int(row['atom']),tier=row['tier'],**{k:k in f for k in PAT}))
    d=pd.DataFrame(flags);assert np.array_equal(d.tunnel_control.to_numpy(bool),tunnel.tunnel_both_same_route.to_numpy(bool))
    OUT.mkdir(parents=True,exist_ok=True)
    d.to_parquet(OUT/'atoms.parquet',index=False);pd.DataFrame(records).to_parquet(OUT/'support_terms.parquet',index=False)
    counts={k:dict(total=int(d[k].sum()),by_tier={str(t):int(g[k].sum()) for t,g in d.groupby('tier')},
                   overlap_tunnel=int((d[k]&d.tunnel_control).sum())) for k in PAT}
    report=dict(complete=True,checks=checks,atoms=len(d),counts=counts,
        products={p.name:sha(p) for p in [OUT/'atoms.parquet',OUT/'support_terms.parquet']},
        inputs={str(p):sha(p) for p in [ATOMS,TUNNEL,SPEC,Path(__file__)]},
        scope='Post-tunnel, fixed-phrase whole-dictionary candidate audit; no re-tiering, filtering or image labels.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(counts,indent=2))
if __name__=='__main__':main()
