#!/usr/bin/env python3
"""Expose held-out caption counterevidence without letting geographic points cancel it."""
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'


def positive_mean(outcomes):
    return any(x['metric']=='mean_r' and x['discovery_sign']==1 and x['state']=='same_sign' for x in json.loads(outcomes))


def main():
    assert positive_mean('[{"metric":"mean_r","discovery_sign":1,"state":"same_sign"}]')
    assert not positive_mean('[{"metric":"mean_r","discovery_sign":-1,"state":"same_sign"}]')
    assert not positive_mean('[{"metric":"max_r","discovery_sign":1,"state":"same_sign"}]')
    assert not positive_mean('[{"metric":"mean_r","discovery_sign":1,"state":"opposite_sign"}]')
    out=BASE/'caption_counterevidence_20260924';out.mkdir(exist_ok=True)
    source=BASE/'caption_evidence/creator_transfer/production/validation'
    termpath=ROOT/'graph_pipeline/outputs_v2_7b/env_axes/capture_terms.txt'
    terms=set(termpath.read_text().split());pieces=[];pins={}
    cols=['atom','term','nominating_family','evaluation_family','route','outcomes_json','mean_r','term_images','term_creators','joint_creators','joint_sequences']
    for n,p in enumerate(sorted(source.glob('*.parquet')),1):
        raw=p.read_bytes();pins[p.name]=hashlib.sha256(raw).hexdigest()
        import io
        d=pd.read_parquet(io.BytesIO(raw),columns=cols);d=d[d.term.isin(terms)]
        d=d[d.outcomes_json.map(positive_mean)]
        if len(d):pieces.append(d)
        if n%256==0:print(f'parts {n}',flush=True)
    long=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=cols)
    assert (long.mean_r>0).all()
    long.to_parquet(out/'associations.parquet',index=False)
    atoms=pd.read_parquet(BASE/'evidence_synthesis/atoms.parquet').set_index('atom')
    for family in ['gemma4','molmo2']:
        d=long[long.evaluation_family==family];g=d.groupby('atom')
        atoms[f'counter_terms_{family}']=g.term.nunique().reindex(atoms.index,fill_value=0)
        atoms[f'counter_max_mean_r_{family}']=g.mean_r.max().reindex(atoms.index)
    atoms.reset_index().to_parquet(out/'atoms.parquet',index=False)
    both=(atoms.counter_terms_gemma4>0)&(atoms.counter_terms_molmo2>0)
    # This is any term in each family, not necessarily the same term or same route.
    summary={'complete':True,'checks':4,'source_parts':len(pins),'association_rows':len(long),'atoms_any_family':int(long.atom.nunique()),
      'atoms_any_term_each_family':int(both.sum()),'by_tier_any_term_each_family':atoms[both].tier.value_counts().to_dict(),
      'scope':'Existing discovery-positive mean-r nominations only. Any term in each family need not be the same term. No significance, semantic exclusion, or negative evidence from missing nominations.',
      'capture_terms_sha256':hashlib.sha256(termpath.read_bytes()).hexdigest(),'source_product_hashes':pins,
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='source_product_hashes'}),flush=True)


if __name__=='__main__':main()
