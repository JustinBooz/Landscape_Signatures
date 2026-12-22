#!/usr/bin/env python3
"""Apply the already frozen caption probes to newly fitted F3-L, not old axes."""
import argparse,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import corr,sha,TERMS,C,P,ROOT

BASE=Path(os.environ.get('F3_LANDSCAPE_BASE', ROOT/'graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iso','rec','lo'],required=True);a=ap.parse_args()
    src=BASE/a.arm/'common_panel';receipt=json.loads((src/'complete.json').read_text());assert receipt['complete']
    assert receipt['fit_receipt_sha256']==sha(BASE/a.arm/'complete.json')
    for n,h in receipt['products'].items():assert sha(src/n)==h
    cp=json.loads((C/'complete.json').read_text());assert sha(C/'caption_terms_cache.parquet')==cp['product_sha256']
    pool=pd.read_parquet(src/'pool.parquet');oldpool=pd.read_parquet(P/'pool.parquet');assert pool.image_uid.equals(oldpool.image_uid)
    old=json.loads((P/'complete.json').read_text());assert sha(P/'F3.npy')==old['products']['F3.npy']
    arrays={v:np.load(src/f'{v}.npy') for v in [a.arm,'aim_v2','vjepa2_v2']}
    arrays['historical_F3_unfiltered']=np.load(P/'F3.npy')
    eligible=pool.all_views_observed.to_numpy() & pool.fold.isin([2,3]).to_numpy()
    if 'landscape_fit_eligible' in pool.columns:eligible &= pool.landscape_fit_eligible.to_numpy()
    assert all(np.isfinite(x[eligible]).all() for x in arrays.values())
    captions=pd.read_parquet(C/'caption_terms_cache.parquet');assert not captions.duplicated(['model','image_uid']).any()
    records=[];coverage={}
    for model in sorted(captions.model.unique()):
        c=captions[(captions.model==model)&captions.terms.map(lambda t:len(t)>0)].set_index('image_uid')
        ix=np.flatnonzero(eligible & pool.image_uid.isin(c.index).to_numpy());sub=pool.iloc[ix]
        w=sub.scene_weight.to_numpy();groups=sub.source.to_numpy();terms=[set(t) for t in c.loc[sub.image_uid,'terms']]
        y=np.array([[term in ts for term in TERMS] for ts in terms],float)
        assert len(ix)>0
        coverage[model]={'rows':len(ix),'discovery_overlap':int(sub.in_discovery_population.sum())}
        for view,x in arrays.items():
            for mode,g in [('ordinary',None),('within_source',groups)]:
                coefficients=corr(x[ix],y,w,g)
                for j,term in enumerate(TERMS):
                    pos=int(y[:,j].sum());supported=pos>=30 and len(ix)-pos>=30
                    for axis in range(coefficients.shape[0]):
                        records.append(dict(arm=a.arm,view=view,model=model,mode=mode,axis_0based=axis,term=term,n=len(ix),positive=pos,supported=supported,correlation=float(coefficients[axis,j]) if supported else np.nan))
    out=src/'caption_probes';out.mkdir(exist_ok=True);pd.DataFrame(records).to_parquet(out/'associations.parquet',index=False)
    result=dict(complete=True,rows=len(records),coverage=coverage,terms=TERMS,score_receipt_sha256=sha(src/'complete.json'),caption_sha256=cp['product_sha256'],script_sha256=sha(__file__),helper_sha256=sha(Path(__file__).with_name('common_caption_control_diagnostic.py')),product_sha256=sha(out/'associations.parquet'),scope='Same literal probes and paired rows, new fitted per-view coordinates plus historical unfiltered F3. Columns are not matched across frames or filtering arms. Discovery overlap reported; descriptive, no purity or causal interpretation.')
    (out/'complete.tmp.json').write_text(json.dumps(result,indent=2)+'\n');(out/'complete.tmp.json').replace(out/'complete.json');print(json.dumps(coverage,indent=2))
if __name__=='__main__':main()
