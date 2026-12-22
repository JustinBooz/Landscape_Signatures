#!/usr/bin/env python3
import argparse,json,shutil,sys
import numpy as np
import render_common_axis_pilot as R
from score_f3_landscape_panel import BASE,ROOT,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iso','rec','lo'],required=True);ap.add_argument('--prepare-only',action='store_true');a=ap.parse_args()
    fit=BASE/a.arm;src=fit/'common_panel';receipt=json.loads((src/'complete.json').read_text());terms=json.loads((src/'measured_terms/complete.json').read_text())
    assert receipt['complete'] and terms['complete'] and terms['score_receipt_sha256']==sha(src/'complete.json')
    assert receipt['fit_receipt_sha256']==sha(fit/'complete.json')
    for n,h in receipt['products'].items():assert sha(src/n)==h
    frec=json.loads((fit/'complete.json').read_text())
    for n,h in frec['products'].items():assert sha(fit/n)==h
    report=json.loads((fit/'discovery_report.json').read_text());k=int(report['K']);assert 0<=k<=np.load(src/f'{a.arm}.npy',mmap_mode='r').shape[1]
    out=src/'photographs';out.mkdir(exist_ok=True);stage=out/'inputs';stage.mkdir(exist_ok=True)
    label=f'F3L_{a.arm}'
    for source,target in [(src/'pool.parquet',stage/'pool.parquet'),(src/f'{a.arm}.npy',stage/f'{label}.npy')]:
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
    (stage/'complete.json').write_text(json.dumps(dict(products={n:sha(stage/n) for n in ['pool.parquet',f'{label}.npy']},source_score_receipt_sha256=sha(src/'complete.json')),indent=2)+'\n')
    if not k:
        (out/'index.html').write_text('<h1>F3-L photographic review</h1><p>The fit reports K=0. No directions admitted by that numerical rule; no landscape interpretation is certified.</p>')
        (out/'complete.json').write_text(json.dumps(dict(complete=True,axes=0,images=0,scope='Empty numerical prefix, not absence of landscape structure.'))+'\n');return
    R.P=stage;R.OUT=out;R.CONFIG=[(label,i) for i in range(k)];R.SPEC=ROOT/'v2/f3_landscape_photographs_20260924.md'
    R.ELIGIBLE_COLUMN='landscape_fit_eligible' if 'night_threshold' in json.loads((BASE/'prepared.json').read_text()) else None
    R.INTRO=f'New F3-L fit, ViT-L arm {a.arm}; AIM and V-JEPA2 peer inputs are unfiltered. All {k} directions in the reported numerical prefix. Numerical admission and measured terms do not establish landscape meaning.'
    for i in range(k):
        descriptions=[]
        for p in terms['axes']:
            if p['axis_0based']==i and p['model'] in ['gemma4','molmo2'] and p['supported']:
                descriptions.append(p['model']+' positive: '+', '.join(p['positive_terms'])+'; negative: '+', '.join(p['negative_terms']))
        R.AXIS_TERMS[(label,i)]=' | '.join(descriptions)
    sys.argv=['renderer']+(['--prepare-only'] if a.prepare_only else [])
    R.main()
    (out/'adapter_provenance.json').write_text(json.dumps(dict(axes=k,arm=a.arm,score_receipt_sha256=sha(src/'complete.json'),term_receipt_sha256=sha(src/'measured_terms/complete.json'),adapter_sha256=sha(__file__),renderer_sha256=sha(R.__file__),spec_sha256=sha(R.SPEC)),indent=2)+'\n')
if __name__=='__main__':main()
