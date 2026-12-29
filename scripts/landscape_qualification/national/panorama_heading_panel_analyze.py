#!/usr/bin/env python3
"""Heading response on identical photographs; no fitted alignment or null test."""
import hashlib
import json
from pathlib import Path
import numpy as np

F=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback')
MODELS=('dino','aim','vjepa2')

def bind(p):
    p=Path(p);raw=p.read_bytes();return {'path':str(p),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}

def unit(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.all(n>1e-12) and np.isfinite(x).all()
    return x/n

def sq(a,b):return float(np.square(a-b).sum())

def main():
    result_path=F/'analysis/whole_panorama_results.json'
    repeat=json.loads(result_path.read_text())
    prepared_path=F/'prepare/manifest.json';prepared=json.loads(prepared_path.read_text())
    assert repeat['inputs']['prepared_manifest']==bind(prepared_path)
    quartets=sorted(prepared['quartets'],key=lambda q:q['quartet_id'])[:12]
    qids={q['quartet_id'] for q in quartets};cap_q={k:q['quartet_id'] for q in quartets for k in q['keys']}
    assert len(qids)==12 and len(cap_q)==48
    frames={r['capture_key']:r for r in prepared['frames']}
    raw=[];pooled=[];summaries=[];native_bindings=[];extra_bindings=[];grid_repeats=[]
    for model in MODELS:
        runp=F/'heading_panel'/model/'run.json';run=json.loads(runp.read_text())
        assert run['status']=='complete' and run['completed_captures']==48
        assert set(run['capture_keys'])==set(cap_q) and run['roll_px']==[o+k*56 for o in (6,16,28) for k in range(8)]
        assert run['model']==model and run['prepared_manifest']==bind(prepared_path)
        baseline_runp=F/'features'/model/'run.json';baseline_run=json.loads(baseline_runp.read_text())
        assert baseline_run['status']=='complete' and baseline_run['completed_rows']==2560
        assert baseline_run==repeat['inputs']['run_receipts'][model]
        assert baseline_run['manifest']==repeat['inputs']['model_input_manifest']
        assert run['baseline_source_bindings']==baseline_run['source_bindings']
        assert bind(baseline_runp) in run['sources']
        accepted={b['path']:b for b in repeat['inputs']['feature_bindings'][model]}
        assert accepted[str(baseline_runp)]==bind(baseline_runp)
        for b in run['actual_model_sources']:
            assert b in baseline_run['source_bindings']
        extra_bindings.append(bind(runp));native_bindings.append(bind(baseline_runp));vectors={}
        for key,qid in cap_q.items():
            stem=hashlib.sha256(key.encode()).hexdigest()[:24]
            bp=F/'features'/model/'features'/(stem+'.npy');ep=runp.parent/(stem+'.npy')
            bsp=bp.with_suffix('.json');esp=ep.with_suffix('.json')
            bs=json.loads(bsp.read_text());es=json.loads(esp.read_text())
            assert bs['capture_key']==es['capture_key']==key
            assert accepted[str(bsp)]==bind(bsp) and accepted[str(bp)]==bind(bp)
            assert bs['version_key']==baseline_run['version_key'] and bs['source_sha256']==frames[key]['file']['sha256']
            assert es['source_sha256']==frames[key]['file']['sha256']
            assert bs['feature_sha256']==bind(bp)['sha256'] and es['feature_sha256']==bind(ep)['sha256']
            assert es['version_key']==run['version_key'] and es['roll_px']==run['roll_px']
            assert bs['roll_px']==list(range(0,448,56))
            baseline_raw=np.load(bp,allow_pickle=False);extra_raw=np.load(ep,allow_pickle=False)
            assert baseline_raw.dtype==extra_raw.dtype==np.float32
            assert baseline_raw.shape[0]==8 and extra_raw.shape==(24,baseline_raw.shape[1])
            assert bs['shape']==list(baseline_raw.shape) and es['shape']==list(extra_raw.shape)
            assert bs['dtype']==es['dtype']=='float32' and np.isfinite(baseline_raw).all() and np.isfinite(extra_raw).all()
            baseline=unit(baseline_raw);extra=unit(extra_raw)
            m0=unit(baseline.mean(0));vectors[key]={0:m0}
            native_bindings.extend((bind(bsp),bind(bp)));extra_bindings.extend((bind(esp),bind(ep)))
            for roll,z in sorted(list(zip(range(0,448,56),baseline))+list(zip(run['roll_px'],extra)),key=lambda p:p[0]):
                raw.append({'model':model,'capture_key':key,'quartet_id':qid,'roll_px':roll,
                            'degrees':roll*360/448,'sqdist_from_original_seam':sq(z,baseline[0])})
            for j,offset in enumerate((6,16,28)):
                z=unit(extra[j*8:(j+1)*8].mean(0));vectors[key][offset]=z
                pooled.append({'model':model,'capture_key':key,'quartet_id':qid,'offset_px':offset,
                               'degrees':offset*360/448,'sqdist_from_original_eight_seam_mean':sq(z,m0)})
        denominators={}
        panel=[r for r in repeat['per_quartet'] if r['model']==model and r['quartet_id'] in qids]
        for mode in ('seam0','all8'):
            v=[r for r in panel if r['mode']==mode];assert len(v)==12
            denominators[mode]={'mean_observed_between_place_sqdist':float(np.mean([r['D'] for r in v])),
                               'mean_same_place_across_visit_sqdist':float(np.mean([r['same_place_across_visit_sqdist_mean'] for r in v]))}
        for kind,rows,field,param in [('unpooled',raw,'sqdist_from_original_seam','roll_px'),
                                     ('eight_seam_pooled',pooled,'sqdist_from_original_eight_seam_mean','offset_px')]:
            selected=[r for r in rows if r['model']==model];den=denominators['seam0' if kind=='unpooled' else 'all8']
            for shift in sorted({r[param] for r in selected}):
                vals=np.array([r[field] for r in selected if r[param]==shift]);assert len(vals)==48
                summaries.append({'model':model,'description':kind,'shift_px':shift,'degrees':shift*360/448,
                    'n_captures':48,'n_quartets':12,'mean_sqdist':float(vals.mean()),'median_sqdist':float(np.median(vals)),
                    'p95_sqdist':float(np.quantile(vals,.95)),'max_sqdist':float(vals.max()),**den,
                    'mean_change_over_observed_between_place':float(vals.mean()/den['mean_observed_between_place_sqdist']),
                    'mean_change_over_same_place_across_visit':float(vals.mean()/den['mean_same_place_across_visit_sqdist'])})
        for shift in (0,6,16,28):
            C=[];D=[]
            for q in (r for r in panel if r['mode']=='all8'):
                a,b,c,d=[vectors[q[k]][shift] for k in ('place_a_visit_a','place_b_visit_a','place_a_visit_b','place_b_visit_b')]
                da=a-b;db=c-d;C.append(float(da@db));D.append(float((da@da+db@db)/2))
            grid_repeats.append({'model':model,'offset_px':shift,'degrees':shift*360/448,'n_quartets':12,
                                 'sum_C':sum(C),'sum_D':sum(D),'alignment':sum(C)/sum(D),'positive_C':sum(c>0 for c in C)})
    out={'schema':'whole_panorama_heading_sensitivity_v1','status':'descriptive_fixed_panel',
         'selection':'First12 prepared quartet IDs lexical; all48 captures; not a probability sample',
         'metric':'Squared Euclidean distance between unit vectors; ratios compare matching unpooled/pooled place descriptors on identical12-quartet panel',
         'limits':['No arbitrary-yaw invariance claim','No pitch/roll test','Observed between-place denominator includes acquisition variation','No independent-population confidence interval'],
         'bindings':{'script':bind(__file__),'repeat_results':bind(result_path),'baseline_features':native_bindings,'extra_features_and_runs':extra_bindings},
         'summaries':summaries,'raw_per_capture':raw,'pooled_per_capture':pooled,'pooled_repeat_offset_diagnostic':grid_repeats}
    dest=F/'heading_panel/heading_results.json';dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for model in MODELS:
        for ax,kind in zip(axes,('unpooled','eight_seam_pooled')):
            vals=[r for r in summaries if r['model']==model and r['description']==kind]
            ax.plot([r['degrees'] for r in vals],[100*r['mean_change_over_observed_between_place'] for r in vals],marker='o',ms=3,label=model)
    axes[0].set_title('One whole-frame descriptor');axes[1].set_title('Mean of eight whole-frame seam positions')
    for ax in axes:
        ax.set_xlabel('Known circular image shift (degrees)');ax.set_ylabel('Change / observed between-place distance (%)');ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Same photographs, changed heading • 48 captures / 12 fixed quartets')
    fig.savefig(F/'heading_panel/heading_response.png',dpi=170);fig.savefig(F/'heading_panel/heading_response.pdf');plt.close(fig)
    print(json.dumps({'output':str(dest),'summaries':len(summaries)}))

if __name__=='__main__':main()
