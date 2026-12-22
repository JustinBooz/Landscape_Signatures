#!/usr/bin/env python3
"""Bounded independent geographic-coverage verification and descriptive figures."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import shapely
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import direct_recurrence_20261013 as strength
import direct_recurrence_breadth_20261013 as breadth


def rank_ids(values,seed=20261013):
    from check_direct_recurrence_20261013 import splitmix
    return np.argsort([splitmix(int(v)^seed) for v in values])


def verify(out):
    report=strength.read(out/'RESULTS.json');inputs=strength.read(out/'INPUTS.json')
    assert report['complete'] and strength.sha(out/'RESULTS.npz')==report['results_sha256']
    assert strength.sha(out/'INPUTS.json')==report['inputs_sha256']
    assert strength.sha(breadth.__file__)==inputs['producer_sha256']
    assert strength.sha(strength.PLAN)==inputs['plan_sha256']
    for name,digest in strength.read(out/'QUERY_BINDING.json').items():
        assert strength.sha(out/name)==digest
    with np.load(out/'RESULTS.npz') as z:
        ids=z['query_capture_id'];anchors=z['anchors'];hs=z['radii_m'];mins=z['minimum_distance_squared'];ok=z['eligible_anchor'];separation=float(z['separation_m'])
    qmeta=pd.read_parquet(out/'queries.parquet');qx=np.load(out/'queries.npy').astype(np.float64)
    np.testing.assert_array_equal(ids,qmeta.capture_id.to_numpy())
    np.testing.assert_array_equal(anchors,np.load(out/'anchors.npy'))
    assert mins.shape==(len(ids),len(hs),len(anchors)) and mins.dtype==np.float64
    assert anchors.shape==(4096,2) and np.all(shapely.intersects_xy(strength.polygon(),anchors[:,0],anchors[:,1]))
    assert not np.isnan(mins).any() and np.all(mins>=0) and np.all(mins[:,1:]<=mins[:,:-1])
    direct_ok=cdist(qmeta[['capture_e','capture_n']].to_numpy(),anchors,'sqeuclidean')>=separation**2
    np.testing.assert_array_equal(ok,direct_ok)
    assert not np.isfinite(mins[~np.broadcast_to(ok[:,None,:],mins.shape)]).any()
    # Full-reference independent recalculation for three fixed-hash queries and
    # eight fixed-hash integration points. Spatial filtering uses dense SciPy
    # distances on this tiny anchor panel, not the producer's tree/scatter.
    qi=rank_ids(ids)[:3];ai=rank_ids(np.arange(len(anchors)),20261014)[:8]
    qm=qmeta.iloc[qi];qxx=qx[qi];aa=anchors[ai];qxy=qm[['capture_e','capture_n']].to_numpy()
    expected=np.full((len(qi),len(hs),len(ai)),np.inf)
    argmin=np.full(expected.shape,-1,dtype=np.int64)
    plan=strength.read(strength.PLAN);b=plan['binding']
    cols=['capture_id','capture_e','capture_n','group_id']
    metadata=pd.read_parquet(b['metadata'],columns=cols).set_index('capture_id',drop=False)
    eligible_reference_rows=0;source_rows=inside_rows=0
    for si,shard in enumerate(b['shards']):
        for key,identity in [('mean','mean_identity'),('shard','shard_identity')]:
            st=Path(shard[key]).stat()
            assert st.st_size==shard[identity]['bytes'] and st.st_mtime_ns==shard[identity]['mtime_ns']
        with np.load(shard['shard']) as z:sid=z['capture_id']
        m=metadata.loc[sid];xy=m[['capture_e','capture_n']].to_numpy()
        inside=shapely.intersects_xy(strength.polygon(),xy[:,0],xy[:,1])
        source_rows+=len(sid);inside_rows+=int(inside.sum())
        geo=cdist(xy,aa,'sqeuclidean')
        ix=np.flatnonzero(inside & (geo<=float(hs.max())**2).any(axis=1))
        eligible_reference_rows+=len(ix)
        if not len(ix):continue
        scores=np.load(shard['mean'],mmap_mode='r')
        for begin in range(0,len(ix),1024):
            rows=ix[begin:begin+1024];rm=m.iloc[rows]
            distances=cdist(qxx,np.asarray(scores[rows],np.float64),'sqeuclidean')
            far=cdist(qxy,xy[rows],'sqeuclidean')>=separation**2
            for j,q in enumerate(qm.itertuples(index=False)):
                legal=(rm.capture_id.to_numpy()!=q.capture_id)&~((q.group_id>=0)&(rm.group_id.to_numpy()>=0)&(rm.group_id.to_numpy()==q.group_id))&far[j]
                for k,a in enumerate(ai):
                    if not ok[qi[j],a]:continue
                    for hi,h in enumerate(hs):
                        take=np.flatnonzero(legal&(geo[rows,k]<=h*h))
                        if len(take):
                            selected=take[np.argmin(distances[j,take])];value=distances[j,selected]
                            if value<expected[j,hi,k]:
                                expected[j,hi,k]=value;argmin[j,hi,k]=sid[rows[selected]]
    actual=mins[qi][:,:,ai]
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-10)
    assert source_rows==b['observed_captures']==report['source_captures']
    assert inside_rows==report['inside_reference_captures']
    receipts=sorted((out/'parts').glob('*.json'))
    assert len(receipts)==len(b['shards'])
    previous_rows=previous_inside=0
    for si,path in enumerate(receipts):
        receipt=strength.read(path)
        assert receipt['shard']==si and receipt['inputs_sha256']==report['inputs_sha256']
        assert receipt['source_captures']>previous_rows and receipt['inside_reference_captures']>=previous_inside
        previous_rows=receipt['source_captures'];previous_inside=receipt['inside_reference_captures']
    last=strength.read(receipts[-1]);state=out/last['state_file']
    assert strength.sha(state)==last['state_sha256']
    with np.load(state) as z:np.testing.assert_array_equal(z['minimum_distance_squared'],mins)
    finite=np.isfinite(actual)
    evidence=dict(passed=True,queries=len(ids),anchors=len(anchors),source_shards=len(b['shards']),source_captures=source_rows,
        inside_reference_captures=inside_rows,independent_query_ids=ids[qi].tolist(),independent_anchor_indices=ai.tolist(),
        independently_recomputed_minima=int(expected.size),finite_independent_minima=int(finite.sum()),
        nearby_reference_rows_examined=eligible_reference_rows,
        maximum_squared_distance_error=float(np.max(np.abs(actual[finite]-expected[finite]),initial=0)),
        independent_selected_capture_ids=argmin.tolist(),
        scope='Independent full-reference calculation at 3 queries × 8 integration anchors × 3 footprints, plus global binding/support/nesting/checkpoint checks; not perceptual validation.')
    return evidence, qmeta, mins, ok, hs


def describe_and_plot(out,qmeta,mins,ok,hs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    review=out/'review';review.mkdir(exist_ok=True)
    distances=np.sqrt(mins);random=qmeta.query_random.to_numpy();gallery=qmeta.query_gallery.to_numpy()
    finite_all=distances[np.isfinite(distances)]
    grid=np.linspace(0,float(finite_all.max())*1.01,501)
    curves=np.full((len(qmeta),len(hs),len(grid)),np.nan)
    support=np.isfinite(distances).sum(axis=2)/ok.sum(axis=1)[:,None]
    halves=np.full((len(qmeta),len(hs)),np.nan);equal_share=np.full_like(halves,np.nan)
    for qi in range(len(qmeta)):
        for hi in range(len(hs)):
            v=distances[qi,hi];vfinite=np.sort(v[np.isfinite(v)])
            if len(vfinite):
                curves[qi,hi]=np.searchsorted(vfinite,grid,side='right')/len(vfinite)
                _,counts=np.unique(vfinite,return_counts=True);equal_share[qi,hi]=counts.max()/len(vfinite)
            a=np.sort(v[::2][np.isfinite(v[::2])]);b=np.sort(v[1::2][np.isfinite(v[1::2])])
            if len(a) and len(b):
                both=np.unique(np.r_[a,b]);halves[qi,hi]=np.max(np.abs(np.searchsorted(a,both,side='right')/len(a)-np.searchsorted(b,both,side='right')/len(b)))
    colours=['#007f91','#cf7a2d','#7855a3']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),sharex=True,sharey=True)
    for hi,(ax,h) in enumerate(zip(axes,hs)):
        for curve in curves[random,hi]:ax.plot(grid,curve,color=colours[hi],alpha=.16,lw=.8)
        ax.plot(grid,np.nanmedian(curves[random,hi],axis=0),color=colours[hi],lw=2.3,label='Median of query curves')
        ax.set_title(f'{h/1000:g} km photographic footprint')
        ax.set_xlabel('Native visual-profile distance');ax.grid(alpha=.15)
        ax.text(.98,.07,f'Median photographed support: {np.median(support[random,hi]):.0%}',ha='right',transform=ax.transAxes,fontsize=9)
    axes[0].set_ylabel('Share of supported geographic area\nwith an analogue at least this close')
    axes[0].legend(loc='upper left',frameon=False,fontsize=8)
    fig.suptitle(f'Geographic recurrence versus visual match distance · {random.sum()} fixed-hash random queries',fontsize=12)
    fig.text(.5,.01,'All references and integration points are at least 50 km from each query. No distance is declared perceptual sameness.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(review/'breadth_curves.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.4))
    panels=[(support,'Photographed support','Share of distant Swiss integration points'),
            (halves,'Integration-panel sensitivity','Largest even/odd CDF difference'),
            (equal_share,'Repeated minimum distances','Largest equal-distance share of supported anchors')]
    for ax,(values,title,label) in zip(axes,panels):
        for hi,h in enumerate(hs):
            y=values[random,hi];jitter=np.linspace(-.16,.16,len(y))
            ax.scatter(np.full(len(y),hi)+jitter,y,color=colours[hi],alpha=.65,s=16)
            ax.plot([hi-.22,hi+.22],[np.nanmedian(y)]*2,color='black',lw=2)
        ax.set_xticks(range(len(hs)),[f'{h/1000:g} km' for h in hs]);ax.set_title(title);ax.set_ylabel(label);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Support and numerical diagnostics for the fixed random query panel',fontsize=12)
    fig.text(.5,.01,'Half-panel differences are numerical diagnostics, not confidence intervals. Equal distances do not identify a unique photograph.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(review/'breadth_diagnostics.png',dpi=170);plt.close(fig)
    summary=[]
    for hi,h in enumerate(hs):
        summary.append(dict(footprint_m=float(h),random_queries=int(random.sum()),gallery_queries=int(gallery.sum()),
            random_support_fraction_quantiles=np.quantile(support[random,hi],[0,.1,.5,.9,1]).tolist(),
            random_half_ecdf_difference_quantiles=np.nanquantile(halves[random,hi],[0,.1,.5,.9,1]).tolist(),
            random_largest_equal_distance_share_quantiles=np.nanquantile(equal_share[random,hi],[0,.1,.5,.9,1]).tolist()))
    return dict(summary=summary,figures=['breadth_curves.png','breadth_diagnostics.png'],
        interpretation='Curves describe native-distance thresholds continuously. Larger footprints improve each individual anchor minimum but can admit new supported anchors, so conditional CDFs need not be ordered. Query-panel medians are descriptive, not nationally weighted human-similarity estimates.',
        limitation='Geographic coverage is invariant to identical duplicate captures at the same location, but locations with more diverse photographs still offer more chances for a close minimum. Integration-panel halves measure numerical spatial integration sensitivity, not source-removal robustness or perceptual calibration.')


def write_page(out,evidence,summary):
    table=''.join(f"<tr><td>{row['footprint_m']/1000:g} km</td><td>{row['random_support_fraction_quantiles'][2]:.1%}</td><td>{100*row['random_half_ecdf_difference_quantiles'][2]:.1f} percentage points</td></tr>" for row in summary['summary'])
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Geographic reach of visual matches</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#0b1015;color:#edf0f4;font:17px/1.6 Arial,sans-serif}}main{{max-width:1150px;margin:auto;padding:44px 24px 70px}}h1{{font-size:clamp(30px,5vw,48px);line-height:1.12;max-width:850px;margin:12px 0 22px}}h2{{font-size:25px;margin:42px 0 12px}}p{{max-width:930px}}a{{color:#86d6e0}}.intro{{font-size:20px;color:#cbd6df}}.note{{color:#b6c3cf;font-size:15px}}figure{{margin:24px 0;background:white;border-radius:6px;overflow:hidden}}img{{display:block;width:100%;height:auto}}figcaption{{padding:10px 18px 14px;color:#283643;background:#f2f5f7;font-size:14px}}table{{width:100%;border-collapse:collapse;margin:20px 0}}th,td{{text-align:left;border-bottom:1px solid #33404a;padding:12px 14px}}th{{font-weight:normal;color:#aebfcc}}.status{{display:inline-block;padding:4px 10px;border:1px solid #406b58;color:#b5e5c9;border-radius:5px;font-size:14px}}.links{{display:flex;gap:20px;flex-wrap:wrap}}@media(max-width:650px){{main{{padding:28px 16px}}table{{font-size:14px}}th,td{{padding:8px}}}}
</style><main><span class="status">Independent numerical checks passed</span>
<h1>Geographic reach of visual matches</h1>
<p class="intro">A close match in one distant place is different from an appearance repeated across many places. These curves measure the second question directly from the landscape model's visual profiles.</p>
<p>Each curve shows how much of the photographed geographic area contains a match within a given visual distance. Moving right allows larger differences in appearance. References and geographic test points must lie at least 50 km from the example; its known acquisition group is excluded.</p>
<figure><img src="review/breadth_curves.png" alt="Geographic coverage curves plotted against native visual-profile distance at three photographic footprint radii"><figcaption>Thin lines represent the fixed random query examples. The thick line is their median curve. No distance is declared to mean human-perceived sameness.</figcaption></figure>
<h2>What area is being counted?</h2>
<p>The denominator is geographic test points with an eligible photograph nearby, not all Swiss land. The three footprint radii describe how far a photograph's location can extend this coverage. They are explicit reporting scales, not boundaries discovered in the landscape.</p>
<table><thead><tr><th>Photographic footprint</th><th>Median share of distant area with photographic support</th><th>Median integration-panel difference</th></tr></thead><tbody>{table}</tbody></table>
<p class="note">The integration-panel difference compares curves from even and odd halves of the geographic test points. It measures numerical sensitivity, not a confidence interval. Larger footprints can add previously unsupported places, so the coverage curves need not stay in the same order.</p>
<h2>How much can we rely on it?</h2>
<p>The calculation searches all {evidence['inside_reference_captures']:,} supported Swiss reference captures, using every one of the model's 2,112 profile coordinates. This is a bounded panel of {evidence['queries']} query examples, not a completed national homogeneity map.</p>
<p>Repeating identical photographs at the same location cannot inflate geographic coverage. A place with more <em>different</em> photographs still offers more chances of finding a close match. The curves therefore describe recurrence in the photographed corpus; they do not remove every sampling or capture effect.</p>
<figure><img src="review/breadth_diagnostics.png" alt="Photographic support, numerical integration sensitivity, and repeated minimum-distance shares for the random query panel"><figcaption>The black marks show medians across the random queries. Identical minimum distances across geographic test points can reflect a shared nearby reference; they do not identify one particular photograph.</figcaption></figure>
<p class="note">An independent implementation rescanned all references for {evidence['independently_recomputed_minima']} query–point–footprint combinations, including unsupported cases. Maximum squared-distance discrepancy: {evidence['maximum_squared_distance_error']:.2g}. Input identities, support, nested footprints and cumulative checkpoints also passed. These are computational checks, not validation of human perception.</p>
<h2>Inspect the record</h2><div class="links"><a href="RESULTS.npz">All pointwise distances and coordinates</a><a href="RESULTS.json">Results and support counts</a><a href="review/INDEPENDENT_CHECK.json">Independent verification</a><a href="review/SUMMARY.json">Figure summary</a></div>
</main></html>'''
    (out/'index.html').write_text(page)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=breadth.OUT);a=p.parse_args();began=time.monotonic()
    with threadpool_limits(limits=2):
        evidence,qmeta,mins,ok,hs=verify(a.output)
        summary=describe_and_plot(a.output,qmeta,mins,ok,hs)
    evidence.update(seconds=time.monotonic()-began,checker_sha256=strength.sha(__file__))
    strength.write(a.output/'review/INDEPENDENT_CHECK.json',evidence)
    strength.write(a.output/'review/SUMMARY.json',summary)
    write_page(a.output,evidence,summary)
    print(json.dumps(dict(verification=evidence,summary=summary),indent=2))


if __name__=='__main__':main()
