#!/usr/bin/env python3
"""Independent finalist audit and public handoff; does not run a selection scan."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from human_study_geographic_options_20261018 import ROOT,OUT,DATA,BASE,Cache,read,write,sha,s,geodata

def independent(c,state,adjust=True,columns=None):
    ix=c.rows(state);p,q,e,g=c.arrays(ix)
    # Direct vector differences, independent of the search dot-product distance kernel.
    i,j=np.triu_indices(6,1)
    full=((p[i]-p[j])**2).sum(1);cfg=((q[i]-q[j])**2).sum(1)
    d=np.column_stack((np.sqrt(np.maximum(0,full-cfg)),np.sqrt(cfg),np.sqrt(((e[i]-e[j])**2).mean(1)),np.linalg.norm(g[i]-g[j],axis=1)))/s.SCALE
    if columns is not None:d=d[:,columns]
    src=c.source[ix];years=c.year[ix];missing=~np.isfinite(years[i])|~np.isfinite(years[j])
    z=np.column_stack((np.ones(15),src[i]!=src[j],np.where(missing,0,np.abs(years[i]-years[j])/10),missing)) if adjust else np.ones((15,1))
    b=np.zeros((15,6));b[np.arange(15),i]=1;b[np.arange(15),j]=1
    results=[]
    for r in [0.,.3,1.]:
        v=np.eye(15)+2*r*(b@b.T);sd=np.sqrt(np.diag(v));v/=sd[:,None]*sd[None,:]
        chol=np.linalg.cholesky(v);y=np.linalg.solve(chol,d);zwhite=np.linalg.solve(chol,z)
        residual=y-zwhite@np.linalg.lstsq(zwhite,y,rcond=1e-10)[0]
        h=residual.T@residual/15;ev=np.linalg.eigvalsh(h)
        results.append(dict(ratio=r,value=max(0.,float(ev[0])),information=h.tolist(),eigenvalues=ev.tolist()))
    return min(x['value'] for x in results),results,d.tolist()

def main():
    c=Cache();one=read(OUT/'one_swap/OPTIONS.json');two=read(OUT/'two_swaps/OPTIONS.json')
    def win(stage,floor):return max((o['winner'] for o in stage['options'] if o['retention_floor']==floor),key=lambda w:(w['geography']['mean_nearest_km'],w['score'])).copy()
    base=c.score(BASE);options=[dict(id='preferred',label='Preferred set',state=BASE,score=base,score_ratio=1.,geography=geodata(c.xy[c.rows(BASE)]),changed_slots=[],change_summary='None',note='Your preferred six singles, including Erstfeld, with the selected Martigny and Sant’Antonino pairs.')]
    labels=[('g1','G1 · One change',one,1.,'Russikon → Confignon','Adds a western apartment-and-woodland scene, with no decrease in the measured design score. Four singles still remain in the northeast.'),('g2','G2 · Two changes, score retained',two,1.,'Dürnten → Frenkendorf; Russikon → Confignon','Adds a woodland lane near Basel and the Confignon apartment setting. The design score exceeds the preferred set, while three singles remain in the northeast.'),('g3','G3 · Two changes, southern urban scene',two,.9,'Russikon → Confignon; Weinfelden → Mendrisio','Adds western apartments and a southern commercial corridor. Retains about 94% of the preferred design score. Mendrisio requires a safe pedestrian recording position; the road/bridge camera position is not an approved field site.'),('g4','G4 · Two changes, greatest spread tested',two,.8,'Dürnten → Poschiavo; Russikon → Avusy','Adds southeastern conifer woodland and western open countryside. Retains about 81% of the preferred score. This is the greatest spread among the tested sequential paths, not a global optimum.')]
    for id,label,stage,floor,change,note in labels:
        w=win(stage,floor);w.update(id=id,label=label,retention_floor=floor,changed_slots=[i for i in range(6) if w['state'][i]!=BASE[i]],change_summary=change,note=note);options.append(w)
    ids=sorted({x for o in options for x in o['state']});reviews={r['capture_id']:r for r in read(OUT/'PHOTO_REVIEW.json')['records']}
    old={r['capture_id']:dict(include=True,tags=('U' if r['visible_urban'] else '')+('E' if r['visible_periurban'] else '')) for r in read(ROOT/'outputs/human_study_20261001/full_database_sets_20261014/rules_codex_review_v2/PHOTO_COVERAGE_REVIEW.json')['records']}
    old.update({r['capture_id']:r for r in read(ROOT/'outputs/human_study_20261001/scene_alternatives_20261016/VISUAL_REVIEW.json')['records']})
    photos={r['capture_id']:r for r in read(OUT/'PHOTOS.json')['records']}
    # Reuse archived exact photographic evidence for the retained scenes.
    stage=ROOT/'v2_data/cloudflare_main_v2_20261008/tool'
    existing=read(stage/'selection.json')['sets'][0]['singles']+read(stage/'scenes/evidence.json')['scenes']
    public={r['capture_id']:r for r in existing}
    for o in options:
        assert len(set(o['state']))==6 and o['state'][1]==404345
        assert len(o['changed_slots'])<=2
        flags=[]
        for cid in o['state']:
            if cid in reviews:
                assert reviews[cid]['include'];assert photos[cid]['validation']['status']=='matched'
                flags.append(read(OUT/'PHOTO_REVIEW.json')['coverage'][str(cid)])
            else:
                assert old[cid]['include'];flags.append(dict(urban='U' in old[cid]['tags'],peri='E' in old[cid]['tags']))
        assert any(f['urban'] for f in flags) and any(f['peri'] for f in flags)
    numerical=[];maxerr=0
    for o in options:
        val,scenario,d=independent(c,o['state']);err=abs(val-o['score']);maxerr=max(maxerr,err);assert err<1e-7,(o,err)
        raw,_,_=independent(c,o['state'],False)
        omit={name:independent(c,o['state'],columns=[k for k in range(4) if k!=ix])[0] for ix,name in enumerate(['content','configuration','environment','geographic_prediction'])}
        numerical.append(dict(id=o['id'],independent_score=val,absolute_error=err,covariance_scenarios=scenario,scaled_pair_distances=d,without_source_year_adjustment=raw,omit_one_block=omit,source=c.source[c.rows(o['state'])].tolist(),year=c.year[c.rows(o['state'])].tolist()))
    # Source-shard identity and frozen data preservation, not merely cache self-consistency.
    checks=[];seen=set();lookup={cid:int(c.lookup[cid]) for cid in ids}
    for recfile in sorted((OUT/'cache_shards').glob('*.json')):
        rec=read(recfile);p=Path(rec['path']);st=p.with_suffix('.mean.npy').stat()
        assert st.st_size==rec['mean_size'] and st.st_mtime_ns==rec['mean_mtime_ns'];assert sha(p.with_suffix('.json'))==rec['receipt_sha256']
        with np.load(p) as z:shardids=z['capture_id']
        assert len(shardids)==rec['scored_rows']
        selected=[cid for cid in ids if cid in shardids]
        if selected:
            array=np.load(p.with_suffix('.mean.npy'),mmap_mode='r')
            for cid in selected:
                pos=np.flatnonzero(shardids==cid);assert len(pos)==1
                np.testing.assert_array_equal(array[pos[0]],c.p[lookup[cid]]);seen.add(cid)
        checks.append(rec)
    assert len(checks)==256 and sum(x['scored_rows'] for x in checks)==9570939 and sum(x['eligible_rows'] for x in checks)==564058 and seen==set(ids)
    for stage_name,n in [('one_swap',5),('two_swaps',12)]:
        r=read(OUT/stage_name/'COMPLETE.json');assert r['complete'] and r['slot_considerations']==n*564058
    # Exact image roles from all 6,605 controlled pairs, descriptive only.
    views=[]
    for cid in ids:
        if cid in photos:vv=photos[cid]['photo']['views']
        else:
            r=public[cid]
            vv=r.get('views',[])
            if not vv:
                # Final public records retain global view IDs in source evidence.
                continue
        views.extend(dict(capture_id=cid,global_index=int(v['global_index']),n_usable=int(v.get('n_usable',64))) for v in vv if int(v.get('n_usable',64))>0)
    # Fetch only metadata for retained capture identities; no archive image recovery.
    from human_study_reselection_photos_20261013 import metadata
    missing=[cid for cid in ids if cid not in {v['capture_id'] for v in views}]
    for cid,rows in metadata(missing).items():
        for v in rows:
            if v.get('n_usable',0)>0:views.append(dict(capture_id=int(cid),global_index=int(v['global_index']),n_usable=int(v['n_usable'])))
    up=Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
    idx=pq.read_table(up/'CANDIDATE_INDEX.parquet').to_pandas();assert len(idx)==6605
    aa=2*idx.axis_a.to_numpy()+idx.pole_a.eq('high').to_numpy();bb=2*idx.axis_b.to_numpy()+idx.pole_b.eq('high').to_numpy()
    gi=pq.read_table(up/'metadata.parquet',columns=['global_index']).column(0).to_numpy();want=np.array([v['global_index'] for v in views]);pos=np.searchsorted(gi,want);assert np.array_equal(gi[pos],want)
    bitsrows=np.zeros((len(views),4224),bool)
    for tile in read(up/'TILES.json'):
        hit=(pos>=tile['start_row'])&(pos<tile['start_row']+tile['rows'])
        if not hit.any():continue
        bits=np.load(up/'bits'/f'{tile["tile"]:05d}_t1.npy',mmap_mode='r')
        for k in np.flatnonzero(hit):
            r=int(pos[k]-tile['start_row']);bitsrows[k]=((bits[:,r//64]>>np.uint64(r%64))&np.uint64(1)).astype(bool)
    av=bitsrows[:,aa];bv=bitsrows[:,bb];roles=np.where(av&bv,0,np.where(av,1,np.where(bv,2,3)))
    pattern_audit=dict(controlled_pairs=6605,exact_views=len(views),captures_with_views=sorted({v['capture_id'] for v in views}),per_view=[dict(v,joint=int((roles[k]==0).sum()),a_only=int((roles[k]==1).sum()),b_only=int((roles[k]==2).sum())) for k,v in enumerate(views)],scope='Exact supported-image roles, descriptive after selection; counts do not certify landscape meaning or human effects.')
    for o in options:
        vi=[k for k,v in enumerate(views) if v['capture_id'] in o['state']];count=0
        for k in range(6605):
            groups=[{views[t]['capture_id'] for t in vi if roles[t,k]==g} for g in range(3)]
            count+=bool(all(groups) and any(len({a,b,d})==3 for a in groups[0] for b in groups[1] for d in groups[2]))
        o['patterns_with_three_distinct_roles']=count
    final=dict(review_complete=True,summary='G1 adds western Switzerland without reducing the measured score. G2 adds a second location while also retaining the score. G3 adds a southern urban scene with a modest score reduction; G4 spreads farther with a larger reduction. The map shows the regional clustering that remains in each set.',options=options,scope='Six-single design score; all options display the same four unscored temporal endpoints. No human power or national representativeness claim.',temporal_pairs=['T03','T04'],distance_scales=s.SCALE.tolist(),population=dict(scored=9570939,eligible=564058),new_photo_exclusions=read(OUT/'PHOTO_REVIEW.json')['excluded'],sensitivity=numerical,pattern_audit=pattern_audit,all_budget_winners=dict(one=[dict(start=o['start'],retention_floor=o['retention_floor'],winner=o['winner']) for o in one['options']],two=[dict(start=o['start'],retention_floor=o['retention_floor'],winner=o['winner']) for o in two['options']]),limitations=['Only one- and sequential two-location changes tested; no simultaneous-pair or all-set global optimum.','The six single scenes alone receive a model design score; these new temporal endpoints have no joint frozen-profile score.','The existing corpus-crop supported views supply the score. Panoramas are exact-location previews; recipe sensitivity has not been re-estimated for these new panoramas.','All filtering is inherited and explicitly narrows the full scored corpus. National coverage is not statistical representativeness.','Average nearest-neighbour distance can reward one remote site while others remain clustered. Closest-pair and diameter diagnostics and the map are shown.'])
    write(OUT/'FINAL_OPTIONS.json',final)
    write(OUT/'FINAL_CHECKS.json',dict(passed=True,final_options_sha256=sha(OUT/'FINAL_OPTIONS.json'),description=f'All 256 source shards accounted for; all {len(ids)} finalist identities match frozen profiles; {len(options)} designs independently recomputed using Cholesky whitening and least-squares residuals (maximum error {maxerr:.2g}); exact reviewed photographs and urban/edge coverage checked. Computational checks validate calculations, not human outcomes.',max_numerical_error=maxerr,source_shards=256,profile_identities=ids,all_scored=9570939,eligible=564058,slot_considerations=9588986,pattern_audit_exact_views=len(views),bindings={str(p.relative_to(OUT)):sha(p) for p in [OUT/'REGISTRATION.json',OUT/'CACHE_COMPLETE.json',OUT/'PHOTO_REVIEW.json',OUT/'one_swap/COMPLETE.json',OUT/'two_swaps/COMPLETE.json']}))
    print(json.dumps(dict(passed=True,options=len(options),max_error=maxerr,pattern_views=len(views)),indent=2))

if __name__=='__main__':main()
