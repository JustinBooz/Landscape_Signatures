#!/usr/bin/env python3
"""Rank every inventoried temporal place using the frozen geographic head.

User authorized place-first ranking on2026-10-09. These are STATIC predictions
at the 2021 camera coordinates. No inferred before/after image difference.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
from build_study_model_options_20261009 import dump,sha,distances
R=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
INVENTORY=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1'
OUT=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/temporal_places')

def predict():
    import torch
    from explanatory_axes.multilevel import model as M,geo_heads as H
    from explanatory_axes.multilevel.store import same_identity
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    frozen=json.loads((R/'release/freeze.json').read_text());final=json.loads((R/'production/final.json').read_text());item=final['models'][frozen['primary']]
    source=INVENTORY/'panoramas.parquet';allp=pd.read_parquet(source);panos=allp[allp.year==2021].sort_values('endpoint_id').reset_index(drop=True)
    assert len(panos)==22936
    state_path=Path(item['axes']['state']);assert same_identity(item['two_component']['state_two_component'])
    binding=dict(freeze_sha256=sha(R/'release/freeze.json'),source_sha256=sha(source),state=item['two_component']['state_two_component'],axes_sha256=sha(item['axes']['axes']),code_sha256=sha(__file__),coordinates='Exact inventoried 2021 camera e/n; 2026 alternatives share a <=10m matching neighborhood',meaning='Static intact-footprint geographic prediction; not observed photographs or temporal change',axes=2112)
    if (OUT/'INPUTS.json').exists():assert json.loads((OUT/'INPUTS.json').read_text())==binding
    else:dump(OUT/'INPUTS.json',binding)
    panos.to_parquet(OUT/'locations.parquet',index=False)
    if (OUT/'PREDICTED.json').exists():return
    blob=torch.load(state_path,map_location='cpu',weights_only=True,mmap=True);state=M.state_from_dict(blob['state'],'cpu')
    with np.load(item['axes']['axes']) as a:
        V=torch.as_tensor(a['scene_V'],dtype=torch.float64);mean=torch.as_tensor(a['scene_mean'],dtype=torch.float64)
    fp=H.Footprints(state);parts=OUT/'parts';parts.mkdir(exist_ok=True);began=time.time();parity=False
    for start in range(0,len(panos),512):
        dest=parts/f'{start:06d}.npy'
        if dest.exists():continue
        xy=torch.as_tensor(panos.iloc[start:start+512][['e','n']].to_numpy(),dtype=torch.float64)
        with torch.no_grad():
            f=state.heads.f(xy);bits=torch.full((len(xy),),-1,dtype=torch.int64)
            value=(fp.solve(bits,fp.apply(H.cells_of_bits(bits,'cpu'),f))-mean)@V
            if not parity:
                reference,extrap,missing=H.place_score(state,f[:3],V,mean)
                error=float(torch.max(torch.abs(value[:3]-reference)));assert error<1e-9
                dump(OUT/'API_PARITY.json',dict(passed=True,max_absolute_error=error,reference_support_extrapolated=extrap,unsupported_training_cells=missing));parity=True
        z=value.numpy().astype(np.float32);assert z.shape==(len(xy),2112) and np.isfinite(z).all()
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as handle:np.save(handle,z)
        tmp.replace(dest);print(json.dumps(dict(stage='place_prediction',locations=min(start+512,len(panos)),total=len(panos),seconds=time.time()-began)),flush=True)
    scores=np.concatenate([np.load(p) for p in sorted(parts.glob('*.npy'))]);assert scores.shape==(len(panos),2112)
    np.save(OUT/'predicted_place_scores.npy',scores)
    dump(OUT/'PREDICTED.json',dict(locations=len(panos),axes=2112,locations_sha256=sha(OUT/'locations.parquet'),scores_sha256=sha(OUT/'predicted_place_scores.npy'),seconds=time.time()-began,place_error_envelope='deferred in release',geographic_transfer='contiguous-territory confirmation remains pending',observed_image_scores=False))

def rank():
    p=pd.read_parquet(OUT/'locations.parquet');x=np.load(OUT/'predicted_place_scores.npy');pairs=pd.read_parquet(INVENTORY/'pairs.parquet');rng=np.random.default_rng(20261009)
    # Three review groupings reflect the three requested paired locations, not
    # three inferred environmental categories or an obligatory final quota.
    cc=x[rng.choice(len(x),3,replace=False)].astype(np.float64);history=[]
    for _ in range(40):
        d=distances(x.astype(np.float64),cc);g=d.argmin(1);near=d[np.arange(len(x)),g];history.append(float(near.mean()));new=cc.copy()
        for j in range(3):
            use=g==j;w=1/np.maximum(near[use],1e-8);new[j]=w@x[use]/w.sum()
        if np.max(np.abs(new-cc))<1e-7:cc=new;break
        cc=new
    d=distances(x.astype(np.float64),cc);g=d.argmin(1);near=d[np.arange(len(x)),g]
    p['review_group']=g+1;p['distance_to_place_prototype']=near
    # Aggregate all pair associations, not only the nearest after image.
    b=pd.read_parquet(INVENTORY/'buildings.parquet').set_index('EGID');meta=[]
    for endpoint,q in pairs.groupby('before_endpoint_id'):
        egids=sorted(set(int(e) for es in q.egids for e in es));bb=b.loc[egids]
        meta.append(dict(endpoint_id=endpoint,pair_options=len(q),building_count=len(egids),registered_building_area_m2=float(bb.GAREA.sum(min_count=1)),municipality=' / '.join(sorted(bb.GGDENAME.unique())),canton=' / '.join(sorted(bb.GDEKT.unique())),same_camera_pair_options=int(q.same_camera_type.sum()),minimum_pair_separation_m=float(q.separation_m.min()),egids=egids))
    p=p.merge(pd.DataFrame(meta),on='endpoint_id',validate='one_to_one');assert len(p)==22936
    p=p.sort_values(['review_group','distance_to_place_prototype','endpoint_id']);p['model_review_rank']=p.groupby('review_group').cumcount()+1
    p['building_area_percentile']=p.registered_building_area_m2.rank(pct=True,method='average')
    p.to_parquet(OUT/'all_ranked_locations.parquet',index=False)
    options=[]
    for j,q in p.groupby('review_group'):
        for name,z in [('nearest place profiles',q),('larger registered projects',q[q.building_area_percentile>=.75])]:
            chosen=[]
            for row in z.to_dict('records'):
                xy=np.array([row['e'],row['n']])
                if chosen and np.linalg.norm(np.array(chosen)-xy,axis=1).min()<1000:continue
                chosen.append(xy);options.append(dict(**row,option_reason=name,option_number=len(chosen)))
                if len(chosen)==6:break
    pd.DataFrame(options).to_parquet(OUT/'review_options.parquet',index=False)
    q=pairs.merge(p[['endpoint_id','review_group','model_review_rank','distance_to_place_prototype','building_area_percentile']],left_on='before_endpoint_id',right_on='endpoint_id',validate='many_to_one')
    assert len(q)==157591;q.to_parquet(OUT/'all_ranked_pairs.parquet',index=False)
    dump(OUT/'RANKED.json',dict(locations=len(p),pairs=len(q),option_rows=len(options),unique_review_locations=len(set(z['endpoint_id'] for z in options)),history=history,metric='all2112 geographic coordinates, unwhitened Euclidean; equal weight per distinct 2021 endpoint',display_rule='six geographically separated (>=1km) nearest profiles per review group, plus six with registered building area in the upper national candidate quartile; neither condition excludes any row from complete rankings',building_area_meaning='sum of current registered areas for associated2022-2025 buildings, not measured net change or visible construction',three_groups_are_review_navigation=True,final_selection=False,observed_image_scores=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['predict','rank']);a=ap.parse_args()
    predict() if a.action=='predict' else rank()
