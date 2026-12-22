"""Matched-footprint place predictions, observed capture distributions and support.

Every scored capture is indexed; no location quota or radius defines a landscape
boundary. Exact radius profiles are available on demand at any requested scale.
"""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from . import geo_heads as H,moments as MO,occasions as O,score as S
from .release_utils import instrument
from .store import atomic_json,atomic_npz,require,sha,fast_identity,same_identity,digest

def prediction_cache_valid(path,identity):
    path=Path(path);receipt=path.with_suffix('.json')
    if not receipt.exists():return False
    saved=json.loads(receipt.read_text())
    return saved.get('identity')==identity and same_identity(saved['file'])

def predict_with_uncertainty(store,key,xy,support_index,bits=None,device='cpu',query_groups=None,source_codes=None):
    """New-acquisition score predictions, in actual or intact reference footprints.

    Supply dependence IDs when known: overlap with training is refused. Without
    them the returned envelope describes a hypothetical new independent capture,
    not confirmation that an existing photograph is independently corroborated.
    """
    from . import calibrate as C
    state,V,mean,_,_=instrument(store,key,device)
    require(state.heads is not None,'The selected instrument has no geographic head')
    reference='intact' if bits is None else 'footprint'
    entry=json.loads((store.out/'calibration'/'calibration.json').read_text())[key]['place_predictive_variation']
    fitted=entry.get(reference,{})
    require(bool(fitted.get('levels')),'This place-error envelope lacks calibration support')
    xy=np.asarray(xy,float);common,_=support_index.predictors(xy,fitted['lengths'],query_groups)
    loc=torch.as_tensor(xy,dtype=torch.float64,device=device)
    with torch.no_grad():
        field=state.heads.f(loc)
        if bits is None:z,extrapolated,missing=H.place_score(state,field,V,mean)
        else:
            b=np.asarray(bits,np.uint64)
            require(len(b)==len(xy) and (b!=0).all(),'Actual footprints must have observed support')
            z=H.view_prediction(b,state,field,V,mean);extrapolated=False;missing=[]
    pred=z.cpu().numpy();specific=np.abs(pred)[:,:,None];envelopes={}
    for level,fit in fitted['levels'].items():
        with np.load(fit['model']) as a:model=dict(a)
        with np.load(fit['offsets']) as a:offset=a['offset']
        envelopes[level]=np.maximum(0,C.predict(model,common,specific)+offset)
    known=np.isfinite(xy).all(1);pred[~known]=np.nan
    for v in envelopes.values():v[~known]=np.nan
    return dict(scores=pred,absolute_error_envelopes=envelopes,reference=reference,
        calibration_status=fitted['status'],reference_support_extrapolated=extrapolated,
        unsupported_training_cells=missing,
        source_in_calibration=None if source_codes is None else np.isin(source_codes,fitted.get('calibrated_source_codes',[])),
        calibrated_source_codes=fitted.get('calibrated_source_codes',[]),
        scope='Verified-sequence new-acquisition variation; transfer to other sources/identity strata unestablished; intact envelope valid for intact views only',
        acquisition_disjointness='verified against training groups' if query_groups is not None else 'not established for an existing capture')

def neighborhood(frame,shards,east,north,radius,anchor_capture=None):
    """Exact supplied radius, whole acquisition sequences excluded for corroboration."""
    xy=frame[['capture_e','capture_n']].to_numpy();valid=np.isfinite(xy).all(1)
    ids=np.flatnonzero(valid)[cKDTree(xy[valid]).query_ball_point([east,north],radius)]
    selected=frame.iloc[ids].copy()
    if anchor_capture is not None:
        anchor=frame.loc[frame.capture_id==anchor_capture]
        if len(anchor):
            if 'group_id' in frame and pd.notna(anchor.group_id.iloc[0]):
                selected=selected[selected.group_id.isna() | selected.group_id.ne(anchor.group_id.iloc[0])]
            same=O.evidence(anchor).occasion_key.iloc[0]
            if pd.notna(same):
                keys=O.evidence(selected).occasion_key
                selected=selected[keys.isna() | keys.ne(same)]
            selected=selected[selected.capture_id!=anchor_capture]
    evidence=O.evidence(selected)
    selected['occasion_key']=evidence.occasion_key
    selected['corroboration_key']=evidence.corroboration_key
    target=set(selected.capture_id.to_numpy());values=[];captures=[]
    for path in shards:
        cap,mean,_=S.capture_arrays(path);mask=np.isin(cap,list(target))
        if mask.any():values.append(np.asarray(mean[mask]));captures.append(cap[mask])
    if not values:return dict(status='no observed support',radius_m=radius)
    scores=np.concatenate(values);capture=np.concatenate(captures)
    metadata=selected.set_index('capture_id').loc[capture]
    verified=metadata.corroboration_key.notna().to_numpy()
    groups=metadata.corroboration_key[verified].unique()
    by_group=np.stack([scores[metadata.corroboration_key.eq(x).fillna(False).to_numpy()].mean(0) for x in groups]) if len(groups) else np.empty((0,scores.shape[1]))
    return dict(radius_m=radius,captures=len(capture),verified_other_occasions=int(metadata.occasion_key.nunique()),
        verified_other_groups=len(groups),
        unresolved_acquisition_captures=int((~verified).sum()),
        quantiles=np.quantile(scores,[.1,.25,.5,.75,.9],axis=0).tolist(),mean=scores.mean(0).tolist(),
        standard_deviation=scores.std(0).tolist(),group_means=by_group.tolist(),
        source_counts=metadata.source_code.value_counts().to_dict(),season_counts=metadata.season.value_counts().to_dict(),
        status='observed distribution; corroboration restricted to verified distinct dependence groups',
        independence='Neither different coordinates nor panorama IDs certify distinct acquisition conditions')

def run(store,args):
    began=time.time();store.verify('corpus_score');MO.set_threads(args);device,_=MO.device_of(args)
    release=store.out/'release';scores=json.loads((release/'scores.json').read_text());key=scores['model']
    state,V,mean,scale,item=instrument(store,key,device)
    metadata=pd.read_parquet(store.out/'captures_partition.parquet')
    metadata=metadata[metadata.capture_supported].copy();extra=O.evidence(metadata)
    for col in extra:metadata[col]=extra[col]
    directory=release/'places';directory.mkdir(exist_ok=True)
    metadata.to_parquet(directory/'capture_locations.parquet',index=False)
    # Axis covariance is measured on observed visual capture means, with equal capture mass.
    K=state.H+state.Q;total=0;sum_z=torch.zeros(K,dtype=torch.float64,device=device);cross=torch.zeros((K,K),dtype=torch.float64,device=device)
    predicted=[]
    prediction_identity=dict(model=key,state=sha(item['axes']['state']),axes=sha(item['axes']['axes']),
        metadata=sha(store.out/'captures_partition.parquet'),code=sha(Path(__file__)),
        geo_heads=sha(Path(H.__file__)))
    for path in scores['capture_shards']:
        cap,z,var=S.capture_arrays(path)
        for start in range(0,len(cap),512):
            zz=torch.as_tensor(np.array(z[start:start+512]),device=device,dtype=torch.float64)
            sum_z+=zz.sum(0);cross+=zz.T@zz;total+=len(zz)
        if state.heads is not None:
            dst=Path(path).with_suffix('.place.npz')
            identity=dict(prediction_identity,capture_ids=digest(cap.tolist()))
            if not prediction_cache_valid(dst,identity):
                xy=metadata.set_index('capture_id').loc[cap,['capture_e','capture_n']].to_numpy();parts=[]
                for start in range(0,len(cap),512):
                    loc=torch.as_tensor(xy[start:start+512],device=device,dtype=torch.float64)
                    f=state.heads.f(loc);zp,extrapolated,_=H.place_score(state,f,V,mean)
                    zp[~torch.isfinite(loc).all(1)]=float('nan');parts.append(zp.cpu().numpy().astype(np.float16))
                atomic_npz(dst,capture_id=cap,scores=np.concatenate(parts),reference_cells=64,
                    reference_support_extrapolated=extrapolated,unsupported_training_cells=np.flatnonzero(state.pi.cpu().numpy()<=0))
                atomic_json(dst.with_suffix('.json'),dict(identity=identity,file=fast_identity(dst,full=False)))
            predicted.append(str(dst))
    covariance=(cross/total-torch.outer(sum_z/total,sum_z/total)).cpu().numpy()
    std=np.sqrt(np.maximum(0,np.diag(covariance)));den=std[:,None]*std[None,:]
    correlation=np.divide(covariance,den,out=np.full_like(covariance,np.nan),where=den>0)
    atomic_npz(directory/'cross_axis.npz',mean=(sum_z/total).cpu().numpy(),covariance=covariance,correlation=correlation)
    calibration=json.loads((store.out/'calibration'/'calibration.json').read_text())[key]['place_predictive_variation']
    manifest=dict(model=key,observed_captures=total,axes=K,metadata=str(directory/'capture_locations.parquet'),
        observed_shards=scores['capture_shards'],place_predictions=predicted,
        place_rule='V^T(R_64 f - m); always compare views using their own R_E',
        geographic_model='available' if predicted else 'not fitted in primary visual fallback',
        place_error_calibration=calibration,
        uncertainty_api='place.predict_with_uncertainty; actual footprints and intact reference have separate envelopes',
        neighborhood_api='place.neighborhood(frame, shards, east, north, radius, anchor_capture)',
        neighborhood_scope='exact requested radius, empirical visual distribution and verified-occasion evidence; no default scientific radius',
        final_18_sites='not selected: exact joint study-design criterion remains unspecified',
        cross_axis='all continuous observed capture-mean covariances; no geographic supervision or exemplars selected')
    atomic_json(directory/'places.json',manifest)
    store.write_receipt('place_estimates',[directory/'places.json',directory/'capture_locations.parquet',directory/'cross_axis.npz'],started=began,
        counts=dict(captures=total,axes=K),extra=dict(partial=True,completed_components=['capture index','continuous cross-axis covariance','on-demand exact neighborhood profiles'],
        incomplete_components=['comprehensive neighborhood atlas','final study selection']));return manifest
