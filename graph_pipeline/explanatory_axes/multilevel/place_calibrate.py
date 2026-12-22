"""Held-out acquisition variation around footprint-matched geographic scores.

This is separate from simulated missing-patch error. It predicts the variation
of a new recorded capture, not uncertainty of an unobserved true landscape mean.
"""
import json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import model as M,geo_heads as H,evaluate as E,fit as F,occasions as O,calibrate as C
from .place_support import SupportIndex
from .release_utils import instrument
from .store import require,atomic_json,atomic_npz,fast_identity,same_identity,sha,log


def training_support(store):
    import pickle,os
    from . import place_support
    directory=store.out/'calibration'/'training_support';directory.mkdir(parents=True,exist_ok=True)
    path=directory/'index.pkl';receipt=directory/'index.json'
    identity=dict(metadata=sha(store.out/'captures_partition.parquet'),
        support=sha(Path(place_support.__file__)),adapter=sha(Path(__file__)))
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['identity']==identity and same_identity(old['file']):
            with path.open('rb') as f:return pickle.load(f)
    frame=pd.read_parquet(store.out/'captures_partition.parquet',columns=['capture_id','capture_key','group_id',
        'capture_e','capture_n','capture_supported','capture_track','source_code','season','identity_stratum','sequence_id'])
    index=SupportIndex(frame[frame.capture_supported & frame.capture_track.eq(0)])
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:pickle.dump(index,f,protocol=5)
    os.replace(temp,path)
    atomic_json(receipt,dict(identity=identity,file=fast_identity(path,full=False),
        training_captures=len(index.points),dependence_groups=len(index.groups),
        scope='training metadata only; no token, score, caption or held-out outcome accessed'))
    return index


def dataset(store,key,stream,device,index,reference='footprint',stage='calibrate',block=None):
    require(reference in ('footprint','intact'),'Unknown place-calibration reference')
    state,V,mean,_,item=instrument(store,key,device)
    require(state.heads is not None,'No fitted geographic prediction in this instrument')
    lengths=sorted(set(float(h.length) for h in state.heads.heads))
    src=E.stream_source(store,stream,256,stage=stage,block=block)
    cap=pd.read_parquet(store.out/'captures_partition.parquet',columns=['capture_id','capture_key','group_id',
        'capture_e','capture_n','source_code','season','identity_stratum','sequence_id']).set_index('capture_id')
    meta=cap.loc[src.views.capture_id.unique()]
    eligible=O.evidence(meta.reset_index()).independent_support_eligible.to_numpy()
    eligible = eligible & np.isfinite(meta[['capture_e','capture_n']].to_numpy()).all(1)
    views=src.views[src.views.capture_id.isin(meta.index[eligible])]
    if reference=='intact':views=views[views.n_usable==64]
    counts=views.groupby('capture_id').size();P=len(counts);accepted=set(views.global_index.to_numpy())
    identity=dict(model=key,stream=stream,views=src.views_sha(),reference=reference,
        state=sha(item['axes']['state']),axes=sha(item['axes']['axes']),code=sha(Path(__file__)),
        support_code=sha(Path(__file__).with_name('place_support.py')),
        metadata=sha(store.out/'captures_partition.parquet'))
    directory=F.trials_root(store)/'_place_calibration'/key/stream/reference
    directory.mkdir(parents=True,exist_ok=True);complete=directory/'complete.json'
    if complete.exists():
        saved=json.loads(complete.read_text())
        if saved['identity']==identity and all(same_identity(f) for f in saved['files']):return saved
    files=[];rows=0;names=None
    for i,b in enumerate(src.batches()):
        use=np.fromiter((int(r) in accepted for r in b.rows),bool,count=len(b.rows))
        if not use.any():continue
        path=directory/f'{i:07d}.npz';receipt=path.with_suffix('.json')
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['identity']==identity and same_identity(old['file']):
                files.append(old['file']);rows+=old['rows'];names=old['predictors'];continue
        require(shutil.disk_usage(directory).free>20*2**30,'Place-calibration storage boundary; checkpoints preserved')
        tb=M.as_torch(b,device)
        part,vi=M.subset_tokens(tb,torch.as_tensor(use,device=device)[tb.tok_view])
        ids=np.asarray(b.capture)[vi.cpu().numpy()];info=cap.loc[ids]
        xy=info[['capture_e','capture_n']].to_numpy(float)
        # Per-batch repeated faces share support, but retain equal within-capture
        # visual weighting. Exact group exclusion is asserted by the index.
        unique,inverse=np.unique(ids,return_inverse=True)
        uinfo=cap.loc[unique]
        common,diagnostics=index.predictors(uinfo[['capture_e','capture_n']].to_numpy(float),lengths,
            query_groups=uinfo.group_id.to_numpy())
        common=common[inverse];names=diagnostics['names']
        with torch.no_grad():
            observed=(M.view_solve(part,state)-mean)@V
            field=state.heads.f(torch.as_tensor(xy,dtype=torch.float64,device=device))
            predicted=H.view_prediction(part.bits,state,field,V,mean)
        atomic_npz(path,capture_id=ids,global_index=np.asarray(b.rows)[vi.cpu().numpy()],
            bits=np.asarray(b.bits)[vi.cpu().numpy()],treatment=np.zeros(len(ids),np.int8),
            weight=1/(P*counts.reindex(ids).to_numpy()),common=common.astype(np.float32),
            specific=predicted.abs().cpu().numpy().astype(np.float32)[:,:,None],
            error=(observed-predicted).abs().cpu().numpy().astype(np.float32),
            source_code=info.source_code.to_numpy(),season=info.season.to_numpy())
        f=fast_identity(path,full=False);files.append(f);rows+=len(ids)
        atomic_json(receipt,dict(identity=identity,file=f,rows=len(ids),predictors=names))
        if i%100==0:log('calibrate',f'place {key[:12]} {stream}/{reference}: {rows} views')
    out=dict(identity=identity,files=files,rows=rows,captures=P,axes=state.H+state.Q,predictors=names,
        lengths=lengths,reference=reference,eligible_stratum='verified dependence groups disjoint from training',
        eligible_source_codes=sorted(map(int,cap.loc[counts.index].source_code.unique())),
        unavailable_captures=int(src.views.capture_id.nunique()-P),
        estimand='new-capture visual-score variation around V^T(R_E f - m)')
    atomic_json(complete,out);return out


def calibrate_model(store,key,device,index):
    directory=store.out/'calibration'/'place'/key;directory.mkdir(parents=True,exist_ok=True)
    products=[];out={}
    for reference in ('footprint','intact'):
        selection=dataset(store,key,'selection',device,index,reference)
        calibration=dataset(store,key,'calibration',device,index,reference)
        if not selection['captures'] or not calibration['captures']:
            out[reference]=dict(status='unavailable: no eligible independent-acquisition support',levels={});continue
        levels={}
        path=directory/f'{reference}_0.9.npz'
        model,fit=C.fit_quantile(selection,path,device,tau=.9)
        ids,residual=C.residual_maxima(calibration,model)
        products += [path,path.with_suffix('.json')]
        for level in (.5,.8,.9,.95):
            offsets=directory/f'{reference}_{level}_offset.npz'
            atomic_npz(offsets,offset=np.quantile(residual,level,axis=0,method='higher'),level=level)
            levels[str(level)]=dict(model=str(path),offsets=str(offsets),fit=fit,calibration_captures=len(ids))
            products.append(offsets)
        out[reference]=dict(levels=levels,status='empirically calibrated' if all(x['fit']['converged'] for x in levels.values()) else 'quantile optimization incomplete',
            predictors=selection['predictors'],lengths=selection['lengths'],
            eligible_stratum=selection['eligible_stratum'],
            calibrated_source_codes=calibration['eligible_source_codes'],
            selection_captures=selection['captures'],calibration_captures=calibration['captures'],
            scope='observed-footprint prediction on eligible captures' if reference=='footprint' else 'all-64-cell reference; intact eligible captures only')
    out['interpretation']='Acquisition variation, not a posterior for an objective landscape mean; empirical dependent-data coverage only'
    return out,products


def confirmation(store,key,entry,device,index):
    out={}
    for reference in ('footprint','intact'):
        if not entry.get(reference,{}).get('levels'):continue
        record=dataset(store,key,'test',device,index,reference,'final_test','capture_track_test')
        if not record['captures']:
            out[reference]=dict(status='unavailable: no eligible test captures');continue
        levels={}
        for level,fit in entry[reference]['levels'].items():
            with np.load(fit['model']) as z:model=dict(z)
            with np.load(fit['offsets']) as z:offset=z['offset']
            ids,residual=C.residual_maxima(record,model)
            meta=E.capture_meta(store,ids,columns=('source_code',))
            strata={}
            for source in sorted(meta.source_code.unique()):
                use=meta.source_code.to_numpy()==source
                strata[str(source)]=dict(captures=int(use.sum()),coverage=np.mean(residual[use]<=offset,axis=0).tolist())
            levels[level]=dict(captures=len(ids),coverage=np.mean(residual<=offset,axis=0).tolist(),by_source=strata)
        out[reference]=dict(levels=levels,status='held-out empirical new-capture error coverage',fit_status=entry[reference]['status'])
    return out
