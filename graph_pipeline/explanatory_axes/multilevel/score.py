"""Every supported canonical view, visual-only scores in frozen axis coordinates."""
import json,time,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import model as M,evaluate as E,fit as F,moments as MO
from .release_utils import bundle,instrument
from .store import atomic_json,atomic_npz,atomic_npy,require,sha,fast_identity,same_identity,log

def score_batch(batch,state,V,mean):
    tb=M.as_torch(batch,state.device)
    with torch.no_grad():
        z=(M.view_solve(tb,state)-mean)@V
        diag=M.mask_diagnostics(tb.bits,state,V=V)
    return z,diag

def token_contributions(batch,state,V,mean,axis):
    """Exact additive attribution of one frozen visual score to retained cells.

    This holds the observed footprint fixed. It is not deletion/occlusion
    importance: deleting a token would also change the ridge and mask response.
    Masked cells remain NaN, and the training centering offset is separate.
    """
    from .geo_heads import Footprints
    require(0<=axis<V.shape[1],'Axis outside the frozen instrument')
    tb=M.as_torch(batch,state.device)
    with torch.no_grad():
        rhs=V[:,axis].expand(tb.V,-1)
        dual=Footprints(state).solve(tb.bits,rhs)
        local=dual[:,:state.H][tb.tok_view]
        if state.Q:
            local=local+torch.einsum('thq,tq->th',state.B[tb.tok_cell],dual[:,state.H:][tb.tok_view])
        y=M._tok_dots(tb,state.W,torch.float64,cell=False)-(state.mu_c@state.W)[tb.tok_cell]
        values=(y*local).sum(1)/tb.n_cells[tb.tok_view]
        cells=torch.full((tb.V,64),float('nan'),dtype=torch.float64,device=tb.device)
        cells[tb.tok_view,tb.tok_cell]=values
        offset=-(mean@V[:,axis])
    return dict(cells=cells.cpu().numpy(),offset=float(offset),axis=int(axis),
                score=(torch.nan_to_num(cells).sum(1)+offset).cpu().numpy(),
                meaning='additive retained-token contribution with the observed footprint held fixed')


def score_with_uncertainty(store,key,batch,device='cpu'):
    """Exact on-demand scores and empirically calibrated mask-error envelopes.

    Keeping this function avoids four additional dense corpus-by-axis caches.
    The envelope targets the intact model score; identification flags and the
    natural-mask caveat remain separate from the finite predicted error scale.
    """
    from . import calibrate as C
    state,V,mean,_,_=instrument(store,key,device)
    tb=M.as_torch(batch,device);z,diag=score_batch(batch,state,V,mean)
    common,specific,_=C.predictors(tb,state,V,z)
    calibrations=json.loads((store.out/'calibration'/'calibration.json').read_text())
    entry=calibrations[key];envelopes={}
    for level,rec in entry['levels'].items():
        with np.load(rec['model']) as fitted:model=dict(fitted)
        with np.load(rec['offsets']) as fitted:offset=fitted['offset']
        envelopes[level]=np.maximum(0,C.predict(model,common,specific)+offset)
    return dict(scores=z.cpu().numpy(),absolute_error_envelopes=envelopes,
                unidentified=diag['unidentified'].cpu().numpy(),zero_energy=diag['zero_energy'].cpu().numpy(),
                calibration_status=entry['missing_support_status'],
                interpretation='simulated-mask error relative to an intact model score; natural-mask coverage not guaranteed')

def stream_scores(store,key,stream,device,stage,block=None,batch_views=512):
    state,V,mean,scale,item=instrument(store,key,device)
    src=E.stream_source(store,stream,batch_views,stage=stage,block=block)
    directory=F.trials_root(store)/'_release_scores'/key/stream;directory.mkdir(parents=True,exist_ok=True)
    identity=dict(model=key,state=sha(item['axes']['state']),axes=sha(item['axes']['axes']),
                  views=src.views_sha(),batch_views=batch_views,score_code=sha(Path(__file__)))
    complete=directory/'complete.json'
    if complete.exists():
        record=json.loads(complete.read_text())
        if record['identity']==identity and all(same_identity(p) for p in record['files']):return record
    files=[];offset=0
    for i,batch in enumerate(src.batches()):
        path=directory/f'{i:07d}.npz';meta=directory/f'{i:07d}.json'
        if meta.exists():
            old=json.loads(meta.read_text())
            if old['identity']==identity and same_identity(old['file']):
                files.append(old['file']);offset+=len(batch.rows);continue
        require(shutil.disk_usage(directory).free>20*2**30,'Corpus-score storage boundary; saved shards retained')
        z,d=score_batch(batch,state,V,mean)
        part=src.views.iloc[offset:offset+len(batch.rows)]
        atomic_npz(path,global_index=np.asarray(batch.rows),capture_id=np.asarray(batch.capture),
            scores=z.cpu().numpy().astype(np.float16),support_bits=np.asarray(batch.bits),
            observed_cells=np.asarray(batch.n_cells),rank=d['rank'].cpu().numpy(),
            condition=d['cond'].cpu().numpy(),leverage=d['leverage'].cpu().numpy(),
            unidentified_axes=(d['unidentified']>1e-9).sum(1).cpu().numpy(),
            zero_energy_axes=d['zero_energy'].sum(1).cpu().numpy(),omega=np.asarray(batch.omega))
        file=fast_identity(path,full=False);files.append(file);atomic_json(meta,dict(identity=identity,file=file))
        offset+=len(batch.rows)
        if i%100==0:log('corpus_score',f'{key[:12]} {stream}: {offset}/{len(src.views)} views')
    record=dict(identity=identity,files=files,views=offset,axes=state.H+state.Q,
                score='visual-only; no coordinates/captions/neighbors at inference',dtype='float16',
                exact_on_demand='score.score_batch on original sparse tokens',unsupported='separate ledger, no fabricated scores')
    atomic_json(complete,record);return record

def capture_scores(record,directory):
    """External-memory capture reduction; every canonical view has equal capture share."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    from .store import digest
    identity=digest(record['identity'])
    count=256  # external-memory partitioning only, never a scientific spatial bin
    reduction=directory/'complete.json'
    if reduction.exists():
        done=json.loads(reduction.read_text())
        if done['identity']==identity and all(same_identity(f) for f in done['files']):
            return [Path(p) for p in done['shards']]
    dtype=np.dtype([('capture','<i8'),('scores','<f4',(record['axes'],))])
    spool=directory/'spool';spool.mkdir(exist_ok=True);manifest=spool/'complete.json'
    if (not manifest.exists() or json.loads(manifest.read_text()).get('identity')!=identity or
            not all((spool/f'{b:03d}.bin').exists() for b in range(count))):
        require(shutil.disk_usage(directory).free>record['views']*dtype.itemsize+20*2**30,'Capture-reduction scratch storage boundary')
        handles=[open(spool/f'{b:03d}.bin','wb',buffering=1024*1024) for b in range(count)]
        try:
            for f in record['files']:
                with np.load(f['path']) as z:
                    buckets=z['capture_id']%count
                    for b in np.unique(buckets):
                        use=buckets==b;out=np.empty(int(use.sum()),dtype=dtype)
                        out['capture']=z['capture_id'][use];out['scores']=z['scores'][use]
                        handles[b].write(out.tobytes())
        finally:
            for h in handles:h.close()
        atomic_json(manifest,dict(identity=identity,partitioning='capture_id mod 256; computation only'))
    for b in range(count):
        path=directory/f'captures_{b:03d}.npz';receipt=path.with_suffix('.json')
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if (saved['identity']==identity and same_identity(saved['file']) and
                    all(same_identity(a) for a in saved.get('arrays',[])) and len(saved.get('arrays',[]))==2):continue
        raw=spool/f'{b:03d}.bin'
        if not raw.stat().st_size:continue
        rows=np.fromfile(raw,dtype=dtype);ids=rows['capture'];values=rows['scores']
        u,inv=np.unique(ids,return_inverse=True);n=np.bincount(inv)
        total=np.zeros((len(u),record['axes']),np.float64);ss=np.zeros_like(total)
        np.add.at(total,inv,values);np.add.at(ss,inv,values.astype(np.float64)**2)
        mean=total/n[:,None];var=np.maximum(0,ss/n[:,None]-mean**2)
        mp=path.with_suffix('.mean.npy');vp=path.with_suffix('.variance.npy')
        atomic_npy(mp,mean.astype(np.float32));atomic_npy(vp,var.astype(np.float32))
        atomic_npz(path,capture_id=u,n_views=n,mean_path=str(mp),variance_path=str(vp))
        atomic_json(receipt,dict(identity=identity,file=fast_identity(path,full=False),
            arrays=[fast_identity(mp,full=False),fast_identity(vp,full=False)]))
    paths=[];files=[]
    for b in range(count):
        path=directory/f'captures_{b:03d}.npz';receipt=path.with_suffix('.json')
        if not receipt.exists():continue
        saved=json.loads(receipt.read_text())
        require(saved['identity']==identity,'Mixed capture-reduction identities')
        require(all(same_identity(f) for f in [saved['file'],*saved['arrays']]),'Invalid capture reduction')
        paths.append(path);files.extend([saved['file'],*saved['arrays']])
    atomic_json(reduction,dict(identity=identity,shards=[str(p) for p in paths],files=files))
    # Scratch is reproducible from immutable score shards. Retain only its small manifest.
    for raw in spool.glob('*.bin'):raw.unlink()
    return paths

def capture_arrays(path):
    with np.load(path) as z:
        return z['capture_id'].copy(),np.load(str(z['mean_path']),mmap_mode='r'),np.load(str(z['variance_path']),mmap_mode='r')

def unsupported_views(out):
    """Canonical zero-support views from the inventory, before eligibility filtering."""
    import pyarrow.parquet as pq
    return pq.read_table(Path(out)/'rows.parquet',
        columns=['global_index','capture_id','n_usable','support_status'],
        filters=[('row_role','=',0),('n_usable','=',0)])

def run(store,args):
    started=time.time();store.verify('freeze');MO.set_threads(args);device,_=MO.device_of(args)
    final=json.loads((store.out/'release'/'freeze.json').read_text());key=final['primary']
    record=stream_scores(store,key,'all',device,'corpus_score',block='capture_track_test')
    caps=capture_scores(record,F.trials_root(store)/'_release_scores'/key/'captures')
    import pyarrow.parquet as pq
    unsupported=unsupported_views(store.out)
    d=store.out/'release';d.mkdir(exist_ok=True);pq.write_table(unsupported,d/'zero_support_views.parquet')
    atomic_json(d/'scores.json',dict(model=key,view_scores=record,capture_shards=[str(p) for p in caps],
        captures=sum(len(np.load(p)['capture_id']) for p in caps),axes=record['axes'],
        fit_population='capture-track training only',score_population='every supported canonical corpus view',
        zero_support_rows=len(unsupported),uncertainty_on_demand='score.score_with_uncertainty',
        acquisition_variation='separate footprint-matched place calibration in calibration/calibration.json; applicable only to fitted geographic heads'))
    store.write_receipt('corpus_score',[d/'scores.json',d/'zero_support_views.parquet'],started=started,
        counts=dict(views=record['views'],zero_support_rows=len(unsupported)))
