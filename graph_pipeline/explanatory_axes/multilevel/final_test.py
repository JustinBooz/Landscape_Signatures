"""One frozen capture-track confirmation analysis, resumable from its receipts."""
from dataclasses import replace
import json,time
from pathlib import Path
import numpy as np
import torch
from . import fit as F,evaluate as E,model as M,moments as MO,calibrate as CAL,geographic as G
from .release_utils import bundle,instrument,open_confirmation
from .store import atomic_json,require,sha,same_identity

def supported(p):
    return (p.get('inference_status') in (E.STATUS_ELIGIBLE,E.STATUS_REGISTERED_SCALE) and
            p['lo'] is not None and p['lo']>0 and not p.get('prevents_scale_robust_promotion',False)
            and not p.get('unqualified_national_claim_prevented',False))

def geographic_losses(store,state,src):
    values=[];means=[];known=[]
    with torch.no_grad():
        for batch in src.batches():
            tb=M.as_torch(batch,state.device);inputs=M.G_inputs(tb,state)
            f=state.heads.f(tb.coords);ok=torch.isfinite(tb.coords).all(1)
            loss=M.G_losses(inputs,state,f);loss[~ok]=float('nan')
            values.append(loss.cpu().numpy());means.append(inputs['d1'].cpu().numpy());known.append(ok.cpu().numpy())
    return E.capture_losses(src.views,dict(g=np.concatenate(values),d1=np.concatenate(means)),keys=['g','d1'])[0]

def run(store,args):
    from . import place_calibrate as PC
    begun=time.time();store.verify('calibrate');final=bundle(store);MO.set_threads(args);device,_=MO.device_of(args)
    directory=store.out/'confirmation';directory.mkdir(exist_ok=True)
    if store.read_receipt('final_test'):
        store.verify('final_test');return json.loads((directory/'confirmation.json').read_text())
    open_confirmation(store,'capture_track_test','final_test')
    src=E.stream_source(store,'test',512,stage='final_test',block='capture_track_test')
    designs=E.block_design(store);evaluations={};products=[]
    todo={h:m['config'] for h,m in final['models'].items()}
    for claim in final['claims']:
        if 'comparator_config' in claim:todo[claim['comparator']]=claim['comparator_config']
    for key,config in todo.items():
        cfg=F.TrialConfig.from_dict(config);state,_=F.load_state(store,cfg,device)
        out=directory/key;out.mkdir(exist_ok=True)
        identity=dict(model=key,source=src.views_sha(),freeze=store.read_receipt('production_fit')['extra']['claims_freeze_sha256'],
                      code=sha(Path(__file__)),evaluate=sha(Path(E.__file__)))
        cached=out/'confirmation_identity.json';summary=None
        if cached.exists() and (out/'test_summary.json').exists():
            previous=json.loads(cached.read_text())
            require(previous['identity']==identity,'Confirmation implementation changed after this analysis began')
            saved=json.loads((out/'test_summary.json').read_text())
            if sha(out/'test_summary.json')==previous['summary_sha256'] and all(same_identity(f) for f in saved['files'].values()):summary=saved
        if summary is None:
            summary=E.evaluate_state(store,replace(state,heads=None),src,out,device,reassign=cfg.reassign_positions,
                                     controls=E.CONTROLS,decisive=True,stage='final_test',block='capture_track_test')
            atomic_json(cached,dict(identity=identity,summary_sha256=sha(out/'test_summary.json')))
        evaluations[key]=dict(summary=summary,losses=str(out));products.append(out/'test_summary.json')
    claims=[]
    for claim in final['claims']:
        row=dict(claim)
        if not claim.get('comparison_available',True):
            row.update(confirmed=False,evidence=None,reason='Required comparator was not completed before the freeze')
            claims.append(row);continue
        if claim['metric']=='s':
            a=E.load_capture_losses(Path(evaluations[claim['candidate']]['losses']),'test',reference=False)
            b=E.load_capture_losses(Path(evaluations[claim['comparator']]['losses']),'test',reference=False)
            require(np.array_equal(a.capture_id,b.capture_id),'Confirmation captures differ')
            meta=E.capture_meta(store,a.capture_id.to_numpy(),columns=('creator_id',))
            p=E.paired_bootstrap(a.s.to_numpy(),b.s.to_numpy(),a.group_id.to_numpy(),designs,
                                creator=meta.creator_id.to_numpy(),purpose='capture-confirmation-'+claim['id'])
            # Unrelated failed trials remain in the ledger without vetoing a
            # completed claim. Configuration does require its own half-fit
            # arrangement gains, not just converged nominal half checkpoints.
            refits=final.get('visual_arrangement_refits',{})
            complete=final.get('visual_replication_complete',False) and all(
                supported(refits.get(half,{})) for half in ('fitA','fitB'))
            row.update(evidence=p,confirmed=bool(complete and supported(p)),replication_complete=complete)
        else:
            candidate=F.TrialConfig.from_dict(final['models'][claim['candidate']]['config'])
            state,_=F.load_state(store,candidate,device)
            a=geographic_losses(store,state,src)
            base=F.TrialConfig.from_dict(final['models'][claim['comparator']]['config']);bst,_=F.load_state(store,base,device)
            heads,_=G.load_head(store.out/'geographic_production'/'head_screen'/'selected_heads.pt',device)
            b=geographic_losses(store,replace(bst,heads=heads),src)
            meta=E.capture_meta(store,a.capture_id.to_numpy());verified=meta.identity_stratum.to_numpy()==0
            ca=a.g.to_numpy();cb=b.g.to_numpy();ca[~verified]=np.nan;cb[~verified]=np.nan
            p=E.paired_bootstrap(ca,cb,a.group_id.to_numpy(),designs,creator=meta.creator_id.to_numpy(),purpose='geographic-capture-confirmation')
            cm=a.d1.to_numpy();cm[~verified]=np.nan
            p0=E.paired_bootstrap(ca,cm,a.group_id.to_numpy(),designs,creator=meta.creator_id.to_numpy(),purpose='geographic-mean-confirmation')
            row.update(evidence=p,against_cell_means=p0,confirmed=bool(claim.get('replication_complete') and claim.get('numerically_eligible',False) and supported(p) and supported(p0)),
                       scope='verified-sequence capture-track transfer; distant geographic transfer not established')
        claims.append(row)
    calibration=json.loads((store.out/'calibration'/'calibration.json').read_text());coverage={}
    place_coverage={};support=None
    for key,c in calibration.items():
        record=CAL.dataset(store,key,'test',device,'final_test','capture_track_test')
        levels={}
        for level,fit in c['levels'].items():
            model=dict(np.load(fit['model']));offset=np.load(fit['offsets'])['offset'];by_treatment={}
            for treatment,label in [(None,'both'),(0,'empirical_footprint'),(1,'count_matched_random')]:
                ids,residual=CAL.residual_maxima(record,model,treatment=treatment)
                meta=E.capture_meta(store,ids,columns=('source_code',))
                strata={}
                for source in sorted(meta.source_code.unique()):
                    use=meta.source_code.to_numpy()==source
                    strata[str(source)]=dict(captures=int(use.sum()),capture_coverage=np.mean(residual[use]<=offset,axis=0).tolist())
                by_treatment[label]=dict(captures=len(ids),capture_coverage=np.mean(residual<=offset,axis=0).tolist(),by_source=strata)
            levels[level]=by_treatment
        coverage[key]=dict(levels=levels,status='empirical intact-reference simulated-mask coverage',fit_status=c['missing_support_status'])
        place=c.get('place_predictive_variation',{})
        if isinstance(place,dict) and any(place.get(ref,{}).get('levels') for ref in ('footprint','intact')):
            if support is None:support=PC.training_support(store)
            place_coverage[key]=PC.confirmation(store,key,place,device,support)
    out=dict(claims=claims,evaluations=evaluations,coverage=coverage,place_error_coverage=place_coverage,coordinates_unchanged=True,
        geographic_challenge='pending contiguous-territory refits; no spatial-transfer confirmation claimed',
        source_transfer='pending registered source-transfer fits',
        test_selection='predeclared claims/comparators only; no new capacity, axis rotation or vocabulary selected')
    atomic_json(directory/'confirmation.json',out)
    store.write_receipt('final_test',[directory/'confirmation.json',*products],started=begun,counts=dict(claims=len(claims)))
    return out
