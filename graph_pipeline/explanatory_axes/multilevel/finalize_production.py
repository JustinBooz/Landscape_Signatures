"""Freeze named model identities, all axis coordinates and explicit fallback claims.

No calibration/test observation enters this stage. Missing replication withholds
the affected claim; a predeclared visual fallback stays usable.
"""
from dataclasses import replace
import json,time
from pathlib import Path
import numpy as np
import torch
from . import fit as F,production as P,model as M,moments as MO,geographic as G,joint as J
from .execution import run_resilient_trial
from .resources import open_session,BudgetInterrupted
from .store import atomic_json,require,sha,StageRefused


def field_overlap(a,b,pi):
    """Training-reference field inner products, all cells/directions retained."""
    c=a.W.T@b.W
    aq=torch.einsum('c,hk,ckq->hq',pi,c,b.B)
    qa=torch.einsum('c,chq,hk->qk',pi,a.B,c)
    qq=torch.einsum('c,chq,hk,ckr->qr',pi,a.B,c,b.B)
    return torch.cat([torch.cat([c,aq],1),torch.cat([qa,qq],1)],0)


def run(store,args):
    budget=open_session(store.out/'geographic_production'/'resources.json',F.trials_root(store))
    status='failed'
    try:
        result=_run(store,args,budget);status='complete';return result
    except BudgetInterrupted as error:
        status='budget_interrupted'
        atomic_json(store.out/'production'/'production_fit_status.json',
                    dict(status=status,receipt_written=False,resumable=True,reason=str(error),checkpoint=error.checkpoint))
        raise SystemExit(79) from error
    finally:
        budget.close(status)


def _run(store,args,budget):
    begun=time.time();store.verify('visual_fit');store.verify('geographic_fit')
    MO.set_threads(args);device,_=MO.device_of(args)
    directory=store.out/'production';visual=json.loads((directory/'visual_production.json').read_text())
    geo=json.loads((store.out/'geographic_production'/'geographic_production.json').read_text())
    models={h:dict(hash=h,axes=a,kind='visual',status='fitted') for h,a in visual['axes'].items()}
    for row in visual['completed']:
        if row['hash'] in models:models[row['hash']]['config']=row['config']
    fallback=visual['visual_nomination']['hash'];candidate=geo.get('joint_nomination')
    provider=F.StoreProvider(store,fit_batch=1024,eval_batch=1024)
    visual_replications=[]
    main_cfg=F.TrialConfig.from_dict(models[fallback]['config'])
    reference,_=F.load_state(store,main_cfg,device)
    # Report the two already-fitted halves, and run the registered second start
    # of the actual full-fit winner. This is distinct from a geographic refit.
    def same_configuration(row):
        other=F.TrialConfig.from_dict(row['config'])
        return replace(other,stream=main_cfg.stream).canonical()==main_cfg.canonical()
    half_rows=list({r['hash']:r for r in visual['completed'] if r['stream'] in ('fitA','fitB') and same_configuration(r)}.values())
    for half in ('fitA','fitB'):
        if any(r['stream']==half for r in half_rows):continue
        # A full-fit content comparator can become the actual nominee. Its own
        # halves must then be fitted; halves of the former nominee do not count.
        hc=replace(main_cfg,stream=half).canonical()
        try:
            hr=run_resilient_trial(store,hc,device,provider=provider,decisive=True)
            half_rows.append(dict(stream=half,hash=hc.hash(),config=hc.as_dict(),status=hr['status']))
        except (StageRefused,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
            half_rows.append(dict(stream=half,hash=hc.hash(),config=hc.as_dict(),status='incomplete',reason=str(error)))
    for row in half_rows:
        rec=dict(stream=row['stream'],status=row['status'],hash=row['hash'])
        if row['status']=='converged':
            state,_=F.load_state(store,F.TrialConfig.from_dict(row['config']),device)
            rec['field_singular_values']=torch.linalg.svdvals(field_overlap(reference,state,reference.pi)).cpu().tolist()
        visual_replications.append(rec)
    try:
        second=replace(main_cfg,seed=1,init='pca')
        rec=run_resilient_trial(store,second,device,provider=provider,decisive=True)
        row=dict(stream='fit',seed=second.canonical().seed,hash=second.hash(),status=rec['status'],
                 replication_kind='deterministic closed-form solution; no random initialization' if F.is_closed_form(second) else 'second initialization')
        if rec['status']=='converged':
            state,_=F.load_state(store,second,device)
            row['field_singular_values']=torch.linalg.svdvals(field_overlap(reference,state,reference.pi)).cpu().tolist()
        visual_replications.append(row)
    except (StageRefused,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
        visual_replications.append(dict(stream='fit',seed=1,status='incomplete',reason=str(error)))
    atomic_json(directory/'visual_replications.json',visual_replications)
    replications=[]
    if candidate is not None:
        cfg=F.TrialConfig.from_dict(candidate['config'])
        axes=P.freeze_axes(store,cfg,device,provider,directory/'axes'/cfg.hash())
        models[cfg.hash()]=dict(hash=cfg.hash(),config=cfg.as_dict(),axes=axes,kind='joint',status='provisional')
        # Half fits use their own visual means/bases and their own geographic landmarks.
        # A second initialization changes only the registered initialization seed.
        from . import geo_route as RT
        family=json.loads((store.out/'geographic_production'/'head_screen'/'screen.json').read_text())['config']
        for stream,seed in [('fitA',0),('fitB',0),('fit',1)]:
            started=time.time()
            try:
                budget.check()
                vc=replace(cfg,stream=stream,heads=(),beta=0.,lambda_f=0.,init='pca',seed=seed)
                rec=run_resilient_trial(store,vc,device,provider=provider,decisive=True)
                require(rec['status']=='converged','Visual initialization refit incomplete')
                state,_=F.load_state(store,vc,device)
                train=G.cache_for(store,state,vc,stream,provider)
                selection=G.cache_for(store,state,vc,'selection',provider)
                d=directory/'joint_refits'/f'{stream}-{seed}'
                features=[RT.feature_for_any(store,train,length,d/'features'/str(length),device,check=budget.check)[0] for length in family['lengths']]
                heads,hr,_=RT.fit_any(store,state,train,selection,features,family['ranks'],cfg.lambda_f,d/'head',budget=budget)
                require(hr['solver_converged'],'Half-specific geographic initialization incomplete')
                seed_head=d/'seed.pt';G.save_head(seed_head,heads,dict(stream=stream,seed=seed))
                rc=replace(cfg,stream=stream,seed=seed,init='extend:'+vc.hash(),
                           heads=({'checkpoint':str(seed_head),'sha256':sha(seed_head)},))
                fitted=J.run_resilient_joint(store,rc,device,provider,budget=budget)
                row=dict(stream=stream,seed=seed,config=rc.as_dict(),hash=rc.hash(),status=fitted['status'])
                if fitted['status']=='converged':
                    a,_=F.load_state(store,cfg,device);b,_=F.load_state(store,rc,device)
                    cross=field_overlap(a,b,a.pi)
                    row['field_singular_values']=torch.linalg.svdvals(cross).cpu().tolist()
                    row['comparison']='continuous field overlap under full-fit cell weights; no threshold creates stable axes'
                replications.append(row)
            except BudgetInterrupted:
                raise
            except StageRefused as error:
                replications.append(dict(stream=stream,seed=seed,status='incomplete',reason=str(error)))
            finally:
                budget.flush(event=dict(label=f'final-refit-{stream}-{seed}',seconds=time.time()-started,
                                        status=replications[-1]['status'] if replications else 'interrupted'))
                atomic_json(directory/'joint_replications.json',replications)
        replicated=len(replications)==3 and all(r['status']=='converged' for r in replications)
        models[cfg.hash()]['replication_complete']=replicated
        models[cfg.hash()]['status']='selection-supported candidate' if replicated and candidate['decision'].get('confirmed_comparison') else 'exploratory candidate'
    # Which completed comparisons need final confirmation is frozen explicitly.
    claims=[]
    for row in visual['completed']:
        if main_cfg.Q and row['status']=='converged' and row['stream']=='fit' and row['role'] in ('position_reassigned','parameter_matched_content','adequate_larger_content'):
            claims.append(dict(id='configuration_'+row['role'],candidate=fallback,comparator=row['hash'],metric='s',
                comparator_config=row['config'],fallback=next((x['hash'] for x in visual['completed'] if x['role']=='content_fallback' and x['stream']=='fit' and x['status']=='converged'),fallback),
                status='pending confirmation',requires_complete_refits=True))
    if main_cfg.Q:
        content=next((r['hash'] for r in visual['completed'] if r['role']=='content_fallback' and
                      r['stream']=='fit' and r['status']=='converged'),None)
        require(content in models,'No converged and frozen content fallback for the configuration candidate')
        for role in ('position_reassigned','parameter_matched_content','adequate_larger_content'):
            if not any(c['id']=='configuration_'+role for c in claims):
                claims.append(dict(id='configuration_'+role,candidate=fallback,metric='s',fallback=content,
                    status='comparison incomplete; promotion withheld',comparison_available=False))
    if candidate is not None:
        claims.append(dict(id='geographic_recurrence',candidate=candidate['hash'],comparator=fallback,fallback=fallback,
            metric='g',status='pending separate geographic/capture confirmation',
            numerically_eligible=bool(candidate.get('decision',{}).get('confirmed_comparison',False)),
            replication_complete=models[candidate['hash']].get('replication_complete',False)))
    final=dict(models=models,primary=fallback,exploratory=candidate['hash'] if candidate else fallback,
        visual_fallback=fallback,claims=claims,visual_incomplete_refits=visual.get('incomplete_refits',[]),
        joint_replications=replications,visual_replications=visual_replications,
        visual_arrangement_refits=visual.get('arrangement_refits',{}),
        visual_replication_complete=len(visual_replications)==3 and all(r['status']=='converged' for r in visual_replications),
        coordinates_frozen=True,calibration_accessed=False,test_accessed=False,
        final_18_site_rule='not specified; release candidate evidence without imposing an axis/site quota',
        geographic_challenge_status='pending contiguous-territory refits and confirmation')
    path=directory/'final.json';atomic_json(path,final)
    products=[path]
    for m in models.values():products += [Path(m['axes']['axes']),Path(m['axes']['state'])]
    store.write_receipt('production_fit',products,started=begun,
        split_sha256=store.read_receipt('partitions')['split_sha256'],counts=dict(models=len(models),claims=len(claims)),
        extra=dict(claims_freeze_sha256=sha(path),coordinates_frozen=True,geographic_transfer_pending=True))
    return final
