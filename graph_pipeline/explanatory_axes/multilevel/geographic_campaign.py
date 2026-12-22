"""Automatic full-population head screening and sequential joint candidates.

Ends at a training/selection nomination. Replication, final claims freeze and
held-out confirmation remain explicit subsequent stages, never implicit passes.

Budget (user 2026-10-05 14:06: "connect the shared deadline and checkpoint handling
before that stage starts"; solver repair 2026-10-05, "Effective budget and
recovery"). All time of the stage accrues to one shared session on
geographic_production/resources.json (resources.open_session with
MLAXES_GEO_HOURS: the record, scope and limit of the preliminary stage, cumulative
over every session and never reset on restart). It is passed to the screen and to
every joint trial, whose head fits check it at every row block and cycle; each trial
is a unit of it, so nothing is charged separately and nothing is counted twice. A
BudgetInterrupted is resumable: no geographic_fit receipt is written (release cannot
proceed without geography), geographic_fit_status.json records the interruption and
the stage exits with EXIT_BUDGET_INTERRUPTED; a rerun with a larger cumulative
MLAXES_GEO_HOURS reuses every completed trial, head fit, statistic and fit state.
Other refusals keep the partial receipt of run().
"""
from dataclasses import replace
import json
import time
from pathlib import Path
import numpy as np
from . import fit as F, model as M, search as S, selection as SEL, evaluate as EV
from . import geographic as G, joint as J, moments as MO
from .execution import run_resilient_trial
from .store import atomic_json, require, log, sha

# Process exit status of a resumable budget interruption (time limit, storage reserve or stop request), raised by run() as
# SystemExit: distinct from the cli's 1 (error), 2 (refused) and 3 (pending amendment), from the scheduler's run-trial
# codes 4 and 75 and from signal exits (>= 128).
EXIT_BUDGET_INTERRUPTED = 79
STATUS_FILE = 'geographic_fit_status.json'   # in geographic_production/: the outcome of the latest run of this stage
JOINT_SEED = 'joint_seed_heads.pt'           # in geographic_production/: the geographic seed of every joint trial


def _same(a,b):
    """Exact equality of two loaded checkpoint values (tensors bitwise with dtype and shape; containers recursively)."""
    import torch
    if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
        return (isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape
                and torch.equal(a,b))
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(_same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return isinstance(b,(list,tuple)) and len(a)==len(b) and all(_same(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b


def joint_seed(directory,screen):
    """The geographic seed manifest of every joint trial (checkpoint, sha256, lengths, ranks); the formal and the
    preliminary stage both take it from here. A trial's configuration hash binds the seed file's sha256, and the screen
    rewrites head_screen/selected_heads.pt on every run with its ledger row (attempts, reuse flags), so seeding from that
    file re-hashed every joint trial on a rerun: nothing completed was reused and nothing interrupted resumed (found
    2026-10-05 with the budget repair). The seed file holds the screen's selected heads model unchanged (its saved state)
    with the selected configuration (key, lengths, ranks, ridge) and is rewritten only when either changes, so its sha256
    and every joint trial's hash survive reruns that select the same heads."""
    import torch
    from .model import _plain
    config=screen['config']
    blob=dict(heads=torch.load(directory/'head_screen'/'selected_heads.pt',map_location='cpu',weights_only=True)['heads'],
              extra=_plain(dict(source='head_screen/selected_heads.pt',key=config['key'],lengths=list(config['lengths']),
                                ranks=list(config['ranks']),lambda_f=float(config['lambda_f']))))
    path=directory/JOINT_SEED
    if not (path.exists() and _same(torch.load(path,map_location='cpu',weights_only=True),blob)):
        tmp=path.with_name(path.name+'.tmp')
        torch.save(blob,tmp);torch.load(tmp,map_location='cpu',weights_only=True,mmap=True);tmp.replace(path)
    return dict(checkpoint=str(path),sha256=sha(path),lengths=config['lengths'],ranks=config['ranks'])


def admissible(row, visual, design, store, comparisons, frozen_loss, mean_loss, fidelity_reference):
    if not row['converged']:
        return dict(admissible=False, reason='unconverged')
    den=row['D_eval']
    require(np.isclose(den,visual['D_eval']), 'Joint and visual fidelity populations differ')
    fidelity=(row['R_T']>=.95 or (not fidelity_reference['target_met'] and
              row['config']['H']==fidelity_reference['H'] and
              (row['T']-fidelity_reference['T_best'])/den<=.01+1e-12))
    paired=SEL.pair(store,row,visual,design)
    no_s_loss=paired['se'] is not None and row['S']-visual['S']<=paired['se']
    loss=np.load(Path(row['dir'])/'losses'/'selection_G.npy',mmap_mode='r')
    against_frozen=comparisons.compare(loss,frozen_loss)
    against_mean=comparisons.compare(loss,mean_loss)
    positive=against_frozen['provisional_positive'] and against_mean['provisional_positive']
    confirmed=against_frozen['supported'] and against_mean['supported'] and paired['inference_status'] in (EV.STATUS_ELIGIBLE,EV.STATUS_REGISTERED_SCALE)
    return dict(admissible=bool(fidelity and no_s_loss and positive),
                confirmed_comparison=bool(fidelity and no_s_loss and confirmed),
                fidelity=bool(fidelity),S_within_one_SE=bool(no_s_loss),paired_S=paired,
                against_frozen=against_frozen,against_mean=against_mean,
                status='selection comparison only; replication and held-out confirmation outstanding')


def _run(store,args):
    started=time.time();store.verify('visual_fit');store.verify('dependence')
    for item in F.GEO_ITEMS:
        from .config import require_amendment
        require_amendment(item,store.gen)
    MO.set_threads(args);device,devname=MO.device_of(args)
    directory=store.out/'geographic_production';directory.mkdir(parents=True,exist_ok=True)
    from .resources import open_session,BudgetInterrupted
    from .store import StageRefused
    # The one accounting context of the stage: the preliminary stage's record, scope and limit (MLAXES_GEO_HOURS), shared
    # by the screen and every trial below and closed with the outcome of this run.
    budget=open_session(directory/'resources.json',F.trials_root(store))
    outcome='failed'
    try:
        report=_campaign(store,budget,started,device,devname,directory)
        outcome='completed'
        return report
    except BudgetInterrupted:
        outcome='budget_interrupted';raise
    except StageRefused:
        outcome='refused';raise
    finally:
        budget.close(outcome)


def _campaign(store,budget,started,device,devname,directory):
    from .resources import BudgetInterrupted
    visual_record=json.loads((store.out/'production'/'visual_production.json').read_text())
    visual=visual_record['visual_nomination'];vcfg=F.TrialConfig.from_dict(visual['config'])
    require(vcfg.stream=='fit' and vcfg.visual,'Geographic seed must be a full-fit visual model')
    provider=F.StoreProvider(store,fit_batch=1024,eval_batch=1024)
    # Explicit alpha=0 PCA/configuration comparator: geography cannot change W or B.
    control_cfg=replace(vcfg,alpha=0.,beta=0.,heads=(),init='pca').canonical()
    control=run_resilient_trial(store,control_cfg,device,provider=provider,decisive=True)
    require(control['status']=='converged','Frozen-visual comparator did not converge')
    frozen,_=F.load_state(store,vcfg,device=device)
    heads,screen=G.screen(store,frozen,vcfg,provider,directory/'head_screen',budget=budget)
    require(screen.get('selected_head') is not None,'No usable geographic head; visual products remain available')
    seed_path=directory/'head_screen'/'selected_heads.pt'
    seed=joint_seed(directory,screen)        # the selected heads in a file whose sha256 survives reruns of the screen
    selection=G.cache_for(store,frozen,vcfg,'selection',provider)
    del frozen,heads
    compare=G.Comparisons(store,selection);design=compare.design
    baseline_loss=np.load(directory/'head_screen'/'selected_G.npy',mmap_mode='r')
    # Fixed fidelity reference from actual completed full-training visual controls.
    full=[]
    for entry in visual_record['completed']:
        cfg=F.TrialConfig.from_dict(entry['config'])
        if cfg.stream=='fit' and not cfg.reassign_positions:
            rec=F.trial_record(store,cfg)
            if rec and rec['status']=='converged':
                full.append(dict(S.summary_of(dict(rec,dir=str(F.trial_dir(store,cfg)))),config=cfg.as_dict()))
    require(bool(full),'Missing complete full-fit fidelity reference')
    maxh=max(x['config']['H'] for x in full)
    reference=dict(target_met=any(x['R_T']>=.95 for x in full),H=maxh,
                   T_best=min(x['T'] for x in full if x['config']['H']==maxh))
    ledger=[];observed={}
    def trial(cfg,tag):
        cfg=cfg.canonical()
        if cfg.hash() in observed:return observed[cfg.hash()]
        # A unit of the stage's session, which accrues the time: the unit only attributes it (no separate charge).
        try:
            with budget.unit(cfg.hash(),kind='trial',tag=tag) as u:
                if F.trial_record(store,cfg) is None:     # before new work only (a recorded trial is reused, never refused)
                    try:budget.check()
                    except BudgetInterrupted as error:
                        u['status']='unsearched_resource';error.started=False;raise   # refused before the trial started
                log('geographic_fit',f'{tag}: alpha={cfg.alpha} beta={cfg.beta} H={cfg.H} Q={cfg.Q}')
                if cfg.visual:
                    raw=run_resilient_trial(store,cfg,device,provider=provider,decisive=True)
                else:
                    raw=J.run_resilient_joint(store,cfg,device,provider=provider,budget=budget)
                u['status']=raw['status']
        except BudgetInterrupted as error:
            error.trial=dict(tag=tag,hash=cfg.hash(),config=cfg.as_dict(),started=bool(error.started))
            raise
        row=dict(S.summary_of(dict(raw,dir=str(F.trial_dir(store,cfg)))),config=cfg.as_dict(),tag=tag)
        if not cfg.visual and cfg.alpha>0:
            row['decision']=admissible(row,visual,design,store,compare,baseline_loss,selection.a['d1'],reference)
            loss=np.load(Path(row['dir'])/'losses'/'selection_G.npy',mmap_mode='r') if row['converged'] else None
            row['G']=(float(loss[compare.verified].mean()) if loss is not None and compare.verified.any() else
                      float(np.asarray(selection.a['weight'])@loss) if loss is not None else None)
            row['G_scope']='verified sequence' if compare.verified.any() else 'all captures descriptive'
            if not screen['numerical_complete'] or not screen['second']['solver_converged']:
                row['decision']['confirmed_comparison']=False
                row['decision']['numerical_status']='geographic approximation/refit incomplete'
        ledger.append(row);observed[cfg.hash()]=row
        atomic_json(directory/'ledger.json',ledger)
        if not cfg.visual and cfg.alpha>0 and row['converged'] and row['R_T']<.95 and cfg.H<store.gen.atom_dim:
            # Registered residual-space extension; capacity is measured, not held fixed at the visual rung.
            larger=min(store.gen.atom_dim,cfg.H*2)
            expanded_heads=Path(row['dir'])/'capacity_seed_heads.pt'
            fitted,_=F.load_state(store,cfg,device=device)
            G.save_head(expanded_heads,fitted.heads,dict(from_trial=cfg.hash()));del fitted
            seed_next=dict(checkpoint=str(expanded_heads),sha256=sha(expanded_heads))
            return trial(replace(cfg,H=larger,heads=(seed_next,),init='extend:'+cfg.hash()),tag+'_residual_capacity')
        return row
    base=replace(vcfg,heads=(seed,),beta=1.,lambda_f=screen['config']['lambda_f'],init='extend:'+vcfg.hash())
    posthoc=trial(replace(base,alpha=0.,init='extend:'+control_cfg.hash(),
                          lambda_a=control_cfg.lambda_a,lambda_q=control_cfg.lambda_q,
                          lambda_B=control_cfg.lambda_B),'frozen_visual_posthoc')
    # Minimum S among fidelity-compatible candidates drives sequential exploration;
    # G and paired S protection decide promotion separately below.
    def choose(rows):
        valid=[r for r in rows if r['converged']]
        require(bool(valid),'No converged candidate at this coordinate; search remains incomplete')
        eligible,_=SEL.compatible(valid)
        protected=[r for r in eligible if r.get('decision',{}).get('S_within_one_SE')]
        if not protected:protected=eligible
        # G directs geographic hyperparameters; every T/S/G point remains in the ledger.
        return min(protected,key=lambda r:(float('inf') if r.get('G') is None else r['G'],r['S'],r['config']['beta'],r['hash']))
    initial=[]
    for alpha in S.ALPHA_JOINT:
        trial(replace(vcfg,alpha=alpha,beta=0.,heads=(),init='extend:'+vcfg.hash()),'matched_beta_zero')
        initial.append(trial(replace(base,alpha=alpha),'initial_beta_one'))
    current=choose(initial)
    cfg=F.TrialConfig.from_dict(current['config'])
    current=choose([current]+[trial(replace(cfg,beta=b),'beta_sweep') for b in (.1,10.)])
    # Registered two-cycle visual/geographic penalty coordinate descent.
    grids=[('lambda_a',S.LA_GRID)]
    if vcfg.Q:grids += [('lambda_q',S.LQ_GRID),('lambda_B',S.LB_GRID)]
    # The ridge population is fitting, not selection.
    training_manifest=json.loads((directory/'head_screen'/'schedule.json').read_text())
    grids += [('lambda_f',training_manifest['ridges'])]
    for cycle in (1,2):
        for coordinate,grid in grids:
            cfg=F.TrialConfig.from_dict(current['config'])
            current=choose([current]+[trial(replace(cfg,**{coordinate:value}),
                f'penalty_cycle_{cycle}_{coordinate}') for value in grid])
    edges={}
    for coordinate,grid in grids+[('beta',[.1,1.,10.])]:
        cfg=F.TrialConfig.from_dict(current['config']);extension=S.edge_ext(getattr(cfg,coordinate),grid)
        if extension is None:continue
        row=trial(replace(cfg,**{coordinate:extension}),f'edge_{coordinate}')
        chosen=choose([current,row]);edges[coordinate]=dict(value=extension,open=chosen['hash']==row['hash'])
        current=chosen
    candidates=[r for r in ledger if r.get('decision',{}).get('admissible')]
    winner=choose(candidates) if candidates else None
    report=dict(generation=store.gen.name,head_screen=screen,posthoc=posthoc,
        visual_fallback=visual,joint_nomination=winner,exploratory_best=current,edges=edges,
        fidelity_reference=reference,claims_frozen=False,calibration_accessed=False,test_accessed=False,
        full_training_population=True,all_trials=len(ledger),
        next_required=['joint half-refit stability and configuration controls if nominated',
                       'training-only rotations for joint winner and retained fallbacks',
                       'final claims freeze, calibration, capture-track and geographic confirmation'],
        status='Training/selection campaign complete; final model not yet confirmed')
    atomic_json(directory/'geographic_production.json',report)
    store.write_receipt('geographic_fit',[directory/'geographic_production.json',directory/'ledger.json',
        directory/'head_screen'/'screen.json',seed_path,Path(seed['checkpoint'])],started=started,
        split_sha256=store.read_receipt('partitions')['split_sha256'],
        counts=dict(trials=len(ledger)),extra=dict(device=devname,claims_frozen=False))
    return report


def _status(directory,status,**fields):
    """geographic_fit_status.json: the outcome of the latest run of this stage ('running', 'completed', 'partial', the
    resumable 'budget_interrupted' or 'failed') with the cumulative seconds and limit of the shared resources record. Not
    a receipt product: it is rewritten by every run."""
    import os
    rec=dict(stage='geographic_fit',status=status,time=time.strftime('%Y-%m-%d %H:%M:%S'),pid=os.getpid(),**fields)
    resources=directory/'resources.json'
    if resources.exists():
        r=json.loads(resources.read_text())
        rec['resources']=dict(path=str(resources),seconds=r.get('seconds'),limit_seconds=r.get('limit_seconds'))
    atomic_json(directory/STATUS_FILE,rec)
    return rec


def run(store,args):
    """Preserve a useful partial release at an explicit component/resource boundary. A budget interruption (time limit,
    storage reserve or stop request at a check of the shared session; resources.BudgetInterrupted) is not such a
    boundary: it is resumable, so no receipt is written (release must not proceed without geography),
    geographic_fit_status.json records it and the stage exits with EXIT_BUDGET_INTERRUPTED (SystemExit: the process exit
    status through cli and the stage runner)."""
    from .store import StageRefused
    from .resources import BudgetInterrupted
    store.verify('visual_fit')
    directory=store.out/'geographic_production';directory.mkdir(parents=True,exist_ok=True)
    _status(directory,'running')
    try:report=_run(store,args)
    except BudgetInterrupted as error:          # before StageRefused, of which it is a subclass
        screen=directory/'head_screen'/'screen.json'
        _status(directory,'budget_interrupted',resumable=True,receipt_written=False,exit_code=EXIT_BUDGET_INTERRUPTED,
                reason=str(error),budget_reason=error.reason,where=error.where,used_seconds=error.used,
                limit_seconds=error.limit,checkpoint=error.checkpoint,started=bool(error.started),
                trial=getattr(error,'trial',None),
                head_screen_status=json.loads(screen.read_text()).get('status') if screen.exists() else None,
                continuation='Raise MLAXES_GEO_HOURS to the desired cumulative total (resources.json counts the seconds of '
                             'every session) and rerun geographic_fit; completed trials, head fits, statistics and fit '
                             'states are reused')
        log('geographic_fit',f'budget interrupted (resumable; no receipt): {error}; exit {EXIT_BUDGET_INTERRUPTED}')
        raise SystemExit(EXIT_BUDGET_INTERRUPTED) from error
    except StageRefused as error:
        directory=store.out/'geographic_production';directory.mkdir(parents=True,exist_ok=True)
        visual=json.loads((store.out/'production'/'visual_production.json').read_text())
        ledger=directory/'ledger.json';screen=directory/'head_screen'/'screen.json'
        report=dict(status='partial: geographic component incomplete',reason=str(error),
            visual_fallback=visual['visual_nomination'],joint_nomination=None,
            head_screen=json.loads(screen.read_text()) if screen.exists() else None,
            frontier=json.loads(ledger.read_text()) if ledger.exists() else [],claims_frozen=False,
            calibration_accessed=False,test_accessed=False,
            continuation='Resume with increased cumulative tranche or corrected numerical implementation; prior evidence retained')
        atomic_json(directory/'geographic_production.json',report)
        products=[directory/'geographic_production.json']+[p for p in (ledger,screen) if p.exists()]
        store.write_receipt('geographic_fit',products,started=time.time(),
            split_sha256=store.read_receipt('partitions')['split_sha256'],counts=dict(complete=0),
            extra=dict(partial=True,claims_frozen=False))
        _status(directory,'partial',resumable=False,receipt_written=True,reason=str(error))
        return report
    except BaseException as error:
        _status(directory,'failed',resumable=False,receipt_written=False,reason=f'{type(error).__name__}: {error}'[:1000])
        raise
    _status(directory,'completed',resumable=False,receipt_written=True,trials=report.get('all_trials'))
    return report
