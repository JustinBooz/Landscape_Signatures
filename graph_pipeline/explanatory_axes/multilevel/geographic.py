"""Full-fit geographic cache and head-search building blocks (amendment §2).

Cache rows are exact capture aggregates of retained original-cell token fields.
All fitted losses use the full fitting population; bounded panels audit numerical
features only. Every completed fit and comparison is reusable independently.
A dense-routed head fit without a prior starts from fit_rank's own initial
directions (geo_heads.init_D), which do not depend on the ridge: they are computed
once per training cache, features, ranks and purpose, stored beside the reduced
statistics and passed to fit_rank as D0 by every ridge (init reuse 2026-10-05;
starting_directions). A start is stored only when two independent computations of
it agree (start guard 2026-10-05; start_agreement); otherwise fit_rank computes its
own start, as before the reuse. CG-routed fits and fits from a prior keep their start.
"""
from __future__ import annotations
from dataclasses import replace
import inspect
import json
import math
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from . import config as C, fit as F, geo as G, geo_heads as H, geo_local as L, model as M, evaluate as E
from .store import atomic_json,atomic_npy,digest,sha,require,log,fast_identity,same_identity


NEW_FIT_RESERVE=0.   # reserve of the pre-check that starts a new screen head fit: none (2026-10-05, user 14:06: every fit is
                     # checkpointed and resumes exactly, so a fit stopped at the limit loses nothing; the former 25 % reserve
                     # left 3 of 12 hours unused). New fits start until the full limit; any later stop is resumable.
START_VERSION='fit-rank-start-2'   # stored starting directions of fits without a prior (init reuse 2026-10-05; 2: start guard)
START_ORTHO_TOL=1e-10              # stored directions whose columns are not orthonormal to this are refused (corruption)
START_AGREE_TOL=1e-12              # two computations of a start agree when every head is within this in each start_agreement measure
START_COMPUTATIONS=3               # computations of a start on a miss at most: the first two that agree confirm it, else nothing is stored


def _precheck(budget,reserve=None):
    """Budget check before new work (never before reuse); a refusal here means the unit was not started. `reserve` is the
    fraction of the limit kept free; the screen's pre-check of a new head fit passes NEW_FIT_RESERVE (0 since 2026-10-05),
    other new work uses the innermost unit's reserve (0 unless a caller sets one)."""
    from .resources import BudgetInterrupted
    try:budget.check(reserve)
    except BudgetInterrupted as error:
        error.started=False;raise


def _running(budget):
    """The budget check of work inside a running fit, verification or evaluation: the full limit (reserve 0), whatever unit
    encloses it; the reserve belongs to the pre-check that starts a new fit only."""
    return None if budget is None else (lambda:budget.check(0.))


def cache_for(store,state,cfg,stream,provider,budget=None):
    rule=H.head_rule(store.gen)
    src=provider.source(stream,'eval')
    # The cache binds the code that produces it (H.CACHE_CODE), not the whole solver module (solver repair 2026-10-05). A
    # cache recorded under an earlier module sha is reused only when that module's cache-building code equals the running
    # one (H.CACHE_CODE_LEGACY), so valid caches survive solver edits and no stale hash is kept.
    identity=dict(owner='visual-shared' if cfg.visual or cfg.alpha==0 else cfg.hash(),W=H._tensor_sha(state.W),B=H._tensor_sha(state.B),means=H._tensor_sha(state.mu_c),
                  views=src.views_sha(),stream=stream,lambda_a=float(state.pen.lambda_a),
                  lambda_q=float(state.pen.lambda_q),code=H.CACHE_CODE)
    for ident in [identity]+[dict(identity,code=old) for old,cc in H.CACHE_CODE_LEGACY.items() if cc==H.CACHE_CODE]:
        manifest=F.trials_root(store)/'_geographic_cache'/digest(ident)/'manifest.json'
        if manifest.exists():
            record=json.loads(manifest.read_text())
            if record['identity']==ident and all(same_identity(v) for v in record['files'].values()):
                if ident is not identity:
                    log('geography',f'{stream} cache reused under its recorded module identity {ident["code"][:12]}: '
                        f'its cache-building code equals the running cache code {H.CACHE_CODE[:12]}')
                arrays={k:np.load(v['path'],mmap_mode='r') for k,v in record['files'].items()}
                return H.HeadCache('capture',arrays,record['meta'])
    key=digest(identity)
    directory=F.trials_root(store)/'_geographic_cache'/key
    manifest=directory/'manifest.json'
    if budget is not None:_precheck(budget)  # new work only; a capture pass is not resumable mid-way, so no check inside it
    directory.mkdir(parents=True,exist_ok=True)
    captures=np.unique(src.views.capture_id.to_numpy(np.int64))
    needed=H.HeadCache.nbytes(len(captures),state.H+state.Q)
    require(shutil.disk_usage(directory).free>needed+20*2**30,'Insufficient cache disk space; no capacity was reduced')
    log('geography',f'build {stream} cache: {len(captures)} captures, {needed/2**30:.1f} GiB; complete population')
    builder=H.CacheBuilder(state,level='capture',capture_ids=captures,path=directory/'h.npy',rule=rule)
    for i,b in enumerate(src.batches()):
        builder.add(b)
        if i%100==0:log('geography',f'{stream} cache: {i+1} batches')
    cache=builder.finalize(dict(identity=identity,trial_hash=cfg.hash(),source=src.info))
    files={}
    for k,a in cache.a.items():
        p=directory/f'{k}.npy'
        if k!='h':atomic_npy(p,a)
        files[k]=fast_identity(p,full=False)
    atomic_json(manifest,dict(identity=identity,meta=cache.meta,files=files,
        interrupted_pass='An incomplete capture-accumulation pass restarts; completed caches are reused'))
    return cache


def feature_for(store,cache,length,directory,device='cpu',doublings=0,origin=None,budget=None,reserve=None):
    rule=G.representation_rule(store.gen)
    xy=np.asarray(cache.a['coords']);weight=np.asarray(cache.a['weight'])*np.asarray(cache.a['delta'])
    known=weight>0
    panel=L.audit_panel(np.asarray(cache.a['capture'])[known], 'geo-fit-feature-audit')
    audit=xy[known][panel];aw=weight[known][panel]
    factor,probes=L.lattice_factor()
    if origin is None:origin=(0.,0.)
    identity=dict(cache=cache.meta['identity'],length=float(length),doublings=int(doublings),origin=list(origin),
                  factor=factor,code=sha(Path(L.__file__)))
    directory=Path(directory);manifest=directory/'admission.json'
    if manifest.exists():
        record=json.loads(manifest.read_text())
        if record['identity']==identity:
            return L.LocalHead.load(directory/'features',device=device),record
    if budget is not None:_precheck(budget,reserve)
    builder=L.LocalBuilder(xy[known],length,factor,L.LANDMARKS,L.POOL,origin,L.JITTER,device)
    head,admission=L.refine(builder,audit,aw,log=lambda r:log('geography',f'length {length}: {r}'))
    require(admission['admitted'],f'Geographic approximation incomplete at {length}m: {admission["status"]}')
    for _ in range(doublings):
        builder.grow(np.flatnonzero(~builder.exhausted()))
    head=builder.head().fit_centring(torch.as_tensor(xy,dtype=torch.float64,device=device),
                                    torch.as_tensor(weight,dtype=torch.float64,device=device))
    final=L.admission(head.omitted_variance(torch.as_tensor(audit)),aw)
    require(final['ok'],'Refined head did not retain numerical admission')
    record=dict(identity=identity,admission=admission,final=final,localization=probes,
                summary=head.summary(),all_training_coordinates=True,fit_captures=int(known.sum()),
                audit_captures=len(panel),rule=rule)
    directory.mkdir(parents=True,exist_ok=True);head.save(directory/'features');atomic_json(manifest,record)
    return head,record


def save_head(path,heads,extra):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(dict(heads=heads.state_dict(),extra=M._plain(extra)),tmp)
    torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
    tmp.replace(path)


def load_head(path,device):
    obj=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    return H.Heads.from_state_dict(obj['heads'],device),obj['extra']


def selection_omitted(store,cache,heads,provider):
    """Fixed numerical audit, no selection filtering or geographic loss exclusions."""
    panel=L.audit_panel(cache.a['capture'],'geo-selection-feature-audit')
    xy=np.asarray(cache.a['coords'])[panel];w=np.asarray(cache.a['weight'])[panel]
    meta=E.capture_meta(store,np.asarray(cache.a['capture'])[panel],columns=('source_code',))
    views=provider.source('selection','eval').views
    from . import identity as ID
    support=views.groupby('capture_id')['n_usable'].min().reindex(np.asarray(cache.a['capture'])[panel]).to_numpy()
    strata=dict(source=meta.source_code.to_numpy(),minimum_view_support=support,tile10=L.tile10(xy))
    rows=[]
    for f in heads.heads:            # each head's features (Heads.feats is a Features object and cannot be iterated: 2026-10-05)
        d=f.omitted_variance(torch.as_tensor(xy,dtype=torch.float64,device=f.device))
        rows.append(dict(length=f.length,distribution=L.omitted_table(d,w,dict(all=np.zeros(len(panel),int),**strata)),
                         audit_captures=len(panel),support_definition='minimum observed cell count of canonical capture views'))
    return rows


def fit_identity(training,selection,features,ranks,lam,purpose,initial=None):
    """Everything a head fit depends on: both caches, the exact features (landmarks, whitening factors, centring), ranks,
    ridge, purpose, the prior it starts from, the solver code that runs and the code of the feature rows (geo_local, geo;
    solver repair 2026-10-05)."""
    return dict(training=training.meta['identity'],selection=selection.meta['identity'],
        features=[dict(length=h.length,m=h.m,summary=h.summary(),exact=H.feature_identity(h)) for h in features],
        ranks=list(ranks),ridge=float(lam),purpose=purpose,solver_code=H._CODE_SHA,solver=H.SOLVER_VERSION,
        row_code=dict(H.ROW_CODE),
        prior=None if initial is None else dict(D=H.tensors_sha(*(initial.D or [])),L=H.tensors_sha(*(initial.L or []))))


def statistics_dir(cache,directory):
    """Reduced-solver statistics live beside the memmapped cache they summarise (their lifetime follows it; every user of
    that cache shares them, keyed by cache and features), else beside the fit directory."""
    h=cache.a.get('h')
    if isinstance(h,np.memmap) and h.filename:return Path(h.filename).parent/'statistics'
    return Path(directory).parent/'_statistics'


def _fit_ranks(problem,ranks):
    """The output ranks as fit_rank applies them: one per head, at most H + Q."""
    return [min(int(r),problem.K) for r in ranks]


def start_identity(problem,ranks,purpose):
    """Everything fit_rank's own start of a fit without a prior depends on: geo_heads.init_D(problem, b, r_b, exclude=None,
    purpose=purpose) for each head, with init_D's default oversample / power / probes (D_b = I for a head at r_b = H + Q).
    So: the training cache, the exact features in order, K and Q, the chunking (block order of every streamed product),
    the ranks, the purpose, the init_D parameters, the solver code and the feature-row code; conservatively also the
    device (type and name) and the torch and numpy versions that compute it; and the confirmation policy of a stored
    start (START_AGREE_TOL, START_COMPUTATIONS). Never the ridge (init_D does not use it)."""
    sig=inspect.signature(H.init_D).parameters
    dev=problem.dev
    return dict(kind='fit-rank-start',version=START_VERSION,cache=H.cache_identity(problem.cache),
                features=[H.feature_identity(h) for h in problem.feats.heads],K=int(problem.K),Q=int(problem.fp.Q),
                chunk=int(problem.chunk),ranks=[int(r) for r in ranks],purpose=str(purpose),exclude=None,
                init_D={k:sig[k].default for k in ('oversample','power','probes')},code=H._CODE_SHA,
                row_code=dict(H.ROW_CODE),device=dev.type,
                device_name=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu',
                torch=torch.__version__,numpy=np.__version__,dtype='float64',
                confirmation=dict(tol=START_AGREE_TOL,computations=START_COMPUTATIONS))


def _start_files(root,key):
    d=Path(root)/key[:24]
    return d/'directions.pt',d/'manifest.json'


def _read_start(root,key,ranks,problem):
    """The stored starting directions of `key`, rebuilt on the problem's device with their recorded values and layout (the
    shape and strides of init_D's output), and the manifest with the stored init_D records; or (None, reason) when absent
    ('absent'), recorded as unconfirmed ('unconfirmed': its computations disagreed) or refused: the manifest or stored key
    differs, the manifest records no confirmation by two agreeing computations, the file or tensor sha256 differs from
    the manifest, or a block is not finite float64 of shape (H + Q, r_b) with orthonormal columns."""
    f,m=_start_files(root,key)
    if not m.exists():return None,'absent'
    try:
        rec=json.loads(m.read_text())
        if rec.get('key')!=key:return None,'manifest key differs'
        if rec.get('status')=='unconfirmed':return None,'unconfirmed'
        conf=rec.get('confirmation') or {}
        if rec.get('status')!='confirmed' or conf.get('agree') is not True or int(conf.get('computations') or 0)<2:
            return None,'not confirmed by two agreeing computations'
        if not f.exists():return None,'directions file missing'
        if sha(f)!=rec.get('sha256'):return None,'file sha256 differs from the manifest'
        z=torch.load(f,map_location='cpu',weights_only=True)
        if z.get('key')!=key:return None,'stored key differs'
        stored,info,strides=list(z['D']),list(z['info']),list(z['strides'])
        if not len(stored)==len(info)==len(strides)==len(ranks):return None,'head count differs'
        if H.tensors_sha(*[x for x in stored if x is not None])!=rec.get('tensors_sha256'):
            return None,'tensor sha256 differs from the manifest'
        D=[]
        for b,(x,r,st) in enumerate(zip(stored,ranks,strides)):
            if x is None:                                    # a head at r = H + Q: fit_rank's D = I (nothing stored)
                if r!=problem.K:return None,f'head {b}: no stored directions below r = H + Q'
                D.append(torch.eye(problem.K,dtype=H.F64,device=problem.dev));continue
            if x.dtype!=H.F64 or tuple(x.shape)!=(problem.K,r) or not bool(torch.isfinite(x).all()):
                return None,f'head {b}: not finite float64 of shape ({problem.K}, {r})'
            if float((x.T@x-torch.eye(r,dtype=H.F64)).abs().max())>START_ORTHO_TOL:
                return None,f'head {b}: columns not orthonormal'
            y=torch.empty_strided(tuple(x.shape),tuple(int(s) for s in st),dtype=H.F64,device=problem.dev)
            y.copy_(x)                                       # exact values in init_D's layout
            D.append(y)
        return D,dict(rec,info=info)
    except Exception as error:                               # unreadable or corrupt: refused and recomputed
        return None,f'unreadable ({type(error).__name__}: {error})'


def _write_start(root,key,ident,D,info,seconds,confirmation):
    """Store the confirmed starting directions (float64 on the host, init_D's strides recorded) with init_D's records, then
    the manifest (key, identity, status 'confirmed' with the confirmation of start_agreement, file and tensor sha256,
    shapes, strides, records, seconds); each write is an atomic replace and the manifest comes last, so an interruption
    never leaves a readable incomplete entry (a reader recomputes)."""
    f,m=_start_files(root,key)
    strides=[None if x is None else [int(s) for s in x.stride()] for x in D]
    stored=[None if x is None else x.detach().to('cpu') for x in D]
    H._save(M._plain(dict(key=key,D=stored,info=info,strides=strides)),f)
    rec=dict(key=key,identity=ident,status='confirmed',confirmation=confirmation,sha256=sha(f),
             tensors_sha256=H.tensors_sha(*[x for x in stored if x is not None]),
             shapes=[None if x is None else list(x.shape) for x in stored],strides=strides,info=info,
             compute_seconds=float(seconds),written=time.strftime('%Y-%m-%d %H:%M:%S'))
    atomic_json(m,rec)
    return rec


def _compute_start(problem,ranks,purpose):
    """fit_rank's own initialisation loop for D0 = None: per head init_D(problem, b, r_b, exclude=None, purpose=purpose), or
    D = I at r_b = H + Q. Returns (D blocks, records), one per head."""
    D,info=[],[]
    for b,r in enumerate(ranks):
        if r==problem.K:
            D.append(torch.eye(problem.K,dtype=H.F64,device=problem.dev));info.append(dict(head=b,rank=r,identity=True))
            continue
        d,i=H.init_D(problem,b,r,exclude=None,purpose=purpose)
        D.append(d);info.append(i)
    return D,info


def _gram_gap(Da,wa,Db,wb,rows=256):
    """Largest entry of Da diag(wa) Da^T - Db diag(wb) Db^T, in row blocks (no (H + Q)^2 temporary)."""
    A,B=Da*wa,Db*wb
    worst=torch.zeros((),dtype=H.F64,device=Da.device)
    for i in range(0,Da.shape[0],rows):
        worst=torch.maximum(worst,(A[i:i+rows]@Da.T-B[i:i+rows]@Db.T).abs().max())
    return float(worst)


def start_agreement(a,b,tol=None):
    """How far two computations of a start are apart (each (D blocks, records) of _compute_start), per head, in three
    measures scaled by that head's cross-moment, so that init_D's run-to-run rounding differences stay near 1e-16 in all
    three whatever the spectrum, while a deviating computation does not (start guard 2026-10-05: on the production problem
    of the 262144 m fits, rounding gave 2.6e-16, 3.0e-16 and 2.4e-17; a deviating run gave 1.3e-9, 8.8e-10 and 6.5e-11):
    gram: the largest entry of D_A diag(s_A^2) D_A^T - D_B diag(s_B^2) D_B^T relative to s_A,1^2 (the r directions weighted
          by their own leading singular values s_1..s_r of init_D's record). Rotations within a group of equal singular
          values, where init_D's directions are not determined, leave it unchanged; entrywise differences of single
          directions are such rotations scaled by 1 / (gap of their singular values) and are recorded (directions), not
          judged;
    singular_values: the largest |s_A,i - s_B,i| over all r + oversample values relative to s_A,1 (each moves by at most
          the size of a perturbation of the cross-moment);
    residual_norm: |sqrt(res_A) - sqrt(res_B)| of init_D's residual estimates (relative residual norms, at most 1).
    The records' other fields (head, rank, purpose, oversample, power, probes, excluded), the shapes and the counts must be
    equal and every value finite; heads at r = H + Q (D = I) agree when both are I. 'agree' when every head is within
    `tol` (START_AGREE_TOL) in all three."""
    tol=START_AGREE_TOL if tol is None else float(tol)
    heads=[]
    if len(a[0])!=len(b[0]) or len(a[1])!=len(b[1]):
        return dict(agree=False,tol=tol,heads=heads,reason='head counts differ')
    num=('singular_values','residual')
    for (da,ia),(db,ib) in zip(zip(*a),zip(*b)):
        h=dict(head=ia.get('head'))
        if ia.get('identity') or ib.get('identity'):
            h.update(identity=True,agree=bool(ia==ib and da.shape==db.shape and torch.equal(da,db.to(da.device))))
            heads.append(h);continue
        sa=torch.as_tensor(ia['singular_values'],dtype=H.F64,device=da.device)
        sb=torch.as_tensor(ib['singular_values'],dtype=H.F64,device=da.device)
        db=db.to(da.device)
        r=da.shape[1]
        same=({k:v for k,v in ia.items() if k not in num}=={k:v for k,v in ib.items() if k not in num}
              and da.shape==db.shape and sa.shape==sb.shape and sa.numel()>=r)
        res=(float(ia['residual']),float(ib['residual']))
        finite=all(bool(torch.isfinite(x).all()) for x in (da,db,sa,sb)) and all(math.isfinite(x) and x>=0 for x in res)
        if not (same and finite):
            h.update(agree=False,settings_equal=bool(same),finite=bool(finite))
            heads.append(h);continue
        s1=max(float(sa.abs().max()),1e-300)
        h.update(gram=_gram_gap(da,sa[:r]**2,db,sb[:r]**2)/s1**2,
                 singular_values=float((sa-sb).abs().max())/s1,
                 residual_norm=abs(math.sqrt(res[0])-math.sqrt(res[1])),
                 directions=float((da-db).abs().max()))
        h['agree']=bool(h['gram']<=tol and h['singular_values']<=tol and h['residual_norm']<=tol)
        heads.append(h)
    return dict(agree=bool(heads) and all(h['agree'] for h in heads),tol=tol,heads=heads)


def _own_start_state(problem,lam,ranks,purpose,state):
    """True when a fit state that fit_rank wrote from its own start (D0 = L0 = None) exists for exactly this fit: its full
    identity key is recomputed (geo_heads.FitCheckpoint: cache, features, chunk, ridge, ranks, solver and row code) with
    its recorded statistics-path settings of this purpose. Such a fit (begun before this reuse) resumes from its state
    through fit_rank's own start, as before, instead of restarting."""
    p=Path(state)
    for f in sorted(p.parent.glob(p.name+'.*.pt')):
        try:
            z=torch.load(f,map_location='cpu',weights_only=True)
            ident=z.get('identity') or {}
            s=ident.get('settings')
            if ident.get('D0') is not None or ident.get('L0') is not None or not isinstance(s,dict) \
                    or s.get('purpose')!=purpose or s.get('route')!='statistics':
                continue
            ck=H.FitCheckpoint(p,problem,lam,ranks,None,None,s)
            if ck.key==z.get('key') and ck.path==f:return True
        except Exception:
            continue
    return False


def _worst(check):
    """A start_agreement in one phrase, for the log: what differs, or the largest of its measures over the heads."""
    if check.get('reason'):return check['reason']
    other=[h['head'] for h in check['heads'] if not h['agree'] and 'gram' not in h]
    if other:return f'records, shapes or finiteness differ for heads {other}'
    vals=[h[k] for h in check['heads'] for k in ('gram','singular_values','residual_norm') if k in h]
    return f'largest measure {max(vals,default=0.):.2e}, tolerance {check["tol"]:.0e}'


def starting_directions(problem,lam,ranks,purpose,root,state):
    """The starting directions of a fit without a prior (head_fit with initial None; init reuse 2026-10-05): exactly those
    fit_rank computes itself for D0 = None (init_D per head, start_identity), computed once and reused by every ridge of
    the same training cache, features, ranks and purpose, stored under `root` (beside the reduced statistics). Returns
    (D0, init_source). D0 holds one block per head on the problem's device in init_D's values and layout; fit_rank's D0
    branch keeps D0_b[:, :r_b] as it is (kept=True), so the fit follows the trajectory of its own start from the same D
    and nothing else changes (fit identity, solver, stopping rule, verification). D0 is None (fit_rank starts itself, as
    before) for a CG-routed fit, when every head is at r = H + Q (D = I) and when a fit state of fit_rank's own start
    resumes (_own_start_state).
    Start guard (2026-10-05): on a miss the start is computed independently (_compute_start) until two computations agree
    (start_agreement), at most START_COMPUTATIONS times; the earlier computation of the first agreeing pair is stored with
    its confirmation and starts this fit, so a single deviating computation is never stored or shared. When no two agree,
    no directions are stored, only an 'unconfirmed' record of the comparisons, and this fit and every later fit of that
    start begin from fit_rank's own start (D0 None, the path before the reuse). A stored entry is used only when it is
    confirmed and its key, file and tensor sha256, shapes, finiteness and orthonormality check; otherwise it is refused
    (logged, recorded in init_source) and recomputed. The computations run with the problem's budget check inside init_D,
    as inside fit_rank (head_fit's pre-check of new work comes first); an interruption propagates before anything is
    stored, and the resume reuses a complete stored entry or recomputes."""
    ranks=_fit_ranks(problem,ranks)
    own=lambda why,**kw:(None,dict(dict(route='fit_rank',cached=False,reason=why,key=None,sha256=None),**kw))
    if len(ranks)!=len(problem.feats.sizes):
        return own('ranks do not match the heads one to one: fit_rank initialises (path unchanged)')
    if H._route_of(problem,ranks)!='dense':
        return own('CG-routed fit: fit_rank computes its own start (path unchanged)')
    if all(r==problem.K for r in ranks):
        return own('every head at r = H + Q: fit_rank starts from D = I')
    if _own_start_state(problem,lam,ranks,purpose,state):
        return own("a fit state of fit_rank's own start resumes")
    ident=start_identity(problem,ranks,purpose)
    key=digest(ident)
    f,m=_start_files(root,key)
    t=time.time()
    D,rec=_read_start(root,key,ranks,problem)
    if D is not None:
        log('geography',f'starting directions {key[:12]} reused ({len(D)} heads; computed in '
            f'{float(rec.get("compute_seconds") or 0.):.1f} s, read and checked in {time.time()-t:.2f} s)')
        return D,dict(route='init_store',cached=True,key=key,path=str(f),manifest=str(m),sha256=rec['sha256'],
                      tensors_sha256=rec['tensors_sha256'],info=rec['info'],seconds=time.time()-t,
                      compute_seconds=rec.get('compute_seconds'),refused=None,store_error=None,
                      confirmation=rec.get('confirmation'))
    if rec=='unconfirmed':
        log('geography',f'starting directions {key[:12]} are recorded as unconfirmed (their computations disagreed); '
            "fit_rank computes this fit's own start")
        return own("the computations of this start disagreed (recorded as unconfirmed): fit_rank computes its own start",
                   key=key,manifest=str(m))
    refused=None if rec=='absent' else rec
    if refused:log('geography',f'stored starting directions {key[:12]} refused ({refused}); recomputed')
    runs,checks,spent,pair=[],[],[],None
    while pair is None and len(runs)<START_COMPUTATIONS:
        t1=time.time()
        runs.append(_compute_start(problem,ranks,purpose))
        spent.append(time.time()-t1)
        for i in range(len(runs)-1):
            check=dict(start_agreement(runs[i],runs[-1]),pair=[i,len(runs)-1])
            checks.append(check)
            if check['agree']:
                pair=check['pair'];break
            log('geography',f'starting directions {key[:12]}: computations {i} and {len(runs)-1} disagree ({_worst(check)})')
    seconds=time.time()-t
    confirmation=dict(agree=pair is not None,pair=pair,computations=len(runs),tol=START_AGREE_TOL,checks=checks,
                      compute_seconds=spent)
    if pair is None:                                         # no two computations agree: nothing is stored or shared
        try:
            atomic_json(m,dict(key=key,identity=ident,status='unconfirmed',confirmation=confirmation,
                               info=[x[1] for x in runs],written=time.strftime('%Y-%m-%d %H:%M:%S')))
            store_error=None
        except OSError as error:
            store_error=str(error)
        log('geography',f'starting directions {key[:12]}: {len(runs)} computations disagree pairwise ({seconds:.1f} s); '
            "not stored; this and every later fit of this start begin from fit_rank's own start")
        return own(f'{len(runs)} computations of the start disagree pairwise beyond {START_AGREE_TOL:.0e}: nothing stored; '
                   "fit_rank computes its own start (the path before the reuse)",key=key,manifest=str(m),
                   confirmation=confirmation,refused=refused,compute_seconds=seconds,store_error=store_error)
    D,info=runs[pair[0]]
    try:                                                     # heads at r = H + Q (D = I) are stored as None
        rec=_write_start(root,key,ident,[None if r==problem.K else d for d,r in zip(D,ranks)],info,seconds,confirmation)
        stored=dict(sha256=rec['sha256'],tensors_sha256=rec['tensors_sha256'],store_error=None)
        log('geography',f'starting directions {key[:12]} computed {len(runs)} times ({len(D)} heads, {seconds:.1f} s), '
            f'computations {pair[0]} and {pair[1]} agree within {START_AGREE_TOL:.0e}; stored for reuse')
    except OSError as error:                                 # the store only saves time: the fit uses the confirmed D
        log('geography',f'starting directions {key[:12]} computed {len(runs)} times ({len(D)} heads, {seconds:.1f} s) and '
            f'confirmed, but not stored ({error}); this fit uses the confirmed directions')
        stored=dict(sha256=None,tensors_sha256=H.tensors_sha(*[d for d,r in zip(D,ranks) if r!=problem.K]),
                    store_error=str(error))
    return D,dict(route='init_store',cached=False,key=key,path=str(f),manifest=str(m),info=info,seconds=time.time()-t,
                  compute_seconds=seconds,refused=refused,confirmation=confirmation,**stored)


def reusable_fit(directory,identity):
    """The recorded result of a finished head fit (converged or numerically incomplete: both final for that identity)
    when its identity and files match, else None. A converged record is a candidate only: head_fit accepts it after a
    fresh streamed-residual check (verify_fit)."""
    record=Path(directory)/'result.json'
    if not record.exists():return None
    r=json.loads(record.read_text())
    if r.get('identity')!=identity or not all(same_identity(v) for v in r['files'].values()):return None
    return r


def verify_fit(training,state,features,heads,lam,check=None):
    """Fresh relative residual of a recorded fit's L at its D on the training cache: ||rhs - RankProblem.operator(L)|| /
    ||rhs|| with rhs recomputed (geo_heads.verify_L; one pass over h, one operator pass)."""
    problem=H.HeadProblem(training,state,features,chunk=2048,row_cache_bytes=256*2**20,check=check)
    return H.verify_L(H.RankProblem(problem,heads.D),heads.L,lam)


def head_fit(store,state,training,selection,features,ranks,lam,directory,initial=None,purpose='geo-output-rank-svd',
             budget=None,reserve=None):
    """Fit every retained scene coordinate through a learned output subspace.

L solves follow geo_heads.LSolver (reduced direct solve on reusable statistics,
fresh streamed-residual acceptance); dense-routed fits cycle on the statistics path
of geo_heads.fit_rank (streamed verification at cycle 0 and of the final L; the
result records route, cycle cap, alternation and verification). Statistics and the fit state are checkpointed
and budget checks run inside the fit and the selection evaluation (at the full
limit; `reserve` applies to the pre-check of a new fit only): an interruption
propagates (no result is written, its checkpoint attached) and resumes; a solve
that misses its target is recorded numerically_incomplete with its diagnostics,
never as a successful fit. A recorded converged result is accepted only after a
fresh streamed-residual check of its L at its D (verify_fit; repair "Accuracy" 2);
when the check misses, the fit is recomputed from the recorded (D, L) as a warm
start (its own fit state) and the result records that. A recorded numerically
incomplete result is final for its identity and claims nothing.
A new dense-routed fit without a prior (initial None, no warm start) starts from
starting_directions: fit_rank's own initial directions, computed once per training
cache, features, ranks and purpose (they do not depend on the ridge), stored
beside the reduced statistics and passed as D0 (L0 None), so every ridge follows
the trajectory of fit_rank's own start; the fit identity is unchanged (completed
fits stay reusable). A start is stored and used only when two independent
computations of it agree (start guard); when none agree, the fit begins from
fit_rank's own start. CG-routed fits, fits at r = H + Q and fits resuming a state of
fit_rank's own start keep D0 None. The result records init (init_D's records, as
fit_rank records its own start) and init_source (route, cached, key, file sha256,
records, confirmation; route 'fit_rank' with its reason when fit_rank started itself).
"""
    from .resources import BudgetInterrupted
    directory=Path(directory);record=directory/'result.json'
    identity=fit_identity(training,selection,features,ranks,lam,purpose,initial)
    check=_running(budget)
    D0,L0=(None,None) if initial is None else (initial.D,initial.L)
    recomputed=None
    r=reusable_fit(directory,identity)
    if r is not None:
        heads,_=load_head(directory/'heads.pt',state.device)
        if not r['solver_converged']:
            return heads,dict(r,reused=True),np.load(directory/'G.npy',mmap_mode='r')
        try:
            rel=verify_fit(training,state,features,heads,lam,check)
        except BudgetInterrupted as error:
            if error.checkpoint is None:error.checkpoint=str(record)   # the recorded result, re-checked on the rerun
            raise
        if rel<=H.L_TOL:
            return heads,dict(r,reused=True,reuse_check=dict(fresh_residual=rel,tol=H.L_TOL)),np.load(directory/'G.npy',mmap_mode='r')
        log('geography',f'{directory.name}: the recorded head fit misses its fresh residual ({rel:.2e} > {H.L_TOL:.0e}); '
            f'recomputed from its (D, L) as a warm start')
        recomputed=dict(fresh_residual=rel,tol=H.L_TOL,warm_start='recorded (D, L)')
        D0,L0=heads.D,heads.L
    if budget is not None:_precheck(budget,reserve)
    directory.mkdir(parents=True,exist_ok=True)
    problem=H.HeadProblem(training,state,features,chunk=2048,row_cache_bytes=256*2**20,check=check)
    t=time.time()
    init_source=None
    if initial is None and recomputed is None:               # fit_rank's own start, computed once for every ridge
        D0,init_source=starting_directions(problem,lam,ranks,purpose,statistics_dir(training,directory)/'init',
                                           directory/'fit_state')
    fit=H.fit_rank(problem,lam,list(ranks),D0=D0,L0=L0,purpose=purpose,
                   stats_dir=statistics_dir(training,directory),state=directory/'fit_state')
    if init_source is not None and init_source['route']=='fit_rank':init_source['info']=fit['init']
    init=fit['init'] if init_source is None else init_source['info']   # init_D's records, never fit_rank's 'kept'
    heads=H.Heads(features,state.H+state.Q,L=fit['L'],D=fit['D'])
    evaluation=H.HeadProblem(selection,state,features,chunk=2048,row_cache_bytes=256*2**20,check=check)
    try:
        losses=evaluation.row_losses(heads)
    except BudgetInterrupted as error:
        if error.checkpoint is None:error.checkpoint=fit['state']   # the finished fit's final state (resumed by identity)
        raise
    known=np.asarray(selection.a['delta'])
    weights=np.asarray(selection.a['weight'])*known
    value=float(weights@losses/weights.sum())
    converged=fit['converged']
    status='converged' if converged else 'numerically_incomplete'
    save_head(directory/'heads.pt',heads,dict(identity=identity,trace=fit['trace'],init=init,status=status))
    atomic_npy(directory/'G.npy',losses)
    result=dict(identity=identity,G_all_known=value,solver_converged=converged,solver_status=status,solver_reason=fit['reason'],
                cycles=fit['cycles'],fit=fit['value'],trace=fit['trace'],init=init,init_source=init_source,seconds=time.time()-t,
                seconds_total=fit['seconds_total'],statistics=fit['statistics'],fit_state=fit['state'],ranks=list(ranks),lambda_f=lam,
                route=fit.get('route'),cycle_cap=fit.get('cap'),alternation=fit.get('alternation'),
                verification=fit.get('verification'),
                recomputed_from_record=recomputed,
                files={k:fast_identity(directory/f,full=False) for k,f in [('head','heads.pt'),('losses','G.npy')]})
    atomic_json(record,result)
    return heads,result,losses


class Comparisons:
    def __init__(self,store,selection):
        self.store,self.cache=store,selection
        self.design=E.block_design(store)
        self.meta=E.capture_meta(store,selection.a['capture'])
        self.known=np.asarray(selection.a['delta'])
        self.verified=self.known & (self.meta.identity_stratum.to_numpy()==0)

    def compare(self,candidate,comparator,purpose='geo-head-selection'):
        a=np.asarray(candidate,dtype=np.float64).copy();b=np.asarray(comparator,dtype=np.float64).copy()
        a[~self.verified]=np.nan;b[~self.verified]=np.nan
        primary=E.paired_bootstrap(a,b,self.meta.group_id.to_numpy(),self.design,
                                  creator=self.meta.creator_id.to_numpy(),purpose=purpose)
        p=np.asarray(self.cache.a['weight'])*self.known
        all_gain=float(p@(np.asarray(comparator)-np.asarray(candidate))/p.sum())
        return dict(primary=primary,all_source_gain=all_gain,verified_captures=int(self.verified.sum()),
                    supported=bool(primary['inference_status'] in (E.STATUS_ELIGIBLE,E.STATUS_REGISTERED_SCALE)
                        and primary['lo'] is not None and primary['lo']>0
                        and not primary.get('prevents_scale_robust_promotion',False)
                        and not primary.get('unqualified_national_claim_prevented',False)),
                    provisional_positive=bool(primary['delta'] is not None and primary['delta']>0),
                    advance=bool(primary['delta'] is not None and primary['delta']>0),
                    inference_scope=primary['inference_status'],
                    independent_inference_eligible=primary['inference_status'] in (E.STATUS_ELIGIBLE,E.STATUS_REGISTERED_SCALE),
                    independent_claim=False)  # selection exploration is not final confirmation


def fit_key(lengths,ranks,lam,tag,purpose='geo-output-rank-svd',prior=None):
    """Directory key of a screen fit. The prior a fit starts from is part of it (a resumed rank step must not reuse a fit
    grown from a different prior); without a prior the key is unchanged."""
    rec=dict(lengths=lengths,ranks=ranks,lam=lam,tag=tag,purpose=purpose)
    if prior is not None:rec['prior']=dict(D=H.tensors_sha(*(prior.D or [])),L=H.tensors_sha(*(prior.L or [])))
    return digest(rec)


def screen(store,state,cfg,provider,directory,budget=None):
    """All registered octave lengths, followed by supported rank/length additions.

Sequential model comparisons, not a Cartesian product of length banks and ranks.
Unresolved comparisons remain provisional; they cannot promote an independent
geographic claim. Refinement and second initialization are explicit products.
One shared budget session (the caller's, or opened here on the stage's
resources.json) accrues all time; checks run inside every solve and evaluation. The
ledger pre-registers the octave grid, merges earlier attempts by key and keeps every
unfinished length and ridge; a budget interruption writes a resumable screen.json
and propagates (solver repair 2026-10-05).
"""
    store.verify('dependence')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    from .resources import open_session,BudgetInterrupted
    owned=budget is None
    budget=budget or open_session(directory.parent/'resources.json',F.trials_root(store))
    status='failed'
    try:
        out=_screen(store,state,cfg,provider,directory,budget)
        status='completed'
        return out
    except BudgetInterrupted:
        status='budget_interrupted';raise
    finally:
        if owned:budget.close(status)


def _screen(store,state,cfg,provider,directory,budget):
    from .resources import BudgetInterrupted
    from .store import StageRefused
    train=cache_for(store,state,cfg,'fit',provider,budget)
    selection=cache_for(store,state,cfg,'selection',provider,budget)
    comparisons=Comparisons(store,selection)
    endpoints=json.loads((store.out/'dependence'/'endpoints.json').read_text())['result']
    schedule=L.length_schedule(endpoints['lower_percentile_m'],endpoints['upper_percentile_m'])
    lengths=list(reversed(schedule['lengths']))  # scheduling only; every octave remains in the manifest
    require(bool(lengths),'No data-supported geographic length schedule')
    ridges=L.lambda_f_grid(int(np.count_nonzero(train.a['delta'])))
    base_rank=min(H.RANK_START,state.H+state.Q)
    features={};initial=[]
    atomic_json(directory/'schedule.json',dict(lengths=lengths,ridges=ridges,initial_rank=base_rank,
        order='coarse to fine; all octaves retained',training_captures=train.N,selection_captures=selection.N,
        missing_lengths_are_unsearched=True))
    # Ledger: earlier attempts merged by key; the registered octave x ridge grid is pre-registered as pending.
    rows={}
    if (directory/'ledger.json').exists():
        for r in json.loads((directory/'ledger.json').read_text()):rows[r['key']]=r
    for length in lengths:
        for lam in ridges:
            k=fit_key([length],[base_rank],lam,'initial')
            rows.setdefault(k,dict(key=k,lengths=[length],ranks=[base_rank],lambda_f=lam,tag='initial',
                                   solver_converged=False,status='pending',attempts=0))
    def put(row):
        old=rows.get(row['key'],{})
        rows[row['key']]=dict(row,attempts=int(old.get('attempts',0))+1)
        atomic_json(directory/'ledger.json',list(rows.values()))
    atomic_json(directory/'ledger.json',list(rows.values()))
    def fit_one(ls,rs,lam,tag,prior=None,purpose='geo-output-rank-svd'):
        key=fit_key(ls,rs,lam,tag,purpose,prior)
        base=dict(key=key,lengths=list(ls),ranks=list(rs),lambda_f=lam,tag=tag)
        fs=[]
        # The unit adds no reserve: checks inside a running fit use the full limit. The pre-checks that start new work for
        # this fit (features, head fit) pass NEW_FIT_RESERVE (0 since 2026-10-05: new fits start until the full limit).
        with budget.unit(key,kind='head_fit',tag=tag) as u:
            try:
                from . import geo_route as RT             # dense path, large route or an adopted large-route result (2026-10-06)
                for length in ls:
                    if length not in features:
                        features[length],_=RT.feature_for_any(store,train,length,directory/'features'/str(length),state.device,
                                                              budget=budget,reserve=NEW_FIT_RESERVE,check=_running(budget))
                    fs.append(features[length])
                heads,rec,loss=RT.fit_any(store,state,train,selection,fs,rs,lam,directory/'fits'/key,initial=prior,
                                          purpose=purpose,budget=budget,reserve=NEW_FIT_RESERVE)
            except BudgetInterrupted as error:
                old=rows.get(key,{})
                if not error.started and old.get('status')=='budget_interrupted':
                    # refused before resuming: the interrupted row keeps its status and checkpoint (its partial work is on
                    # disk and resumes by identity); the refusal is noted, not counted as an attempt
                    u['status']='unsearched_resource'
                    rows[key]=dict(old,last_refusal=str(error))
                    atomic_json(directory/'ledger.json',list(rows.values()))
                else:
                    u['status']='budget_interrupted' if error.started else 'unsearched_resource'
                    put(dict(base,solver_converged=False,status=u['status'],reason=str(error),checkpoint=error.checkpoint))
                raise
            except RT.LargeRouteUnavailable as error:
                # needs the large route on a larger device (or its recorded result): unsearched, never failed
                u['status']='unsearched_resource'
                put(dict(base,solver_converged=False,status='unsearched_resource',reason=str(error)))
                return None,rows[key],np.full(selection.N,np.nan)
            except (StageRefused,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
                u['status']='incomplete'
                put(dict(base,solver_converged=False,status='incomplete',reason=str(error)))
                return None,rows[key],np.full(selection.N,np.nan)
            except BaseException as error:
                put(dict(base,solver_converged=False,status=f'failed:{type(error).__name__}',reason=str(error)[:1000]))
                raise
            solver_status=rec.get('solver_status','converged' if rec['solver_converged'] else 'numerically_incomplete')
            u['status']='reused' if rec.get('reused') else solver_status
        ev=comparisons.compare(loss,selection.a['d1'])
        known=comparisons.verified
        primary=float(np.asarray(loss)[known].mean()) if known.any() else None
        put(dict(base,G_verified=primary,G_all=rec['G_all_known'],solver_converged=rec['solver_converged'],status=solver_status,
                 solver_reason=rec.get('solver_reason'),reused=bool(rec.get('reused')),seconds_total=rec.get('seconds_total'),
                 adopted_from=rec.get('adopted_from'),reuse_check=rec.get('reuse_check'),
                 against_cell_mean=ev,path=str(directory/'fits'/key)))
        return heads,rows[key],np.asarray(loss)
    try:
        return _search(store,state,provider,directory,budget,train,selection,comparisons,lengths,ridges,base_rank,features,
                       initial,rows,fit_one)
    except BudgetInterrupted as error:
        for r in rows.values():
            if r.get('status')=='pending':r['status']='unsearched_resource'
        ledger=list(rows.values());atomic_json(directory/'ledger.json',ledger)
        atomic_json(directory/'screen.json',dict(status='budget_interrupted',resumable=True,reason=str(error),
            numerical_complete=False,selected_head=None,all_octaves_screened=False,length_ledger=ledger,
            interrupted=[r for r in ledger if r.get('status')=='budget_interrupted'],
            unsearched=[r['key'] for r in ledger if r.get('status')=='unsearched_resource'],
            resource_tranche=budget.record,claims_frozen=False,
            continuation='Increase MLAXES_GEO_HOURS to the desired cumulative total and rerun; completed fits, '
                         'statistics and fit states are reused'))
        raise


def _search(store,state,provider,directory,budget,train,selection,comparisons,lengths,ridges,base_rank,features,initial,
            rows,fit_one):
    from . import geo_route as RT
    from .resources import BudgetInterrupted
    from .store import StageRefused
    # Screen every length at the initial learned output rank, using the complete ridge grid.
    for length in lengths:
        for lam in ridges:
            heads,row,loss=fit_one([length],[base_rank],lam,'initial')
            if row['solver_converged']:initial.append((row,loss))
            del heads
        features.clear()
        if state.device.type=='cuda':torch.cuda.empty_cache()
    if not initial:
        result=dict(status='geographic search incomplete',numerical_complete=False,selected_head=None,
                    all_octaves_screened=False,length_ledger=list(rows.values()),claims_frozen=False)
        atomic_json(directory/'screen.json',result);return None,result
    key=lambda item:(item[0]['G_verified'] if item[0]['G_verified'] is not None else item[0]['G_all'],
                     sum(item[0]['ranks']),len(item[0]['lengths']),item[0]['key'])
    current,current_loss=min(initial,key=key)
    current_heads,_=load_head(Path(current['path'])/'heads.pt',state.device)
    rank_steps=[];failures=0
    # Rank increments on the selected family; D spans all H+Q coordinates.
    for rank in H.rank_schedule(state.H+state.Q)[1:]:
        hs,row,loss=fit_one(current['lengths'],[rank]*len(current['lengths']),current['lambda_f'],'rank',current_heads)
        comparison=comparisons.compare(loss,current_loss) if row['solver_converged'] else dict(advance=False,status='incomplete')
        rank_steps.append(dict(candidate=row,comparison=comparison))
        if row['solver_converged'] and comparison['advance']:
            current,current_heads,current_loss=row,hs,loss;failures=0
        else:
            failures+=1
            if failures>=2:break
    # Add length banks only after a complete pass over remaining lengths.
    while True:
        additions=[]
        for length in lengths:
            if length in current['lengths']:continue
            features.clear()
            ls=current['lengths']+[length];rs=current['ranks']+[base_rank]
            for lam in ridges:
                hs,row,loss=fit_one(ls,rs,lam,'length_addition')
                compare=comparisons.compare(loss,current_loss) if row['solver_converged'] else dict(advance=False,status='incomplete')
                if row['solver_converged'] and compare['advance']:additions.append((row,loss))
                del hs
        if not additions:break
        current,current_loss=min(additions,key=key)
        current_heads,_=load_head(Path(current['path'])/'heads.pt',state.device)
    # Registered one-time half-octave probes and supported endpoint extensions.
    probes=[]
    original=list(current['lengths'])
    for slot,length in enumerate(original):
        alternatives=[length/np.sqrt(2.),length*np.sqrt(2.)]
        if current['against_cell_mean']['advance'] and length in (min(lengths),max(lengths)):
            alternatives.append(length/2 if length==min(lengths) else length*2)
        for alternative in alternatives:
            # Both half-octave neighbors belong to this registered probe even
            # when the first improves the incumbent. Track the family slot.
            ls=list(current['lengths']);ls[slot]=alternative
            features.clear()
            for lam in ridges:
                hs,row,loss=fit_one(ls,current['ranks'],lam,'length_refinement')
                comparison=comparisons.compare(loss,current_loss) if row['solver_converged'] else dict(advance=False,status='incomplete')
                probes.append(dict(candidate=row,comparison=comparison))
                if row['solver_converged'] and comparison['advance']:
                    current,current_heads,current_loss=row,hs,loss
    from .search import edge_ext
    extension=edge_ext(current['lambda_f'],ridges)
    ridge_boundary=None
    if extension is not None:
        hs,row,loss=fit_one(current['lengths'],current['ranks'],extension,'ridge_extension')
        comparison=comparisons.compare(loss,current_loss) if row['solver_converged'] else dict(advance=False,status='incomplete')
        ridge_boundary=dict(candidate=row,comparison=comparison,open=False)
        if row['solver_converged'] and comparison['advance']:
            current,current_heads,current_loss=row,hs,loss;ridge_boundary['open']=True
    # Refit decisive model from a second recorded initialization.
    second,second_row,second_loss=fit_one(current['lengths'],current['ranks'],current['lambda_f'],
                                         'second_initialization',purpose='geo-output-rank-svd-second')
    repeat=(comparisons.compare(second_loss,current_loss,purpose='geo-head-reinitialization') if second_row['solver_converged'] else
            dict(status='incomplete',reason=second_row.get('reason')))
    # Decisive numerical refinement: same W/B, output ranks and raw ridge.
    numerical=[];previous=current_heads
    selection_problem=H.HeadProblem(selection,state,previous.feats,chunk=2048,check=_running(budget))
    # Explicit resource boundary (checked before new work only); every unmet refinement remains unconfirmed.
    refinement_converged=current['solver_converged']
    for doubling in range(1,65):
        with budget.unit(f'refinement-{doubling}',kind='refinement') as u:
            try:
                refined=[]
                for length in current['lengths']:
                    f,_=RT.feature_for_any(store,train,length,directory/'refinement'/f'{length}-{doubling}',state.device,
                                    doublings=doubling,budget=budget,check=_running(budget))
                    refined.append(f)
                hs,rr,ll=RT.fit_any(store,state,train,selection,refined,current['ranks'],current['lambda_f'],
                                  directory/'refinement'/f'fit-{doubling}',budget=budget)
                qp=H.HeadProblem(selection,state,refined,chunk=2048,check=_running(budget))
                check=H.doubling_check(selection_problem,previous,qp,hs)
                before=comparisons.compare(current_loss,selection.a['d1'])
                after=comparisons.compare(ll,selection.a['d1'])
                check['promotion_unchanged']=before['supported']==after['supported']
                numerical.append(check)
                previous,selection_problem,current_loss=hs,qp,np.asarray(ll)
                refinement_converged=rr['solver_converged']
                u['status']='reused' if rr.get('reused') else rr.get('solver_status')
                if check['ok'] and check['promotion_unchanged'] and rr['solver_converged']:break
            except BudgetInterrupted:raise
            except (StageRefused,RT.LargeRouteUnavailable,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
                numerical.append(dict(ok=False,promotion_unchanged=False,status="incomplete",reason=str(error)))
                u['status']='incomplete'
                break
    numerical_ok=bool(numerical[-1]["ok"] and numerical[-1]["promotion_unchanged"] and refinement_converged)
    try:
        diagnostics=selection_omitted(store,selection,previous,provider)
    except BudgetInterrupted:raise
    except (StageRefused,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
        diagnostics=dict(status='incomplete',reason=str(error));numerical_ok=False
    shift=dict(status='incomplete',ok=False)
    with budget.unit('half-cell-origin-shift',kind='shift') as u:
        try:
            factor,_=L.lattice_factor()
            shifted=[RT.feature_for_any(store,train,length,directory/'shift'/str(length),state.device,
                        origin=(factor*length/2,factor*length/2),budget=budget,check=_running(budget))[0] for length in current['lengths']]
            shifted_head,sr,sl=RT.fit_any(store,state,train,selection,shifted,current['ranks'],current['lambda_f'],
                                        directory/'shift'/'fit',budget=budget)
            shift=H.doubling_check(selection_problem,previous,
                                   H.HeadProblem(selection,state,shifted,chunk=2048,check=_running(budget)),shifted_head)
            shift.update(status='completed',solver_converged=sr['solver_converged'],
                promotion_unchanged=comparisons.compare(sl,selection.a['d1'])['supported']==comparisons.compare(current_loss,selection.a['d1'])['supported'])
        except BudgetInterrupted:raise
        except (StageRefused,RT.LargeRouteUnavailable,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
            shift.update(reason=str(error))
        u['status']=shift['status']
    numerical_ok=numerical_ok and shift['ok'] and shift.get('solver_converged',False) and shift.get('promotion_unchanged',False)
    save_head(directory/'selected_heads.pt',previous,dict(configuration=current,numerical=numerical))
    atomic_npy(directory/'selected_G.npy',current_loss)
    ledger=list(rows.values())
    result=dict(status='completed',config=current,rank_steps=rank_steps,length_probes=probes,ridge_boundary=ridge_boundary,
                length_boundary_open=any(x<min(lengths) or x>max(lengths) for x in current['lengths']),
                repeat=repeat,second=second_row,numerical=numerical,origin_shift=shift,selection_omitted=diagnostics,
                numerical_complete=numerical_ok,against_cell_mean=comparisons.compare(current_loss,selection.a['d1']),
                independent_geographic_claim=False,geographic_transfer_not_tested=True,
                selected_head=str(directory/'selected_heads.pt'),
                all_octaves_screened=all(any(r['lengths']==[length] and r.get('solver_converged') for r in ledger) for length in lengths),
                length_ledger=ledger,resource_tranche=budget.record,
                full_training_population=True,claims_frozen=False)
    confirmed=[row for row in ledger if row.get('solver_converged') and row.get('against_cell_mean',{}).get('supported')]
    result['confirmed_simple_comparator']=min(confirmed,key=lambda r:(len(r['lengths']),sum(r['ranks']),r['key'])) if confirmed else None
    result['provisional_exploration']='Positive G point estimates may advance; support and numerical checks separately govern promotion'
    atomic_json(directory/'screen.json',result)
    return previous,result
