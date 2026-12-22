"""Resource-bounded constructor and artifact wrapper for coupled geographic fits.
Original streamed equations independently verify every accepted result.
"""
import hashlib,importlib.util,math,os,time,gc
from pathlib import Path
import numpy as np
import torch
from explanatory_axes.multilevel import geo_large as LG,geo_heads as H,geographic as GEO
from explanatory_axes.multilevel.store import atomic_json,atomic_npy,digest,fast_identity,same_identity
from . import geo_multi as GM
MODULE_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
F64=torch.float64
_ACTIVE_SHARE={}


def host_available():
    available=int(os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'))
    try:available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    except (OSError,ValueError,StopIteration):pass
    for cap,used in [('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),
                     ('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
        try:
            val=Path(cap).read_text().strip()
            if val!='max':available=min(available,max(0,int(val)-int(Path(used).read_text())))
        except (OSError,ValueError):pass
    return available


def code_identity():
    from . import geo_csr_compact as CSR
    return dict(version='coupled-large-1',code=GM.MODULE_SHA,runtime=MODULE_SHA,large=LG.MODULE_SHA,
                solver=H._CODE_SHA,row_code=dict(H.ROW_CODE),compact_csr=CSR.MODULE_SHA,
                row_kernel=LG.ROW_KERNEL,precision='float64',operator='csr-multi',preconditioner='block-head')


def confirmed_start(problem,stats,ranks,purpose,root,log):
    ranks=GEO._fit_ranks(problem,ranks)
    if all(r==problem.K for r in ranks):return None,dict(route='identity',info=[dict(head=j,rank=r,identity=True) for j,r in enumerate(ranks)])
    ident=GEO.start_identity(problem,ranks,purpose);key=digest(ident)
    D,rec=GEO._read_start(root,key,ranks,problem)
    if D is not None:return D,dict(route='init_store',cached=True,key=key,sha256=rec['sha256'],info=rec['info'],confirmation=rec['confirmation'])
    if rec=='unconfirmed':raise RuntimeError('stored multi-head initialization was not independently confirmed')
    runs=[];checks=[];spent=[];pair=None;t=time.time()
    kinds=['streamed','statistics','streamed'] if all(s.get('C') is not None for s in stats) else ['streamed']*3
    for kind in kinds:
        start=time.time()
        if kind=='streamed':runs.append(GEO._compute_start(problem,ranks,purpose))
        else:
            ds=[];info=[]
            for j,(st,r) in enumerate(zip(stats,ranks)):
                if r==problem.K:d,i=torch.eye(problem.K,dtype=F64,device=problem.dev),dict(head=j,rank=r,identity=True)
                else:d,i=LG.init_D_statistics(st['C'].to(problem.dev),j,r,purpose=purpose)
                ds.append(d);info.append(i)
            runs.append((ds,info))
        spent.append(time.time()-start)
        for i in range(len(runs)-1):
            comp=dict(GEO.start_agreement(runs[i],runs[-1]),pair=[i,len(runs)-1]);checks.append(comp)
            if comp['agree']:pair=comp['pair'];break
        if pair is not None:break
    conf=dict(agree=pair is not None,pair=pair,computations=len(runs),tol=GEO.START_AGREE_TOL,checks=checks,compute_seconds=spent,kinds=kinds[:len(runs)])
    if pair is None:
        _,manifest=GEO._start_files(root,key);atomic_json(manifest,dict(key=key,identity=ident,status='unconfirmed',confirmation=conf))
        raise RuntimeError('multi-head starting directions disagree; no substituted initialization')
    D,info=runs[pair[0]]
    rec=GEO._write_start(root,key,ident,[None if r==problem.K else d for d,r in zip(D,ranks)],info,time.time()-t,conf)
    log(f'coupled initialization {key[:12]} independently confirmed')
    return D,dict(route='init_store',cached=False,key=key,sha256=rec['sha256'],info=info,confirmation=conf)


def prepare(training,state,features,ranks,root,share,block_elems,check,log):
    key=digest(dict(training=H.cache_identity(training),features=[H.feature_identity(h) for h in features],ranks=ranks,
                    K=training.K,Q=state.Q,block_elems=block_elems,code=code_identity()))
    if share.get('key')==key:return share
    share.clear();gc.collect()
    dev=state.device
    if dev.type=='cuda':torch.cuda.empty_cache()
    host=host_available();device=torch.cuda.mem_get_info(dev)[0] if dev.type=='cuda' else host
    geometry=8*training.N*(2+1+4+64+3)*len(features)
    if geometry>.5*host:raise MemoryError('combined host row-layout reservation exceeds half of current cgroup allowance')
    layouts=[LG.RowLayout(training,h,device=dev,resident=False,block_elems=block_elems) for h in features]
    failure=None
    for route in [None,'schwarz']:
        try:
            plans=[LG.plan(h,training,layout=l,ranks=[r],device=dev,device_bytes=device,host_bytes=host,route=route)
                   for h,l,r in zip(features,layouts,ranks)]
            # C-free for every head if any cannot retain C; the shared solver has one mode.
            if any(p['c_mode']=='free' for p in plans):
                for p in plans:p['c_mode']='free'
            admission=GM.admit_combined(plans,training,ranks,state.Q,device,host,block_elems)
            if dev.type=='cpu' and admission['device_required_bytes']+admission['host_required_bytes']>.8*host:
                raise MemoryError('combined CPU working sets exceed the one shared host allowance')
            break
        except MemoryError as error:failure=error
    else:raise failure
    stats=[];parts=[]
    for head,lay,plan in zip(features,layouts,plans):
        if check is not None:check()
        st=LG.statistics(training,head,lay,state.Q,path=root,g0_device=plan['g0_device'],check=check,log=log,
                         dense_g0=plan['route'] in ('eigh','cholesky'),g0_sweep=plan['route']!='schwarz',store_C=plan['c_mode']=='stored')
        if plan['route']=='eigh':part=LG.Kronecker(st,device=dev,path=root,log=log)
        elif plan['route']=='cholesky':part=LG.ShiftedCholesky(st,device=dev,log=log)
        else:
            part=LG.Schwarz(head,lay,st,margin=plan['schwarz_margin'],b=plan['schwarz_b'],store_device=plan['schwarz_store'],
                            block_elems=block_elems,log=log,check=check,store_dtype=torch.float32 if plan['schwarz_dtype']=='float32' else F64)
            # Bound optional Gram retention with the same real cgroup check.
            # The admission reserved all Grams already; this avoids relying on a host-wide count.
            part.keep=part.keep and host_available()>int(1.5*part.grams_bytes)+(part.bytes if part.store.type=='cpu' else 0)
        st['G0']=None;stats.append(st);parts.append(part)
    share.update(key=key,lengths=[float(h.length) for h in features],layouts=layouts,stats=stats,precond=GM.BlockPreconditioner(parts),plans=plans,admission=admission)
    return share


def head_fit(state,training,selection,features,ranks,lam,directory,initial=None,purpose=H.SVD_PURPOSE,stats_root=None,
             share=None,check=None,log=LG._log,block_elems=LG.BLOCK_ELEMS,cap=H.STATS_CYCLES):
    features=list(features);ranks=list(map(int,ranks));directory=Path(directory)
    if len(features)!=len(ranks) or any(r<1 or r>state.H+state.Q for r in ranks):raise ValueError('one valid output rank per head')
    if initial is not None and [H.feature_identity(x) for x in initial.heads]!=[H.feature_identity(x) for x in features]:
        raise ValueError('prior feature identities or ordering differ')
    identity=dict(GEO.fit_identity(training,selection,features,ranks,lam,purpose,initial),large_route=dict(code_identity(),cap=int(cap),block_elems=int(block_elems)))
    if (directory/'result.json').exists():
        old=GEO.reusable_fit(directory,identity)
        if old is None:raise RuntimeError('existing result has a different identity or modified files; preserve it and use a distinct fit directory')
        if old is not None:
            heads,extra=GEO.load_head(directory/'heads.pt',state.device)
            if extra.get('identity')!=identity:raise ValueError('saved heads identity differs from result')
            if not old['solver_converged']:return heads,dict(old,reused=True),np.load(directory/'G.npy',mmap_mode='r')
            problem=H.HeadProblem(training,state,features,chunk=old['resources']['verify_chunk'],row_cache_bytes=0,check=check)
            residual=H.verify_L(H.RankProblem(problem,heads.D),heads.L,lam)
            if not residual<=H.L_TOL:raise RuntimeError('saved coupled result fails independent residual check')
            return heads,dict(old,reused=True,reuse_check=dict(fresh_residual=residual,tol=H.L_TOL)),np.load(directory/'G.npy',mmap_mode='r')
    directory.mkdir(parents=True,exist_ok=True);t=time.time()
    root=Path(stats_root) if stats_root is not None else directory.parent/'_large_statistics'
    share=prepare(training,state,features,ranks,root,_ACTIVE_SHARE if share is None else share,block_elems,check,log)
    admission=share['admission'];chunk=admission['verify_chunk']
    problem=H.HeadProblem(training,state,features,chunk=chunk,row_cache_bytes=0,check=check)
    if initial is None:D0,source=confirmed_start(problem,share['stats'],ranks,purpose,root/'init',log);L0=None
    else:D0,L0,source=initial.D,initial.L,None
    C=[s['C'] for s in share['stats']] if all(s.get('C') is not None for s in share['stats']) else None
    fit=GM.fit_multi(problem,share['layouts'],share['precond'],lam,ranks,D0=D0,L0=L0,state=directory/'fit_state',
                      purpose=purpose,check=check,log=log,cap=cap,block_elems=block_elems,C=C,cache_bytes=admission['compact_cache_bytes'])
    init=fit['init'] if source is None else source['info']
    heads=H.Heads(features,state.H+state.Q,L=fit['L'],D=fit['D'])
    evaluation=H.HeadProblem(selection,state,features,chunk=chunk,row_cache_bytes=0,check=check);losses=evaluation.row_losses(heads)
    weight=np.asarray(selection.a['weight'])*np.asarray(selection.a['delta']);value=float(weight@losses/weight.sum())
    status='converged' if fit['converged'] else 'numerically_incomplete'
    GEO.save_head(directory/'heads.pt',heads,dict(identity=identity,trace=fit['trace'],init=init,status=status))
    atomic_npy(directory/'G.npy',losses)
    result=dict(identity=identity,G_all_known=value,solver_converged=fit['converged'],solver_status=status,
                 solver_reason=fit['reason'],cycles=fit['cycles'],fit=fit['value'],trace=fit['trace'],init=init,init_source=source,
                 seconds=time.time()-t,seconds_total=fit['seconds_total'],statistics=[s['meta'] for s in share['stats']],
                 fit_state=fit['state'],ranks=ranks,lambda_f=lam,route='large-multi',cycle_cap=fit['cap'],
                 alternation=fit['alternation'],verification=fit['verification'],operator=fit['operator'],precision=fit['precision'],
                 resources=admission,plans=share['plans'],files={k:fast_identity(directory/f,full=True) for k,f in [('head','heads.pt'),('losses','G.npy')]})
    atomic_json(directory/'result.json',result)
    return heads,result,losses


def release_on_new_length(length):
    """Release a previous family's factors before constructing a different bank."""
    if _ACTIVE_SHARE and float(length) not in _ACTIVE_SHARE.get('lengths',[]):
        _ACTIVE_SHARE.clear();gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
