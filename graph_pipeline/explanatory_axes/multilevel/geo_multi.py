"""Exact coupled multi-head operator, bounded row products and resumable fitting.

Cross-head terms are formed by applying the full D^T M D to concatenated
predictions. Only the local sparse products and centring accumulation change.
"""
import hashlib,time
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from explanatory_axes.multilevel.geo_csr_compact import CompactCSROperator
F64=torch.float64
MODULE_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

class MultiOperator:
    def __init__(self,layouts,heads,Q,block_elems):
        if len(layouts)!=len(heads) or not heads:raise ValueError('one layout per head required')
        base=layouts[0];self.lay=base;self.heads=heads;self.Q=int(Q)
        self.ops=[];self.passes=0;self.seconds=0.
        population=np.sort(base.rows)
        for lay,hd in zip(layouts,heads):
            if lay.n!=base.n or not np.array_equal(np.sort(lay.rows),population):raise ValueError('head row populations differ')
            # Compact rows need no head-specific cell grouping. Use one common
            # row order, but a distinct immutable cache for each feature head.
            common=SimpleNamespace(c=base.c,g=base.g,cells=base.cells,rows=base.rows,n=base.n,nnz=lay.nnz,head=hd)
            op=CompactCSROperator(common,hd,Q,block_elems)
            op.max_cache//=len(heads)
            self.ops.append(op)
        self.rows=min(op.rows for op in self.ops)
        for op in self.ops:op.rows=self.rows

    def apply(self,Ls,rp,lam,stats=False,check=None,keep_f=False,h_cache=None):
        t=time.time();betas=[h.to_beta(L) for h,L in zip(self.heads,Ls)]
        centers=[h.center_raw@b for h,b in zip(self.heads,betas)]
        acc=[torch.zeros_like(b) for b in betas];sums=[torch.zeros_like(c) for c in centers]
        R=int(rp.cols[-1]);dev=betas[0].device
        GG=torch.zeros(R,R,dtype=F64,device=dev) if stats else None
        GGc=torch.zeros(64,R,R,dtype=F64,device=dev) if stats and self.Q else None
        Fr=torch.empty(self.lay.n,R,dtype=F64,device=dev) if keep_f else None
        Hs=torch.zeros(rp.p.K,R,dtype=F64,device=dev) if stats and h_cache is not None else None
        streams=[op._blocks(check) for op in self.ops]
        for blocks in zip(*streams,strict=True):
            sl,_,g,cells=blocks[0]
            if any(b[0]!=sl for b in blocks):raise ValueError('head blocks differ')
            f=[]
            for (_, (csr,cols,known),_,_),beta,center in zip(blocks,betas,centers):
                f.append(torch.sparse.mm(csr,beta[cols])-known.to(F64)[:,None]*center[None,:])
            f=torch.cat(f,1);Y=rp.split(g[:,None]*rp._Ng(cells,f))
            for j,((_,(csr,cols,known),_,_),y) in enumerate(zip(blocks,Y)):
                acc[j].index_add_(0,cols,torch.sparse.mm(csr.t(),y));sums[j]+=known.to(F64)@y
            if stats:
                wg=g[:,None]*f;GG+=f.T@wg
                if GGc is not None:GGc+=torch.einsum('vc,vr,vs->crs',cells,wg,f)
                if Hs is not None:
                    h=self._h_block(h_cache,sl,dev)
                    Hs.addmm_(h.T,wg)
            if Fr is not None:Fr[sl]=f
        out=[]
        for hd,a,z,L in zip(self.heads,acc,sums,Ls):
            a-=hd.center_raw[:,None]*z[None,:];out.append(float(lam)*L+hd.from_rows(a))
        self.passes+=1;self.seconds+=time.time()-t
        return out,dict(GG=GG,GGc=GGc,F=Fr,Hs=Hs) if stats else None

    def rhs_pass(self,Y,ranks,check=None):
        off=0;out=[]
        for op,r in zip(self.ops,ranks):
            out.append(op.rhs_pass(Y[:,off:off+r],check));off+=r
        if off!=Y.shape[1]:raise ValueError('rhs rank columns differ')
        return out

    def _h_block(self,cache,sl,dev):
        # Gather only this block; no full N x rank projection survives a pass.
        rows=self.lay.rows[sl]
        return torch.as_tensor(np.asarray(cache.a['h'][rows])).to(dev,F64)

    def bind_rank(self,K,R,block_elems):
        # Bound h, f, M f, and weighted/output-row scratch even at unrestricted rank.
        rows=max(1,min(self.rows,int(block_elems)//max(1,2*int(K)+(8+128*bool(self.Q))*int(R))))
        if rows!=self.rows:
            for op in self.ops:
                op.cache.clear();op.lay._compact_rows_bytes=0;op.rows=rows
            self.rows=rows

    def rhs_cache(self,cache,rp,check=None):
        dev=self.heads[0].device
        out=[torch.zeros(h.m,r,dtype=F64,device=dev) for h,r in zip(self.heads,rp.ranks)]
        sums=[torch.zeros(r,dtype=F64,device=dev) for r in rp.ranks]
        streams=[op._blocks(check) for op in self.ops]
        for blocks in zip(*streams,strict=True):
            sl,_,g,_=blocks[0]
            if any(b[0]!=sl for b in blocks):raise ValueError('head blocks differ')
            h=self._h_block(cache,sl,dev)
            y=rp.split(g[:,None]*(h@rp.Dc))
            for j,((_,(csr,cols,known),_,_),v) in enumerate(zip(blocks,y)):
                out[j].index_add_(0,cols,torch.sparse.mm(csr.t(),v));sums[j]+=known.to(F64)@v
        return [h.from_rows(a-h.center_raw[:,None]*z[None,:]) for h,a,z in zip(self.heads,out,sums)]

import math
from explanatory_axes.multilevel import geo_heads as H, geo_large as LG

class BlockPreconditioner:
    """Per-head SPD preconditioners; cross-head terms remain in the exact operator."""
    kind='block-head'
    def __init__(self,parts):self.parts=parts
    def set(self,rp,lam):
        if len(self.parts)!=len(rp.D):raise ValueError('preconditioner head count')
        for j,p in enumerate(self.parts):
            a,b=map(int,rp.cols[j:j+2])
            p.set(SimpleNamespace(N0=rp.N0[a:b,a:b],KD=None if rp.KD is None else rp.KD[:,a:b,a:b]),lam)
    def __call__(self,ys):return [p(y) for p,y in zip(self.parts,ys,strict=True)]

class MultiLSolver:
    """Exact list-valued counterpart of geo_large.LSolver float64.

The original streamed rhs/operator/value independently certify cycle zero and
final solves. Every PCG convergence claim is refreshed against the full coupled
operator; no uncoupled result can pass by construction.
"""
    def __init__(self,op,cache,precond,lam,sd1,tol=H.L_TOL,inner_tol=LG.INNER_TOL,maxiter=LG.PCG_MAXITER,check=None,C=None,block_elems=LG.BLOCK_ELEMS):
        self.op,self.P,self.lam,self.sd1=op,precond,float(lam),float(sd1)
        self.tol,self.inner,self.maxiter,self.check=float(tol),float(inner_tol),int(maxiter),check
        self.cache=cache;self.C=C;self.block_elems=int(block_elems)
        if C is not None and (len(C)!=len(op.heads) or any(c is None for c in C)):raise ValueError('all heads need C or all stream')
        self._rhs=None;self.last=None
    def rhs(self,rp):
        key=H.tensors_sha(rp.Dc)
        if self._rhs is None or self._rhs[0]!=key:
            self.op.bind_rank(rp.p.K,int(rp.cols[-1]),self.block_elems)
            self._rhs=(key,[c@d for c,d in zip(self.C,rp.D)] if self.C is not None else self.op.rhs_cache(self.cache,rp,self.check))
        return self._rhs[1]
    def q(self,b,x,Ax):return self.sd1-2*float(H._dot(b,x))+float(H._dot(x,Ax))
    def solve(self,rp,b,x0):
        t0=time.time();p0=self.op.passes;bn=H._nrm(b);self.P.set(rp,self.lam)
        self.op.bind_rank(rp.p.K,int(rp.cols[-1]),self.block_elems)
        x=[torch.zeros_like(v) for v in b] if x0 is None else [v.clone() for v in x0]
        Ax,sx=self.op.apply(x,rp,self.lam,stats=True,check=self.check,h_cache=self.cache if self.C is None else None)
        inc=self.q(b,x,Ax);r=[u-v for u,v in zip(b,Ax)];rel=H._rel(H._nrm(r),bn)
        hist=[rel];it=0;failure=None
        for restart in range(LG.PCG_RESTARTS+1):
            if rel<=self.inner or it>=self.maxiter or not math.isfinite(rel):break
            z=self.P(r);p=[v.clone() for v in z];rz=float(H._dot(r,z));rec_rel=rel
            while it<self.maxiter and rec_rel>self.inner:
                Ap,_=self.op.apply(p,rp,self.lam,check=self.check)
                pap=float(H._dot(p,Ap))
                if not(math.isfinite(pap) and pap>0 and math.isfinite(rz) and rz>0):
                    failure='nonpositive or nonfinite PCG curvature';break
                alpha=rz/pap
                for xv,pv,rv,av in zip(x,p,r,Ap):xv.add_(pv,alpha=alpha);rv.sub_(av,alpha=alpha)
                it+=1;rec_rel=H._rel(H._nrm(r),bn)
                if not math.isfinite(rec_rel):failure='nonfinite recursive residual';break
                if rec_rel<=self.inner:break
                z=self.P(r);newrz=float(H._dot(r,z))
                if not(math.isfinite(newrz) and newrz>0):failure='nonpositive preconditioned residual';break
                p=[a+(newrz/rz)*v for a,v in zip(z,p)];rz=newrz
            Ax,sx=self.op.apply(x,rp,self.lam,stats=True,check=self.check,h_cache=self.cache if self.C is None else None)
            r=[u-v for u,v in zip(b,Ax)];new=H._rel(H._nrm(r),bn);hist.append(new)
            stalled=restart>0 and not new<=.5*rel;rel=new
            if failure or stalled or not math.isfinite(rel):break
        return x,Ax,sx,dict(iterations=it,true_residual=rel,history=hist,objective=self.q(b,x,Ax),
            objective_incumbent=inc,passes=self.op.passes-p0,seconds=time.time()-t0,inner_tol=self.inner,
            preconditioner=self.P.kind,failure=failure)
    def dstats(self,rp,L,sx):
        return dict(kind='large-d-stats',Hs=torch.cat([c.T@l for c,l in zip(self.C,L)],1) if self.C is not None else sx['Hs'],GG=sx['GG'],GGc=sx['GGc'],
                    d1=self.sd1,pen=float(H._dot(L,L)))
    def stats_L(self,rp,Lin):
        x,Ax,sx,rec=self.solve(rp,self.rhs(rp),Lin);e,inc=rec['objective'],rec['objective_incumbent']
        ok=math.isfinite(e) and (not math.isfinite(inc) or e<=inc+1e-12*max(1.,abs(inc)))
        self.last=(x,sx)
        return x,dict(rec,accepted=bool(rec['true_residual']<=self.tol and ok),dense_residual=rec['true_residual'],
                      objective_not_above_incumbent=bool(ok))
    def streamed(self,rp,Lin):
        t0=time.time();b=self.rhs(rp);x,Ax,sx,rec=self.solve(rp,b,Lin)
        if rp._cached():rp._proj=LG.proj_h(rp)
        rhs=rp.rhs();bn=H._nrm(rhs);hist=[];steps=[];best=None
        for step in range(H.REFINE_STEPS+1):
            r=[u-v for u,v in zip(rhs,rp.operator(x,self.lam))];rel=H._rel(H._nrm(r),bn);hist.append(rel)
            if best is None or rel<best[1] or not math.isfinite(best[1]):best=(x,rel)
            if rel<=self.tol or not math.isfinite(rel) or step==H.REFINE_STEPS or (step and not rel<=.5*hist[-2]):break
            dx,_,_,rr=self.solve(rp,r,None);steps.append(dict(iterations=rr['iterations'],true_residual=rr['true_residual']))
            x=[a+d for a,d in zip(x,dx)]
        x,rel=best
        if steps:Ax,sx=self.op.apply(x,rp,self.lam,stats=True,check=self.check,h_cache=self.cache if self.C is None else None)
        e=rp.value(x,self.lam)['E'];inc=LG.value_at_zero(rp.p) if Lin is None else rp.value(Lin,self.lam)['E']
        ok=math.isfinite(e) and (not math.isfinite(inc) or e<=inc+1e-12*max(1.,abs(inc)))
        self.last=(x,sx)
        return x,dict(route='large-multi',converged=bool(rel<=self.tol and ok),streamed_residual=rel,tol=self.tol,
            refinement=hist,refinement_solves=steps,rhs_norm=bn,objective=e,objective_incumbent=inc,
            objective_not_above_incumbent=bool(ok),objective_incumbent_finite=math.isfinite(inc),
            objective_dense=self.q(b,x,Ax),objective_dense_incumbent=rec['objective_incumbent'],
            rhs_statistics_gap=H._rel(H._nrm([a-bb for a,bb in zip(b,rhs)]),bn),pcg=rec,seconds=time.time()-t0)


def fit_multi(problem,layouts,precond,lam,ranks,D0=None,L0=None,d_iters=20,rel_stop=1e-9,
              tol=H.L_TOL,inner_tol=LG.INNER_TOL,cap=H.STATS_CYCLES,purpose=H.SVD_PURPOSE,state=None,
              check=None,log=print,block_elems=LG.BLOCK_ELEMS,C=None,cache_bytes=None):
    """Coupled outer fit, matching the registered statistics-loop phases.

The caller must admit the combined preconditioner resources and bind the
feature/input identities through geo_multi_fit.head_fit before a campaign run.
"""
    K=problem.K
    ranks=[min(int(r),K) for r in ranks]
    if len(ranks)!=len(problem.feats.heads) or any(r<1 for r in ranks):raise ValueError('one valid rank per head')
    full=all(r==K for r in ranks)
    settings = dict(cycles=20, d_iters=int(d_iters), cg_tol=float(tol), maxiter=None, precond=True, rel_stop=float(rel_stop),
                    purpose=purpose, route='large', cap=int(cap),
                    large=dict(version='coupled-large-1', code=MODULE_SHA, inner_tol=float(inner_tol),
                               preconditioner=precond.kind,
                               margin=getattr(precond, 'margin', None), supercell=getattr(precond, 'b', None),
                               operator='csr-multi', c_free=C is None, precision='float64',block_elems=int(block_elems),cache_bytes=cache_bytes))
    settings['large']['row_kernel'] = LG.ROW_KERNEL
    settings['large']['implementation'] = LG.MODULE_SHA
    settings['large']['row_scratch'] = 'blocked-h-and-predictions'
    settings['large']['compact_csr'] = __import__('explanatory_axes.multilevel.geo_csr_compact',fromlist=['MODULE_SHA']).MODULE_SHA
    ck = None if state is None else H.FitCheckpoint(state, problem, lam, ranks, D0, L0, settings)
    t_call = time.time()
    saved = None if ck is None else ck.load()
    if saved is None:
        D, inits = [], []
        for j,r in enumerate(ranks):
            old = None if D0 is None or j>=len(D0) else D0[j].to(problem.dev,F64)
            if old is not None and old.shape[1]>=r:
                d,info=old[:,:r],dict(head=j,rank=r,kept=True)
            elif r==K and old is None:
                d,info=torch.eye(K,dtype=F64,device=problem.dev),dict(head=j,rank=r,full=True)
            else:
                new,info=H.init_D(problem,j,r-(0 if old is None else old.shape[1]),exclude=old,purpose=purpose)
                d=new if old is None else torch.cat([old,new],1)
            D.append(d);inits.append(info)
        Lstart=None
        if L0 is not None:
            Lstart=[]
            for j,(head,r) in enumerate(zip(problem.feats.heads,ranks)):
                v=torch.zeros(head.m,r,dtype=F64,device=problem.dev)
                if j<len(L0):
                    n=min(r,L0[j].shape[1]);v[:,:n]=L0[j][:,:n].to(problem.dev,F64)
                Lstart.append(v)
        if ck is not None:
            ck.save('initialized',D=D,L=Lstart,inits=inits,cycle=0,trace=[],e_prev=None,converged=False,
                    reason='cycle budget exhausted')
    else:
        D,inits,Lstart=saved['D'],saved['inits'],saved['L']
    rp=LG.RankProblem(problem,D)
    op=MultiOperator(layouts,problem.feats.heads,problem.fp.Q,block_elems)
    if cache_bytes is not None:
        for part in op.ops:part.max_cache=min(part.max_cache,int(cache_bytes)//len(op.ops))
    solve=MultiLSolver(op,problem.cache,precond,lam,LG.value_at_zero(problem),tol,inner_tol,check=check,block_elems=block_elems,C=C)
    phase = 'initialized' if saved is None else saved['phase']
    L, trace, e_prev, cyc, first, ver = Lstart, [], None, 0, None, None
    converged, reason, alt_s, alt_n = False, 'cycle budget exhausted', 0.0, 0
    if phase != 'initialized':
        L, trace, e_prev, cyc = saved['L'], list(saved['trace']), saved['e_prev'], int(saved['cycle'])
        first, ver, reason = saved['first'], saved['verification'], saved['reason']
        converged = phase == 'final' and bool(saved['converged'])
        alt_s, alt_n = float(saved['alt_seconds']), int(saved['alt_cycles'])
    Lm = lambda: L

    def stage(ph, write=True):
        if ck is not None:
            ck.stage(ph, D=rp.D, L=L, inits=inits, cycle=cyc, trace=trace, e_prev=e_prev, first=first, verification=ver,
                     converged=converged, reason=reason, alt_seconds=alt_s, alt_cycles=alt_n, route='large', cap=cap)
            if write:
                ck.write()

    try:
        if phase == 'final' and converged:
            rel = H.verify_L(rp, L, lam)
            if not rel <= tol:
                converged, reason = False, f'resumed final L misses its fresh residual ({rel:.2e} > {tol:.0e})'
        if phase == 'initialized' and cap < 1:
            phase = 'done'
        if phase == 'initialized':                      # cycle 0: streamed-verified L at the starting D
            Lin = Lm()
            x, info = solve.streamed(rp, Lin)
            log(f'cycle 0: streamed residual {info["streamed_residual"]:.2e}, E {info["objective"]!r}, '
                f'{info["pcg"]["iterations"]} PCG iterations, {info["seconds"]:.0f} s')
            if not info['converged']:
                e_c, e_i = info['objective'], info['objective_incumbent']
                keep_inc = math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i)
                L = ([v.clone() for v in Lin] if Lin is not None else [torch.zeros_like(v) for v in x]) if keep_inc else x
                trace.append(dict(cycle=0, E_after_L=e_i if keep_inc else e_c, E_after_D=None, d_accepted=0, cg=info,
                                  L_returned='incumbent' if keep_inc else 'candidate', route='streamed'))
                cyc, reason, phase = 1, 'L solve numerically incomplete', 'done'
            else:
                L = x
                eL, q0 = info['objective'], info['objective_dense']
                nacc, e0, e1 = (0, eL, eL) if full else rp.step_D(L, lam, d_iters, stats=solve.dstats(rp, x, solve.last[1]))
                first = dict(cycle=0, E_after_L=eL, E_after_D=e1, d_accepted=nacc, cg=info, route='streamed',
                             E_after_L_statistics=q0, objective_statistics_gap=H._rel(abs(eL - q0), abs(eL)),
                             E_before_D_statistics=e0)
                trace.append(first)
                cyc = 1
                if full or nacc == 0:
                    reason, phase = ('full output solve' if full else 'stationary D step'), 'verify0'
                else:
                    e_prev, phase = e1, 'stats'
                    stage('stats')
        if phase == 'stats':
            last, rule = time.time(), False
            while cyc < cap:
                if check is not None:
                    check()
                tc = time.time()
                Lin = L
                x, rec = solve.stats_L(rp, Lin)
                if not rec['accepted']:
                    e_c, e_i = rec['objective'], rec['objective_incumbent']
                    if math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i):
                        L, which, eL = Lin, 'incumbent', e_i
                    else:
                        L, which, eL = x, 'candidate', e_c
                    H._trace_add(trace, dict(cycle=cyc, E_after_L=eL, E_after_D=None, d_accepted=0,
                                             dense_residual=rec['dense_residual'], L_returned=which, solve=rec))
                    cyc, alt_n, alt_s = cyc + 1, alt_n + 1, alt_s + time.time() - tc
                    reason, phase = 'L solve numerically incomplete (large route)', 'done'
                    break
                L = x
                nacc, e0, e1 = rp.step_D(L, lam, d_iters, stats=solve.dstats(rp, x, solve.last[1]))
                H._trace_add(trace, dict(cycle=cyc, E_after_L=rec['objective'], E_after_D=e1, d_accepted=nacc,
                                         dense_residual=rec['dense_residual'], pcg_iterations=rec['iterations'],
                                         passes=rec['passes'], seconds=round(time.time() - tc, 3)))
                cyc, alt_n, alt_s = cyc + 1, alt_n + 1, alt_s + time.time() - tc
                if e_prev - e1 <= rel_stop * abs(e1) or nacc == 0:
                    rule = True
                    reason = 'stationary D step' if nacc == 0 else 'relative objective convergence'
                    break
                gain, e_prev = (e_prev - e1) / abs(e1), e1
                if time.time() - last >= H.FIT_CHECKPOINT_S:
                    stage('stats')
                    last = time.time()
                    log(f'{cyc} cycles, E {e1!r}, relative gain {gain:.2e}, {alt_s / max(alt_n, 1):.1f} s per cycle '
                        f'({rec["iterations"]} PCG iterations, residual {rec["dense_residual"]:.1e})')
                else:
                    stage('stats', write=False)
            if phase == 'stats':
                phase = 'refresh' if rule else 'done'
                if rule:
                    stage('refresh')
        if phase == 'refresh':
            Lin = L
            x, info = solve.streamed(rp, Lin)
            rec = dict(cycle=cyc - 1, final_L=True, cg=info, E_after_L=info['objective'])
            which = 'candidate'
            if not info['converged']:
                e_c, e_i = info['objective'], info['objective_incumbent']
                if math.isfinite(e_i) and not (math.isfinite(e_c) and e_c <= e_i):
                    L, which, rec['E_after_L'] = Lin, 'incumbent', e_i
                else:
                    L, rec['E_after_L'] = x, e_c
                rec['L_returned'] = which
            else:
                L = x
            q_f = info['objective_dense' if which == 'candidate' else 'objective_dense_incumbent']
            ver = H._final_verification(info, rec['E_after_L'], q_f, first, tol)
            rec['verification'] = ver
            trace.append(rec)
            log(f'final refresh: streamed residual {info["streamed_residual"]:.2e}, objective gap '
                f'{ver["objective_gap"]:.2e}, verification {"passed" if ver["passed"] else "FAILED " + str(ver["failed"])}')
        elif phase == 'verify0':
            ver = H._final_verification(first['cg'], first['E_after_L'], first['E_after_L_statistics'], first, tol)
        if phase in ('refresh', 'verify0'):
            converged = bool(ver['passed'])
            if not converged:
                reason = f'final streamed verification failed ({ver["failed"]})'
        stage('final')
        value = rp.value(L, lam)
    except Exception as error:
        if ck is not None:
            try:
                ck.write()
            except Exception:
                pass
            if getattr(error, 'checkpoint', 0) is None:
                error.checkpoint = str(ck.path)
        raise
    return dict(L=L, D=rp.D, value=value, trace=trace, init=inits, ranks=rp.ranks, lambda_f=float(lam),
                converged=converged, reason=reason, cycles=cyc, statistics={'coupled':True,'code':MODULE_SHA},
                seconds_total=None if ck is None else ck.seconds(), state=None if ck is None else str(ck.path),
                route='large', cap=int(cap), seconds=time.time() - t_call, verification=ver,
                alternation=dict(cycles=alt_n, seconds=alt_s, seconds_per_cycle=alt_s / alt_n if alt_n else None,
                                 trace_rows=len(trace), trace_policy=H.TRACE_POLICY),
                operator=dict(passes=op.passes, seconds=op.seconds, seconds_per_pass=op.seconds / max(op.passes, 1),
                              compact_csr=op.cache_record() if hasattr(op, 'cache_record') else None,
                              fp32_passes=getattr(op, 'passes32', 0), fp32_seconds=getattr(op, 'seconds32', 0.0)),
                precision={'policy':'float64'})



def admit_combined(plans,cache,ranks,Q,device_bytes,host_bytes,block_elems=LG.BLOCK_ELEMS,cache_bytes=8*2**30):
    """Conservative admission AFTER inputs are loaded, BEFORE combined factors.

Per-head proposals must already bind their actual features/layout. This guard
accounts for simultaneous factors, iterates and cross-head statistics instead
of treating each proposal's independent free-memory claim as cumulative space.
The constructor must keep layouts on host and enforce returned cache/row bounds.
"""
    if len(plans)!=len(ranks) or not ranks:raise ValueError('one proposed route per rank')
    R=sum(map(int,ranks));K=int(cache.K);N=int(cache.N)
    if any(r<1 or r>K for r in ranks):raise ValueError('rank outside output dimension')
    unknowns=sum(int(p['features'])*int(r) for p,r in zip(plans,ranks))
    # Current/candidate/CG/operator/checkpoint work, D and its Stiefel scratch,
    # and simultaneous N0/KD/GG/GGc work. No N x R hD/F tensor is retained.
    common=8*(18*unknowns+6*K*R+6*(1+(64 if Q else 0))*R*R)
    row_blocks=8*int(block_elems)*4
    row_cache=min(int(cache_bytes),max(0,int(device_bytes)//20))
    gpu=common+row_blocks+row_cache
    host=8*N*(2+1+4+64+3)*len(plans)+8*4*unknowns
    detail=[]
    for p in plans:
        b=p['bytes'];route=p['route'];d=int(b['factors']);h=0
        if p.get('c_mode')=='stored':d+=int(b['C'])
        if route=='eigh':d+=4*int(b['G0'])
        elif route=='cholesky':d+=int(b['G0']);h+=int(b['G0'])
        elif route=='schwarz':
            factors=int(b['schwarz_factors']);cpu=str(p.get('schwarz_store','')).startswith('cpu')
            if cpu:h+=factors
            else:d+=factors
            # Always reserve retained unshifted float64 local Grams. Smaller
            # memory requires an explicit no-retention constructor policy.
            h+=factors*(2 if p.get('schwarz_dtype')=='float32' else 1)
            d+=3*8*int(p['schwarz_size_max'])**2
            h+=8*N*int(p.get('schwarz_subdomains',0))
        else:raise ValueError('unrecognized per-head preconditioner route')
        gpu+=d;host+=h;detail.append(dict(route=route,device_bytes=d,host_bytes=h))
    # Independent verification also builds per-row KD products and feature rows.
    nnz=sum(float(p.get('kernel_entries_per_row') or p['features']) for p in plans)
    verify_row_bytes=max(1,int(8*(2*K+(8+128*bool(Q))*R)+100*nnz))
    verify_chunk=max(1,min(2048,int(8*block_elems)//verify_row_bytes))
    if verify_row_bytes>8*block_elems:
        raise MemoryError('one independent verification row exceeds the bounded scratch allowance')
    ok=gpu<=.8*int(device_bytes) and host<=.8*int(host_bytes)
    out=dict(admitted=ok,device_required_bytes=gpu,host_required_bytes=host,device_available_bytes=int(device_bytes),
             host_available_bytes=int(host_bytes),head_resources=detail,common_bytes=common,row_blocks_bytes=row_blocks,
             compact_cache_bytes=row_cache,verify_chunk=verify_chunk,rows_resident=False,retained_global_prediction_bytes=0,
             reserve_fraction=.2)
    if not ok:
        error=MemoryError(f'combined heads require {gpu/2**30:.2f}GiB device and {host/2**30:.2f}GiB host before reserve; '
                          f'available {device_bytes/2**30:.2f}/{host_bytes/2**30:.2f}GiB')
        error.admission=out;raise error
    return out
