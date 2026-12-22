"""Bounded full-Gram Cholesky preparation with checkpointed cell contributions.

The matrix, centring, starts, objective and independent acceptance are unchanged.
Only uncentred nonzero cell blocks are persisted; full G0 stays in host memory.
"""
import copy,gc,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from . import geo_large as LG,geo_heads as H
from .store import digest,atomic_json,sha
F64=torch.float64
MODULE_SHA=sha(Path(__file__))
_ORIGINAL_STATS=LG.statistics
_ORIGINAL_PLAN=LG.plan
_ORIGINAL_ROUTE=LG.route_identity
_ORIGINAL_CHECKPOINT=H.FitCheckpoint


def center_gram_inplace(A,c,p,weight,block=2048):
    for i in range(0,len(c),block):
        e=min(len(c),i+block)
        for j in range(i,len(c),block):
            f=min(len(c),j+block)
            v=A[i:e,j:f]+A[j:f,i:e].T
            v-=torch.outer(c[i:e],p[j:f])+torch.outer(p[i:e],c[j:f])
            v+=weight*torch.outer(c[i:e],c[j:f])
            A[i:e,j:f].copy_(v)
            if i!=j:A[j:f,i:e].copy_(v.T)
    return A


def cell_storage(layout):
    sizes=[]
    for _,_,ws in layout.groups:
        ks=[h-l for _,_,l,h in ws]
        sizes.append(8*sum(ks[i]*ks[j] for i in range(len(ks)) for j in range(i,len(ks))))
    return dict(total=sum(sizes),largest=max(sizes,default=0))


def admit(head,cache,layout,ranks,device_free,host_free,storage_free):
    m,K,N,R=head.m,cache.K,cache.N,sum(ranks);g0=8*m*m;c=8*m*K
    cells=cell_storage(layout)
    # Features and the planning RowLayout are already allocated. Count only
    # future allocations, including the fit's second layout and verifier scratch.
    row=8*layout.n*(2+1+4+LG.CELLS+R)
    nnz=max(1,layout.nnz/max(1,layout.n))
    verify=4096*nnz*100  # unchanged 4096-row verifier, conservatively 100B/entry
    factor_work=8*(4096**2+16384*4096)*3
    iteration=24*8*m*R+8*N*R*3+8*64*R*R*4
    gpu_need=max(g0+factor_work,cells['largest']+4*8*layout.block_elems)+c+row+verify+iteration
    host_need=g0+2*cells['largest']+c+8*N*(2+1+4+LG.CELLS+3)
    disk_need=cells['total']+cells['largest']+2*c+2**30
    rec=dict(device_required=gpu_need,host_required=host_need,storage_required=disk_need,
             device_available=int(device_free),host_available=int(host_free),storage_available=int(storage_free),
             margin=.15,full_gram_bytes=g0,cell_blocks=cells,verify_chunk=4096,version='bounded-cholesky-1',code=MODULE_SHA)
    if gpu_need>.85*device_free or host_need>.85*host_free or disk_need>storage_free:
        raise MemoryError('bounded Cholesky resource admission refused: '+json.dumps(rec))
    return rec


def statistics(cache,head,layout,Q,path=None,g0_device=None,check=None,log=LG._log,every_s=120,**kwargs):
    if not kwargs.get('dense_g0',True) or not kwargs.get('g0_sweep',True):
        return _ORIGINAL_STATS(cache,head,layout,Q,path=path,g0_device=g0_device,check=check,log=log,**kwargs)
    if path is None:raise ValueError('bounded Cholesky requires persistent cell checkpoints')
    if kwargs.get('store_C',True) is not True:raise ValueError('bounded Cholesky requires the admitted stored C')
    dev=head.device;m=head.m
    ident=dict(LG.stats_identity(cache,head),bounded_cholesky=MODULE_SHA,block_elems=int(layout.block_elems),groups=len(layout.groups))
    key=digest(ident);root=Path(path)/('cellgram_'+key[:24]);root.mkdir(parents=True,exist_ok=True)
    # Reuse the already-computed exact C/sd1/sw; Schwarz traces are deliberately
    # NOT reused as the full Gram's traces. Same input/feature/code identity.
    source=_ORIGINAL_STATS(cache,head,layout,Q,path=path,dense_g0=False,g0_sweep=False,store_C=True,check=check,log=log)
    G0=torch.zeros(m,m,dtype=F64,device='cpu');p=torch.zeros(m,dtype=F64,device='cpu')
    tr0=0.;trc=torch.zeros(LG.CELLS,dtype=F64,device='cpu');W=0.
    ct=head.from_rows(head.center_raw[:,None])[:,0];ct2=float(ct@ct)
    for gi,(_,_,ws) in enumerate(layout.groups):
        if check is not None:check()
        if not ws:continue
        dest=root/f'group_{gi:05d}.pt';partial=root/f'partial_{gi:05d}.pt'
        gid=dict(key=key,group=gi,windows=[list(w) for w in ws])
        if dest.exists():
            z=torch.load(dest,map_location='cpu',weights_only=True,mmap=True)
            if z['identity']!=gid:raise RuntimeError('cell Gram checkpoint identity mismatch')
            log(f'cell Gram {gi+1}/{len(layout.groups)} reused')
        else:
            if partial.exists():
                z=torch.load(partial,map_location='cpu',weights_only=True)
                if z['identity']!=gid:raise RuntimeError('partial cell Gram identity mismatch')
                loc={k:v.to(dev) for k,v in z['blocks'].items()};lp={k:v.to(dev) for k,v in z['p'].items()}
                lt=z['trc'].to(dev);lw=z['W'];l0=z['tr0'];skip=z['blocks_done']
            else:
                loc={(i,j):torch.zeros(ws[i][3]-ws[i][2],ws[j][3]-ws[j][2],dtype=F64,device=dev) for i in range(len(ws)) for j in range(i,len(ws))}
                lp={i:torch.zeros(ws[i][3]-ws[i][2],dtype=F64,device=dev) for i in range(len(ws))}
                lt=torch.zeros(LG.CELLS,dtype=F64,device=dev);lw=l0=0.;skip=0
            last=time.time();done=skip;PT=[];gP=[]
            def snapshot(dst):
                H._save(dict(identity=gid,blocks={k:v.cpu() for k,v in loc.items()},p={k:v.cpu() for k,v in lp.items()},
                             tr0=l0,trc=lt.cpu(),W=lw,blocks_done=done),dst)
            try:
                for bi,(_,block) in enumerate(layout.blocks(check,groups=[gi])):
                    if bi<skip:continue
                    PT=[LG._whiten(head,k,w) for k,(_,w,_,_) in zip(layout.kernels(block),block.wins)]
                    gP=[v*block.g[None,:] for v in PT]
                    for i in range(len(ws)):
                        for j in range(i,len(ws)):loc[i,j].addmm_(PT[i],gP[j].T,alpha=.5 if i==j else 1.)
                        lp[i]+=PT[i]@block.g
                    norm=sum((v*v).sum(0) for v in PT)
                    dot=sum(ct[lo:hi]@v for v,(_,_,lo,hi) in zip(PT,ws))
                    phi2=norm-2.*dot+ct2
                    l0+=float((block.g*phi2).sum());lt+=block.cells.T@(block.g*phi2);lw+=float(block.g.sum())
                    done=bi+1
                    if time.time()-last>=every_s:snapshot(partial);last=time.time()
                snapshot(dest)
                if partial.exists():partial.unlink()
                del loc,lp,lt,PT,gP
                z=torch.load(dest,map_location='cpu',weights_only=True,mmap=True)
                log(f'cell Gram {gi+1}/{len(layout.groups)} computed and checkpointed')
            except Exception:
                snapshot(partial);raise
        for (i,j),v in z['blocks'].items():G0[ws[i][2]:ws[i][3],ws[j][2]:ws[j][3]]+=v
        for i,v in z['p'].items():p[ws[i][2]:ws[i][3]]+=v
        tr0+=z['tr0'];trc+=z['trc'];W+=z['W'];del z
    center_gram_inplace(G0,ct.cpu(),p,W)
    out=dict(source,G0=G0,tr0=tr0,trc=trc.to(dev))
    out['meta']=dict(key=key,identity=ident,kind='checkpointed-cell-Gram',C_source=source['meta'],groups=len(layout.groups),features=m)
    atomic_json(root/'manifest.json',out['meta']);log(f'full Gram assembled in host memory; {len(layout.groups)} compact checkpoints retained')
    return out


def checkpoint_equations(identity):
    x=copy.deepcopy(identity);large=x['settings']['large']
    for k in ('preconditioner','margin','supercell','bounded_cholesky'):large.pop(k,None)
    return x


class MigratingCheckpoint(_ORIGINAL_CHECKPOINT):
    def __init__(self,path,problem,lam,ranks,D0,L0,settings):
        if settings.get('large',{}).get('preconditioner')=='cholesky-shift':
            settings=copy.deepcopy(settings);settings['large']['bounded_cholesky']=MODULE_SHA
        super().__init__(path,problem,lam,ranks,D0,L0,settings)
        source=os.environ.get('GEO_CHOLESKY_RESUME')
        if self.path.exists() or not source or settings.get('large',{}).get('preconditioner')!='cholesky-shift':return
        old=torch.load(source,map_location='cpu',weights_only=True)
        if old['identity']['lam']!=self.identity['lam']:return
        if sha(Path(source))!=os.environ.get('GEO_CHOLESKY_RESUME_SHA'):raise RuntimeError('migration source changed')
        if old['key']!=digest(old['identity']) or checkpoint_equations(old['identity'])!=checkpoint_equations(self.identity):
            raise RuntimeError('checkpoint migration changes the fitting problem or scientific settings')
        if old['identity']['settings']['large']['preconditioner']!='schwarz' or old['phase'] not in ('stats','refresh'):
            raise RuntimeError('unsupported migration source phase or preconditioner')
        for name in ('D','L'):
            if not all(torch.isfinite(v).all() for v in old[name]):raise RuntimeError('nonfinite checkpoint')
        receipt=dict(source=str(source),source_sha256=sha(Path(source)),source_identity=old['identity'],destination_identity=self.identity,
                     retained_cycle=old['cycle'],retained_phase=old['phase'],D_sha=H.tensors_sha(*old['D']),L_sha=H.tensors_sha(*old['L']),code=MODULE_SHA)
        old.update(key=self.key,identity=self.identity,preconditioner_migration=receipt)
        H._save(old,self.path);atomic_json(self.path.with_suffix('.migration.json'),receipt)


def install():
    LG.statistics=statistics
    def route_identity(*args,**kwargs):
        out=_ORIGINAL_ROUTE(*args,**kwargs)
        if out['preconditioner']=='cholesky-shift':out['bounded_cholesky']=MODULE_SHA
        return out
    LG.route_identity=route_identity;H.FitCheckpoint=MigratingCheckpoint
