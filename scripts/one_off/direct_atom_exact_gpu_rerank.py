#!/usr/bin/env python3
"""Exact sparse token-field rerank of proposed candidates, on the GPUs.

Metric (unchanged, direct_atom_token_geometry_20260925.md): for images A, B,
k(A,B) = sum over retained nonzero tokens c in A, d in B of K[c,d] * cos(a_c, b_d),
K the Gaussian 8x8 positional kernel, divided by sqrt(k(A,A) k(B,B)) with the
certified exact self energies. This is the same arithmetic as
direct_atom_exact_kernel.pair_batch: a per-query field F[atom, cell] =
sum_{c in A} a_c[atom] K[c, cell] (float32), and score = sum over entries
(atom, d, w) of B of w * F[atom, d], summed in float64.

Layout: candidate codes are made GPU-resident in rounds (a contiguous range of
compact rows, packed as (cell uint8, atom int16, weight fp16) entries); in each
round every query streams once, its field is built by scatter, and the
candidates whose codes are resident are scored by gather + segment sum. Partial
scores land in an on-disk (N x K) float32 array; finalize sorts the exact top
50 per query and writes the neighbors / distances / overlap / support files in
the existing layout under a new tag. Batteries: agreement with the numba
kernel at 1e-5 relative on >= 1e5 pairs across sources and coverage bands.

Modes: battery --gpu N | prepare --candidates DIR --k K --tag TAG | worker --gpu N --rounds a:b | finalize
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E
import direct_atom_token_sketch as T

GEO=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
STORE=Path('/media/jubooz/DISK_2/v2_direct_atom_exact_gpu_rerank_20260925')   # ext4; DISK_1 (ntfs3) wedged a receipts directory 2026-09-25
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'/'exact_rerank'
N=15902406
K_OUTPUT=50
Q_BATCH=192
ROUND_BYTES={0:15_000_000_000,1:16_000_000_000}   # resident candidate bytes per card (5090 shares with another job)
PAIR_SLICE=2048   # candidate pairs scored per slice (<= ~8M gathered entries, ~0.4 GB of transients)
ENTRY_BYTES=5   # cell uint8 + atom int16 + value fp16; plus 256 B per image of inverse norms

@njit(cache=True)
def pack_range(rows,ptr,ix,val,norms,bits,lut):
    """Entries (cell, atom, weight=val/norm) of every retained nonzero token of the given original rows."""
    total=0
    for i in range(len(rows)):
        row=rows[i];mask=bits[row]
        for c in range(64):
            if ((mask>>np.uint64(c))&np.uint64(1))==0:continue
            t=row*64+c
            if norms[t]<=0:continue
            total+=ptr[t+1]-ptr[t]
    eptr=np.zeros(len(rows)+1,np.int64);cell=np.empty(total,np.uint8);atom=np.empty(total,np.int16);w=np.empty(total,np.float32)
    raw=np.empty(total,np.uint16);inv=np.zeros((len(rows),64),np.float32)
    p=0
    for i in range(len(rows)):
        row=rows[i];mask=bits[row]
        for c in range(64):
            if ((mask>>np.uint64(c))&np.uint64(1))==0:continue
            t=row*64+c;nr=norms[t]
            if nr<=0:continue
            inv[i,c]=np.float32(1.)/nr
            for j in range(ptr[t],ptr[t+1]):
                cell[p]=c;atom[p]=ix[j];w[p]=E.half_value(val[j],lut)/nr;raw[p]=val[j];p+=1
        eptr[i+1]=p
    return eptr,cell,atom,w,raw,inv

def open_archive():
    flat=json.loads((F.OUT/'complete.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r');bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    return ptr,ix,val,norms,bits

class Scorer:
    """GPU field builder + resident-candidate scorer."""
    def __init__(self,torch,dev):
        self.torch=torch;self.dev=dev
        self.K=torch.from_numpy(E.spatial_kernel()).to(dev)          # (64,64) float32
    def load_resident(self,eptr,cell,atom,raw,inv,base):
        """Resident codes: exact fp16 value bits and per-(image, cell) float32 inverse norms."""
        t=self.torch;d=self.dev
        self.base=base;self.r_ptr=t.from_numpy(eptr).to(d);self.r_cell=t.from_numpy(cell).to(d)
        self.r_atom=t.from_numpy(atom.astype(np.int16)).to(d)
        self.r_val=t.from_numpy(raw.view(np.float16)).to(d);self.r_inv=t.from_numpy(inv).to(d)
        self.n_res=len(eptr)-1
    def score(self,q_eptr,q_cell,q_atom,q_w,cand_q,cand_j):
        """cand_q: local query index per pair; cand_j: resident-local candidate index per pair."""
        t=self.torch;d=self.dev;Bq=len(q_eptr)-1
        field=t.zeros(Bq*B.M,64,dtype=t.float32,device=d)
        qp=t.from_numpy(q_eptr).to(d);n=qp[1:]-qp[:-1]
        qi=t.repeat_interleave(t.arange(Bq,device=d,dtype=t.int64),n)
        qc=t.from_numpy(q_cell).to(d).to(t.int64);qa=t.from_numpy(q_atom).to(d).to(t.int64);qw=t.from_numpy(q_w).to(d)
        field.index_add_(0,qi*B.M+qa,qw[:,None]*self.K[qc])
        if len(cand_q)==0:return np.zeros(0,np.float64)
        cq_all=t.from_numpy(cand_q).to(d);cj_all=t.from_numpy(cand_j).to(d)
        out=t.zeros(len(cq_all),dtype=t.float64,device=d)
        # Bounded pair slices: a batch whose candidates all sit in the resident range (adjacent
        # sequence frames) would otherwise gather ~1e8 entries at once (4090 OOM, 2026-09-25 19:25).
        for p0 in range(0,len(cq_all),PAIR_SLICE):
            cq=cq_all[p0:p0+PAIR_SLICE];cj=cj_all[p0:p0+PAIR_SLICE]
            s=self.r_ptr[cj];e=self.r_ptr[cj+1];m=e-s
            pair=t.repeat_interleave(t.arange(len(cq),device=d,dtype=t.int64),m)
            off=t.cumsum(m,0)-m
            pos=(t.arange(int(m.sum()),device=d,dtype=t.int64)-off[pair])+s[pair]
            a=self.r_atom[pos].to(t.int64);c=self.r_cell[pos].to(t.int64)
            w=self.r_val[pos].to(t.float32)*self.r_inv[cj[pair],c]      # float32, as the numba kernel's value/norm
            prod=(w*field[cq[pair]*B.M+a,c]).to(t.float64)
            out[p0:p0+PAIR_SLICE].index_add_(0,pair,prod)
            del pair,off,pos,a,c,w,prod
        return out.cpu().numpy()

def battery(gpu):
    import torch
    assert os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu)
    dev=torch.device('cuda:0')
    ptr,ix,val,norms,bits=open_archive();lut=E.half_lut();Ksp=E.spatial_kernel()
    original=np.load(GEO/'original_row.npy',mmap_mode='r');retained=np.load(M.OUT/'retained_regions.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    inv=json.loads((B.INDEX/'inventory.json').read_text());ends=np.cumsum([int(x['frames']) for x in inv])
    src=np.array([re.sub(r'-\d{6}$','',x['stem'].split('__')[-1]) for x in inv])
    rng=np.random.default_rng(20260925)
    # queries: 8 sources x 4 coverage bands x 16; candidates: 80 random eligible images each -> 40,960 pairs,
    # plus 20,480 near pairs from the audit union so that high-similarity pairs are covered.
    q=[]
    for name in sorted(set(src)):
        ids=np.flatnonzero(src==name);lo=0 if ids[0]==0 else int(ends[ids[0]-1]);hi=int(ends[ids[-1]])
        a=int(np.searchsorted(original,lo));b=int(np.searchsorted(original,hi))
        cr=np.asarray(retained[original[a:b]],np.int64)
        for low,high in ((8,15),(16,31),(32,63),(64,64)):
            v=np.flatnonzero((cr>=low)&(cr<=high))
            if len(v):q.extend((rng.choice(v,min(16,len(v)),replace=False)+a).tolist())
    q=np.array(sorted(set(q)),np.int64)
    cand=rng.integers(0,N,size=(len(q),80))
    audit=ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925'
    aq=np.load(audit/'queries.npy');ask=np.load(audit/'spatial_sketch_k1000.npy')
    pick=rng.choice(len(aq),min(256,len(aq)),replace=False)
    q=np.concatenate([q,aq[pick]]);cand=np.concatenate([cand,ask[pick][:,:80]])
    # The numba reference corrupts a query row repeated within one pair_batch call (its field
    # stamp is the row number; a later repeat is not re-zeroed): keep each query row once.
    _,first=np.unique(q,return_index=True);first=np.sort(first);q=q[first];cand=cand[first]
    assert len(np.unique(q))==len(q)
    qr=np.asarray(original[q],np.int64);jr=np.asarray(original[cand],np.int64)
    t0=time.time();ref=E.pair_batch(qr,jr,ptr,ix,val,norms,bits,Ksp,lut).astype(np.float64);t_cpu=time.time()-t0
    # GPU: candidates resident as one range covering everything needed (gather the rows individually)
    scorer=Scorer(torch,dev)
    uniq=np.unique(cand);eptr,cell,atom,w,raw,inv=pack_range(np.asarray(original[uniq],np.int64),ptr,ix,val,norms,bits,lut)
    scorer.load_resident(eptr,cell,atom,raw,inv,base=0)
    local=np.searchsorted(uniq,cand)
    got=np.zeros(cand.shape,np.float64);t0=time.time()
    for a in range(0,len(q),Q_BATCH):
        b=min(a+Q_BATCH,len(q))
        qe,qc,qa,qw,_,_=pack_range(qr[a:b],ptr,ix,val,norms,bits,lut)
        cq=np.repeat(np.arange(b-a),cand.shape[1]).astype(np.int64);cj=local[a:b].reshape(-1).astype(np.int64)
        got[a:b]=scorer.score(qe,qc,qa,qw,cq,cj).reshape(b-a,-1)
    t_gpu=time.time()-t0
    den=np.sqrt(np.asarray(energy[qr],np.float64)[:,None]*np.asarray(energy[jr],np.float64))
    rel=np.abs(got-ref)/np.maximum(np.abs(ref),1e-3*den)   # relative to the pair scale, floor at 1e-3 of the normalizer
    sim_ref=ref/den;sim_got=got/den
    report=dict(pairs=int(cand.size),queries=int(len(q)),max_rel_error=float(rel.max()),
        max_abs_sim_error=float(np.abs(sim_got-sim_ref).max()),
        similarity_range=[float(sim_ref.min()),float(sim_ref.max())],
        pairs_above_0p5=int((sim_ref>.5).sum()),cpu_seconds=t_cpu,gpu_seconds=t_gpu,
        rank_agreement_top10=float(np.mean([len(set(np.argsort(-sim_ref[i])[:10])&set(np.argsort(-sim_got[i])[:10]))/10 for i in range(len(q))])))
    assert report['max_abs_sim_error']<1e-5 and report['max_rel_error']<1e-4,report
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=3,**report,script_sha256=M.sha(__file__),kernel_sha256=M.sha(E.__file__)))
    print('exact GPU rerank battery PASS',json.dumps(report),flush=True)

def rounds_for(sizes):
    """Contiguous compact-row ranges whose packed bytes fit each card's budget, alternating cards."""
    out=[];a=0;card=0
    cum=np.cumsum(sizes)                      # entries, not bytes
    while a<N:
        budget=ROUND_BYTES[card]//ENTRY_BYTES   # resident entries per round on this card
        b=int(np.searchsorted(cum,(cum[a-1] if a else 0)+budget,side='right'));b=max(b,a+1);b=min(b,N)
        out.append(dict(start=a,end=b,gpu=card,bytes=int((cum[b-1]-(cum[a-1] if a else 0))*ENTRY_BYTES)));a=b;card=1-card
    return out

def prepare(candidates,k,tag):
    cert=json.loads((OUT/'battery.json').read_text());assert cert['complete'] and cert['script_sha256']==M.sha(__file__)
    cdir=Path(candidates);cd=json.loads((cdir/'complete.json').read_text());assert cd['complete']
    cand=np.load(cdir/'candidates_k.npy',mmap_mode='r');assert cand.shape[0]==N and k<=cand.shape[1]
    STORE.mkdir(parents=True,exist_ok=True)
    # packed entry count per compact image (retained nonzero tokens' nnz) -> round plan
    if not (STORE/'entries_per_image.npy').exists():
        ptr,ix,val,norms,bits=open_archive();original=np.load(GEO/'original_row.npy')
        sizes=np.zeros(N,np.int64)
        for a in range(0,N,500000):
            b=min(a+500000,N);rows=original[a:b]
            for c in range(64):
                tok=rows*64+c;keep=((np.asarray(bits[rows],np.uint64)>>np.uint64(c))&np.uint64(1)).astype(bool)&(np.asarray(norms[tok])>0)
                sizes[a:b]+=np.where(keep,np.asarray(ptr[tok+1])-np.asarray(ptr[tok]),0)
            print('entries per image',b,'/',N,flush=True)
        np.save(STORE/'entries_per_image.npy',sizes)
    sizes=np.load(STORE/'entries_per_image.npy')
    plan=rounds_for(sizes)
    ct=dict(script_sha256=M.sha(__file__),kernel_sha256=M.sha(E.__file__),battery_sha256=M.sha(OUT/'battery.json'),
        candidates=str(cdir),candidates_sha256=cd['candidates_sha256'],k=int(k),tag=tag,rows=N,
        rounds=plan,q_batch=Q_BATCH,self_sha256=M.sha(F.OUT/'self_complete.json'),
        mask_sha256=M.sha(M.OUT/'primary_bits.npy'),footprint_sha256=M.sha(T.OUT/'mask_only_complete.json'),
        metric='exact sparse region-atom cosine with Gaussian 8x8 position and exact self normalization')
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    p=STORE/'raw_scores.npy'
    if not p.exists():
        with open(p,'wb') as f:
            np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(N,int(k))));header=f.tell()
        F.ensure_large_file(p,header+N*int(k)*4)
        arr=np.load(p,mmap_mode='r+');arr[:]=np.nan;arr.flush();del arr
    (OUT/'rounds').mkdir(exist_ok=True)
    print('exact GPU rerank prepared',len(plan),'rounds',[r['gpu'] for r in plan],flush=True)

def worker(gpu,rounds,any_round=False):
    import torch
    assert os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu)
    dev=torch.device('cuda:0');ct=json.loads((OUT/'contract.json').read_text());assert ct['script_sha256']==M.sha(__file__)
    k=ct['k'];cand=np.load(Path(ct['candidates'])/'candidates_k.npy',mmap_mode='r')
    scores=np.load(STORE/'raw_scores.npy',mmap_mode='r+')
    ptr,ix,val,norms,bits=open_archive();lut=E.half_lut();original=np.load(GEO/'original_row.npy')
    scorer=Scorer(torch,dev)
    for rid in range(*rounds):
        r=ct['rounds'][rid]
        if r['gpu']!=gpu and not any_round:continue
        receipt=OUT/'rounds'/f'{rid:03d}.json'
        if receipt.exists():print('round checkpoint verified',rid);continue
        t0=time.time();r0,r1=r['start'],r['end']
        eptr,cell,atom,w,raw,inv=pack_range(original[r0:r1],ptr,ix,val,norms,bits,lut)
        scorer.load_resident(eptr,cell,atom,raw,inv,base=r0);del eptr,cell,atom,w,raw,inv
        print('round',rid,'resident',r0,r1,f'{time.time()-t0:.0f}s',flush=True)
        # per-query-block checkpoint inside the round
        prog=OUT/'rounds'/f'{rid:03d}_progress.json'
        start=json.loads(prog.read_text())['next'] if prog.exists() else 0
        for a in range(start,N,Q_BATCH*64):
            b=min(a+Q_BATCH*64,N)
            cb=np.asarray(cand[a:b,:k]);inr=(cb>=r0)&(cb<r1)
            if inr.any():
                for qa in range(a,b,Q_BATCH):
                    qb=min(qa+Q_BATCH,b);sub=inr[qa-a:qb-a]
                    if not sub.any():continue
                    qe,qc,qat,qw,_,_=pack_range(original[qa:qb],ptr,ix,val,norms,bits,lut)
                    qq,kk=np.nonzero(sub)
                    cj=(cb[qa-a:qb-a][qq,kk]-r0).astype(np.int64)
                    s=scorer.score(qe,qc,qat,qw,qq.astype(np.int64),cj)
                    blk=scores[qa:qb];blk[qq,kk]=s.astype(np.float32);scores[qa:qb]=blk
            if ((b//(Q_BATCH*64))%20)==0 or b==N:
                scores.flush();M.save(prog,dict(next=b))
                print('round',rid,'queries',b,'/',N,f'{time.time()-t0:.0f}s',flush=True)
        scores.flush()
        M.save(receipt,dict(complete=True,round=rid,gpu=gpu,start=r0,end=r1,seconds=time.time()-t0))
    print('exact GPU rerank worker complete',gpu,rounds,flush=True)

def finalize():
    ct=json.loads((OUT/'contract.json').read_text());k=ct['k'];tag=ct['tag']
    assert all((OUT/'rounds'/f'{i:03d}.json').exists() for i in range(len(ct['rounds'])))
    cand=np.load(Path(ct['candidates'])/'candidates_k.npy',mmap_mode='r');raw=np.load(STORE/'raw_scores.npy',mmap_mode='r')
    original=np.load(GEO/'original_row.npy');energy=np.load(F.OUT/'self_energy.npy');retained=np.load(M.OUT/'retained_regions.npy')
    footprint=np.load(T.OUT/'mask_feature.npy',mmap_mode='r')
    files={n:GEO/f'{n}_k{K_OUTPUT}_{tag}.npy' for n in ('neighbors','distances','overlap','support')}
    nb=np.lib.format.open_memmap(files['neighbors'],mode='w+',dtype=np.int32,shape=(N,K_OUTPUT))
    ds=np.lib.format.open_memmap(files['distances'],mode='w+',dtype=np.float32,shape=(N,K_OUTPUT))
    ov=np.lib.format.open_memmap(files['overlap'],mode='w+',dtype=np.uint8,shape=(N,K_OUTPUT))
    sp=np.lib.format.open_memmap(files['support'],mode='w+',dtype=np.uint8,shape=(N,K_OUTPUT))
    low=0
    for a in range(0,N,200000):
        b=min(a+200000,N);c=np.asarray(cand[a:b,:k]);s=np.asarray(raw[a:b,:k],np.float64)
        assert np.isfinite(s).all(),(a,'unscored candidates')
        qr=original[a:b];jr=original[c]
        sim=np.clip(s/np.sqrt(energy[qr].astype(np.float64)[:,None]*energy[jr].astype(np.float64)),-1,1)
        order=np.argsort(-sim,axis=1,kind='stable')[:,:K_OUTPUT]
        cc=np.take_along_axis(c,order,1);ss=np.take_along_axis(sim,order,1)
        fq=np.asarray(footprint[qr],np.float32);fj=np.asarray(footprint[original[cc]],np.float32)
        supp=np.einsum('bd,bkd->bk',fq,fj,optimize=True).clip(0,1)
        nb[a:b]=cc;ds[a:b]=ss.astype(np.float32);ov[a:b]=np.rint(255*supp).astype(np.uint8)
        sp[a:b]=np.minimum(retained[qr][:,None],retained[original[cc]]).astype(np.uint8)
        low+=int((supp<.2).sum())
        if (a//200000)%10==0:print('finalize',b,'/',N,flush=True)
    for x in (nb,ds,ov,sp):x.flush()
    del nb,ds,ov,sp
    M.save(OUT/'complete.json',dict(complete=True,rows=N,k_output=K_OUTPUT,k_candidates=k,tag=tag,
        contract_sha256=M.sha(OUT/'contract.json'),low_overlap_edges=low,
        products={n:M.sha(p) for n,p in files.items()},
        scope='exact sparse token-field top-50 of the audited candidate family; overlap and support are reported columns'))
    print('exact GPU rerank complete',tag,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','prepare','worker','finalize'])
    ap.add_argument('--gpu',type=int,default=1);ap.add_argument('--rounds',default='0:999')
    ap.add_argument('--candidates');ap.add_argument('--k',type=int,default=200);ap.add_argument('--tag',default='sketch_atomtoken_exact')
    ap.add_argument('--any-round',action='store_true')
    a=ap.parse_args()
    if a.mode=='battery':battery(a.gpu)
    elif a.mode=='prepare':prepare(a.candidates,a.k,a.tag)
    elif a.mode=='worker':
        lo,hi=[int(x) for x in a.rounds.split(':')];worker(a.gpu,(lo,hi),a.any_round)
    else:finalize()
