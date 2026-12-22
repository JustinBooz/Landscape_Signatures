"""Diagnostic: locate the pairs where the GPU rerank and the numba kernel disagree, and compute the float64 exact value."""
import json,os,sys,numpy as np
sys.path.insert(0,'scripts/one_off')
import torch
import build_exterior_mask_v1 as M, build_region_first_exterior_sensitivity as B, direct_atom_flat_codes as F, direct_atom_exact_kernel as E
import direct_atom_exact_gpu_rerank as R
from scipy import sparse as sp
ptr,ix,val,norms,bits=R.open_archive();lut=E.half_lut();Ksp=E.spatial_kernel()
original=np.load(R.GEO/'original_row.npy',mmap_mode='r');energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
audit=R.ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925'
aq=np.load(audit/'queries.npy');ask=np.load(audit/'spatial_sketch_k1000.npy')
import re
retained=np.load(M.OUT/'retained_regions.npy',mmap_mode='r')
inv=json.loads((B.INDEX/'inventory.json').read_text());ends=np.cumsum([int(x['frames']) for x in inv])
src=np.array([re.sub(r'-\d{6}$','',x['stem'].split('__')[-1]) for x in inv])
rng=np.random.default_rng(20260925)
q=[]
for name in sorted(set(src)):
    ids=np.flatnonzero(src==name);lo=0 if ids[0]==0 else int(ends[ids[0]-1]);hi=int(ends[ids[-1]])
    a=int(np.searchsorted(original,lo));b=int(np.searchsorted(original,hi))
    cr=np.asarray(retained[original[a:b]],np.int64)
    for low,high in ((8,15),(16,31),(32,63),(64,64)):
        v=np.flatnonzero((cr>=low)&(cr<=high))
        if len(v):q.extend((rng.choice(v,min(16,len(v)),replace=False)+a).tolist())
q=np.array(sorted(set(q)),np.int64);cand=rng.integers(0,R.N,size=(len(q),80))
pick=rng.choice(len(aq),min(256,len(aq)),replace=False)
q=np.concatenate([q,aq[pick]]);cand=np.concatenate([cand,ask[pick][:,:80]])
print('battery population',len(q),'queries, duplicates in q:',len(q)-len(np.unique(q)))
qr=np.asarray(original[q],np.int64);jr=np.asarray(original[cand],np.int64)
ref=E.pair_batch(qr,jr,ptr,ix,val,norms,bits,Ksp,lut).astype(np.float64)
dev=torch.device('cuda:0');scorer=R.Scorer(torch,dev)
uniq=np.unique(cand);eptr,cell,atom,w,raw,inv=R.pack_range(np.asarray(original[uniq],np.int64),ptr,ix,val,norms,bits,lut)
scorer.load_resident(eptr,cell,atom,raw,inv,base=0);local=np.searchsorted(uniq,cand)
got=np.zeros(cand.shape,np.float64)
for a in range(0,len(q),R.Q_BATCH):
    b=min(a+R.Q_BATCH,len(q));qe,qc,qa,qw,_,_=R.pack_range(qr[a:b],ptr,ix,val,norms,bits,lut)
    cq=np.repeat(np.arange(b-a),cand.shape[1]).astype(np.int64);cj=local[a:b].reshape(-1).astype(np.int64)
    got[a:b]=scorer.score(qe,qc,qa,qw,cq,cj).reshape(b-a,-1)
den=np.sqrt(np.asarray(energy[qr],np.float64)[:,None]*np.asarray(energy[jr],np.float64))
sr=ref/den;sg=got/den;err=np.abs(sr-sg)
i,j=np.unravel_index(np.argmax(err),err.shape)
print('max err',err[i,j],'sim ref',sr[i,j],'sim gpu',sg[i,j],'q row',qr[i],'cand row',jr[i,j],'same?',qr[i]==jr[i,j],'query index',i,'first-population?',i<len(q)-256)
bad=np.argwhere(err>1e-5)
print('bad pairs (query index, cand index, sim_ref, sim_gpu):',[(int(a),int(b),round(float(sr[a,b]),6),round(float(sg[a,b]),6)) for a,b in bad[:12]])
print('bad query indices unique:',np.unique(bad[:,0]).tolist()[:20], 'rows',[int(qr[x]) for x in np.unique(bad[:,0])[:10]])
print('n pairs with err>1e-5:',int((err>1e-5).sum()),'of',err.size,'; sim_ref>1:',int((sr>1+1e-6).sum()),'; sim_gpu>1:',int((sg>1+1e-6).sum()))
def exact64(rowA,rowB):
    def mat(row):
        cells=[c for c in range(64) if (int(bits[row])>>c)&1 and norms[row*64+c]>0]
        rows=[];cols=[];vals=[]
        for k,c in enumerate(cells):
            t=row*64+c;lo,hi=int(ptr[t]),int(ptr[t+1])
            rows+= [k]*(hi-lo);cols+=np.asarray(ix[lo:hi]).tolist();vals+=(np.asarray(val[lo:hi]).view(np.float16).astype(np.float64)/np.float64(norms[t])).tolist()
        return sp.csr_matrix((vals,(rows,cols)),shape=(len(cells),B.M)),np.array(cells)
    A,ca=mat(rowA);Bm,cb=mat(rowB);G=(A@Bm.T).toarray();Kd=Ksp.astype(np.float64)
    return float((Kd[np.ix_(ca,cb)]*G).sum())
x=exact64(qr[i],jr[i,j]);ea=exact64(qr[i],qr[i]);eb=exact64(jr[i,j],jr[i,j])
print('float64 exact raw',x,'ref raw',ref[i,j],'gpu raw',got[i,j])
print('float64 exact sim',x/np.sqrt(ea*eb),'| stored energies',float(energy[qr[i]]),float(energy[jr[i,j]]),'float64 energies',ea,eb)
print('reverse pair_batch(B,A) raw',float(E.pair_batch(jr[i,j:j+1],qr[i:i+1][:,None],ptr,ix,val,norms,bits,Ksp,lut)[0,0]))
# where do the two differ most across all pairs: relative to raw
rel=np.abs(ref-got)/np.abs(ref);print('rel err quantiles 50/90/99/max:',np.quantile(rel,[.5,.9,.99,1]).tolist())
