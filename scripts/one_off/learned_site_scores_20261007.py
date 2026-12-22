"""Bounded, read-only scoring of existing fit/selection candidates; no fitting or release mutation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline'))
from explanatory_axes.multilevel import model as M,fit as F,archive as A,geo_heads as G
OUT=ROOT/'outputs/human_study_20261001/learned_comparative_sites_20261007'
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
KEY='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
torch.set_num_threads(4)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(name,x):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
 start=time.time();meta=json.loads((OUT/'observed_metadata.json').read_text())
 use=[i for i,r in enumerate(meta) if 'cache' in r]
 assert all(meta[i]['stream'] in ['fit','selection'] for i in use)
 ids={meta[i]['capture_id']:i for i in use};wanted=pa.array(list(ids),type=pa.int64())
 vp=OUT/'scored_candidate_views.parquet'
 if not vp.exists():
  chunks=[]
  for b in pq.ParquetFile(BASE/'views.parquet').iter_batches(batch_size=100000):
   t=pa.Table.from_batches([b]);t=t.filter(pc.is_in(t['capture_id'],value_set=wanted));
   if len(t):chunks.append(t)
  pq.write_table(pa.concat_tables(chunks),vp)
 views=pq.read_table(vp).to_pandas();views=views[views.n_usable>0].sort_values('global_index')
 # Only captures already available in the fit/selection caches; never inspect calibration/final-test responses.
 assert set(views.capture_id)<=set(ids)
 dev='cuda:0' if torch.cuda.is_available() else 'cpu'
 st,extra=F._load(BASE/'trials'/KEY/'state.pt',dev)
 ident=json.loads((OUT/'geographic_2048.json').read_text())['training_identity']
 assert F._tensor_sha(st.W)==ident['W'] and F._tensor_sha(st.B)==ident['B']
 assert st.pen.lambda_a==ident['lambda_a'] and st.pen.lambda_q==ident['lambda_q']
 flat=A.open_flat();fp=G.Footprints(st)
 native={L:np.load(OUT/f'geographic_{L}.npy') for L in [2048,4096,8192]}
 N=len(meta);K=st.H+st.Q
 # Uniform reference for geographic comparisons; observed matching remains view-specific.
 reference={}
 with torch.no_grad():
  for L,arr in native.items():
   vals=[]
   for a in range(0,N,16):
    v=torch.as_tensor(arr[a:a+16],dtype=torch.float64,device=dev)
    bits=torch.full((len(v),),-1,dtype=torch.int64,device=dev)
    vals.append(fp.solve(bits,fp.apply(torch.full((len(v),64),1/64,dtype=torch.float64,device=dev),v)).cpu().numpy())
   reference[L]=np.concatenate(vals);np.save(OUT/f'geographic_reference_{L}.npy',reference[L])
 sums=np.zeros((N,K));squares=np.zeros((N,K));counts=np.zeros(N,np.int64)
 preds={L:np.zeros((N,K)) for L in native};all_rows=[];all_scores=[];bits_list=[]
 # Per-batch files make interruption resumable, and save view-level rather than pseudo-independent capture claims.
 parts=OUT/'view_score_parts';parts.mkdir(exist_ok=True)
 completed=0;parity=None
 for j,batch in enumerate(A.flat_batches(flat,views,np.ones(len(views)),8)):
  path=parts/f'{j:05d}.npz'
  if path.exists():
   z=np.load(path);assert np.array_equal(z['rows'],batch.rows)
   theta=z['theta'];pred={L:z[f'p{L}'] for L in native}
  else:
   with torch.no_grad():
    tb=M.as_torch(batch,dev);theta=M.view_solve(tb,st).cpu().numpy()
    indexes=[ids[int(c)] for c in batch.capture];pred={}
    for L in native:
     f=torch.tensor(native[L][indexes],device=dev,dtype=torch.float64)
     pred[L]=fp.solve(tb.bits,fp.apply(G.cells_of_bits(tb.bits,dev),f)).cpu().numpy()
    if parity is None:
     exact=M.view_solve(tb,st,gemm=torch.float64).cpu().numpy()
     parity=dict(rows=batch.rows.tolist(),relative_error=float(np.linalg.norm(theta-exact)/max(np.linalg.norm(exact),1e-30)),max_abs_error=float(np.max(np.abs(theta-exact))))
     assert parity['relative_error']<1e-5,parity
   np.savez(path,rows=batch.rows,theta=theta,**{f'p{L}':p for L,p in pred.items()})
  ix=np.array([ids[int(c)] for c in batch.capture]);np.add.at(sums,ix,theta);np.add.at(squares,ix,theta**2);np.add.at(counts,ix,1)
  for L in native:np.add.at(preds[L],ix,pred[L])
  all_rows.extend(batch.rows.tolist());all_scores.append(theta);bits_list.extend(batch.bits.tolist())
  completed+=len(batch.rows)
  if j%10==0:
   print(f'scored {completed}/{len(views)} views; {time.time()-start:.1f}s',flush=True)
   write('candidate_scoring_status.json',dict(state='scoring',views=completed,total_views=len(views),unix=time.time()))
 valid=counts>0;means=np.full((N,K),np.nan);means[valid]=sums[valid]/counts[valid,None]
 np.save(OUT/'visual_theta.npy',means);np.save(OUT/'visual_view_variance.npy',np.where(valid[:,None],squares/np.maximum(counts,1)[:,None]-np.nan_to_num(means)**2,np.nan));np.save(OUT/'scored_view_counts.npy',counts)
 for L in preds:
  p=np.full((N,K),np.nan);p[valid]=preds[L][valid]/counts[valid,None];np.save(OUT/f'geographic_matched_{L}.npy',p);np.save(OUT/f'departure_{L}.npy',means-p)
 np.savez(OUT/'view_scores.npz',rows=np.array(all_rows),theta=np.concatenate(all_scores),bits=np.array(bits_list,dtype=np.uint64))
 with torch.no_grad():
  gram=torch.einsum('c,chq,chr->qr',st.pi,st.B,st.B).cpu().numpy()
  centered=torch.einsum('c,chq->hq',st.pi,st.B).abs().max().item()
 np.save(OUT/'configuration_gram.npy',gram)
 rec=dict(state='complete',scope='Existing atlas candidates available in fit/selection caches; experimental design pool, not national representation',captures=int(valid.sum()),views=int(counts.sum()),seconds=time.time()-start,device=dev,H=st.H,Q=st.Q,training_identity=ident,state_sha256=sha(BASE/'trials'/KEY/'state.pt'),view_table_sha256=sha(vp),parity=parity,configuration_metric='training-cell-weighted reconstructed configuration energy',configuration_center_max_abs=centered,configuration_gram_identity_error=float(np.max(np.abs(gram-np.eye(st.Q)))),geographic_comparison='R_64 f in original compatible coordinates; observed local departure averages theta_i - R_Ei f over canonical views',release_status='pre-release extraction; verify final attached instrument identity before freezing study panel',source_sha256=sha(Path(__file__)))
 rec['outputs']={p.name:sha(p) for p in OUT.glob('*.npy')}
 write('candidate_scoring_receipt.json',rec);write('candidate_scoring_status.json',dict(state='complete',captures=int(valid.sum()),views=int(counts.sum()),unix=time.time()))
 print(json.dumps(rec,indent=2),flush=True)
if __name__=='__main__':main()
