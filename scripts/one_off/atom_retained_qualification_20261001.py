"""Bounded matched retained-token diagnostic. No axis fit or national certification."""
from atom_encoder_spotcheck_20261001 import ROOT,GATHER,DICT,sha,quantile
import json,time,sys
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.stats import spearmanr
from interrogation.sae import encode_csr
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design/retained_qualification'
FLAT=__import__('pathlib').Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
def run():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'summary.json').exists(): print('Completed checkpoint exists');return
 t=time.time();torch.set_num_threads(4);rng=np.random.default_rng(20261002)
 f=pd.read_parquet(GATHER/'frames.parquet');f['frame']=np.arange(len(f))
 blocks=np.unique(f.block5km);ev=np.random.default_rng(20260902).choice(blocks,max(1,int(len(blocks)*.05)),replace=False)
 f=f[f.block5km.isin(ev)].copy()
 layout=json.loads((FLAT/'layout.json').read_text());parts={p['stem']:p for p in layout['parts']}
 f['global_row']=[parts[s]['row_start']+int(r) for s,r in zip(f.stem,f.row)]
 bits=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy',mmap_mode='r')
 f['coverage']=[int(bits[g]).bit_count() for g in f.global_row];population=f.groupby('source').size().to_dict();f=f[f.coverage>0]
 # Uniform random frames within each source. Equal-source panel is diagnostic, not corpus weighting.
 selected=pd.concat([g.iloc[rng.choice(len(g),min(64,len(g)),replace=False)] for _,g in f.groupby('source')]).sort_values('frame').copy()
 for stem,g in selected.groupby('stem'):
  ids=np.load(DICT/'lattice8_vitl_m32768_k64_s0_conv/codes'/f'{stem}.global_index.npy',mmap_mode='r')
  assert np.array_equal(ids[g.row.to_numpy(int)],g.global_row.to_numpy()),stem
 selected.to_parquet(OUT/'frames.parquet',index=False)
 rows=[]
 for z in selected.itertuples():
  for c in range(64):
   if (int(bits[z.global_row])>>c)&1: rows.append((z.frame,z.global_row,c,z.source,z.coverage))
 tok=pd.DataFrame(rows,columns=['frame','global_row','cell','source','coverage'])
 x=np.asarray(np.load(GATHER/'fit8_aligned.npy',mmap_mode='r')[tok.frame.to_numpy()*64+tok.cell.to_numpy()],np.float32)
 norm=np.linalg.norm(x,axis=1);valid=np.isfinite(norm)&(norm>1e-6);excluded=int((~valid).sum());tok=tok[valid].reset_index(drop=True);x=x[valid]/norm[valid,None]
 tok.to_parquet(OUT/'tokens.parquet',index=False);np.save(OUT/'aligned_inputs.npy',x)
 ptr=np.load(FLAT/'indptr.npy',mmap_mode='r');ix=np.memmap(FLAT/'indices_uint16.mmap',dtype='uint16',mode='r');vals=np.memmap(FLAT/'values_uint16.mmap',dtype='uint16',mode='r')
 inds=[];data=[];ip=[0]
 for row in tok.global_row.to_numpy()*64+tok.cell.to_numpy():
  a,b=map(int,ptr[row:row+2]);inds.append(np.array(ix[a:b],np.int32));data.append(np.array(vals[a:b]).view(np.float16).astype(np.float32));ip.append(ip[-1]+b-a)
 stored=sparse.csr_matrix((np.concatenate(data),np.concatenate(inds),ip),shape=(len(x),32768));sparse.save_npz(OUT/'production_codes_s0.npz',stored)
 left=rng.integers(len(x),size=16384);right=(left+rng.integers(1,len(x),size=len(left)))%len(x)
 xp=(x[left]*x[right]).sum(1);pairs=[];metrics=[]
 # Queries compare against a sampled reference pool, never a dense token-by-token matrix.
 query=rng.choice(len(x),min(128,len(x)),replace=False);ref=rng.choice(len(x),min(4096,len(x)),replace=False)
 same=tok.frame.to_numpy()[query,None]==tok.frame.to_numpy()[ref][None,:]
 truth=x[query]@x[ref].T;truth[same]=-np.inf;near=np.argsort(-truth,axis=1)[:,:10]
 for seed in range(3):
  checkpoint=OUT/f'fresh_codes_s{seed}.npz';pp=DICT/f'lattice8_vitl_m32768_k64_s{seed}_conv/params.pt';p=torch.load(pp,map_location='cpu',weights_only=False)
  if checkpoint.exists(): a=sparse.load_npz(checkpoint)
  else:
   with torch.no_grad(): a=encode_csr(p,(x[i:i+128] for i in range(0,len(x),128)),len(x))
   sparse.save_npz(checkpoint,a)
  r=np.asarray(a@p['W_dec'].numpy())+p['b_dec'].numpy();err=((r-x)**2).sum(1);rn=r/np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-12)
  an=a.multiply(1/np.maximum(np.sqrt(a.multiply(a).sum(1)).A,1e-12)).tocsr();cp=an[left].multiply(an[right]).sum(1).A.ravel();pairs.append(cp)
  sim=(an[query]@an[ref].T).toarray();sim[same]=-np.inf;pred=np.argsort(-sim,axis=1)[:,:10]
  rec=rn[query]@rn[ref].T;rec[same]=-np.inf;recnear=np.argsort(-rec,axis=1)[:,:10]
  groups={}
  for source,g in tok.groupby('source'):
   j=g.index.to_numpy();den=((x[j]-x[j].mean(0))**2).sum();groups[source]={'tokens':len(j),'fvu':float(err[j].sum()/den),'reconstruction_cosine':quantile((x[j]*rn[j]).sum(1))}
  result={'seed':seed,'params_sha256':sha(pp),'sources':groups,'panel_fvu':float(err.sum()/((x-x.mean(0))**2).sum()),'code_input_pair_spearman':float(spearmanr(cp,xp).statistic),'reconstruction_input_pair_spearman':float(spearmanr((rn[left]*rn[right]).sum(1),xp).statistic),'code_neighbor_recall10':float(np.mean([len(set(a)&set(b))/10 for a,b in zip(near,pred)])),'reconstruction_neighbor_recall10':float(np.mean([len(set(a)&set(b))/10 for a,b in zip(near,recnear)]))}
  if seed==0:
   sn=stored.multiply(1/np.maximum(np.sqrt(stored.multiply(stored).sum(1)).A,1e-12)).tocsr();result['stored_fresh_code_cosine']=quantile(sn.multiply(an).sum(1).A.ravel())
   sr=np.asarray(stored@p['W_dec'].numpy())+p['b_dec'].numpy();result['stored_reconstruction_fvu_against_gather']=float(((sr-x)**2).sum()/((x-x.mean(0))**2).sum())
  metrics.append(result);print(json.dumps(result),flush=True)
  pd.DataFrame({'frame':tok.frame,'cell':tok.cell,'squared_error':err,'reconstruction_cosine':(x*rn).sum(1)}).to_parquet(OUT/f'fidelity_s{seed}.parquet',index=False)
 summary={'scope':'source-stratified pilot on retained cells of the historical stopping-validation gather; not independent certification','frames':len(selected),'tokens':len(x),'zero_or_invalid_retained_inputs':excluded,'source_frame_counts':selected.source.value_counts().to_dict(),'validation_population_including_zero_coverage':population,'comparisons':metrics,'cross_seed_code_pair_spearman':{f'{i}-{j}':float(spearmanr(pairs[i],pairs[j]).statistic) for i in range(3) for j in range(i+1,3)},'identity':'every selected frame checked against its production codes global_index','limitations':['64 frames per source is a compute budget, not a dimension or sufficiency threshold','equal-source diagnostic panel; pooled statistics are not corpus estimates','existing validation blocks informed dictionary stopping','raw 8x8 feature gather absent; native versus aligned comparison pending','fresh float16 gather differs from quantized production input','sampled reference-pool recall excludes own image but does not certify spatial transfer or semantic meaning'],'runtime_seconds':time.time()-t,'script_sha256':sha(__import__('pathlib').Path(__file__)),'selection_sha256':sha(OUT/'frames.parquet')}
 np.savez(OUT/'comparison_indices.npz',left=left,right=right,query=query,reference=ref)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',flush=True)
if __name__=='__main__':run()
