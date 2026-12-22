#!/usr/bin/env python3
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline';OLD=GP/'outputs_v2_7b/axis_frame_comparison_20260923';OUT=GP/'outputs_v2_vitl_iso/common_axis_panel_20260924'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ident(p):
 p=Path(p);s=p.stat();return {'path':str(p.resolve()),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
def score(x,mean,basis):
 valid=np.isfinite(x).all(1)&(np.linalg.norm(x,axis=1)>0);z=np.full((len(x),basis.shape[1]),np.nan,dtype=np.float32);z[valid]=(x[valid]-mean)@basis;return z

def main():
 x=np.array([[1.,2.],[3.,4.],[0.,0.],[np.nan,1.]]);mu=np.array([1.,1.]);q=np.array([[0.,2.],[1.,0.]])
 z=score(x,mu,q);assert np.array_equal(z[:2],[[1.,0.],[3.,4.]]) and np.isnan(z[2:]).all()
 receipt=json.loads((OLD/'prepare.done.json').read_text());inv=json.loads((OLD/'input_inventory.json').read_text())
 for p,i in receipt['products'].items():assert sha(p)==i['sha256']
 pool=pd.read_parquet(OLD/'common_pool.parquet');rows=pool.native_7b_row.to_numpy();assert pool.image_uid.is_unique and len(rows)==35825
 source=Path(inv['native_embedding_identity']['path']);assert ident(source)==inv['native_embedding_identity']
 n=source.stat().st_size//(4096*2);assert n==16576564
 attestation=GP/'outputs_v2_vitl_iso/reconstruction/attestation.json';att=json.loads(attestation.read_text())
 assert att['ok'] and att['coverage_ok'] and att['contiguity_ok'] and att['uid_ok'] and att['zero_set_ok_all_arms'] and att['covered']==n
 OUT.mkdir(exist_ok=True);inputs={str(OLD/'prepare.done.json'):sha(OLD/'prepare.done.json'),str(ROOT/'v2/common_frame_score_panel_20260924.md'):sha(ROOT/'v2/common_frame_score_panel_20260924.md')};large={};products={};inputs[str(attestation)]=sha(attestation)
 frames=[]
 for name in ['F3','FD']:
  p=GP/'outputs_v2_7b/env_axes'/name;bp=p/'axes_7b_v2.npy';mp=p/'mu_7b_v2.npy';frames.append((name,source,4096,np.load(mp),np.load(bp)));inputs[str(bp)]=sha(bp);inputs[str(mp)]=sha(mp)
 for v in ['rec','iso']:
  p=GP/f'outputs_v2_vitl_{v}/explanatory_axes_20260924/axes_k16.npz';inputs[str(p)]=sha(p)
  with np.load(p) as a:frames.append((f'{v}_own_K16',GP/f'outputs_v2_vitl_{v}/embeddings_normed.mmap',1024,a['mean'].copy(),a['basis'].copy()))
 p=GP/'outputs_v2_vitl_rec/explanatory_axes_20260924/axes_k16.npz'
 with np.load(p) as a:mu=a['mean'].copy();q=a['basis'].copy()
 for v in ['rec','iso','lo']:frames.append((f'{v}_in_rec_K16',GP/f'outputs_v2_vitl_{v}/embeddings_normed.mmap',1024,mu,q))
 stats={}
 for name,path,dim,mean,basis in frames:
  before=ident(path);assert before['bytes']==n*dim*2;large[str(path)]=before
  mm=np.memmap(path,mode='r',dtype=np.float16,shape=(n,dim));s=np.empty((len(rows),basis.shape[1]),np.float32)
  for start in range(0,len(rows),1024):
   end=min(start+1024,len(rows));s[start:end]=score(np.asarray(mm[rows[start:end]],dtype=np.float32),mean,basis)
  assert ident(path)==before;target=OUT/f'{name}.npy';np.save(target,s);products[target.name]=sha(target);stats[name]={'columns':basis.shape[1],'observed_rows':int(np.isfinite(s).all(1).sum())};print(name,stats[name],flush=True)
 pool.to_parquet(OUT/'pool.parquet',index=False);products['pool.parquet']=sha(OUT/'pool.parquet')
 report={'complete':True,'inputs':inputs,'large_inputs':large,'script_sha256':sha(__file__),'rows':len(rows),'frames':stats,'products':products,'scope':'Retrospective common caption-selected score panel. Full-reconstruction K16 orientation held fixed for intervention scores; no landscape-only axis fit or semantic certification.'}
 (OUT/'complete.tmp.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'complete.tmp.json').replace(OUT/'complete.json')
if __name__=='__main__':main()
