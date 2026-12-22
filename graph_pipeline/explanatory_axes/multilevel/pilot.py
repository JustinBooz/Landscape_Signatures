"""Direct full-feature, masked content/configuration pilot; no PCA bottleneck.

Shared loading: y_ic = mu_c + V q_i.
Field loading: y_ic = mu_c + V_c q_i, at each of the original 64 cells.
The field permits each factor to carry both content and configuration. Its mean
and deviations are a descriptive decomposition, not independent variance terms.
"""
from pathlib import Path
import argparse,json,time,hashlib,re,os
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design'
INPUT=BASE/'retained_qualification';OUT=BASE/'content_configuration_pilot'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def dense(a):return a.toarray() if sparse.issparse(a) else np.asarray(a)
def norms(a):return np.asarray(a.multiply(a).sum(1)).ravel() if sparse.issparse(a) else np.einsum('ij,ij->i',a,a)
def unit(a):
 n=np.maximum(np.sqrt(norms(a)),1e-12)
 return a.multiply(1/n[:,None]).tocsr() if sparse.issparse(a) else a/n[:,None]
def parent(s,u):
 u=u.split('::')[0];u=re.sub(r'^(unified_|mlypanoch_)','',u)
 if s=='apple':u=re.sub(r'_face\d+_face\d+$','',u)
 elif s in ['google','mapillary_pano','mapillary_pano_ch']:u=re.sub(r'_(0_180|90_270)$','',u)
 elif s=='mapillary_sequence':u=u.rsplit('_',2)[0] # conservative sequence grouping
 return ('mapillary' if s.startswith('mapillary') else s)+':'+u

def inventory():
 OUT.mkdir(parents=True,exist_ok=True)
 f=pd.read_parquet(INPUT/'frames.parquet').reset_index(drop=True);t=pd.read_parquet(INPUT/'tokens.parquet')
 f['parent']= [parent(s,u) for s,u in zip(f.source,f.uid)]
 rng=np.random.default_rng(20261003);blocks=np.unique(f.block5km);rng.shuffle(blocks);n=len(blocks)//5
 parts={int(b):('test' if i<n else 'validation' if i<2*n else 'train') for i,b in enumerate(blocks)}
 f['split']=f.block5km.map(parts)
 # Move known parent groups to the most reserved partition before spatial buffer.
 for _,g in f.groupby('parent'):
  split=max(g.split,key={'train':0,'validation':1,'test':2}.get);f.loc[g.index,'split']=split
 xy=f[['lv95_easting','lv95_northing']].to_numpy();before=f.split.copy()
 for target,against in [('validation',['test']),('train',['validation','test'])]:
  a=np.flatnonzero(f.split.eq(target));b=np.flatnonzero(f.split.isin(against));dist=cKDTree(xy[b]).query(xy[a])[0]
  f.loc[a[dist<1000],'split']='buffer_excluded'
 assert not set(f.loc[f.split=='train','parent'])&set(f.loc[f.split!='train','parent'])
 for sp in ['train','validation','test']:
  assert (f.split==sp).sum()>20,(sp,f.split.value_counts())
 frameid={int(v):i for i,v in enumerate(f.frame)};t['image']=t.frame.map(frameid)
 # Withhold about one quarter of retained cells; never target an excluded cell.
 t['query']=False
 for i,g in t.groupby('image'):
  n=max(1,int(round(len(g)*.25)))
  if len(g)<2:continue
  t.loc[rng.choice(g.index,n,replace=False),'query']=True
 t['split']=t.image.map(f.split)
 f.to_parquet(OUT/'frames.parquet',index=False);t.to_parquet(OUT/'tokens.parquet',index=False)
 config={'seed':20261003,'ranks':[4,8,16],'ridge':[.01,.1],'max_iterations':30,'relative_objective_tolerance':1e-4,'coefficient_ridge':.01,'frame_weighting':'each image total fitting mass one; panel source-balanced by selection, not a national estimand','spatial_holdout':'frozen historical 5km blocks, 60/20/20 approximate split; known parsed parent groups coassigned; 1km buffer','buffer_m':'1000 is a conservative pilot guard, not a landscape scale; report distances and do not claim whole-region transfer','representations':['production_sparse_atoms','decoded_seed0','aligned_input','decoder_residual'],'models':['content_global','content_position','configuration'],'selection':'minimum validation image-mean withheld-retained-token squared error, separately per representation and model; test read after choices frozen','confidence':'paired spatial-block bootstrap 1000 replicates; no practical pass margin invented','scope':'conditional frozen-representation pilot; full atom coordinates and all exact cell positions, no geography or CLS inputs','input_summary_sha256':digest(INPUT/'summary.json'),'script_sha256':digest(__file__),'split_counts':f.split.value_counts().to_dict(),'source_split_counts':pd.crosstab(f.source,f.split).to_dict(),'limitations':['source-balanced 512-photo panel, not a national population estimate','dictionary stopping validation was previously observed; these are new model holdouts conditional on frozen dictionaries','known parent IDs parsed from verified UID conventions; complete duplicate and sequence metadata unavailable','stored contextualized outputs withheld, not previously unseen pixels','unregularized cell-to-cell shape except loading ridge; no claim of geometric depth or object relations']}
 save(OUT/'configuration.json',config)
 print('INVENTORY',config['split_counts'],flush=True)

def representation(name):
 if name.startswith('atoms_seed'):
  return unit(sparse.load_npz(INPUT/f'fresh_codes_s{name[-1]}.npz'))
 if name=='production_sparse_atoms':return unit(sparse.load_npz(INPUT/'production_codes_s0.npz'))
 x=np.load(INPUT/'aligned_inputs.npy').astype(np.float32)
 if name=='aligned_input':return x
 import torch
 p=torch.load(ROOT/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt',map_location='cpu',weights_only=False)
 a=sparse.load_npz(INPUT/'production_codes_s0.npz');r=np.asarray(a@p['W_dec'].numpy())+p['b_dec'].numpy()
 return unit(r) if name=='decoded_seed0' else x-r

def prepare(x,t,f):
 rows=np.flatnonzero(t.split.eq('train'));ti=t.iloc[rows];imgs=ti.image.to_numpy();cells=ti.cell.to_numpy();counts=np.bincount(imgs,minlength=len(f));w=1/np.maximum(counts[imgs],1)
 xt=x[rows];D=x.shape[1];mu=np.zeros((64,D),np.float32)
 for c in range(64):
  j=np.flatnonzero(cells==c);mu[c]=dense((xt[j].T@w[j,None]).T).ravel()/w[j].sum()
 globalmu=dense((xt.T@w[:,None]).T).ravel()/w.sum()
 return rows,imgs,cells,w,mu,globalmu

def infer(x,imgs,cells,mu,V,ridge,nimages,weights=None):
 k=V.shape[-1];q=np.zeros((nimages,k),np.float32);gram=np.zeros((nimages,k,k),np.float64);rhs=np.zeros((nimages,k),np.float64)
 if weights is None:
  counts=np.bincount(imgs,minlength=nimages);weights=1/np.maximum(counts[imgs],1)
 for c in range(64):
  j=np.flatnonzero(cells==c)
  if not len(j):continue
  v=V[c if len(V)==64 else 0];z=np.asarray(x[j]@v)-mu[c]@v
  np.add.at(rhs,imgs[j],z*weights[j,None]);np.add.at(gram,imgs[j],weights[j,None,None]*(v.T@v))
 gram+=ridge*np.eye(k)[None];q[:]=np.linalg.solve(gram,rhs[...,None])[...,0]
 return q,gram

def errors(x,imgs,cells,mu,V,q):
 e=norms(x).astype(np.float64)
 for c in range(64):
  j=np.flatnonzero(cells==c)
  if not len(j):continue
  v=V[c if len(V)==64 else 0];qi=q[imgs[j]];m=mu[c]
  e[j]+=np.sum(qi*(qi@(v.T@v)),axis=1)+2*(qi@(v.T@m))+m@m
  e[j]-=2*(np.sum(np.asarray(x[j]@v)*qi,axis=1)+np.asarray(x[j]@m).ravel())
 return np.maximum(e,0)

def fit(x,t,f,model,k,lam,seed,maxiter=30):
 rows,imgs,cells,w,pm,gm=prepare(x,t,f);xt=x[rows];D=x.shape[1];mu=np.tile(gm,(64,1)) if model=='content_global' else pm
 nfield=64 if model=='configuration' else 1;rng=np.random.default_rng(seed);q=rng.normal(size=(len(f),k)).astype(np.float32)
 V=np.zeros((nfield,D,k),np.float32);trace=[];beg=time.time()
 for it in range(maxiter):
  for c in range(nfield):
   j=np.arange(len(rows)) if nfield==1 else np.flatnonzero(cells==c)
   qq=q[imgs[j]];ww=w[j];lhs=(qq.T*ww)@qq+(lam/nfield)*np.eye(k)
   rhs=np.asarray(xt[j].T@(qq*ww[:,None]))
   if nfield==1:
    for pc in range(64):
     z=cells[j]==pc;rhs-=mu[pc,:,None]*(qq[z]*ww[z,None]).sum(0)[None,:]
   else:rhs-=mu[c,:,None]*(qq*ww[:,None]).sum(0)[None,:]
   V[c]=np.linalg.solve(lhs,rhs.T).T
  q,_=infer(xt,imgs,cells,mu,V,.01,len(f),w)
  loss=float(errors(xt,imgs,cells,mu,V,q)@w+.01*np.sum(q*q)+(lam/nfield)*np.sum(V*V))
  trace.append(loss)
  if it>2 and abs(trace[-2]-loss)/max(abs(trace[-2]),1e-9)<1e-4:break
 return mu,V,{'rank':k,'lambda':lam,'iterations':len(trace),'objective_trace':trace,'converged':len(trace)>3 and abs(trace[-2]-trace[-1])/max(abs(trace[-2]),1e-9)<1e-4,'runtime_seconds':time.time()-beg,'loading_parameters':int(V.size),'position_mean_parameters':int(mu.size if model!='content_global' else D),'training_scene_parameters':int((f.split=='train').sum()*k)}

def evaluate(x,t,f,mu,V,split,shuffle=False):
 context=np.flatnonzero(t.split.eq(split)&~t['query']);query=np.flatnonzero(t.split.eq(split)&t['query']);cells=t.cell.to_numpy().copy()
 if shuffle:
  rng=np.random.default_rng(20261004)
  for _,g in t[t.split.eq(split)].groupby('image'):cells[g.index]=rng.permutation(cells[g.index])
 q,g=infer(x[context],t.image.to_numpy()[context],cells[context],mu,V,.01,len(f))
 e=errors(x[query],t.image.to_numpy()[query],cells[query],mu,V,q)
 z=pd.DataFrame({'image':t.image.to_numpy()[query],'error':e}).groupby('image').error.mean()
 return z,q,g

def run():
 if not (OUT/'configuration.json').exists():inventory()
 f=pd.read_parquet(OUT/'frames.parquet');t=pd.read_parquet(OUT/'tokens.parquet');cfg=json.loads((OUT/'configuration.json').read_text());assert cfg['script_sha256']==digest(__file__),'Driver changed; use new generation'
 for rep in cfg['representations']:
  x=representation(rep);directory=OUT/rep;directory.mkdir(exist_ok=True);records=[]
  for model in cfg['models']:
   for k in cfg['ranks']:
    for lam in cfg['ridge']:
     tag=f'{model}_r{k}_l{lam}';receipt=directory/(tag+'.json');checkpoint=directory/(tag+'.npz')
     if receipt.exists():rec=json.loads(receipt.read_text())
     else:
      mu,V,rec=fit(x,t,f,model,k,lam,cfg['seed']);val,_,_=evaluate(x,t,f,mu,V,'validation');rec.update(model=model,representation=rep,validation_error=float(val.mean()),tag=tag)
      np.savez(checkpoint,mu=mu,V=V);save(receipt,rec)
      print('FIT',rep,tag,'validation',rec['validation_error'],'seconds',rec['runtime_seconds'],flush=True)
     records.append(rec)
  chosen={m:min([r for r in records if r['model']==m],key=lambda r:r['validation_error']) for m in cfg['models']}
  save(directory/'selection.json',chosen) # frozen before opening test results
  output=[]
  for model,rec in chosen.items():
   z=np.load(directory/(rec['tag']+'.npz'));err,q,gram=evaluate(x,t,f,z['mu'],z['V'],'test');shuf,_,_=evaluate(x,t,f,z['mu'],z['V'],'test',shuffle=True)
   for i,e in err.items():output.append(dict(image=int(i),model=model,error=float(e),shuffled_error=float(shuf.loc[i]),block5km=int(f.iloc[i].block5km),source=f.iloc[i].source))
   np.savez(directory/(model+'_test_scores.npz'),scores=q,information=gram)
  # Offsets only are actual controls, not fitted scene coefficients.
  _,_,_,_,pm,gm=prepare(x,t,f)
  for name,mu in [('global_mean',np.tile(gm,(64,1))),('position_mean',pm)]:
   err,_,_=evaluate(x,t,f,mu,np.zeros((1,x.shape[1],1),np.float32),'test')
   for i,e in err.items():output.append(dict(image=int(i),model=name,error=float(e),shuffled_error=None,block5km=int(f.iloc[i].block5km),source=f.iloc[i].source))
  pd.DataFrame(output).to_parquet(directory/'test_errors.parquet',index=False)
  save(directory/'complete.json',{'selection':chosen,'script_sha256':digest(__file__)})
  del x
 report()

def report():
 cfg=json.loads((OUT/'configuration.json').read_text());results={};rng=np.random.default_rng(20261005)
 for rep in cfg['representations']:
  directory=OUT/rep
  if not (directory/'test_errors.parquet').exists():continue
  df=pd.read_parquet(directory/'test_errors.parquet');pivot=df.pivot(index='image',columns='model',values='error');meta=df.drop_duplicates('image').set_index('image');blocks=meta.block5km.unique()
  diff=pivot.content_position-pivot.configuration;boots=[]
  for _ in range(1000):
   b=rng.choice(blocks,len(blocks),replace=True);ids=np.concatenate([meta.index[meta.block5km==v].to_numpy() for v in b]);boots.append(float(diff.loc[ids].mean()))
  results[rep]={'mean_test_errors':pivot.mean().to_dict(),'configuration_gain_over_content_position':float(diff.mean()),'gain_95pct_block_bootstrap':np.quantile(boots,[.025,.975]).tolist(),'test_images':len(pivot),'test_blocks':len(blocks),'source_errors':df.groupby(['source','model']).error.mean().unstack().to_dict(),'shuffled_test_errors':df.groupby('model').shuffled_error.mean().dropna().to_dict(),'selected':json.loads((directory/'selection.json').read_text())}
 save(OUT/'summary.json',{'results':results,'configuration':cfg,'status':'bounded pilot complete; no national axis instrument or semantic certification'})
 print('COMPLETE',OUT/'summary.json',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--inventory',action='store_true');args=parser.parse_args()
 with threadpool_limits(limits=4):
  if args.inventory:inventory()
  else:run()
