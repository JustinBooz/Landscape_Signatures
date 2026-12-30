"""Frozen finite Task9 conditional repeat diagnostic; no primary R3 claim.

Consumes capture descriptors and exact metadata comparisons. No inference,
source features, broad scan, parameter search or automatic retries.
"""
from pathlib import Path
import argparse, collections, hashlib, json, os, resource, time, warnings
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

BASE=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_matched_experiment_20261230')
SEEDS=(20261230,20261231,20261232)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()

def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)

def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]

def ends(r):return [r['place_i']['a'],r['place_i']['b'],r['place_j']['a'],r['place_j']['b']]

def pair_indices(rows,index):
 out=[]
 for r in rows:
  a,b,c,d=[index[x] for x in ends(r)];out.extend([(a,b),(c,d),(a,d),(c,b)])
 return np.asarray(out,dtype=int).reshape(-1,2)

def weights(rows):
 # Independent acquisition-connected units, not dense local edge populations,
 # receive equal total weight. Within a unit comparisons receive equal weight.
 n=collections.Counter(r['acquisition_dependence_unit'] for r in rows)
 return np.array([1/n[r['acquisition_dependence_unit']] for r in rows],float)/len(n)

def metric(p):
 p=np.asarray(p).reshape(-1,4)
 win=((p[:,0,None]>p[:,2:]).astype(float)+(p[:,0,None]==p[:,2:])*.5).sum(1)
 win+=((p[:,1,None]>p[:,2:]).astype(float)+(p[:,1,None]==p[:,2:])*.5).sum(1)
 return {'margin':p[:,:2].mean(1)-p[:,2:].mean(1),'win_rate':win/4,
         'brier':((p-np.array([1,1,0,0]))**2).mean(1)}

def summary_values(values,rows):
 w=weights(rows);out={k:float(w@v) for k,v in values.items()}
 out['micro']={k:float(np.mean(v)) for k,v in values.items()}
 out['per_creator']={}
 for creator in sorted({r['creator_id'] for r in rows}):
  take=np.array([r['creator_id']==creator for r in rows]);ww=weights([r for r,b in zip(rows,take) if b])
  out['per_creator'][str(creator)]={k:float(ww@v[take]) for k,v in values.items()}
 return out

def standardized(x,train):
 x=np.asarray(x,dtype=np.float64);mask=np.isfinite(x)
 cnt=mask[train].sum(0);mu=np.divide(np.where(mask[train],x[train],0).sum(0),cnt,out=np.zeros(x.shape[1]),where=cnt>0)
 z=np.where(mask,x,mu);sd=z[train].std(0);sd[sd<1e-10]=1
 return (z-mu)/sd

def transform_content(x,train,rank=8):
 if len(train)<16:raise ValueError('fewer_than_16_training_captures')
 # Full descriptor coordinates are preserved on disk; rank reduction is only a
 # fixed predictive diagnostic. All fitted numerical state sees training rows.
 norm=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel()) if sparse.issparse(x) else np.linalg.norm(x,axis=1)
 inv=1/np.maximum(norm,1e-12)
 z=sparse.diags(inv)@x if sparse.issparse(x) else x*inv[:,None]
 if z.shape[1]<=rank:return standardized(z.toarray() if sparse.issparse(z) else z,train)
 svd=TruncatedSVD(n_components=rank,n_iter=5,random_state=20261230)
 svd.fit(z[train]);return standardized(svd.transform(z),train)

def content_cosine_pairs(x,pairs):
 # Only the explicitly listed pairs, never a dense all-pairs bank. This keeps
 # full-coordinate content distance alongside the low-rank readout features.
 a,b=x[pairs[:,0]],x[pairs[:,1]]
 if sparse.issparse(x):
  dot=np.asarray(a.multiply(b).sum(1)).ravel()
  norms=np.sqrt(np.asarray(a.multiply(a).sum(1)).ravel()*np.asarray(b.multiply(b).sum(1)).ravel())
 else:
  dot=np.einsum('ij,ij->i',a,b);norms=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
 if np.any(norms<=0):raise ValueError('zero content vector has no cosine distance')
 return (1-np.clip(dot/norms,-1,1))[:,None]

def arms(content,layer):
 base=[content,f'position_L{layer}','grid',f'availability_L{layer}','source_support']
 out={'baseline':base,'grid_only':['grid','source_support'],
      'availability_only':[f'availability_L{layer}','source_support']}
 for fams,name in [(('attention',),'attention'),(('relation',),'relation'),(('attention','relation'),'joint')]:
  out[name]=base+[f'{f}_L{layer}' for f in fams]
  for seed in SEEDS:out[f'{name}_reassigned_{seed}']=base+[f'{f}_structure_s{seed}_L{layer}' for f in fams]
 return out

def split_folds(rows):
 # Connected geographic tiles: captures never cross outer folds, including
 # alternative matches that happen to have a midpoint across a tile boundary.
 parent={tuple(r['block_i_500m']):tuple(r['block_i_500m']) for r in rows}
 def find(t):
  while parent[t]!=t:parent[t]=parent[parent[t]];t=parent[t]
  return t
 cap_tile={}
 for r in rows:
  t=tuple(r['block_i_500m']);assert t==tuple(r['block_j_500m'])
  for c in ends(r):
   if c in cap_tile:parent[find(t)]=find(cap_tile[c])
   cap_tile[c]=t
 groups=collections.defaultdict(list)
 for i,r in enumerate(rows):groups[find(tuple(r['block_i_500m']))].append(i)
 if len(groups)<3:return None,{'reason':'fewer_than_three_geographic_groups','groups':len(groups)}
 # Balance held-out comparison counts using metadata alone; no outcome used.
 assignments={};load=[0,0,0]
 for g,indices in sorted(groups.items(),key=lambda x:(-len(x[1]),x[0])):
  fold=min(range(3),key=lambda f:(load[f],f));assignments[g]=fold;load[fold]+=len(indices)
 f=np.array([assignments[find(tuple(r['block_i_500m']))] for r in rows])
 return f,{'groups':len(groups),'comparisons_per_fold':load}

def train_test(rows,folds,k,coordinates,buffer_m=100):
 test=np.flatnonzero(folds==k);testcaps={c for j in test for c in ends(rows[j])}
 tree=cKDTree([coordinates[c] for c in sorted(testcaps)])
 train=[];purged=0
 for j in np.flatnonzero(folds!=k):
  caps=ends(rows[j])
  if any(c in testcaps for c in caps) or np.any(tree.query([coordinates[c] for c in caps])[0]<buffer_m):purged+=1
  else:train.append(j)
 return np.asarray(train,int),test,{'purged_comparisons':purged,'test_capture_count':len(testcaps),'buffer_m':buffer_m}

def evaluate_case(rows,blocks,index,coordinates,content,layer,buffer_m=100):
 folds,foldinfo=split_folds(rows)
 if folds is None:return {'status':'unsupported',**foldinfo},None
 configs=arms(content,layer);allp={name:np.full((len(rows),4),np.nan) for name in configs}
 failures={name:[] for name in configs};details=[]
 for fold in range(3):
  tri,tei,purge=train_test(rows,folds,fold,coordinates,buffer_m);tr=[rows[j] for j in tri];te=[rows[j] for j in tei]
  traincaps=sorted({index[c] for r in tr for c in ends(r)})
  trainunits={r['acquisition_dependence_unit'] for r in tr};testunits={r['acquisition_dependence_unit'] for r in te}
  detail={'fold':fold,'train_comparisons':len(tr),'test_comparisons':len(te),'train_captures':len(traincaps),'train_acquisition_units':len(trainunits),'test_acquisition_units':len(testunits),'shared_train_test_acquisition_units':len(trainunits&testunits),**purge,'arms':{}}
  details.append(detail)
  if len(tr)<4 or len(te)<1 or len(traincaps)<16:
   for name in configs:failures[name].append({'fold':fold,'reason':'insufficient_training_or_test_support'})
   continue
  use=sorted({n for ns in configs.values() for n in ns});z={}
  for n in use:
   x=blocks[n]
   if n==content:z[n]=transform_content(x,traincaps)
   elif sparse.issparse(x):raise ValueError('Only content may be sparse')
   else:z[n]=standardized(x,traincaps)
  pi=pair_indices(tr,index);qi=pair_indices(te,index);y=np.tile([1,1,0,0],len(tr))
  fullp=content_cosine_pairs(blocks[content],pi);fullq=content_cosine_pairs(blocks[content],qi)
  samplew=np.repeat(weights(tr),4);samplew*=len(samplew)/samplew.sum()
  for name,components in configs.items():
   features=np.concatenate([z[n] for n in components],axis=1)
   xp=np.abs(features[pi[:,0]]-features[pi[:,1]]);xq=np.abs(features[qi[:,0]]-features[qi[:,1]])
   if content in components:xp=np.column_stack([xp,fullp]);xq=np.column_stack([xq,fullq])
   # Pair-coordinate scale is fitted only on labelled training pairs.
   mu=xp.mean(0);sd=xp.std(0);sd[sd<1e-10]=1;xp=(xp-mu)/sd;xq=(xq-mu)/sd
   model=LogisticRegression(C=1.,max_iter=1000,solver='lbfgs',tol=1e-6)
   with warnings.catch_warnings(record=True) as ww:
    warnings.simplefilter('always');model.fit(xp,y,sample_weight=samplew)
   conv=not any(issubclass(w.category,ConvergenceWarning) for w in ww)
   detail['arms'][name]={'width':xp.shape[1],'n_training_pairs':len(y),'iterations':int(model.n_iter_[0]),'converged':conv}
   if not conv:failures[name].append({'fold':fold,'reason':'nonconvergence'});continue
   allp[name][tei]=model.predict_proba(xq)[:,1].reshape(-1,4)
 summaries={};vals={}
 for name,p in allp.items():
  if failures[name] or not np.isfinite(p).all():summaries[name]={'status':'unsupported','failures':failures[name]};continue
  v=metric(p);vals[name]=v;summaries[name]={'status':'computed','comparisons':len(rows),**summary_values(v,rows)}
 contrasts=[];units=sorted({r['acquisition_dependence_unit'] for r in rows})
 for name in ['attention','relation','joint']:
  for ref in ['baseline']+[f'{name}_reassigned_{seed}' for seed in SEEDS]:
   if name not in vals or ref not in vals:contrasts.append({'arm':name,'reference':ref,'status':'unsupported'});continue
   delta={k:vals[name][k]-vals[ref][k] for k in ['margin','win_rate','brier']}
   c={'arm':name,'reference':ref,'status':'computed','identical_capacity':ref!='baseline',**summary_values(delta,rows)}
   if len(units)>=8:
    means=np.array([np.mean(delta['margin'][[r['acquisition_dependence_unit']==u for r in rows]]) for u in units]);rng=np.random.default_rng(20261230)
    boot=means[rng.integers(0,len(means),size=(1999,len(means)))].mean(1);c['descriptive_margin_95pct_interval']=np.quantile(boot,[.025,.975]).tolist()
    c['interval_scope']='Conditional on fitted readouts and observed acquisition units; exploratory, no familywise correction or national inference'
   else:c['interval']='withheld_fewer_than_8_acquisition_connected_units'
   contrasts.append(c)
 required=set(configs)
 status='computed' if required.issubset(vals) else ('partial' if vals else 'unsupported')
 return {'status':status,'content':content,'layer':layer,'comparisons':len(rows),'acquisition_units':len(units),'folds':foldinfo,'fold_details':details,'arms':summaries,'contrasts':contrasts},allp

def generated_checks():
 a=metric(np.array([[.9,.8,.2,.1]]));assert np.isclose(a['margin'][0],.7) and a['win_rate'][0]==1
 b=metric(np.full((1,4),.5));assert b['margin'][0]==0 and b['win_rate'][0]==.5 and b['brier'][0]==.25
 c=metric(np.array([[.2,.1,.9,.8]]));assert c['margin'][0]<0 and c['win_rate'][0]==0
 x=np.arange(80.,dtype=float).reshape(20,4);z=standardized(x,list(range(16)));x[16:]+=10000;zz=standardized(x,list(range(16)));assert np.array_equal(z[:16],zz[:16])
 v=np.array([[1.,0.],[0.,1.],[-1.,0.]]);pairs=np.array([[0,0],[0,1],[0,2]])
 assert np.allclose(content_cosine_pairs(v,pairs).ravel(),[0,1,2])
 assert np.allclose(content_cosine_pairs(sparse.csr_matrix(v),pairs),content_cosine_pairs(v,pairs))
 for l in [12,18]:
  aa=arms('region_dense',l)
  for f in ['attention','relation','joint']:
   for seed in SEEDS:assert len(aa[f])==len(aa[f'{f}_reassigned_{seed}'])
 return {'metric_known_answers':'pass','heldout_does_not_change_training_scaler':'pass','full_content_cosine_dense_sparse':'pass','fixed_control_block_counts':'pass'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path);p.add_argument('--selftest',action='store_true');p.add_argument('--preflight',action='store_true');a=p.parse_args()
 if a.selftest:print(json.dumps(generated_checks()));return
 protocol=json.loads(a.protocol.read_text());assert protocol['schema']=='task9_conditional_diagnostic_v1' and protocol['frozen']
 assert protocol['evaluator_sha256']==sha(__file__)
 cases=protocol['cases'];meta=lines(protocol['images']);coordinates={r['capture_id']:[r['capture_e'],r['capture_n']] for r in meta}
 assert sha(protocol['images'])==protocol['images_sha256']
 assert sha(protocol['qc'])==protocol['qc_sha256']
 qc=json.loads(Path(protocol['qc']).read_text());assert qc['complete'];excluded=set(qc['exclude_capture_ids'])
 roster={name:[r for r in lines(rec['path']) if not excluded.intersection(ends(r))] for name,rec in cases.items()}
 for name,rec in cases.items():assert sha(rec['path'])==rec['sha256']
 forecast={}
 for name,rows in roster.items():
  f,info=split_folds(rows) if rows else (None,{'groups':0});forecast[name]={'comparisons':len(rows),'acquisition_units':len({r['acquisition_dependence_unit'] for r in rows}),**info,'folds':[]}
  if f is not None:
   for k in range(3):
    tr,te,purge=train_test(rows,f,k,coordinates,cases[name]['buffer_m']);forecast[name]['folds'].append({'train':len(tr),'test':len(te),'train_captures':len({c for j in tr for c in ends(rows[j])}),**purge})
 if a.preflight:print(json.dumps({'case_forecast':forecast,'fit_ceiling':len(cases)*3*len(protocol['contents'])*2*15,'selftest':generated_checks()},indent=2));return
 started=time.monotonic();out=Path(protocol['output']);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise ValueError('Use a fresh evaluation output; no silent retries')
 manifest=json.loads(Path(protocol['descriptors']).read_text());assert manifest['complete'];assert sha(protocol['descriptors'])==protocol['descriptor_sha256']
 index={c:i for i,c in enumerate(manifest['capture_ids'])};blocks={}
 for name,rec in manifest['blocks'].items():
  assert sha(rec['path'])==rec['sha256'];x=sparse.load_npz(rec['path']) if rec['sparse'] else np.load(rec['path'],allow_pickle=False)
  if rec.get('valid_fraction'):
   frac=rec['valid_fraction'];assert sha(frac['path'])==frac['sha256'];x=np.column_stack([x,np.load(frac['path'],allow_pickle=False),~np.isfinite(x)])
  blocks[name]=x
 results={};performed=0
 with threadpool_limits(limits=8):
  for casename,rows in roster.items():
   for content in protocol['contents']:
    for layer in [12,18]:
     if time.monotonic()-started>1800:raise TimeoutError('Finite evaluation wall bound')
     key=f'{casename}__{content}__L{layer}'
     if not rows:result={'status':'unsupported','reason':'no_qualified_comparisons'};pred=None
     else:result,pred=evaluate_case(rows,blocks,index,coordinates,content,layer,cases[casename]['buffer_m'])
     results[key]=result;write(out/(key+'.json'),result)
     if pred is not None:
      np.savez(out/(key+'.npz'),**pred);performed+=sum(len(f['arms']) for f in result['fold_details'])
     print(key,result['status'],flush=True)
 report={'schema':'task9_conditional_diagnostic_result_v1','scope':protocol['scope'],'protocol_sha256':sha(a.protocol),'forecast':forecast,'results':results,'fits_attempted':performed,'cost':{'wall_s':time.monotonic()-started,'cpu_s':time.process_time(),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},'interpretation':'Reduced conditional comparison, not primary R3, equivalence or national family admission'}
 write(out/'summary.json',report)

if __name__=='__main__':main()
