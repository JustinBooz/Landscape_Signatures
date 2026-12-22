"""Prespecified frozen-choice replication and support sensitivity; no test tuning."""
import json,time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pilot import OUT,INPUT,save,representation,fit,evaluate,infer,errors,digest

def run():
 f=pd.read_parquet(OUT/'frames.parquet');t=pd.read_parquet(OUT/'tokens.parquet');base=OUT/'production_sparse_atoms';chosen=json.loads((base/'selection.json').read_text());out=OUT/'confidence';out.mkdir(exist_ok=True);rows=[]
 # Same rank/ridge, different dictionary or numerical initialization; never reselect on test.
 for arm,rep,init in [('same_dictionary_new_initialization','production_sparse_atoms',20261017),('dictionary_seed1','atoms_seed1',20261003),('dictionary_seed2','atoms_seed2',20261003)]:
  x=representation(rep)
  for model in ['content_position','configuration']:
   rec=chosen[model];p=out/f'{arm}_{model}.npz';j=out/f'{arm}_{model}.json'
   if p.exists():z=np.load(p);mu,V=z['mu'],z['V']
   else:
    mu,V,info=fit(x,t,f,model,rec['rank'],rec['lambda'],init,maxiter=100);np.savez(p,mu=mu,V=V);save(j,info)
   er,q,_=evaluate(x,t,f,mu,V,'test')
   np.save(out/f'{arm}_{model}_scores.npy',q)
   for i,e in er.items():rows.append({'arm':arm,'model':model,'image':int(i),'block5km':int(f.iloc[i].block5km),'error':float(e)})
   print('REPLICATION',arm,model,float(er.mean()),flush=True)
 pd.DataFrame(rows).to_parquet(out/'replication_errors.parquet',index=False)
 # Map score families using training scenes only; evaluate that frozen map on test.
 # This checks the common latent family, not numerical atom IDs or individual names.
 x0=representation('production_sparse_atoms');train=np.flatnonzero(t.split.eq('train'));test_images=np.flatnonzero(f.split.eq('test'));train_images=np.flatnonzero(f.split.eq('train'));stability={}
 z0=np.load(base/(chosen['configuration']['tag']+'.npz'))
 q0,_=infer(x0[train],t.image.to_numpy()[train],t.cell.to_numpy()[train],z0['mu'],z0['V'],.01,len(f))
 target=np.load(base/'configuration_test_scores.npz')['scores'][test_images]
 for arm,rep in [('same_dictionary_new_initialization','production_sparse_atoms'),('dictionary_seed1','atoms_seed1'),('dictionary_seed2','atoms_seed2')]:
  xa=representation(rep);za=np.load(out/f'{arm}_configuration.npz');qa,_=infer(xa[train],t.image.to_numpy()[train],t.cell.to_numpy()[train],za['mu'],za['V'],.01,len(f))
  A=np.column_stack([qa[train_images],np.ones(len(train_images))]);B=q0[train_images];mapping=np.linalg.lstsq(A,B,rcond=1e-6)[0]
  testq=np.load(out/f'{arm}_configuration_scores.npy')[test_images];pred=np.column_stack([testq,np.ones(len(testq))])@mapping
  den=np.sum((target-B.mean(0))**2);stability[arm]={'test_score_family_r2_after_training_alignment':float(1-np.sum((target-pred)**2)/den),'scope':'linear map fitted on training scenes; test coefficients inferred from context cells only; not per-axis identity'}
 save(out/'score_family_stability.json',stability)
 x=representation('production_sparse_atoms');context=np.flatnonzero(t.split.eq('test')&~t['query']);query=np.flatnonzero(t.split.eq('test')&t['query']);rng=np.random.default_rng(20261018);support=[]
 # Random thinning of admissible context. Same held-out retained query cells every time.
 for fraction in [1.,.75,.5,.25]:
  ids=[]
  for _,g in t.iloc[context].groupby('image'):ids.extend(rng.choice(g.index,max(1,round(len(g)*fraction)),replace=False))
  ids=np.asarray(ids)
  for model in ['content_position','configuration']:
   z=np.load(base/(chosen[model]['tag']+'.npz'));q,gram=infer(x[ids],t.image.to_numpy()[ids],t.cell.to_numpy()[ids],z['mu'],z['V'],.01,len(f));er=errors(x[query],t.image.to_numpy()[query],t.cell.to_numpy()[query],z['mu'],z['V'],q)
   per=pd.DataFrame({'image':t.image.to_numpy()[query],'error':er}).groupby('image').error.mean()
   support.append({'fraction_of_context':fraction,'model':model,'image_mean_error':float(per.mean()),'context_tokens':len(ids),'query_tokens':len(query)})
 save(out/'support_sensitivity.json',support)
 # A stronger content-only control, selected on validation before reading its test.
 expanded={}
 for rep in ['production_sparse_atoms','aligned_input']:
  xr=representation(rep);dd=OUT/rep;selection=json.loads((dd/'selection.json').read_text());candidates=[selection['content_position']]
  for rank in [32,64]:
   lam=selection['content_position']['lambda'];tag=f'{rep}_content_r{rank}';cp=out/(tag+'.npz');rp=out/(tag+'.json')
   if cp.exists():zz=np.load(cp);mu,V=zz['mu'],zz['V'];info=json.loads(rp.read_text())
   else:
    mu,V,info=fit(xr,t,f,'content_position',rank,lam,20261003,maxiter=100);ve,_,_=evaluate(xr,t,f,mu,V,'validation');info.update(validation_error=float(ve.mean()),tag=tag);np.savez(cp,mu=mu,V=V);save(rp,info)
   candidates.append(info)
  best=min(candidates,key=lambda z:z['validation_error']);save(out/(rep+'_expanded_selection.json'),best)
  if best is candidates[0]:zz=np.load(dd/(best['tag']+'.npz'))
  else:zz=np.load(out/(best['tag']+'.npz'))
  er,_,_=evaluate(xr,t,f,zz['mu'],zz['V'],'test');baseline=pd.read_parquet(dd/'test_errors.parquet');ce=baseline[baseline.model=='configuration'].set_index('image').error;delta=er-ce
  b=f.loc[delta.index,'block5km'];boots=[];rr=np.random.default_rng(20261020)
  for _ in range(1000):
   ids=np.concatenate([b.index[b==v].to_numpy() for v in rr.choice(b.unique(),b.nunique(),replace=True)]);boots.append(float(delta.loc[ids].mean()))
  expanded[rep]={'selected_content_rank':best['rank'],'content_test_error':float(er.mean()),'configuration_gain_over_expanded_content':float(delta.mean()),'ci95':np.quantile(boots,[.025,.975]).tolist(),'candidates':candidates,'note':'content-only capacity sensitivity, fixed previously selected ridge; no claim of global optimal rank'}
  print('EXPANDED CONTENT',rep,expanded[rep]['selected_content_rank'],float(delta.mean()),flush=True)
 save(out/'expanded_content_control.json',expanded)
 df=pd.DataFrame(rows);results={};rng=np.random.default_rng(20261019)
 for arm,g in df.groupby('arm'):
  p=g.pivot(index='image',columns='model',values='error');b=g.drop_duplicates('image').set_index('image').block5km;delta=p.content_position-p.configuration;draw=[];blocks=b.unique()
  for _ in range(1000):
   ids=np.concatenate([b.index[b==v].to_numpy() for v in rng.choice(blocks,len(blocks),replace=True)]);draw.append(float(delta.loc[ids].mean()))
  results[arm]={'gain':float(delta.mean()),'ci95':np.quantile(draw,[.025,.975]).tolist(),'mean_errors':p.mean().to_dict()}
 save(out/'summary.json',{'replication':results,'support':support,'score_family_stability':stability,'expanded_content_control':expanded,'limitations':['dictionary seeds have different coordinate spaces; replicated gains concern each own code-space target','uncertainty intervals resample spatial blocks; no complete sequence/duplicate graph','random admissible-cell thinning does not emulate every real mask footprint','these are predictive diagnostics, not validated names or national geometry'],'script_sha256':digest(__file__)})
 print('CONFIDENCE COMPLETE',flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=4):run()
