"""Diagnose the saved failed iterate without another field solve."""
from pathlib import Path
import argparse,json,time,resource,os,hashlib
import numpy as np
import scipy.sparse as sp
from bodily_metric_operator import Alpha2Action
from bodily_national_solver_readiness import build_rhs


def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);a=p.parse_args()
 out=a.root/'solver_revision/action_diagnosis';out.mkdir(exist_ok=True,parents=True)
 if (out/'receipt.json').exists():raise RuntimeError('preserve prior diagnostic')
 s=a.root/'solver_readiness';start=time.monotonic();old=json.loads((s/'solver/national_v3/receipt.json').read_text());G=old['original_G'];lam=old['lambda_value'];kappa=old['kappa_per_m']
 M=sp.load_npz(a.root/'operator/M_p1.npz');S=sp.load_npz(a.root/'operator/S_p1.npz');R=sp.load_npz(s/'observation/R_network.npz')
 rhs_path=a.stage/'rhs_H4.npy';cache_receipt=a.stage/'rhs_H4_receipt.json'
 if rhs_path.exists():
  cache=json.loads(cache_receipt.read_text());assert cache['G']==G and cache['shape']==[M.shape[0],4]
  rhs=np.load(rhs_path,mmap_mode='r')
 else:
  t=time.monotonic();rhs=build_rhs(s,a.fit,a.stage,M.shape[0],G)
  tmp=a.stage/'rhs_H4.tmp.npy';np.save(tmp,rhs);os.replace(tmp,rhs_path)
  cache_receipt.write_text(json.dumps(dict(shape=list(rhs.shape),dtype=str(rhs.dtype),G=G,columns=[0,512,1024,1536],seconds=time.monotonic()-t,source='exact existing fit mappings, moments and h68 staged values',source_code_sha256=hashlib.sha256(Path(__file__).with_name('bodily_national_solver_readiness.py').read_bytes()).hexdigest()),indent=2)+'\n')
 x=np.load(s/'solver/national_v3/H_0000.npy');b=np.array(rhs[:,0],copy=True);bn=float(np.linalg.norm(b));op=Alpha2Action(M,S,kappa)
 obs=R@x;actions=[];prev=None
 for tol in [1e-10,1e-13]:
  t=time.monotonic();kx=op(x,rtol=tol);ax=obs+lam*kx;res=b-ax
  rec=dict(mass_rtol=tol,seconds=time.monotonic()-t,fresh_relative_residual=float(np.linalg.norm(res)/bn),mass_solve=dict(op.last_mass_solve),penalty_norm=float(np.linalg.norm(lam*kx)),observation_norm=float(np.linalg.norm(obs)),normal_objective=float(.5*np.dot(x,ax)-np.dot(b,x)))
  if prev is not None:rec['action_difference_over_rhs_norm']=float(np.linalg.norm(ax-prev)/bn)
  actions.append(rec);prev=ax
 # Report concentration using exact existing matrix rows, without changing eligibility.
 ids=np.argpartition(np.abs(res),-32)[-32:];ids=ids[np.argsort(-np.abs(res[ids]))];mass=np.asarray(M.sum(axis=1)).ravel();sd=S.diagonal();rd=R.diagonal()
 top=[dict(node_row=int(i),residual=float(res[i]),M_row_sum=float(mass[i]),S_diag=float(sd[i]),R_diag=float(rd[i]),value=float(x[i]),rhs=float(b[i])) for i in ids]
 result=dict(schema='bodily_action_diagnosis/1',status='complete',original_failed_receipt=str(s/'solver/national_v3/receipt.json'),rhs_path=str(rhs_path),rhs_norm=bn,iterate_norm=float(np.linalg.norm(x)),actions=actions,top32_residual_squared_fraction=float(np.dot(res[ids],res[ids])/np.dot(res,res)),top32=top,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),full_training=False,another_solve=False,protected_outcome_reads=0,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='top32'},indent=2))


if __name__=='__main__':main()
