"""Keep accepted, identity-bound results across explicitly reviewed operational solver upgrades."""
import math
LEGACY_EIGH_CODES = {
 '2f72f796de41e92a89ca365ce5249da561c71d8234beed8ef361e780678c4436',
 '8974c391c08fba881babe6d1c2fe95562815a251d28e2d9457c626ff3e358167',
 'b5b5835b6533753d82fe7a77851b16f82f1dddd492b0247bf2d3e0bfcd053f86',
}
REVIEWED_ROUTE_CODES = LEGACY_EIGH_CODES | {'c1bdfb4bb0363e5f65c6525527ddba91f0bf5c73c33e42b5896682c496dd9ba9',
 '30fa0578f2472467adf35342867acd522a2e04b1614ef367b4216248156ff0d9',
 '2a0a3f0d407a1ad2a7b3023437bf1dac2f14c127669c1ad67300e7c49e7e3cb6'}

def compatible_identity(old, new):
 if not isinstance(old,dict) or not isinstance(new,dict):return False
 if old==new:return True
 if {k:v for k,v in old.items() if k!='large_route'} != {k:v for k,v in new.items() if k!='large_route'}:return False
 a,b=dict(old.get('large_route') or {}),dict(new.get('large_route') or {})
 if a.get('code') not in REVIEWED_ROUTE_CODES|{b.get('code')}:return False
 if a.get('row_kernel') not in (None,b.get('row_kernel')):return False
 if a.get('precision') not in (None,b.get('precision')):return False
 if a.get('compact_csr') not in (None,b.get('compact_csr')):return False
 if a.get('preconditioner')=='kronecker-G0' and a.get('code') in LEGACY_EIGH_CODES:
  a['preconditioner']='kronecker-eigh'
 return {k:v for k,v in a.items() if k not in ('code','row_kernel','precision','compact_csr')}=={k:v for k,v in b.items() if k not in ('code','row_kernel','precision','compact_csr')}

def numerically_accepted(result):
 v=result.get('verification') or {}
 try:
  residual=float(v['streamed_residual']);gap=float(v['objective_gap'])
  return result.get('solver_status')=='converged' and result.get('solver_converged') is True and v.get('passed') is True and math.isfinite(residual) and 0<=residual<=1e-10 and math.isfinite(gap) and abs(gap)<=1e-9
 except (ValueError,TypeError,KeyError):return False

def reusable_completed(result, identity):
 if not numerically_accepted(result) or not compatible_identity(result.get('identity'),identity):return False
 from .store import same_identity
 files=result.get('files') or {}
 return all(k in files and same_identity(files[k]) for k in ('head','losses'))
