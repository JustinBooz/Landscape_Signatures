#!/usr/bin/env python3
"""Descriptive distances among the 63 reviewed options; no fitting or selection."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/reselection_20261013'
NAT=Path('/media/jubooz/DISK_4/study_panel_20261010/national')
BANK=Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/prepared')
ANALYSIS=Path('/home/jubooz/.cache/landscape-signatures/national-structure-20261013')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 c=json.loads((OUT/'context/CONTEXT.json').read_text());assert c['complete']
 for name,r in c['arrays'].items():assert sha(OUT/'context'/name)==r['sha256']
 x=np.load(OUT/'context/exact_profile.npy').astype('float64');q=np.load(OUT/'context/configuration64.npy');ids=c['capture_ids']
 noms=json.loads((OUT/'BANK_NOMINEES.json').read_text())['photograph_nominees'];nom={r['capture_id']:r for r in noms}
 assert set(ids)==set(nom)
 receipt=json.loads((ANALYSIS/'MEMBERSHIPS_COMPLETE.json').read_text())
 meta=pd.read_parquet(receipt['artifacts']['bank_metadata']['path'])
 assert sha(Path(receipt['artifacts']['bank_metadata']['path']))==receipt['artifacts']['bank_metadata']['sha256']
 nid=np.load(NAT/'capture_id.npy',mmap_mode='r');lookup=np.full(9945391,-1,np.int32);lookup[nid]=np.arange(len(nid));nr=lookup[meta.capture_id.to_numpy()];assert (nr>=0).all()
 env=np.asarray(np.load(NAT/'env10.npy',mmap_mode='r')[nr],np.float64);border=np.load(NAT/'border.npz')['border_distance_m'][nr]
 eligible=(meta.split.to_numpy()!=2)&(border>=1024)
 fields=json.loads((NAT/'TABLE.json').read_text())['env_fields'];ne=np.array([[nom[i]['environment1024'][f] for f in fields] for i in ids],float)
 ranked=np.empty_like(ne)
 for j in range(len(fields)):
  ref=np.sort(env[eligible&np.isfinite(env[:,j]),j]);ranked[:,j]=(np.searchsorted(ref,ne[:,j],'left')+np.searchsorted(ref,ne[:,j],'right'))/(2*len(ref))
 assert np.isfinite(ne).all();pairs=[]
 for i in range(len(ids)):
  for j in range(i+1,len(ids)):
   a,b=nom[ids[i]],nom[ids[j]];dx=x[i]-x[j];dq=q[i]-q[j];full2=float(dx@dx);conf2=float(dq@dq);assert full2-conf2>=-1e-7
   pairs.append(dict(capture_a=ids[i],capture_b=ids[j],pattern_a=a['pattern_id'],pattern_b=b['pattern_id'],role_a=a['role'],role_b=b['role'],same_source=a['source']==b['source'],same_year=a['year']==b['year'],source_a=a['source'],source_b=b['source'],year_a=a['year'],year_b=b['year'],supported_views_a=a['supported_views'],supported_views_b=b['supported_views'],support_fraction_difference=abs(a['support_fraction']-b['support_fraction']),geographic_distance_m=float(np.hypot(a['e']-b['e'],a['n']-b['n'])),full_profile_distance=full2**.5,configuration_distance=conf2**.5,content_distance=max(0,full2-conf2)**.5,environment_bank_rank_rms=float(np.sqrt(np.mean((ranked[i]-ranked[j])**2))),environment_raw_differences={f:float(ne[j,k]-ne[i,k]) for k,f in enumerate(fields)}))
 # Display percentiles compare only this deliberately nominated 63-option pool.
 for f in ['full_profile_distance','content_distance','configuration_distance','environment_bank_rank_rms']:
  vals=np.sort([p[f] for p in pairs])
  for p in pairs:p[f+'_review_pool_percentile']=float((np.searchsorted(vals,p[f],'left')+np.searchsorted(vals,p[f],'right'))/(2*len(vals)))
 companions={}
 for cid in ids:
  r=nom[cid];cand=[p for p in pairs if cid in [p['capture_a'],p['capture_b']] and p['pattern_a']==r['pattern_id'] and p['pattern_b']==r['pattern_id']];o=[]
  for role in ['joint','a_only','b_only']:
   if role==r['role']: continue
   pp=[p for p in cand if (p['role_b'] if p['capture_a']==cid else p['role_a'])==role]
   for metric in ['environment_bank_rank_rms','full_profile_distance']:
    p=min(pp,key=lambda z:(z[metric],z['capture_a'],z['capture_b']));other=p['capture_b'] if p['capture_a']==cid else p['capture_a']
    o.append(dict(capture_id=other,role=role,reason='smallest '+metric+' among the three reviewed opposite-role options',pair=p))
  companions[str(cid)]=o
 result=dict(schema='human-study-option-distances-v1',complete=True,capture_ids=ids,pair_count=len(pairs),scope='All unordered pairs of63 photograph-reviewed nominees; not national all-pairs and not an optimum or adopted panel.',definitions={'full':'Euclidean full2112 frozen scene scores.','configuration':'Euclidean rotated-back64 configuration coordinates, including mean which cancels in differences.','content':'sqrt(full squared minus configuration squared); preserves original block scaling.','environment':'RMS difference of ten equal-weight field midranks against eligible reference-bank rows. Not all environmental variables, no causal matching.','percentiles':'Descriptive empirical midpercentiles among1953 option pairs only, not national percentiles.'},environment_fields=fields,environment_reference_rows=int(eligible.sum()),context_sha256=sha(OUT/'context/CONTEXT.json'),nominees_sha256=sha(OUT/'BANK_NOMINEES.json'),producer_sha256=sha(Path(__file__)),pairs=pairs,comparison_suggestions=companions,limitations=['Numeric nearness does not establish matching on source, season, retained support, road access or unmeasured environment.','Full, content and configuration blocks have different scales; within-block review-pool percentiles are descriptive only.','This is exploratory site comparison after nomination, not preregistered hypothesis testing or landscape-class certification.'])
 (OUT/'COMPARISONS.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'complete':True,'pairs':len(pairs),'file':str(OUT/'COMPARISONS.json')}))
if __name__=='__main__':
 with threadpool_limits(2):main()
