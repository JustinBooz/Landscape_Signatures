from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--graph',required=True);p.add_argument('--out',required=True);p.add_argument('--population-label',default='Development panorama metadata');a=p.parse_args()
 run=Path(a.run);out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
 m=json.loads((run/'manifest.json').read_text());ats=pd.read_parquet(run/'attachments.parquet');s=pd.read_parquet(run/'scale_support.parquet');targets=pd.read_parquet(run/'targets.parquet');sites=pd.read_parquet(run/'sites.parquet')
 primary=ats[ats.arm.eq('primary_public_10m')];core=primary[primary.core]
 z=s[s.arm.eq('primary_public_10m')&s.population.eq('arm_attached')&s.target_status.eq('matched')]
 agg=[]
 for radius,g in z.groupby('scale_m'):
  agg.append({'radius_m':int(radius),'matched_targets':len(g),'network_median':float(g.network_site_count.median()),'network_q25':float(g.network_site_count.quantile(.25)),'network_q75':float(g.network_site_count.quantile(.75)),'euclidean_median':float(g.euclidean_site_count.median()),'euclidean_q25':float(g.euclidean_site_count.quantile(.25)),'euclidean_q75':float(g.euclidean_site_count.quantile(.75)),'jaccard_median':float(g.jaccard.median()) if g.jaccard.notna().any() else None,'targets_with_network_support':int(g.network_site_count.gt(0).sum()),'median_cross_provider_sites':float(g.network_cross_provider_sites.median())})
 # Independent accounting from saved sparse pairs, no graph rerun.
 pairs=pd.read_parquet(run/'sparse_pairs.parquet');q=pairs[pairs.arm.eq('primary_public_10m')]
 by_target=dict(tuple(q.groupby('target_site_id',sort=False)))
 for row in z.itertuples():
  g=by_target.get(row.target_site_id,q.iloc[:0])
  e=set(g.loc[g.euclidean_m.le(row.scale_m),'contributor_site_id']);n=set(g.loc[g.network_m.le(row.scale_m),'contributor_site_id'])
  assert len(e)==row.euclidean_site_count and len(n)==row.network_site_count
  assert len(e&n)==row.intersection_count and len(e|n)==row.union_count
  assert row.target_site_id not in e|n
  j=len(e&n)/len(e|n) if e|n else np.nan
  assert (np.isnan(j) and pd.isna(row.jaccard)) or abs(j-row.jaccard)<1e-12
 fig,(ax,bx)=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.15,1]})
 bounds=(2582947.325446364,1218153.5603120516,2587947.325446364,1223153.5603120516)
 features=json.loads((Path(a.graph)/'edges.geojson').read_text())['features'];lines={'explicit':[],'inferred':[]}
 for f in features:
  c=f['properties']['classification'];xy=np.asarray(f['geometry']['coordinates'])[:,:2]
  if c in lines and xy[:,0].max()>=bounds[0] and xy[:,0].min()<=bounds[2] and xy[:,1].max()>=bounds[1] and xy[:,1].min()<=bounds[3]:lines[c].append(xy/1000)
 for c,color,lw in [('inferred','#c7c7c7',.45),('explicit','#4b9f90',.65)]:ax.add_collection(LineCollection(lines[c],colors=color,linewidths=lw,alpha=.7))
 for status,color in [('matched','#17365d'),('ambiguous','#d68421'),('unmatched','#b73434')]:
  g=core[core.status.eq(status)];ax.scatter(g.x/1000,g.y/1000,s=5,color=color,label=f'{status}: {len(g):,}',alpha=.7,zorder=3)
 ax.scatter(targets.x/1000,targets.y/1000,s=25,facecolors='none',edgecolors='black',linewidths=.5,label='128 coverage targets',zorder=4)
 ax.set(xlim=(bounds[0]/1000,bounds[2]/1000),ylim=(bounds[1]/1000,bounds[3]/1000),xlabel='LV95 easting (km)',ylabel='LV95 northing (km)',title='Biel core: mapped network and panorama attachment');ax.set_aspect('equal');ax.legend(fontsize=8,loc='upper left',framealpha=.9)
 ag=pd.DataFrame(agg)
 for label,key,color in [('Straight-line','euclidean','#7b6cad'),('Pedestrian network','network','#007f73')]:
  bx.plot(ag.radius_m,ag[key+'_median'],color=color,label=label,marker='o',ms=3)
  bx.fill_between(ag.radius_m,ag[key+'_q25'],ag[key+'_q75'],color=color,alpha=.12)
 bx.set_xscale('log');bx.set_yscale('symlog',linthresh=1);bx.set_ylim(bottom=0);bx.set(xlabel='Context radius (metres)',ylabel='Other exact panorama positions',title='Coverage-panel context: median and middle 50%');bx.legend(fontsize=9);bx.grid(alpha=.2)
 fig.suptitle('Pedestrian context feasibility | '+a.population_label,fontsize=13)
 fig.text(.5,.015,'Support diagnostics only. Access/mapping and coordinate uncertainty remain. No representation effect or walking-flow inference.\n© OpenStreetMap contributors / Geofabrik, snapshot 29 Dec 2026. Viewsheds deferred.',ha='center',fontsize=8)
 fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(out/'pedestrian_support.png',dpi=170);plt.close(fig)
 result={'population':m['population'],'core_primary_attachment_counts':core.status.value_counts().to_dict(),'primary_target_status_counts':m['arms']['primary_public_10m']['target_status_counts'],'scales':agg,'independent_saved_pair_accounting':{'status':'pass','target_scale_rows':len(z),'scope':'primary arm-attached pool count, overlap, self-exclusion and Jaccard replay'},'run_dir':str(run),'figure':str(out/'pedestrian_support.png')}
 (out/'support_summary.json').write_text(json.dumps(result,indent=2)+'\n');ag.to_csv(out/'support_by_scale.csv',index=False);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
