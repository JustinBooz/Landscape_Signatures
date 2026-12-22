"""Observed neighborhood evidence; no new axis fitting or replacement nominations.
Radii are sensitivity probes, not place boundaries. Parent-balanced and local
capture-density-balanced summaries are reported separately, not a certification.
"""
from pathlib import Path
import json, hashlib, html
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from field_location_atlas_20261001 import DEFAULT_OUT as O, save

def quantile(x,w,q):
    order=np.argsort(x);x=x[order];w=w[order]
    return float(np.interp(q,np.cumsum(w)/w.sum(),x))

def main():
    cfg=json.loads((O/'configuration.json').read_text());axes=cfg['axes']
    sites=pd.read_parquet(O/'candidate_parents.parquet')
    selections=pd.read_parquet(O/'anchor_selections.parquet')
    limits=pd.read_parquet(O/'all_axis_evidence.parquet').set_index('direction')
    checkpoint=O/'neighborhood_observations.parquet'
    if not checkpoint.exists():
        tree=cKDTree(sites[['lv95_easting','lv95_northing']].to_numpy());chunks=[];seen=0
        site_axes=[int(selections[selections.parent_key==r.parent_key].iloc[0].direction) for r in sites.itertuples()]
        for batch in pq.ParquetFile(O/'panoramic_view_frame.parquet').iter_batches(batch_size=100000):
            f=batch.to_pandas();xy=f[['lv95_easting','lv95_northing']].to_numpy()
            hits=tree.query_ball_point(xy,1000,workers=4)
            source=f.source.to_numpy();pano=f.pano_id.astype(str).to_numpy();scores={a:f[f'd{a}'].to_numpy() for a in axes}
            for j,si in enumerate(hits):
                for k in si:
                    a=site_axes[k]
                    chunks.append((k,('mapillary' if str(source[j]).startswith('mapillary') else source[j])+':'+pano[j],source[j],xy[j,0],xy[j,1],float(scores[a][j])))
            seen+=len(f);print('Scanned',seen,'nearby view records',len(chunks),flush=True)
        pd.DataFrame(chunks,columns=['site_index','parent_key','source','e','n','score']).to_parquet(checkpoint,index=False)
    obs=pd.read_parquet(checkpoint);results=[]
    for k,f in obs.groupby('site_index',sort=True):
        site=sites.iloc[int(k)];sel=selections[selections.parent_key==site.parent_key].iloc[0];a=int(sel.direction);lim=limits.loc[a]
        f=f.copy();f['low']=(f.score<=lim.q10).astype(float);f['middle']=((f.score>=lim.q25)&(f.score<=lim.q75)).astype(float);f['high']=(f.score>=lim.q90).astype(float)
        p=f.groupby('parent_key').agg(e=('e','median'),n=('n','median'),score=('score','median'),low=('low','mean'),middle=('middle','mean'),high=('high','mean'),view_min=('score','min'),view_max=('score','max'),views=('score','size'),source=('source','first')).reset_index()
        p=p[p.parent_key!=site.parent_key].copy() # corroboration must exclude nominated capture
        dist=np.hypot(p.e-site.lv95_easting,p.n-site.lv95_northing)
        for radius in [50,100,250,500,1000]:
            q=p[dist<=radius].copy();base=dict(site_id=site.site_id,direction=a,role=sel.role,radius_m=radius,parents=len(q),distinct_coordinates=len(q[['e','n']].drop_duplicates()),sources=q.source.nunique())
            if not len(q):results.append(base);continue
            xy=q[['e','n']].to_numpy();t=cKDTree(xy)
            for bandwidth in [0,10,25,50]:
                # Reciprocal local capture counts reduce dense routes; this is NOT sequence independence.
                w=np.ones(len(q)) if bandwidth==0 else 1/t.query_ball_point(xy,bandwidth,return_length=True)
                x=q.score.to_numpy();r=base.copy();r.update(density_bandwidth_m=bandwidth,effective_weight_support=float(w.sum()**2/(w@w)),median=quantile(x,w,.5),q25=quantile(x,w,.25),q75=quantile(x,w,.75),low_view_fraction=float(np.average(q.low,weights=w)),middle_view_fraction=float(np.average(q.middle,weights=w)),high_view_fraction=float(np.average(q.high,weights=w)),mean_directional_range=float(np.average(q.view_max-q.view_min,weights=w)))
                r['target_band_fraction']=r[str(sel.role)+'_view_fraction'];results.append(r)
    save(O,'neighborhood_support.json',results)
    pd.DataFrame(results).to_parquet(O/'neighborhood_support.parquet',index=False)
    explanation='Nearby observations exclude the nominated parent panorama. Each parent contributes its median score and the fractions of its recorded views in each band. Radii 50–1,000 m are sensitivity probes, not inferred place boundaries. Density balancing uses reciprocal capture counts within 10, 25 or 50 m; 0 means equal parent weights. It limits dense-route dominance but does not establish sequence, date or source independence. Effective weight support is not an independent sample size. Missing observations are missing evidence, not rejection. Intermediate medians may hide opposing views: inspect all three fractions and directional range. Historical capture conditions may differ.'
    from bs4 import BeautifulSoup
    for site in sites.itertuples():
        rows=[r for r in results if r['site_id']==site.site_id];body='<aside id="neighborhood-evidence"><h2>Observed neighborhood support</h2><p>'+explanation+'</p><p><a href="../neighborhood_support.parquet">All numerical results and weighting sensitivities</a></p><table><tr><th>Radius</th><th>Other parents / coordinates</th><th>Weighting radius</th><th>Median [Q25, Q75]</th><th>Low / middle / high view fractions</th></tr>'
        for r in rows:
            if 'median' not in r:body+=f'<tr><td>{r["radius_m"]} m</td><td>0</td><td colspan="3">No corroborating scored panorama</td></tr>';continue
            body+=f'<tr><td>{r["radius_m"]} m</td><td>{r["parents"]} / {r["distinct_coordinates"]}</td><td>{r["density_bandwidth_m"]} m</td><td>{r["median"]:+.3f} [{r["q25"]:+.3f}, {r["q75"]:+.3f}]</td><td>{r["low_view_fraction"]:.0%} / {r["middle_view_fraction"]:.0%} / {r["high_view_fraction"]:.0%}</td></tr>'
        body+='</table></aside>';(O/'neighborhood_fragments').mkdir(exist_ok=True);(O/'neighborhood_fragments'/f'{site.site_id}.html').write_text(body);path=O/'sites'/f'{site.site_id}.html';soup=BeautifulSoup(path.read_text(),'html.parser');old=soup.find(id='neighborhood-evidence')
        if old:old.decompose()
        soup.find('main').append(BeautifulSoup(body,'html.parser'));path.write_text(str(soup))
    for path in [O/'index.html', *O.glob('axis_d*.html')]:
        text=path.read_text().replace('Photo-based nominations: neighborhood support has not yet been computed.', 'Photo-based nominations: open each location for measured neighborhood support across five spatial scales. Rankings remain unchanged; capture independence is not established.')
        path.write_text(text)
    save(O,'neighborhood_complete.json',dict(complete=True,sites=len(sites),nearby_view_records=len(obs),radii_m=[50,100,250,500,1000],density_bandwidths_m=[0,10,25,50],sequence_independence='not established',ranking='unchanged; evidence only',selection_sha256=hashlib.sha256((O/'selection_before_retrieval.json').read_bytes()).hexdigest()))
    print('Neighborhood evidence complete',flush=True)
if __name__=='__main__':main()
