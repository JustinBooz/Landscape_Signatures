"""Publish an evidence-linked view of the completed direct-token clustering.

The photographs are a fixed intersection with the already-published axis example
sample, not medoids or representative draws from each community.
"""
from pathlib import Path
import html, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
GEOM=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
REPORT=BASE/'campaign_findings_20260927'
OUT=REPORT/'clusters';OUT.mkdir(exist_ok=True)
examples=json.loads((REPORT/'global_axis_pairs/examples/examples.json').read_text())
photo_sample=[s for d in examples for s in d['sides'] if Path(s['photograph']['path']).is_file()]
ids=[s['image']['image_id'] for s in photo_sample]
assert len(ids)==len(set(ids))==320
labels=pq.read_table(GEOM/'cluster_labels_leiden.parquet',columns=['image_id','leiden_sketch2048_atomtoken_exact_k50_gsnn_jaccard_res100_seed0'],filters=[('image_id','in',ids)]).to_pandas()
assert len(labels)==320 and labels.image_id.is_unique
by_id=dict(zip(labels.image_id,labels.iloc[:,1].astype(int)))
med=pd.read_parquet(GEOM/'cluster_medoids_res100.parquet',columns=['cluster_id','cluster_size'])
nuis=pd.read_parquet(GEOM/'cluster_nuisance_control.parquet',columns=['cluster_id','source_dominant','source_purity','nuisance_confounded'])
sweep=pd.read_parquet(BASE/'scale_sweep/columns/leiden_r1.0_s0.parquet',columns=['community','size','best_jaccard_mean','modal_block_share','mean_pairwise_km_sample'])
stats=med.merge(nuis,on='cluster_id',validate='one_to_one').merge(sweep,left_on='cluster_id',right_on='community',validate='one_to_one')
top=stats.nlargest(12,'cluster_size').copy()
assert top.cluster_id.tolist()==list(range(12))
assert (top.cluster_size==top['size']).all()

# The UMAP sample is cluster-stratified, so its proportions are never interpreted
# as corpus proportions. The source table supplies all-corpus sizes instead.
u=pd.read_parquet(GEOM/'umap_sample_250k.parquet',columns=['norm_easting','norm_northing','umap_x','umap_y','leiden_res100'])
plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#111722','axes.facecolor':'#111722','text.color':'#edf3f4','axes.labelcolor':'#d8e5e8','xtick.color':'#b6c7cc','ytick.color':'#b6c7cc'})
palette=plt.cm.tab20(np.linspace(0,.9,12))
def panel(ax,x,y,lab,cid,title):
    ax.scatter(x,y,s=.25,c='#8c9ca8',alpha=.13,rasterized=True,linewidths=0)
    keep=(lab==cid)
    ax.scatter(x[keep],y[keep],s=1.2,color=palette[cid],alpha=.66,rasterized=True,linewidths=0)
    ax.set_title(title,fontsize=12,loc='left',pad=7)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_color('#344454')
    return int(keep.sum())
for r in top.itertuples():
    fig,axs=plt.subplots(1,2,figsize=(8.3,3.9))
    n=panel(axs[0],u.umap_x.to_numpy(),u.umap_y.to_numpy(),u.leiden_res100.to_numpy(),r.cluster_id,'Visual embedding view')
    panel(axs[1],u.norm_easting.to_numpy(),u.norm_northing.to_numpy(),u.leiden_res100.to_numpy(),r.cluster_id,'Where sampled members were photographed')
    fig.suptitle(f'Community {r.cluster_id} · {r.cluster_size:,} images',fontsize=15,x=.05,ha='left')
    fig.text(.05,.015,f'Cluster-stratified diagnostic sample: {n:,} highlighted. Gray: other sampled images. No area or share estimate from this sample.',fontsize=8,color='#a9bcc4')
    fig.subplots_adjust(left=.04,right=.98,top=.86,bottom=.10,wspace=.08)
    fig.savefig(OUT/f'community_{r.cluster_id:02d}.webp',dpi=155,facecolor=fig.get_facecolor())
    plt.close(fig)

ss=json.loads((BASE/'scale_sweep/summary.json').read_text())
records=[]
for key,v in ss['partitions'].items():
    if key.startswith('leiden_r') and key.endswith('_s0'):
        records.append((float(key.split('_')[1][1:]),v['communities_ge100'],v['weighted_source_dominant_share']))
records.sort()
fig,axs=plt.subplots(1,2,figsize=(9.6,3.5))
rr,counts,src=map(np.array,zip(*records))
axs[0].plot(rr,counts,'o-',color='#7ccbb5',lw=2);axs[0].set_xscale('log');axs[0].set_ylabel('Communities with ≥100 images')
axs[1].plot(rr,100*src,'o-',color='#f3a56f',lw=2);axs[1].set_xscale('log');axs[1].set_ylim(0,100);axs[1].set_ylabel('Mean dominant-source share (%)')
for ax in axs:
    ax.set_xlabel('Leiden resolution');ax.grid(alpha=.14);ax.spines[['top','right']].set_visible(False)
fig.suptitle('More partitions as scale changes; capture source remains prominent',x=.07,ha='left',fontsize=15)
fig.tight_layout(rect=(0,0,1,.88));fig.savefig(OUT/'scale.webp',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)

def esc(x):return html.escape(str(x),quote=True)
cards=[];audit=[]
for r in top.itertuples():
    members=[s for s in photo_sample if by_id[s['image']['image_id']]==r.cluster_id]
    members.sort(key=lambda s:(s['direction'],s['target_percentile'],s['label']))
    items=[]
    for s in members[:6]:
        im=s['image'];row=im['original_global_index'];path='../'+Path(s['photograph']['path']).relative_to(REPORT).as_posix()
        items.append(f'<a class="photo" href="{path}"><img loading="lazy" src="{path}" alt="Existing axis example assigned to community {r.cluster_id}"><span>{esc(im["name"])} · {esc(im["source"])} · direction {s["direction"]} {esc(s["label"])}</span></a>')
    cards.append(f'''<article id="c{r.cluster_id}" class="card"><div class="cardhead"><h3>Community {r.cluster_id}</h3><span>{r.cluster_size:,} images · {100*r.cluster_size/15902406:.1f}% of corpus</span></div><img class="map" src="community_{r.cluster_id:02d}.webp" alt="Visual embedding and location sample for community {r.cluster_id}"><div class="facts"><span>Largest source: <b>{esc(r.source_dominant)} {100*r.source_purity:.0f}%</b></span><span>Across-seed best overlap: <b>{r.best_jaccard_mean:.2f}</b></span><span>Most common 5 km block: <b>{100*r.modal_block_share:.0f}%</b></span><span>Mean sampled separation: <b>{r.mean_pairwise_km_sample:.0f} km</b></span></div><div class="photos">{''.join(items)}</div><p class="foot">{len(members)} of the 320 already-published, axis-selected photographs fall in this community. The {min(6,len(members))} shown are sorted by direction and are <b>not</b> representative medoids.</p></article>''')
    audit.append(dict(community=int(r.cluster_id),all_corpus_size=int(r.cluster_size),source_dominant=r.source_dominant,source_share=float(r.source_purity),axis_sample_count=len(members),displayed_rows=[int(s['image']['original_global_index']) for s in members[:6]]))
assert all(a['axis_sample_count']>0 for a in audit)

page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Visual clustering · Swiss Landscape Signatures</title><style>
:root{{--bg:#0f141d;--panel:#19222c;--line:#34424a;--ink:#edf2f4;--muted:#adc0c7;--accent:#82cdbb}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Arial,sans-serif}}a{{color:var(--accent)}}header{{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding:17px 4vw;font-size:13px}}header nav{{display:flex;gap:15px;flex-wrap:wrap}}main{{max-width:1320px;margin:auto;padding:35px 22px 100px}}h1,h2,h3{{font-family:Georgia,serif;font-weight:400;line-height:1.14}}h1{{font-size:clamp(42px,5vw,68px);margin:12px 0}}h2{{font-size:clamp(28px,3vw,39px)}}p{{max-width:920px;color:var(--muted)}}.lead{{font-size:20px}}.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:.14em;color:var(--accent)}}.note{{background:#192b31;border-left:3px solid var(--accent);padding:17px 20px;margin:25px 0;max-width:1050px}}.note p{{margin:0}}.overview{{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:22px;align-items:center;margin:28px 0 40px}}.overview img{{max-width:100%;background:var(--panel);border:1px solid var(--line)}}.summary{{background:var(--panel);padding:20px;border:1px solid var(--line)}}.summary p{{margin:10px 0;font-size:14px}}.tabs{{display:flex;gap:8px;flex-wrap:wrap;margin:20px 0 28px}}.tabs a{{border:1px solid var(--line);padding:7px 12px;text-decoration:none;font-size:13px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}}.card{{background:var(--panel);border:1px solid var(--line);padding:17px;scroll-margin-top:20px}}.cardhead{{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}}.cardhead h3{{font-size:26px;margin:0 0 12px}}.cardhead span{{font-size:13px;color:var(--muted)}}.map{{width:100%;display:block}}.facts{{display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;margin:14px 0;font-size:12px;color:var(--muted)}}.facts b{{color:var(--ink)}}.photos{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}}.photo{{text-decoration:none;color:var(--muted);font-size:11px;line-height:1.3}}.photo img{{width:100%;aspect-ratio:1;object-fit:cover;display:block;background:#111b20}}.photo span{{display:block;padding:4px 0}}.foot{{font-size:12px;margin:14px 0 0}}.sources{{padding:35px 0;border-top:1px solid var(--line);margin-top:45px;font-size:13px}}@media(max-width:800px){{.grid,.overview{{grid-template-columns:1fr}}.photos{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><header><span>Swiss Landscape Signatures · Research synthesis</span><nav><a href="../index.html">Findings</a><a href="../methods.html">Methods</a><a href="../../axis_overlay_v1style_20260928/index.html">Axis maps</a><a href="../../spatial_regions_r1024/index.html">National regions</a><a href="../../spatial_regions_city_core_v2_20260928/atlas_public_50m/index.html">City regions</a></nav></header><main><p class="eyebrow">Whole-corpus visual clustering</p><h1>What groups together in the image graph?</h1><p class="lead">These are communities of photographs with similar retained exterior patch patterns. Their members may be far apart geographically. The first twelve communities are shown because they contain the most images in the registered resolution-1.0 graph partition.</p><div class="note"><p><b>How to read this page:</b> color marks one community on a visual embedding plot and a location plot. The plot uses a cluster-stratified diagnostic sample, so its point density does not estimate population share. Corpus sizes and source shares below come from all 15,902,406 eligible images. The photographs are exact existing atlas examples assigned to each community, selected originally for axis scores; they illustrate membership but are not representative samples or cluster names.</p></div><div class="overview"><img src="scale.webp" alt="Leiden community counts rise smoothly as resolution changes while source dominance remains high"><div class="summary"><h2>What the checks say</h2><p><b>Graph communities:</b> at resolution 1.0, 924 groups of at least 100 images hold 96.5% of the corpus.</p><p><b>No preferred scale:</b> 13 resolutions show smooth changes, rather than a stable plateau.</p><p><b>Density clustering:</b> its main mode contains 80–100% of the corpus; its fine modes leave 86–93% unassigned.</p><p><b>Centroid and mixture checks:</b> k-means matches Leiden weakly (ARI 0.039); soft mixtures also disagree (ARI 0.026–0.060).</p><p><b>Capture source:</b> it dominates many graph communities. Across communities with at least 100 images, the median source share is about 97% in the nuisance check.</p><p><b>Interpretation:</b> these are useful visual partitions, not certified discrete landscape signatures. Geographic regions are mapped separately.</p></div></div><div class="tabs">{''.join(f'<a href="#c{i}">Community {i}</a>' for i in range(12))}</div><div class="grid">{''.join(cards)}</div><section class="sources"><h2>Scope and provenance</h2><p>Leiden labels: exact sparse-token top-50 shared-neighbor graph, resolution 1.0, seed 0, bounded CPU run. Community sizes, capture-source diagnostics, geography and stability read the registered full-corpus result tables. The two scatter plots use the saved 250,000-image stratified UMAP diagnostic. UMAP is a visualization, not the geometry or a test. The pictured photographs are joined by immutable image ID from the published axis-example set to the full-corpus community labels. <a href="cluster_receipt.json">Download this page's selection receipt</a>.</p><p><a href="../../spatial_regions_r1024/index.html">Explore the national geographic regionalizations →</a> · <a href="../../spatial_regions_city_core_v2_20260928/atlas_public_50m/index.html">Explore cities →</a></p></section></main></body></html>'''
(OUT/'index.html').write_text(page)
(OUT/'cluster_receipt.json').write_text(json.dumps(dict(selection='Largest twelve resolution-1.0 seed-0 CPU Leiden groups by full-corpus size; photographs are intersection with the existing 320 fixed axis examples, sorted by direction/percentile/label',population=15902406,figure_sample='Saved cluster-stratified UMAP 250k; not population-proportional',clusters=audit),indent=2))
print(json.dumps(dict(page=str(OUT/'index.html'),clusters=len(audit),photographs=sum(min(6,a['axis_sample_count']) for a in audit)),indent=2))
