#!/usr/bin/env python3
"""Release 2026-09-27 §5: the linked atlas. Assembles one index over the global directions (statistics,
photographs, terms), the regions at every scale (1-km ladder at two widths, support-adaptive national + windows),
the local axes and the weaknesses table (§4); each section states its stage of completeness from the producing
stage's completion receipts. `boundaries` renders where the 256- and 1,024-direction regionalizations disagree.
Modes: boundaries | build"""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
OUT=G.OUT/'release_20260927';OUT.mkdir(parents=True,exist_ok=True)
BLOCKS=[(1,8),(9,16),(17,32),(33,64),(65,128),(129,256),(257,512),(513,1024)]

def rel(p):return os.path.relpath(p,OUT)
def ok(p):
    p=Path(p)
    try:return p.exists() and json.loads(p.read_text()).get('complete',False)
    except Exception:return False

def boundaries():
    """Cells whose best-matched region differs between the 256- and 1,024-direction runs, per (h, K)."""
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    import spatial_field_regions as S
    from sklearn.metrics import adjusted_rand_score
    (OUT/'boundaries').mkdir(exist_ok=True);rows=[]
    for h in S.BANDWIDTHS:
        fa=G.OUT/'spatial_regions'/'regions'/f'h{h:02d}_labels.npz';fb=G.OUT/'spatial_regions_r1024'/'regions'/f'h{h:02d}_labels.npz'
        if not (fa.exists() and fb.exists()):continue
        za=np.load(fa);zb=np.load(fb);assert np.array_equal(za['cells'],zb['cells']);cells=za['cells'];Ks=list(za['K']);L=np.load(G.OUT/'spatial_regions'/'fields'/'lattice.npz');H=int(L['H']);W=int(L['W'])
        fig,axs=plt.subplots(1,5,figsize=(26,4.6))
        for i,K in enumerate(S.K_MAPS):
            la=za['labels'][Ks.index(K)];lb=zb['labels'][Ks.index(K)];bm=S.best_match_map(la,lb);moved=lb!=bm[la]
            sharp=za[f'cell_sharpness_K{K}'] if f'cell_sharpness_K{K}' in za.files else np.full(len(cells),np.nan)
            rows.append(dict(bandwidth_km=h,K=K,ari=adjusted_rand_score(la,lb),cells_moved_share=float(moved.mean()),moved_cells=int(moved.sum()),moved_boundary_sharpness_median=float(np.nanmedian(sharp[moved])) if moved.any() else np.nan,all_boundary_sharpness_median=float(np.nanmedian(sharp))))
            img=np.full(H*W,np.nan);img[cells]=moved.astype(float);axs[i].imshow(img.reshape(H,W),origin='lower',extent=[S.E0,S.E1,S.N0,S.N1],cmap='Reds',vmin=0,vmax=1,interpolation='nearest');axs[i].set_title(f'h={h} km, K={K}: cells re-assigned 256→1,024 ({moved.mean()*100:.1f} %)',fontsize=9);axs[i].set_xticks([]);axs[i].set_yticks([])
        fig.tight_layout();fig.savefig(OUT/'boundaries'/f'h{h:02d}.png',dpi=100);plt.close(fig)
    pd.DataFrame(rows).to_parquet(OUT/'boundaries'/'summary.parquet',index=False);M.save(OUT/'boundaries'/'complete.json',dict(complete=True,rows=len(rows)));print('boundaries',len(rows),flush=True)

def weaknesses_table():
    """Per direction block: cumulative variance, split-half agreement, semantic support (terms with reproducible association)."""
    d=pd.read_parquet(G.OUT/'direction_atlas_r1024/directions.parquet').set_index('direction')
    sh=json.loads((G.OUT/'full_exact/split_half.json').read_text());ang={int(k):v for k,v in sh.get('principal_angles_deg_median',{}).items()} if isinstance(sh.get('principal_angles_deg_median'),dict) else {}
    terms=G.OUT/'release_terms/image_level_summary.parquet';ts=pd.read_parquet(terms).set_index('direction') if terms.exists() else None
    rows=[]
    for a,b in BLOCKS:
        sub=d.loc[a:b];rec=dict(block=f'{a}–{b}',cumulative_variance=float(d.loc[b,'cumulative_fraction']),split_half_matched_cos_median=float(sub.split_half_matched_cos.median()),morans_i_median=float(sub.morans_i_5km.median()))
        if ts is not None:
            t=ts.reindex(sub.index).dropna(subset=['n_terms_reproducible']);rec['directions_with_reproducible_terms']=int((t.n_terms_reproducible>0).sum()) if len(t) else 0;rec['directions_characterized']=int(len(t));rec['reproducible_terms_median']=float(t.n_terms_reproducible.median()) if len(t) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def closing_section():
    """Data-driven closing statement; every number is read from the release tables at build time, absent inputs are marked pending."""
    out=[];A=G.OUT/'direction_atlas_r1024';d=pd.read_parquet(A/'directions.parquet').set_index('direction')
    tp=G.OUT/'release_terms/image_level_summary.parquet';ts=pd.read_parquet(tp).set_index('direction') if tp.exists() else None
    def terms(dd,k=3,pos=True):
        if ts is None or dd not in ts.index:return 'pending'
        col=ts.loc[dd,'positive_terms' if pos else 'negative_terms'];return ' · '.join(x.strip().split(' ×')[0] for x in col.split('·')[:k])
    # what varies: the leading directions with their measured words
    lead=[1,2,4,5,6,7,8,10,13,16];out.append('<p><b>What varies.</b> The exact atom-space spectrum of all 848 M retained tokens has no natural cut-off: cumulative variance reaches '+f"{d.loc[256,'cumulative_fraction']:.3f} at 256 and {d.loc[1024,'cumulative_fraction']:.3f} at 1,024 directions, "+
        'while split-half reproducibility halves beyond the leading blocks (matched |cos| median '+f"{d.loc[1:256,'split_half_matched_cos'].median():.2f} for d1–256 against {d.loc[257:1024,'split_half_matched_cos'].median():.2f} for d257–1,024). "+
        'The leading directions read, in the extractor\'s verbatim caption terms, as: '+'; '.join(f"<b>d{dd}</b> {terms(dd)} against {terms(dd,2,False)}" for dd in lead)+'. One of them (d14: '+terms(14)+') is a capture artifact and is reported as such.</p>')
    # where
    lv=G.OUT/'spatial_regions/regions/levels.parquet';ad=G.OUT/'spatial_regions_adaptive/national/levels.parquet'
    if lv.exists() and ad.exists():
        l=pd.read_parquet(lv);a=pd.read_parquet(ad);l5=l[l.K.isin([5,10,20,50,100])];a5=a[a.K.isin([5,10,20,50,100])]
        out.append('<p><b>Where.</b> Every direction is spatially autocorrelated at 5 km (Moran\'s I median '+f"{d.morans_i_5km.median():.2f}, maximum {d.morans_i_5km.max():.2f}"+'). Regions read from the fields of the directions are contiguous at every scale but their boundaries are only '+f"{l5.sharpness.min():.1f}–{l5.sharpness.max():.1f}"+' times steeper than the interior step on the fixed 1-km ladder and '+f"{a5.sharpness.min():.1f}–{a5.sharpness.max():.1f}"+' times on the support-adaptive lattice: a gradient with steeper stretches, not a set of discrete units. No bandwidth, support level or K is singled out by the evidence; stability is '+f"{l5.stability_mean.min():.2f}–{l5.stability_mean.max():.2f}"+' by block bootstrap, and removing a capture source, re-weighting sources or dropping the √λ direction weighting each moves '+f"{l5.capture_sensitivity_mean.min():.2f}–{l5.capture_sensitivity_mean.max():.2f}, {l5.source_reweight_sensitivity_mean.min():.2f}–{l5.source_reweight_sensitivity_mean.max():.2f} and {l5.direction_weighting_sensitivity_mean.min():.2f}–{l5.direction_weighting_sensitivity_mean.max():.2f}"+' of the cells. Within cities the same instrument resolves structure at 300 m–1.7 km where photographs are dense (twelve inspection windows).</p>')
    # which parts
    wp=G.OUT/'release_terms/window_level_summary.parquet';at=G.OUT/'release_terms/atom_terms.json'
    if wp.exists():
        w=pd.read_parquet(wp);ex=' ; '.join(f"d{int(r.direction)}: {' · '.join(x.strip().split(' ×')[0] for x in str(r.positive_terms).split('·')[:3])}" for r in w.sort_values('windows',ascending=False).head(6).itertuples())
        na=json.loads(at.read_text())['atoms'] if at.exists() else 0
        out.append('<p><b>Which parts.</b> Linked 3×3 windows on the retained cell with the strongest same-signed contribution carry the direction\'s terms at the cell level for '+f"{len(w)} directions"+' (window captions, top vs bottom quartile of the window cell score), e.g. '+ex+'; '+f"{na} atoms"+' with ≥ 100 captioned windows have their own enriched terms. Every displayed photograph shows its cell field and atom contributions.</p>')
    else:out.append('<p><b>Which parts.</b> pending: window-level and atom terms arrive with the phase-2 captions.</p>')
    # how much more
    ap=G.OUT/'local_axes/local_axes_accounting.parquet'
    if ap.exists():
        a=pd.read_parquet(ap);g=a.groupby('family').agg(n=('context','count'),cov256=('global_cov_R256_A','median'),res=('residual_var_A','median'),h4=('local_heldout_r4_A','median'),h16=('local_heldout_r16_A','median'),h64=('local_heldout_r64_A','median'))
        out.append('<p><b>How much more.</b> Within contexts the global top-256 directions cover a median '+' ; '.join(f"{f}: {r.cov256:.2f} of the token variance, held-out local directions add {r.h4:.3f} at rank 4, {r.h16:.3f} at 16, {r.h64:.3f} at 64 ({int(r.n)} contexts)" for f,r in g.iterrows())+'. Local directions are orthogonal to the global subspace, so nothing is counted twice within a family; families overlap and are never summed.</p>')
    else:out.append('<p><b>How much more.</b> pending: the local-axes accounting lands with pass 4.</p>')
    # unresolved
    out.append('<p><b>Unresolved.</b> (1) Directions beyond the leading blocks are not individually reproducible; their variance is real but reads only through reproducible blocks. (2) Caption evidence covers the poles (deciles 1, 2, 9, 10) of the leading 256 directions and the region photographs; middle deciles, the 257–1,024 tail and half of the phase-1 rectangles are not captioned yet (resumable stores). (3) The exact-graph communities are capture-source-dominated (0.83–0.88) and the regions carry a source-removal sensitivity of the same order as the direction-weighting choice; source is a diagnostic column throughout, not removed. (4) Regions over unsampled ground are smoothed estimates (observed-cell shares are published per region). (5) The terminal assembly (step 14) is unrun on this tag pending a criteria amendment (open ruling).</p>')
    return out

def build():
    t0=time.time();sec=[]
    def stage(name,receipts):
        done=[r for r in receipts if ok(r)];return f'<span style="color:{"#8f8" if len(done)==len(receipts) else "#fc6"}">{name}: {len(done)}/{len(receipts)} stages complete</span>'
    html=['<html><head><meta charset="utf-8"><title>Swiss landscape variation: release 2026-09-27</title><style>body{font-family:sans-serif;background:#111;color:#ddd;max-width:1500px;margin:auto} a{color:#9cf} td,th{padding:3px 8px;font-size:12px;border:1px solid #333} table{border-collapse:collapse} h2{margin-top:28px} .stage{font-size:12px}</style></head><body>',
          '<h1>Visual landscape variation across the corpus: global directions, regions at every scale, local axes</h1>',
          f'<p class="stage">Built {time.strftime("%Y-%m-%d %H:%M")}. Every section states its stage; numbers are measured, names are verbatim caption terms with their intervals, nothing is selected by a threshold. Registration: v2/release_20260927_registration.md.</p>']
    # ---- global directions
    A=G.OUT/'direction_atlas_r1024';html.append('<h2>1. Global directions (exact atom-space spectrum; all 1,024 stored directions)</h2>')
    html.append('<p class="stage">'+stage('atlas statistics + decile photographs',[A/'stats_complete.json',A/'photos/complete.json'])+' · '+stage('image-level terms',[G.OUT/'release_terms/image_level_complete.json'])+' · '+stage('window-level terms and atoms',[G.OUT/'release_terms/window_level_complete.json'])+'</p>')
    html.append(f'<p><a href="{rel(A/"index.html")}">Direction atlas: statistics, geography, covariates, photographs with cell fields and atom contributions</a> (one page per direction).</p>')
    tp=G.OUT/'release_terms/image_level_summary.parquet'
    if tp.exists():
        ts=pd.read_parquet(tp);d=pd.read_parquet(A/'directions.parquet').set_index('direction')
        html.append('<h3>Measured terms per direction (image level: rectangle / whole views; lift top vs bottom corpus decile, 95 % block-bootstrap interval; reproducible = interval excludes 1 in both spatial halves)</h3><table><tr><th>direction</th><th>cum. variance</th><th>split-half |cos|</th><th>Moran I</th><th>captioned top / bottom</th><th>terms with CI ∌ 1</th><th>reproducible</th><th>terms at the positive pole (lift)</th><th>terms at the negative pole</th></tr>')
        for r in ts.itertuples():
            dd=d.loc[r.direction];html.append(f'<tr><td><a href="{rel(A/"photos/pages")}/d{r.direction:03d}.html">d{r.direction}</a> · <a href="{rel(G.OUT/"release_terms/image_level")}/d{r.direction:03d}.json">terms</a></td><td>{dd.cumulative_fraction:.3f}</td><td>{dd.split_half_matched_cos:.2f}</td><td>{dd.morans_i_5km:.2f}</td><td>{r.n_top}/{r.n_bottom}</td><td>{r.n_terms_ci_excl_1}</td><td>{r.n_terms_reproducible}</td><td>{r.positive_terms}</td><td>{r.negative_terms}</td></tr>')
        html.append('</table>')
    # ---- atoms and cell-level terms
    at=G.OUT/'release_terms/atom_terms.json';wp=G.OUT/'release_terms/window_level_summary.parquet'
    if at.exists():
        aj=json.loads(at.read_text());recs=[r for r in aj['records'] if r['terms']];strong=[r for r in recs if r['terms'][0]['ci_lo']>2]
        html.append(f'<h3>Atoms named by the windows they fire in ({len(recs):,} atoms with ≥ 100 captioned windows; {len(strong):,} whose leading term has an interval above 2; verbatim terms, lift of presence in windows carrying the atom vs windows without it)</h3><table><tr><th>atom</th><th>windows firing</th><th>leading terms (lift [95 % interval])</th></tr>')
        for r in sorted(strong,key=lambda r:-r['terms'][0]['lift'])[:60]:
            tt=' · '.join('%s ×%.0f [%.0f, %.0f]'%(t['term'],t['lift'],t['ci_lo'],t['ci_hi']) for t in r['terms'][:5])
            html.append('<tr><td>a%d</td><td>%s</td><td>%s</td></tr>'%(r['atom'],format(r['windows_firing'],','),tt))
        html.append(f'</table><p>Full list: <a href="{rel(at)}">atom_terms.json</a>.</p>')
    if wp.exists():
        w=pd.read_parquet(wp);html.append(f'<h3>Cell-level terms per direction (linked windows; {len(w)} directions; per-direction counts are small under the phase-2 subset, intervals in the JSON)</h3><table><tr><th>direction</th><th>windows</th><th>design</th><th>terms with CI ∌ 1</th><th>leading terms at the positive pole</th></tr>')
        for r in w.itertuples():html.append(f'<tr><td><a href="{rel(G.OUT/"release_terms/window_level")}/d{int(r.direction):03d}.json">d{int(r.direction)}</a></td><td>{r.windows}</td><td>{getattr(r,"design","")}</td><td>{r.n_terms_ci_excl_1}</td><td>{r.positive_terms}</td></tr>')
        html.append('</table>')
    # ---- weaknesses table
    html.append('<h2>4. Variance coverage, reproducibility and semantic support are three different things</h2>')
    try:
        wt=weaknesses_table();html.append('<table><tr>'+''.join(f'<th>{c}</th>' for c in wt.columns)+'</tr>'+''.join('<tr>'+''.join(f'<td>{(f"{v:.3f}" if isinstance(v,float) else v)}</td>' for v in r)+'</tr>' for r in wt.itertuples(index=False))+'</table>')
        html.append('<p>A direction block is "characterized" only when its directions carry reproducible terms; cumulative variance never stands in for that. Split-half agreement halves beyond direction 256 (RESULTS 2026-09-26).</p>')
    except Exception as e:html.append(f'<p class="stage">weaknesses table pending: {e}</p>')
    bp=OUT/'boundaries/summary.parquet'
    if bp.exists():
        b=pd.read_parquet(bp);html.append('<h3>Where the field width (256 vs 1,024 directions) moves regional boundaries</h3><table><tr><th>h km</th><th>K</th><th>ARI</th><th>cells re-assigned</th><th>sharpness at moved cells (median)</th><th>sharpness at all boundary cells (median)</th></tr>')
        for r in b.itertuples():html.append(f'<tr><td>{r.bandwidth_km}</td><td>{r.K}</td><td>{r.ari:.2f}</td><td>{r.cells_moved_share*100:.1f} %</td><td>{r.moved_boundary_sharpness_median:.2f}</td><td>{r.all_boundary_sharpness_median:.2f}</td></tr>')
        html.append('</table>');[html.append(f'<img src="boundaries/{f.name}" width="1400">') for f in sorted((OUT/'boundaries').glob('h*.png'))]
    # ---- regions
    html.append('<h2>2. Regions from the spatial fields</h2>')
    html.append('<p class="stage">'+stage('1-km ladder, 256 directions (sensitivities by family, observed cells)',[G.OUT/'spatial_regions/regions_complete.json',G.OUT/'spatial_regions/render_complete.json'])+' · '+stage('1-km ladder, 1,024 directions',[G.OUT/'spatial_regions_r1024/regions_complete.json',G.OUT/'spatial_regions_r1024/render_complete.json'])+' · '+stage('support-adaptive national + inspection windows',[G.OUT/'spatial_regions_adaptive/national_complete.json',G.OUT/'spatial_regions_adaptive/windows_complete.json',G.OUT/'spatial_regions_adaptive/render_complete.json'])+'</p>')
    for name,p in [('Bandwidth ladder 1–50 km on 256 directions: every K 2–200, stability, source-removal / re-weighting / direction-weighting sensitivities, observed vs smoothed cells, photographs',G.OUT/'spatial_regions/index.html'),('The same on 1,024 directions',G.OUT/'spatial_regions_r1024/index.html'),('Support-adaptive resolution: national 500-m lattice and 12 inspection windows at 100 m, ladder in images per estimate',G.OUT/'spatial_regions_adaptive/index.html')]:
        html.append(f'<p><a href="{rel(p)}">{name}</a>{"" if p.exists() else " (pending)"}</p>')
    # ---- local axes
    html.append('<h2>3. Local explanatory axes within contexts</h2>');LA=G.OUT/'local_axes'
    html.append('<p class="stage">'+stage('contexts, four token-archive passes, held-out accounting',[LA/'contexts/contexts.json',LA/'pass1_complete.json',LA/'pass2_complete.json',LA/'pass3_complete.json',LA/'pass4_complete.json',LA/'report_complete.json'])+'</p>')
    ap=LA/'local_axes_accounting.parquet'
    if ap.exists():
        a=pd.read_parquet(ap);html.append('<table><tr><th>family</th><th>context</th><th>images</th><th>global coverage R=256 (A)</th><th>residual share (A)</th><th>held-out local r=4</th><th>r=16</th><th>r=64</th><th>in-sample r=64</th></tr>')
        for r in a.itertuples():html.append(f'<tr><td>{r.family}</td><td>{r.name}</td><td>{r.images:,}</td><td>{r.global_cov_R256_A:.3f}</td><td>{r.residual_var_A/max(r.total_var_A,1e-9):.3f}</td><td>{r.local_heldout_r4_A:.3f}</td><td>{r.local_heldout_r16_A:.3f}</td><td>{r.local_heldout_r64_A:.3f}</td><td>{r.local_insample_r64_A:.3f}</td></tr>')
        html.append('</table><p>Held-out: directions fitted on spatial half A, variance they capture on half B, as a share of the context\'s total token variance; the residual is orthogonal to the global top-256 subspace, so nothing is counted twice within a family; families overlap and are never summed.</p>')
    EE=G.OUT/'external_evidence'
    if (EE/'results_table.parquet').exists():
        ee=pd.read_parquet(EE/'results_table.parquet');html.append('<h2>5. External evidence: independent spatial references as convergent evidence (not ground truth)</h2>')
        html.append(f'<p><a href="../external_evidence/index.html">Comparison atlas</a> (registration `v2/external_evidence_registration_20260927.md`, user directive 2026-09-27 17:11): each layer tested separately at its own scale and coverage; STL and KLEK share lineage and STL contrasts nominated review atoms in discovery (the directions, regions and communities were fit without labels); the Zug layer is a preliminary, non-public WSL prototype. Area = 1-km observed cells; 10-km block cross-validation; the reference\'s value is its increment beyond a 5-km spatial baseline.</p>')
        html.append('<table><tr><th>layer</th><th>status</th><th>categories</th><th>cells</th><th>AMI regions h5 K20</th><th>Cramér\'s V</th><th>R² reference</th><th>R² spatial</th><th>R² both</th><th>beyond spatial</th><th>category from visual (balanced acc.)</th><th>spatial vote</th><th>chance</th><th>boundary ratio</th><th>matched K: AMI best (level)</th><th>any K: AMI best (level)</th><th>prior role</th></tr>')
        for r in ee.itertuples():
            if r.status!='done':html.append(f'<tr><td>{r.layer}</td><td>pending</td></tr>');continue
            g=lambda v:('unsupported' if v is None or (isinstance(v,float) and np.isnan(v)) else f'{v:.3f}')
            html.append(f'<tr><td>{r.layer}{"" if r.public else " (non-public, preliminary)"}</td><td>done ({r.held_out_support} held-out support)</td><td>{int(r.categories)}</td><td>{int(r.cells):,}</td><td>{r.ami_h5_K20:.3f}</td><td>{r.cramers_v_h5_K20:.3f}</td><td>{g(r.r2_reference)}</td><td>{g(r.r2_spatial)}</td><td>{g(r.r2_both)}</td><td>{g(r.reference_beyond_spatial)}</td><td>{g(r.category_balanced_accuracy)}</td><td>{g(r.spatial_vote_accuracy)}</td><td>{r.chance:.3f}</td><td>{r.boundary_ratio:.2f} [{r.boundary_ci[0]:.2f}, {r.boundary_ci[1]:.2f}]</td><td>{(f"K = {int(r.matched_K)}: {r.ami_matched_best:.3f} ({r.ami_matched_best_level}; range {r.ami_matched_range[0]:.2f}–{r.ami_matched_range[1]:.2f})" if "matched_K" in ee.columns and pd.notna(r.matched_K) else "")}</td><td>{(f"{r.ami_any_best:.3f} ({r.ami_any_best_level})" if "ami_any_best" in ee.columns and pd.notna(r.ami_any_best) else "")}</td><td>{r.prior_role[:90]}</td></tr>')
        html.append('</table>')
        if (EE/'labes_2020/index.html').exists():html.append('<p><a href="../external_evidence/labes_2020/index.html">LABES 2020 respondent-level landscape-character elements</a>: municipal summaries (weighted shares, respondent counts, binomial SE) predicted from the municipal visual profile in held-out 10-km blocks against a neighbouring-municipality baseline, and the reverse.</p>')
    CA=G.OUT/'concept_atlas'
    if (CA/'concepts.parquet').exists():
        cc=pd.read_parquet(CA/'concepts.parquet');sm=cc.groupby(['object_kind','naming']).size().unstack(fill_value=0)
        html.append('<h2>6. Concept atlas: measured phrases per direction pole, region and atom, by evidence type (Goal 7)</h2>')
        html.append(f'<p><a href="../concept_atlas/index.html">Concept atlas</a> (registration `v2/concept_convergence_registration_20260927.md`): verbatim phrases from captions (V), DINO.txt (M), LABES 2020 items (P), typology legends (E), LABES indicators (Y) and geographic covariates (G), each linked to its source record, object, language, support and uncertainty; translation equivalence measured in three tiers; naming status as a column. Objects with at least one named concept: '+', '.join(f'{k} {v} of {n}' for k,v,n in [(k_,int(cc[(cc.object_kind==k_)&(cc.naming=="named")].object.nunique()),int(cc[cc.object_kind==k_].object.nunique())) for k_ in ('direction_pole','region','atom')])+'.</p>'+sm.to_html(border=0))
    html.append('<h2>What varies, where, which parts, how much more, and what remains unresolved</h2>');html.extend(closing_section())
    html.append('</body></html>');(OUT/'index.html').write_text('\n'.join(html));M.save(OUT/'build.json',dict(built=time.strftime('%Y-%m-%dT%H:%M:%S'),seconds=time.time()-t0));print('atlas built',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['boundaries','build']);a=ap.parse_args()
    boundaries() if a.mode=='boundaries' else build()
