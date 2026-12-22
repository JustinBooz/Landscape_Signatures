#!/usr/bin/env python3
"""Decile photographs for the direction atlas: whole images with patch and atom resolution.

For every direction, photographs are sampled from each decile of the whole-corpus image score
(seeded, sources in their natural proportion). Each is rendered as the exact original beside the
same image with every retained cell shaded by its token score on that direction (diverging scale,
masked cells hatched), with retained count, source, image score and the leading atoms contributing
to that image's aggregate (signed contribution, cells where the atom fires). Illustrations of the
distribution, not poles; no names.
"""
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
import corpus_tars
from s37c_region_crop_select import square518
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_exact_kernel as E
import direct_atom_flat_codes as F
import sparse_atom_full_gram as G
import sparse_atom_token_scores as T
import sparse_atom_direction_atlas as A

OUT=A.OUT/'photos'
DECILES=10
PER_DECILE=6
SEED=20260925
TOP_ATOMS=6

def select():
    import pyarrow.parquet as pq
    assert json.loads((A.OUT/'stats_complete.json').read_text())['complete']
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'selection.json').exists():print('selection exists');return
    mean=np.asarray(np.load(A.SCORES/'mean.npy',mmap_mode='r'))
    original=np.load(A.GEO/'original_row.npy');retained=np.load(M.OUT/'retained_regions.npy')[original]
    man=pq.read_table(A.GEO/'manifest.parquet',columns=['source']).to_pandas();src=man.source.to_numpy()
    rng=np.random.default_rng(SEED);sel={}
    for d in range(A.R):
        s=mean[:,d].astype(np.float32);ok=np.flatnonzero(np.isfinite(s))
        edges=np.percentile(s[ok],np.linspace(0,100,DECILES+1));rows=[]
        for k in range(DECILES):
            lo,hi=edges[k],edges[k+1];pool=ok[(s[ok]>=lo)&(s[ok]<=hi if k==DECILES-1 else s[ok]<hi)]
            pick=rng.choice(pool,min(PER_DECILE,len(pool)),replace=False)
            rows.append([dict(compact_row=int(r),original_global_index=int(original[r]),decile=k+1,image_score=float(s[r]),retained=int(retained[r]),source=str(src[r])) for r in pick])
        sel[str(d+1)]=rows
        if d%32==0:print('photo selection',d+1,'/',A.R,flush=True)
    M.save(OUT/'selection.json',dict(complete=True,deciles=DECILES,per_decile=PER_DECILE,seed=SEED,directions=sel,
        note='decile samples of the whole-corpus image score; sources in natural proportion'))
    print('photo selection complete',sum(len(x) for v in sel.values() for x in v),'photographs',flush=True)

def cell_scores(row,V,offset,ptr,ix,val,norms,bits,lut):
    """Token score per retained cell (nan where masked/zero) and per-atom contributions to the image aggregate."""
    scores=np.full((64,V.shape[1]),np.nan,np.float32);contrib=defaultdict(lambda:np.zeros(V.shape[1]));fires=defaultdict(int)
    mask=int(bits[row]);n=0
    for c in range(64):
        if not (mask>>c)&1:continue
        t=row*64+c;nr=float(norms[t])
        if nr<=0:continue
        lo,hi=int(ptr[t]),int(ptr[t+1]);a=np.asarray(ix[lo:hi]).astype(np.int64);w=np.asarray(val[lo:hi]).view(np.float16).astype(np.float32)/nr
        scores[c]=w@V[a]-offset;n+=1
        for ai,wi in zip(a,w):contrib[int(ai)]+=wi*V[ai];fires[int(ai)]+=1
    return scores,contrib,fires,n

def shade(im,scores_d,mask,lim):
    base=square518(im.convert('RGB')).convert('RGBA');layer=Image.new('RGBA',base.size,(0,0,0,0));d=ImageDraw.Draw(layer)
    for c in range(64):
        r,col=divmod(c,8);box=(round(col*518/8),round(r*518/8),round((col+1)*518/8),round((r+1)*518/8))
        if not (mask>>c)&1 or not np.isfinite(scores_d[c]):
            d.rectangle(box,fill=(20,20,20,200))
            for k in range(0,65,16):d.line([(box[0],box[1]+k),(box[0]+k,box[1])],fill=(90,90,90,220),width=2)
            continue
        z=float(np.clip(scores_d[c]/lim,-1,1))
        color=(230,60,30,int(40+150*z)) if z>0 else (30,90,230,int(40+150*(-z)))
        d.rectangle(box,fill=color,outline=(255,255,255,60))
    return Image.alpha_composite(base,layer).convert('RGB')

def render(worker=None,workers=1):
    """Archive pass: extract, shade and score every selected photograph. With worker/workers set, this
    process takes the archives whose sorted index % workers == worker and stops after the pass (per-worker
    progress file); per-photo records (atoms, cell scores) are written to per_photo/ as each archive
    finishes, so a resumed or parallel run never loses them (2026-09-26: they used to live only in memory
    until the pages were built). pages() assembles the pages from those records."""
    sel=json.loads((OUT/'selection.json').read_text());assert sel['complete']
    V=np.load(T.OUT/'axes_f32.npy');offset=np.load(T.OUT/'offset_f32.npy')
    layout,ptr,ix,val,norms,bits,_=G.open_archive();lut=E.half_lut()
    import pyarrow.parquet as pq
    wants=defaultdict(list)
    for d,rows in sel['directions'].items():
        for dec in rows:
            for rec in dec:wants[rec['original_global_index']].append((int(d),rec))
    (OUT/'images').mkdir(exist_ok=True);(OUT/'pages').mkdir(exist_ok=True)
    fields=['image_uid','embedding_file','sample_key','image_type','source','original_global_index']
    table=pq.read_table(A.MAN if hasattr(A,'MAN') else A.GEO/'manifest.parquet',columns=fields,filters=[('original_global_index','in',list(wants))]).to_pandas()
    assert table.original_global_index.is_unique and set(table.original_global_index)==set(wants)
    archives=defaultdict(list)
    for row in table.itertuples():archives[row.embedding_file].append(row)
    items=sorted(archives.items())
    if worker is not None:items=items[worker::workers];progress=OUT/f'render_progress_w{worker}.json'
    else:progress=OUT/'render_progress.json'
    # archives finished by ANY earlier worker layout are skipped (their records are on disk); this worker
    # appends to its own progress file
    done=set()
    for f in OUT.glob('render_progress*.json'):done|=set(json.loads(f.read_text())['archives'])
    mine=set(json.loads(progress.read_text())['archives']) if progress.exists() else set()
    per_photo=OUT/'per_photo';per_photo.mkdir(exist_ok=True)
    # a common shading scale per direction: the 98th percentile of |cell score| over the corpus is not stored;
    # use the direction's image-score q99-q1 span from the atlas as the cell scale.
    import pyarrow.parquet as pq2
    dirs=pq2.read_table(A.OUT/'directions.parquet').to_pandas().set_index('direction')
    lims={int(d):float(max(dirs.loc[d,'q99']-dirs.loc[d,'q1'],1e-6)) for d in dirs.index}
    for no,(file,rows) in enumerate(items,1):
        if file in done:continue
        photo_records={}
        wanted={corpus_tars.member_name(row):row for row in rows}
        archive,path,status=corpus_tars.open_tar(embedding_file=file,stream=True)   # sequential pass: one read stream per tar (spinning-drive archives)
        with archive:
            for member in archive:
                row=wanted.pop(member.name,None)
                if row is None:continue
                raw=archive.extractfile(member).read();orow=int(row.original_global_index)
                scores,contrib,fires,n=cell_scores(orow,V,offset,ptr,ix,val,norms,bits,lut)
                with Image.open(io.BytesIO(raw)) as im:
                    original=square518(im.convert('RGB'));original.thumbnail((240,240));original.save(OUT/'images'/f'{orow}_original.jpg',quality=86)
                    for d,rec in wants[orow]:
                        view=shade(im,scores[:,d-1],int(bits[orow]),lims[d]);view.thumbnail((240,240));view.save(OUT/'images'/f'{orow}_d{d:03d}.jpg',quality=86)
                        top=sorted(contrib.items(),key=lambda kv:-abs(kv[1][d-1]))[:TOP_ATOMS]
                        rec['atoms']=[dict(atom=a,contribution=float(v[d-1]/max(n,1)),cells=fires[a]) for a,v in top]
                        rec['cell_scores']=[None if not np.isfinite(x) else round(float(x),4) for x in scores[:,d-1]]
                        photo_records.setdefault(str(orow),{})[str(d)]=dict(atoms=rec['atoms'],cell_scores=rec['cell_scores'])
                if not wanted:break
        for orow_,recs in photo_records.items():M.save(per_photo/f'{orow_}.json',recs)
        done.add(file);mine.add(file);M.save(progress,dict(archives=sorted(mine)))
        if no%20==0:print('direction photos archives',no,'/',len(items),flush=True)
    if worker is not None:print('direction photos worker',worker,'complete',len(items),'archives',flush=True);return
    pages()

def pages():
    """Assemble the per-direction pages and the index from selection.json + per_photo/ records."""
    sel=json.loads((OUT/'selection.json').read_text());assert sel['complete']
    wants=defaultdict(list)
    for d,rows in sel['directions'].items():
        for dec in rows:
            for rec in dec:wants[rec['original_global_index']].append((int(d),rec))
    per_photo=OUT/'per_photo';missing=[]
    for orow,lst in wants.items():
        f=per_photo/f'{orow}.json'
        if not f.exists():missing.append(orow);continue
        recs=json.loads(f.read_text())
        for d,rec in lst:
            r=recs.get(str(d))
            if r is None:missing.append(orow);continue
            rec['atoms']=r['atoms'];rec['cell_scores']=r['cell_scores']
    assert not missing,f'{len(missing)} photographs without records (archive pass incomplete), e.g. {missing[:5]}'
    import pyarrow.parquet as pq2
    dirs=pq2.read_table(A.OUT/'directions.parquet').to_pandas().set_index('direction')
    # pages
    for d,rows in sel['directions'].items():
        d=int(d);sc=dirs.loc[d]
        html=[f'<html><head><meta charset="utf-8"><title>direction {d}</title><style>body{{font-family:sans-serif;background:#111;color:#ddd}} .row{{display:flex;flex-wrap:wrap}} .card{{margin:4px;width:250px;font-size:11px}} img{{display:block}} h3{{margin:12px 0 4px}}</style></head><body>',
              f'<h2>direction {d}</h2><p>eigenvalue {sc.eigenvalue:.5f} · cumulative fraction {sc.cumulative_fraction:.4f} · split-half matched |cos| {sc.split_half_matched_cos:.3f} · Moran I (5 km) {sc.morans_i_5km:.2f} · images {int(sc.n_images):,}</p>',
              f'<p>leading covariates (Spearman): {", ".join(str(sc[f"top_cov_{i}"]) for i in range(1,9))}</p>',
              f'<div class="row"><img src="../../maps/d{d:03d}.png" width="560"><img src="../../hist/d{d:03d}.png" width="620"></div>']
        for dec in rows:
            html.append(f'<h3>decile {dec[0]["decile"]} · image score {min(r["image_score"] for r in dec):.3f} … {max(r["image_score"] for r in dec):.3f}</h3><div class="row">')
            for rec in dec:
                o=rec['original_global_index'];atoms=' · '.join(f'a{x["atom"]} {x["contribution"]:+.3f} ({x["cells"]}c)' for x in rec.get('atoms',[]))
                html.append(f'<div class="card"><img src="../images/{o}_original.jpg" width="240"><img src="../images/{o}_d{d:03d}.jpg" width="240">{rec["source"]} · {rec["retained"]}/64 cells · score {rec["image_score"]:+.3f}<br>{atoms}</div>')
            html.append('</div>')
        html.append('</body></html>');(OUT/'pages'/f'd{d:03d}.html').write_text('\n'.join(html))
    M.save(OUT/'selection_scored.json',sel)
    idx=['<html><head><meta charset="utf-8"><title>direction atlas</title><style>body{font-family:sans-serif;background:#111;color:#ddd} td,th{padding:2px 8px;font-size:12px} a{color:#9cf}</style></head><body><h1>Exact atom-space directions: whole-corpus characterization</h1><table><tr><th>d</th><th>eigenvalue</th><th>cum. fraction</th><th>split-half |cos|</th><th>Moran I</th><th>leading covariates</th></tr>']
    for d in dirs.index:
        sc=dirs.loc[d];idx.append(f'<tr><td><a href="photos/pages/d{d:03d}.html">{d}</a></td><td>{sc.eigenvalue:.5f}</td><td>{sc.cumulative_fraction:.4f}</td><td>{sc.split_half_matched_cos:.3f}</td><td>{sc.morans_i_5km:.2f}</td><td>{sc.top_cov_1}, {sc.top_cov_2}, {sc.top_cov_3}</td></tr>')
    idx.append('</table></body></html>');(A.OUT/'index.html').write_text('\n'.join(idx))
    M.save(OUT/'complete.json',dict(complete=True,photographs=len(wants),directions=A.R,index=str(A.OUT/'index.html'),script_sha256=M.sha(__file__),per_photo_records=len(wants)))
    print('direction photos complete',len(wants),flush=True)
