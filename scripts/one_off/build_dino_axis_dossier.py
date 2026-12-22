#!/usr/bin/env python
"""Render the frozen DINO K64 axes as named, illustrated internal review cards."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'graph_pipeline'))
import pandas as pd
from PIL import Image, ImageDraw, ImageOps, ImageFont
from explanatory_axes import cli as A


def esc(x):return html.escape(str(x))
def pct(x):return 'pending' if x is None else f'{100*x:.1f}%'
def num(x):return 'pending' if x is None else f'{x:.3f}'

REVIEW_CLASSES={
    'landscape_candidate':'Landscape content candidate; validation pending',
    'appearance':'Weather / seasonal appearance',
    'capture':'Capture effects evident in displayed examples',
    'scope':'Landscape scope / visibility concern',
    'mixed':'Mixed content, context or capture',
    'unresolved':'Meaning or working label unresolved',
    'pending':'Interpretation review pending',
}


def review_panel(visual):
    kind=visual.get('interpretation_class','pending')
    flags=visual.get('flags',[])
    return (f'<section class="review"><strong>{esc(REVIEW_CLASSES.get(kind,kind))}</strong>'
            f'<p>{esc(visual["note"])}</p>'
            f'<p class="review-scope">Review flags: {esc(", ".join(flags) or "none assigned in this limited review")}.'
            f' {esc(visual.get("scope","Photographic review pending."))}</p></section>')


def build(source,out):
    A.certificate();A.require_stage(source,'semantic_k64')
    out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    report=json.loads((source/'axes_k64.json').read_text());geometry=json.loads((source/'geometry.json').read_text())
    frames=report['frames']['semantic'];train=frames['poles']['train'];test=frames['poles']['test']
    scale_path=source/'scales_k64.json'
    if scale_path.exists():A.require_stage(source,'scales_k64')
    scale=json.loads(scale_path.read_text()) if scale_path.exists() else None
    peers={}
    for peer in ('aim_v2','vjepa2_v2','vitl_v2'):
        path=source/f'peer_{peer}_k64.json'
        if path.exists():A.require_stage(source,f'peer_{peer}_k64');peers[peer]=json.loads(path.read_text())
    stability_path=source/'characterization/half_refit.json'
    stability=None
    if stability_path.exists() and (stability_path.parent/'half_refit.done.json').exists():
        done=json.loads((stability_path.parent/'half_refit.done.json').read_text())
        A.require(A.identity(stability_path)==done['product'],'changed half-refit report')
        stability=json.loads(stability_path.read_text())
    source_map=pd.read_parquet(REPO/'v2_data/caption_campaign/frames.parquet',columns=['image_uid','source']).set_index('image_uid').source.to_dict()
    root_images=REPO/'v2_data/caption_campaign/images'
    review_path=out/'visual_review.json'
    visual_reviews=json.loads(review_path.read_text()) if review_path.exists() else {}
    records=[];cards=[];missing=[]
    for i in range(64):
        axis_id=f'D64-{i+1:02d}';sides={};name=[];parts=[]
        for side in ('positive','negative'):
            words=[t['term'] for t in train[i].get('poles',{}).get(side,{}).get('terms',[])[:2]]
            name.append(' / '.join(words) or 'unresolved')
            term_rows=test[i].get('poles',{}).get(side,{}).get('terms',[])
            terms=', '.join(t['term'] for t in term_rows)
            uids=test[i].get('poles',{}).get(side,{}).get('exemplar_uids',[])[:4]
            imgs=[]
            for uid in uids:
                src=root_images/(uid+'.jpg');dst=out/'images'/(uid+'.jpg')
                if src.exists():
                    if not dst.exists():
                        with Image.open(src) as im:
                            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((420,280));im.save(dst,quality=87)
                    imgs.append(f'<figure><img loading="lazy" src="images/{esc(uid)}.jpg" alt="{axis_id} {side} exemplar"><figcaption>{esc(source_map.get(uid,"unknown"))} · {esc(uid[:10])}</figcaption></figure>')
                else:missing.append(uid);imgs.append('<p>Image unavailable</p>')
            sides[side]={'name_terms':words,'test_terms':term_rows,'exemplar_uids':uids,
                         'exemplar_sources':dict(Counter(source_map.get(u,'unknown') for u in uids))}
            parts.append(f'<div class="pole"><h3>{esc(" + " if side=="positive" else " − ")}{esc(name[-1])}</h3><p class="terms">Test terms: {esc(terms)}</p><div class="photos">{"".join(imgs)}</div></div>')
        full_half=None if stability is None else float(stability['minimum_cosine'][i])
        half_vals=[] if stability is None else [h['absolute_cosines'][i] for h in stability['halves']]
        cond=min(float(report['rotation_half_stability'][str(h)]['matched_cosines'][i]) for h in (0,1))
        peer_values={k:float(v['r2'][i]) for k,v in peers.items()}
        shares={} if scale is None else {k:float(v['between_share'][i]) for k,v in scale['scales'].items()}
        overlap=[x['jaccard'] for x in frames['test_term_overlap'] if x['axis']==i]
        var=float(frames['train_axis_variance'][i])/geometry['coverage']['train']['total_variance']
        stable=full_half is not None and full_half>=.8
        status='passes full-half stability screen' if stable else ('full-half stability pending' if full_half is None else 'below full-half stability screen')
        visual=visual_reviews.get(axis_id,{'status':'pending','note':'Photographic review pending.'})
        row={'id':axis_id,'axis_index':i,'name':' ↔ '.join(name),'sides':sides,'status':status,
             'full_half_min_cosine':full_half,'full_half_cosines':half_vals,'conditional_half_min_cosine':cond,
             'train_variance_share':var,'test_pole_counts':[test[i]['high_n'],test[i]['low_n']],
             'pole_term_jaccard':overlap,'between_shares':shares,'peer_r2':peer_values,
             'visual_review':visual,'source_scope':'displayed extreme exemplars only; full source-sensitivity audit pending'}
        records.append(row)
        stats=[('Full-half minimum cosine',num(full_half)),('Conditional-half minimum cosine',num(cond)),
               ('Training variance share',pct(var)),('Test photos at + / −',f'{test[i]["high_n"]} / {test[i]["low_n"]}'),
               ('Pole term overlap + / −',' / '.join(num(x) for x in overlap))]
        stats += [(k+' test R²',num(peer_values.get(k))) for k in ('aim_v2','vjepa2_v2','vitl_v2')]
        stats += [(k+' between-place share',pct(v)) for k,v in shares.items()]
        table=''.join(f'<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>' for k,v in stats)
        review_class=visual.get('interpretation_class','pending')
        cards.append(f'<article id="{axis_id}" data-stable="{str(stable).lower()}" data-review="{esc(review_class)}"><header><span>{axis_id} · native axis index {i} · provisional caption label</span><h2>{esc(row["name"])}</h2><p>{esc(status)} · {esc(visual["status"])}</p></header>{review_panel(visual)}<div class="poles">{"".join(parts)}</div><details><summary>Evidence and characterization</summary><table>{table}</table><p>Half refits include their own PCA and semantic rotation. Conditional halves share the full PCA span. Peer scores characterize the DINO axis and do not gate it. Source tags describe these extreme exemplars only. Caption terms summarize pole deciles; the photographs are four score extremes from the held-out captioned subset. Neither these examples nor their source proportions estimate corpus prevalence.</p></details></article>')
    inputs={str(p):A.identity(p) for p in [source/'axes_k64.json',source/'geometry.json']+[p for p in (scale_path,stability_path) if p.exists()]}
    for k in peers:inputs[str(source/f'peer_{k}_k64.json')]=A.identity(source/f'peer_{k}_k64.json')
    if review_path.exists():inputs[str(review_path)]=A.identity(review_path)
    summary={'frame':'frozen K64, generation 20260923','axes':records,'missing_images':sorted(set(missing)),
             'inputs':inputs,'renderer':A.identity(__file__),'working_labels':64,
             'interpretation_class_counts':dict(Counter(r['visual_review'].get('interpretation_class','pending') for r in records)),
             'interpretation_scope':'qualitative displayed-exemplar review; no landscape admission or population confounding estimate',
             'n_pass_full_half':None if stability is None else sum(r['full_half_min_cosine']>=.8 for r in records)}
    A.atomic_json(out/'axes.json',summary)
    title='DINO axes: interpretation review'
    nav=' '.join(f'<a href="#{r["id"]}">{r["id"]}</a>' for r in records)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'''+title+'''</title><style>
body{font:16px/1.5 system-ui,sans-serif;background:#f3f1eb;color:#202620;max-width:1250px;margin:0 auto;padding:32px}h1{font-size:36px;line-height:1.1}h2{font-size:24px;margin:6px 0}h3{font-size:18px}p{max-width:1000px}a{color:#21594a}nav{display:flex;gap:10px;flex-wrap:wrap;margin:25px 0}nav a{font-size:13px}article{background:white;border:1px solid #c7c8bd;border-radius:8px;margin:28px 0;padding:24px;scroll-margin:20px}header span{font-size:13px;color:#58675b}header p{font-size:14px}.poles{display:grid;grid-template-columns:1fr 1fr;gap:28px}.photos{display:grid;grid-template-columns:1fr 1fr;gap:8px}figure{margin:0}img{display:block;width:100%;height:180px;object-fit:contain;background:#eaece6}figcaption{font-size:11px;color:#59675d}.terms{font-size:13px;min-height:40px}details{margin-top:22px}summary{cursor:pointer;font-weight:600}table{border-collapse:collapse;width:100%;margin-top:12px}th,td{text-align:left;padding:6px;border-bottom:1px solid #ddd;font-size:14px}th{font-weight:500}input{padding:10px;width:350px;max-width:90%;font:inherit}button{font:inherit;padding:10px;margin-left:8px}footer{font-size:13px;color:#526458}@media(max-width:750px){body{padding:16px}.poles{grid-template-columns:1fr}img{height:150px}h1{font-size:28px}}</style><h1>'''+title+'''</h1><p>Working bipolar names use measured training-caption terms verbatim. Each card shows held-out photograph exemplars, pole terms and available stability, geographic and cross-model evidence. This is the review package for the named-axis delivery due 25 September.</p><p>The full 64-axis span retains 48.2% of held-out DINO reconstruction energy. The 0.8 half-refit cosine screen is a declared practical convention. Passing that screen does not itself validate a name. Photograph and source review determines which labels are ready for the delivered set.</p><input id="search" placeholder="Find a term or axis"><button id="stable">Show stability-screen passers</button><nav>'''+nav+'''</nav>'''+''.join(cards)+'''<footer>Image UIDs and machine-readable evidence: <a href="axes.json">axes.json</a>. Frame coordinates remain frozen; characterization may be added as its jobs complete.</footer><script>let onlyStable=false;function filter(){let q=document.getElementById('search').value.toLowerCase();document.querySelectorAll('article').forEach(a=>a.hidden=!a.textContent.toLowerCase().includes(q)||(onlyStable&&a.dataset.stable!=='true'))}document.getElementById('search').oninput=filter;document.getElementById('stable').onclick=()=>{onlyStable=!onlyStable;document.getElementById('stable').textContent=onlyStable?'Show all axes':'Show stability-screen passers';filter()}</script></html>'''
    # The geometric stability control must never look like a landscape-admission filter.
    banner='''<aside class="scope-note"><h2>Stable geometry does not establish a landscape axis</h2><p>The reviewed examples expose tunnel interiors, night driving, dashboards, glare, motion blur and weather. These can explain DINO variation and remain stable across refits. Working labels are provisional and some fail to describe the displayed images.</p><p>The 48.2% figure describes the existing selected image corpus, including these effects. It is not a percentage of landscape variation explained. Weather and snow are appearance dimensions; persistent place character needs separate evidence. No card has yet passed representative, matched-capture landscape validation.</p><p>Each review below covers only the four displayed extremes per pole. Terms summarize caption differences across pole deciles. Review classes organize observations; they are not measured confounding fractions or automatic exclusions.</p></aside>'''
    options=''.join(f'<option value="{esc(k)}">{esc(v)}</option>' for k,v in REVIEW_CLASSES.items())
    controls=f'<label class="review-filter">Interpretation review <select id="review-filter"><option value="all">All review classes</option>{options}</select></label><p id="visible-count" aria-live="polite"></p>'
    page=page.replace('<input id="search"',banner+controls+'<input id="search"',1)
    page=page.replace('</style>','.scope-note{background:#fff0d6;border-left:5px solid #9c5b15;padding:16px 22px;margin:24px 0}.scope-note h2{font-size:21px}.review{border-left:4px solid #9c5b15;background:#faf5ea;padding:12px 16px;margin:16px 0}.review p{margin:8px 0}.review-scope{font-size:13px;color:#5e5546}.review-filter{display:block;margin:20px 0}select{font:inherit;padding:8px;max-width:100%}</style>',1)
    script_start=page.index('<script>');script_end=page.index('</script>',script_start)+len('</script>')
    page=page[:script_start]+'''<script>
let onlyStable=false;
function filter(){
    const q=document.getElementById('search').value.toLowerCase();
    const review=document.getElementById('review-filter').value;
    let shown=0;
    document.querySelectorAll('article').forEach(a=>{
        a.hidden=!a.textContent.toLowerCase().includes(q)||(onlyStable&&a.dataset.stable!=='true')||(review!=='all'&&a.dataset.review!==review);
        if(!a.hidden)shown++;
        const link=document.querySelector('nav a[href="#'+a.id+'"]');
        if(link)link.hidden=a.hidden;
    });
    document.getElementById('visible-count').textContent=shown+' of 64 axes shown. Review class and directional stability are separate.';
}
document.getElementById('search').oninput=filter;
document.getElementById('review-filter').onchange=filter;
document.getElementById('stable').onclick=()=>{
    onlyStable=!onlyStable;
    document.getElementById('stable').textContent=onlyStable?'Show all directional stabilities':'Show directional-stability passers';
    filter();
};
filter();
</script>'''+page[script_end:]
    page=page.replace('Show stability-screen passers','Show directional-stability passers')
    tmp=out/'index.html.tmp';tmp.write_text(page);tmp.replace(out/'index.html')
    standing='pending' if stability is None else f'{summary["n_pass_full_half"]}/64'
    lines=['# DINO K64 interpretation review','',f'Full-half stability screen passers: {standing}. This is not a count of admitted landscape axes.',
           '48.2% reconstruction refers to the existing image selector, including capture/weather and out-of-scope views. It is not landscape-only coverage.',
           'Review covers four extreme captioned images per pole, not representative prevalence or causal confounding. Labels remain provisional.','',
           '| ID | Working measured-term label | Displayed-example review | Full-half minimum cosine | AIM test R² |','|---|---|---|---:|---:|']
    for r in records:lines.append(f'| {r["id"]} | {r["name"].replace("|", "/")} | {REVIEW_CLASSES.get(r["visual_review"].get("interpretation_class","pending"),"pending")} | {num(r["full_half_min_cosine"])} | {num(r["peer_r2"].get("aim_v2"))} |')
    (out/'index.md').write_text('\n'.join(lines)+'\n')
    # Contact sheet for the first four physical/visual candidates, before human review.
    chosen=[0,3,4,6];sheet=Image.new('RGB',(1280,4*250),(248,247,242));draw=ImageDraw.Draw(sheet)
    font_path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font=ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default()
    for row,i in enumerate(chosen):
        draw.text((10,row*250+5),records[i]['id']+' '+records[i]['name'],fill=(20,30,20),font=font)
        for side_idx,side in enumerate(('positive','negative')):
            for j,uid in enumerate(records[i]['sides'][side]['exemplar_uids'][:2]):
                p=out/'images'/(uid+'.jpg')
                if p.exists():
                    with Image.open(p) as im:
                        im=im.copy();im.thumbnail((310,205));sheet.paste(im,(side_idx*640+j*320,row*250+35))
    sheet.save(out/'first_candidates.jpg',quality=92)
    print(json.dumps({'dossier':str(out/'index.html'),'working_labels':64,'stability_passers':summary['n_pass_full_half'],'review_classes':summary['interpretation_class_counts'],'missing_images':len(set(missing))}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=REPO/'graph_pipeline/outputs_v2_7b/explanatory_axes_20260923')
    ap.add_argument('--out',type=Path,default=REPO/'graph_pipeline/outputs_v2_7b/explanatory_axes_20260923/characterization/dossier')
    a=ap.parse_args();build(a.source,a.out)
