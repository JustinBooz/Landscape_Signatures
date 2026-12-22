#!/usr/bin/env python3
"""Whole-set overview from identity-bound, source-preserving panoramas."""
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import textwrap
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/human_study_20261001'
OUT=BASE/'urban_revision_20261014'
DEST=OUT/'whole_sets'
MEDIA=DEST/'media'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
esc=lambda x:html.escape(str(x))
PLACE_LABELS={125063:'Lungern / Steinlaui',263116:'Wittenwil / Aadorf',151455:'Istighofen / Bürglen',355548:'Rifferswil / Jonentalstrasse',90751:'Zürich / Freyastrasse',197716:'La Chaux-de-Fonds / Av. Léopold-Robert'}

CSS='''
.ws-wrap{font:15px/1.45 system-ui,sans-serif;color:#21352d;margin:0 auto 36px;max-width:1760px}.ws-wrap *{box-sizing:border-box}.ws-wrap h1{font-size:clamp(30px,3.4vw,48px);line-height:1.12;margin:10px 0 14px;max-width:none}.ws-wrap h2{font-size:24px;margin:0 0 5px}.ws-eyebrow{text-transform:uppercase;letter-spacing:.12em;font-size:11px;color:#5d6c63}.ws-lead{font-size:17px;max-width:1100px}.ws-toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:18px 0}.ws-toolbar button,.ws-toolbar a,.ws-dialog button,.ws-dialog a{font:inherit;border:1px solid #aebeb2;border-radius:4px;background:#fff;padding:7px 12px;color:#244e40;text-decoration:none;cursor:pointer}.ws-toolbar button[aria-pressed=true]{background:#244e40;color:white}.ws-panel{border-top:2px solid #b9c9bd;padding:20px 0 28px;margin-top:20px}.ws-panel header{display:flex;justify-content:space-between;align-items:start;gap:20px;margin-bottom:12px}.ws-panel header p{margin:4px 0;max-width:1100px}.ws-small{font-size:12px;color:#5e6b65}.ws-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}.ws-wrap.ws-large .ws-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.ws-card{margin:0;background:white;border:1px solid #cbd5cb;border-radius:5px;overflow:hidden;min-width:0}.ws-card.ws-before,.ws-card.ws-after{border-top:4px solid #9b783f}.ws-title{display:flex;gap:7px;align-items:baseline;padding:8px 9px;min-height:46px;font-size:13px;line-height:1.25}.ws-number{font-weight:700;color:#244e40}.ws-photo{width:100%;display:block;padding:0!important;border:0;background:#e7ece5;cursor:zoom-in}.ws-photo img{display:block;width:100%;height:auto;aspect-ratio:2/1;object-fit:contain;max-height:none}.ws-meta{padding:6px 9px;font-size:11px;line-height:1.35;color:#4f5e55;min-height:42px}.ws-links{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0}.ws-wrap a{color:#244e40;text-underline-offset:3px}.ws-baseline{margin-top:20px}.ws-baseline summary{cursor:pointer;padding:12px;background:#e6ece3;font-weight:600}.ws-note{background:#e7eee6;padding:12px 16px;border-left:3px solid #52735f;max-width:1300px}.ws-dialog{width:min(96vw,1800px);max-width:96vw;max-height:96vh;background:#f7f6f1;color:#21352d;border:1px solid #aebeb2;border-radius:6px;padding:16px}.ws-dialog::backdrop{background:#11221cbb}.ws-dialog header{display:flex;justify-content:space-between;gap:15px;align-items:center;margin-bottom:10px}.ws-dialog h2{font:600 18px system-ui;margin:0}.ws-view{overflow:auto;max-height:77vh;background:#e6ece3}.ws-view img{display:block;width:100%;height:auto;max-height:none;object-fit:contain}.ws-view.ws-zoom img{width:2400px;max-width:none}.ws-dialog footer{display:flex;gap:10px;align-items:center;margin-top:12px;font:13px system-ui}.ws-instructions{font-size:12px;color:#52645a;margin:8px 0}@media(max-width:1100px){.ws-grid{grid-template-columns:repeat(4,minmax(0,1fr))}}@media(max-width:800px){.ws-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.ws-panel header{display:block}}@media(max-width:440px){.ws-title{min-height:54px;font-size:12px}.ws-grid{gap:7px}}@media print{.ws-toolbar,.ws-dialog,.ws-instructions{display:none}.ws-panel{break-inside:avoid}.ws-grid{grid-template-columns:repeat(5,minmax(0,1fr))}.ws-card{break-inside:avoid}.ws-baseline{display:none}}
'''
JS='''
(()=>{const root=document.querySelector('.ws-wrap'); if(!root)return; const dialog=document.querySelector('#ws-dialog'); const image=dialog.querySelector('img'); const title=dialog.querySelector('h2'); const open=dialog.querySelector('.ws-original');const view=dialog.querySelector('.ws-view');let trigger;
root.querySelectorAll('[data-ws-image]').forEach(button=>button.addEventListener('click',()=>{trigger=button;image.src=button.dataset.wsImage;image.alt=button.dataset.wsTitle;title.textContent=button.dataset.wsTitle;open.href=button.dataset.wsImage;view.classList.remove('ws-zoom');dialog.querySelector('[data-ws-zoom]').textContent='Zoom in';dialog.showModal();}));
dialog.querySelector('[data-ws-close]').addEventListener('click',()=>dialog.close());dialog.addEventListener('close',()=>trigger?.focus());dialog.addEventListener('click',event=>{if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();}});
dialog.querySelector('[data-ws-zoom]').addEventListener('click',event=>{const zoom=view.classList.toggle('ws-zoom');event.target.textContent=zoom?'Fit panorama':'Zoom in';});
root.querySelectorAll('[data-ws-size]').forEach(button=>button.addEventListener('click',()=>{root.classList.toggle('ws-large',button.dataset.wsSize==='large');root.querySelectorAll('[data-ws-size]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));}));})();
'''

def copy_bound(path, expected):
    path=Path(path);assert sha(path)==expected
    dest=MEDIA/(expected[:24]+'.jpg')
    if not dest.exists():shutil.copyfile(path,dest)
    assert sha(dest)==expected
    with Image.open(dest) as im:
        assert im.size==(4096,2048), (path,im.size)
        im.verify()
    return dest


def camera_view_fallback(x):
    """An explicitly separated contact sheet, never an inferred panorama."""
    canvas=Image.new('RGB',(4096,2048),'#e7ece5');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',42)
    draw.text((40,18),'FOUR ARCHIVED CAMERA VIEWS · NOT A STITCHED PANORAMA',fill='#21352d',font=font)
    sources=[]
    for i,p in enumerate(x['photos']):
        source=Path(p['path']);assert sha(source)==p['image_sha256']
        with Image.open(source) as im:
            tile=ImageOps.contain(im.convert('RGB'),(1990,880),Image.Resampling.LANCZOS)
        left=32+(i%2)*2048;top=90+(i//2)*960
        canvas.paste(tile,(left+(1990-tile.width)//2,top+(880-tile.height)//2))
        draw.text((left,top+880),f'Archive view {i+1}',fill='#21352d',font=font)
        sources.append({'path':str(source),'sha256':sha(source)})
    dest=MEDIA/f'camera_views_{x["capture_id"]}.jpg';canvas.save(dest,quality=94,subsampling=0)
    return dest,sources


def contact_sheet(name, exposures):
    width=3200; margin=32;gap=18;cw=(width-2*margin-4*gap)//5
    ih=cw//2; ch=ih+112;top=120;height=top+2*ch+gap+45
    canvas=Image.new('RGB',(width,height),'#f7f6f1');draw=ImageDraw.Draw(canvas)
    fontdir=Path('/usr/share/fonts/truetype/dejavu')
    font=lambda size,bold=False:ImageFont.truetype(str(fontdir/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
    draw.text((margin,20),f'{name} | complete ten-image set',fill='#21352d',font=font(35,True))
    complete=all(e['full_panorama'] for e in exposures)
    subtitle='Ten full 360° panoramas.' if complete else 'Nine full panoramas; La Chaux-de-Fonds shows four separate archived views.'
    draw.text((margin,70),'Six single sites + two before/after pairs. '+subtitle,fill='#52645a',font=font(21))
    for i,e in enumerate(exposures):
        x=margin+(i%5)*(cw+gap);y=top+(i//5)*(ch+gap)
        draw.rectangle((x,y,x+cw,y+ch),fill='white',outline='#cbd5cb',width=2)
        label=f'{i+1:02}  {e["label"]}'
        lines=textwrap.wrap(label,width=35)
        for j,line in enumerate(lines[:2]):draw.text((x+9,y+7+26*j),line,fill='#21352d',font=font(21,True))
        with Image.open(e['display_path']) as im:
            thumb=im.convert('RGB').resize((cw-4,ih-2),Image.Resampling.LANCZOS)
        canvas.paste(thumb,(x+2,y+62))
        draw.text((x+9,y+ih+66),e['date'][:10]+'  |  '+e['phase_label'],fill='#52645a',font=font(19))
    draw.text((margin,height-32),'Review layout only, not participant presentation order. Full panoramas north centered; original source blur and seams retained.',fill='#52645a',font=font(18))
    p=DEST/f'{name}_WHOLE_SET.jpg';canvas.save(p,quality=94,subsampling=0)
    return {'path':str(p),'sha256':sha(p),'width':width,'height':height,'meaning':'Ten-slot set overview; complete source panoramas except explicitly labeled camera-view fallback; no scene synthesis'}


def gallery(panels,prefix):
    parts=['<section class="ws-wrap" id="whole-set-overviews"><div class="ws-eyebrow">Whole-set panorama overview</div><h1>All ten images, together</h1><p class="ws-lead">Six single sites and both before/after pairs in each set. SET06A and the original SET06 have ten full panoramas each. SET06B has nine, plus the four archived La Chaux-de-Fonds views in one labelled slot. Click to enlarge; switch to larger cards for closer comparison.</p><div class="ws-toolbar"><button type="button" data-ws-size="compact" aria-pressed="true">Whole-set view</button><button type="button" data-ws-size="large" aria-pressed="false">Larger panoramas</button><a href="#ws-SET06A">SET06A</a><a href="#ws-SET06B">SET06B</a><a href="#ws-baseline">Original SET06</a></div>']
    for panel in panels:
        name=panel['display_id']
        if name=='SET06':parts.append('<details class="ws-baseline" id="ws-baseline"><summary>Original SET06 · see the complete baseline</summary>')
        parts.append(f'<div class="ws-panel" id="ws-{name}"><header><div><h2>{esc(name)} · {esc(panel["title"])}</h2><p>{esc(panel["summary"])}</p></div><span class="ws-small">10 images · 8 places</span></header><div class="ws-grid">')
        for i,e in enumerate(panel['exposures']):
            url=prefix+'media/'+Path(e['display_path']).name
            title=f'{name} · {i+1:02} · {e["label"]} · {e["date"][:10]}'
            kind='Full 360° × 180° panorama' if e['full_panorama'] else 'Four camera views · panorama unavailable'
            if e.get('coverage_type')=='BACKPACK':kind+=' · backpack capture'
            phase=e['phase'];parts.append(f'<figure class="ws-card ws-{phase}"><figcaption class="ws-title"><span class="ws-number">{i+1:02}</span><span>{esc(e["label"])}</span></figcaption><button class="ws-photo" type="button" data-ws-image="{esc(url)}" data-ws-title="{esc(title)}" aria-label="Enlarge {esc(title)}"><img src="{esc(url)}" alt="{esc(title)}" width="4096" height="2048" loading="eager"></button><div class="ws-meta">{esc(e["date"][:10])} · {esc(e["phase_label"])}<br>{esc(kind)}</div></figure>')
        parts.append('</div><div class="ws-links"><a href="'+prefix+name+'_WHOLE_SET.jpg">Open / save complete-set contact sheet</a></div></div>')
        if name=='SET06':parts.append('</details>')
    parts+=['<p class="ws-note">Full panoramas preserve the exact capture identities and dates. The eight single-site panoramas were assembled from six original camera images using recorded lens geometry; the four temporal images reuse the verified full panoramas. They share a north-centered, level-corrected spherical projection. Source blur, glare, polar stretching and seams remain visible. La Chaux-de-Fonds retains four separate archived views because exact panorama metadata could not be recovered; its earlier correction used nearby calibration metadata, so it is not a verified spherical panorama. Zürich was captured by backpack, the other recovered singles by vehicle. These are review images; earlier scores still refer to their stated image recipes.</p><p class="ws-instructions">All six single-site slots show historical imagery, not new field recordings. Numbering identifies set membership and keeps temporal pairs adjacent; it does not prescribe experimental presentation order. Full panoramas contain no nearby-scene substitutions or generated fill. Common orientation does not remove the temporal pairs’ measured viewpoint shifts.</p></section><dialog class="ws-dialog" id="ws-dialog"><header><h2>Panorama</h2><button type="button" data-ws-close aria-label="Close panorama">Close ×</button></header><div class="ws-view"><img alt="Selected full panorama"></div><footer><button type="button" data-ws-zoom>Zoom in</button><a class="ws-original" target="_blank" rel="noopener">Open full-resolution image</a><span>Esc closes · scroll to inspect the enlarged image</span></footer></dialog>']
    return '\n'.join(parts)


def main():
    DEST.mkdir(exist_ok=True);MEDIA.mkdir(exist_ok=True)
    source_manifest=read(DEST/'SINGLE_PANORAMAS.json')
    singles={int(r['capture_id']):r for r in source_manifest['records']}
    temporal={r['pair_id']:r for r in read(BASE/'set_design_10_20261013/temporal/CONSTRUCTION_PHOTO_AUDIT.json')['records']}
    assignments=[('SET06A',OUT/'sets/ROBUST_URBAN_EDGE_KEEP_LAKE_FOREST.json','Zürich + Rifferswil','City street and peri-urban edge; lake, woodland and both temporal pairs retained.'),('SET06B',OUT/'sets/TWO_URBAN_EDGE_KEEP_LAKE_FOREST.json','La Chaux-de-Fonds + Rifferswil','Alternative city setting with the same peri-urban edge, lake, woodland and temporal pairs.'),('SET06',BASE/'set_design_10_20261013/sets/SET06.json','Original baseline','The original set, preserved for direct comparison.')]
    panels=[];bindings={}
    for name,path,title,summary in assignments:
        s=read(path);exposures=[];bindings[str(path)]=sha(path)
        for x in s['singles']:
            place=' / '.join(x['municipality']) if isinstance(x['municipality'],list) else x['municipality']
            place=PLACE_LABELS.get(x['capture_id'],place)
            r=singles.get(x['capture_id'])
            common={'phase':'single','phase_label':'Single-site archive','label':place,'capture_id':x['capture_id'],'e':x['e'],'n':x['n']}
            if r and r['ready']:
                assert r['date']==x['capture_dates'][0]
                p=copy_bound(r['image'],r['image_sha256'])
                exposures.append(common|{'date':r['date'],'source_image':r['image'],'source_sha256':r['image_sha256'],'display_path':str(p),'panorama_identity':r['pano_id'],'full_panorama':True,'coverage_type':r['coverage_type']})
            else:
                assert x['capture_id']==197716
                p,sources=camera_view_fallback(x)
                exposures.append(common|{'date':x['capture_dates'][0],'display_path':str(p),'display_sha256':sha(p),'source_photos':sources,'full_panorama':False,'limitation':'Exact historical metadata unavailable; four archived corrected views shown separately. Earlier correction used a nearby calibration donor; no new panorama inferred.'})
        for p in s['temporal_pairs']:
            a=temporal[p['pair_id']]
            for phase in ['before','after']:
                e=a['endpoints'][phase];pathp=copy_bound(e['panorama_path'],e['panorama_sha256'])
                assert e['held_full_equirectangular'] and e['declared_coverage']==1
                exposures.append({'phase':phase,'phase_label':phase.upper()+' · temporal pair','label':p['municipality']+' · '+phase,'date':e['date'],'source_image':e['panorama_path'],'source_sha256':e['panorama_sha256'],'display_path':str(pathp),'scene_id':e['scene_id'],'pair_id':p['pair_id'],'panorama_identity':e['scene_id'],'full_panorama':True})
        assert len(exposures)==10 and len({x.get('capture_id',x.get('pair_id')) for x in exposures})==8
        panel={'display_id':name,'title':title,'summary':summary,'exposures':exposures}
        panel['contact_sheet']=contact_sheet(name,exposures);panels.append(panel)
    head='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human study | Whole sets in panoramas</title><style>body{margin:0;background:#f7f6f1}main{padding:28px 24px;max-width:1820px;margin:auto}'+CSS+'</style></head><body><main>'
    standalone=DEST/'WHOLE_SETS.html'
    standalone.write_text(head+gallery(panels,'')+'<p><a href="../SET06_URBAN_OPTIONS.html">Detailed set comparison and scientific evidence</a></p></main><script>'+JS+'</script></body></html>')
    prior=DEST/'prior_report/SET06_URBAN_OPTIONS.html';text=prior.read_text()
    assert text.count('<main>')==1 and text.count('</body>')==1
    text=text.replace('</head>','<style>'+CSS+'</style></head>',1)
    text=text.replace('<main>','<main>'+gallery(panels,'whole_sets/')+'<hr><p class="small">Detailed design evidence follows. The whole-set overview above changes presentation only.</p>',1)
    text=text.replace('</body>','<script>'+JS+'</script></body>',1)
    (OUT/'SET06_URBAN_OPTIONS.html').write_text(text)
    unique_full=len({e['source_sha256'] for p in panels for e in p['exposures'] if e['full_panorama']})
    result={'complete':True,'created_at':datetime.now(timezone.utc).isoformat(),'panels':panels,'panel_bindings':bindings,'single_panorama_manifest_sha256':sha(DEST/'SINGLE_PANORAMAS.json'),'generator_sha256':sha(__file__),'unique_full_panoramas':unique_full,'unstitched_capture_ids':[197716],'all_requested_captures_stitched':False,'source_preserving':True,'selected_sites_changed':False,'scores_changed':False,'display_order_is_experimental_order':False,'original_prior_report_sha256':sha(prior),'outputs':{str(p):sha(p) for p in [standalone,OUT/'SET06_URBAN_OPTIONS.html']},'browser_rendering_verified':False}
    (DEST/'GALLERY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'complete':True,'panels':len(panels),'unique_full_panoramas':unique_full,'unstitched_capture_ids':[197716],'standalone':str(standalone)}))

if __name__=='__main__':main()
