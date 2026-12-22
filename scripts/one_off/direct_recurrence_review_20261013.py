#!/usr/bin/env python3
"""LOCAL ONLY photographic review of supplied direct-profile retrieval results.

Input (order is authoritative; this script never selects or ranks matches):
 {"schema":"direct-recurrence-review-input-v1", "model":"...", "metric":"...",
  "selection":"numerical query and candidate selection rule", "queries":[
   {"capture_id":123, "e":2600000, "n":1200000,
    "comparisons":[{"label":"At least 50 km away", "candidates":[
      {"capture_id":456,"profile_distance":0.2,"geographic_distance_km":70,
       "rank":1}]}]}]}
A query can instead provide a single `candidates` list. Other scalar fields are
retained in REVIEW.json and shown under supplied measurements. No predictor,
metric, nearest-neighbour search, geographic class or new naming is introduced.

Exact arbitrary capture IDs resolve through the frozen release, canonical frame
manifest and corpus_tars. Existing cached constituent views/panoramas are reused;
otherwise only requested exact members are read from local canonical archives.
Missing photographs retain their place in the review. --cached-only disables
archive reads. Run with the repository's baukultur_vpr conda environment.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
WORK = Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/example_work')
CATALOG = Path('/media/jubooz/DISK_4/atlas_area_photos_20261012/index.json')
PANORAMAS = Path('/media/jubooz/DISK_4/direction_profiles_20261010')
MANIFEST = ROOT/'graph_pipeline/outputs_v2_vitl/manifest.parquet'
SCHEMA = 'direct-recurrence-photographic-review-v1'
SOURCES = ['google','mapillary_pano','mapillary_pano_ch','apple','commons','flickr','mapillary_sequence','mapillary_expansion']


def readj(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()
def dump(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def esc(value): return html.escape(str(value),quote=True)
def scalar(value):
    if hasattr(value,'item'): value=value.item()
    if isinstance(value,float) and not math.isfinite(value): return None
    return value

def normalise(data):
    queries=data.get('queries')
    if not isinstance(queries,list) or not queries: raise ValueError('Input needs a nonempty queries list')
    ids=set()
    for q in queries:
        q['capture_id']=int(q['capture_id']);ids.add(q['capture_id'])
        if 'comparisons' not in q:
            q['comparisons']=[{'label':'Supplied nearest matches','candidates':q.get('candidates',[])}]
        for comparison in q['comparisons']:
            if not isinstance(comparison.get('candidates'),list): raise ValueError('Comparison requires candidates list')
            for i,c in enumerate(comparison['candidates']):
                if c is None:
                    c={'capture_id':None,'status':'No supported candidate supplied'};comparison['candidates'][i]=c
                if c.get('capture_id') is None:continue
                c['capture_id']=int(c['capture_id']);ids.add(c['capture_id'])
    return sorted(ids)


def same_metadata(item,photo):
    for key,alias in [('e','capture_e'),('n','capture_n')]:
        value=item.get(key,item.get(alias))
        if value is not None and photo.get(key) is not None and abs(float(value)-photo[key])>.02:
            raise ValueError(f'Capture {item["capture_id"]} {key} differs from frozen release')
    for key in ('group_id','source_code'):
        if item.get(key) is not None and int(item[key])!=photo[key]:
            raise ValueError(f'Capture {item["capture_id"]} {key} differs from frozen release')


def recover(ids,out,cached_only=False,workers=2):
    import pandas as pd
    import pyarrow.parquet as pq
    from PIL import Image,ImageOps
    sys.path.insert(0,str(ROOT/'graph_pipeline'))
    import corpus_tars
    frames_dir=out/'images';frames_dir.mkdir(exist_ok=True)
    cols=['capture_id','capture_key','capture_e','capture_n','group_id','source_code','n_supported_views','n_canonical_views']
    positions=pq.read_table(RELEASE/'captures.parquet',columns=cols,filters=[('capture_id','in',ids)]).to_pandas()
    if positions.capture_id.duplicated().any(): raise ValueError('Duplicate frozen capture identity')
    rows=pq.read_table(RELEASE/'views.parquet',columns=['capture_id','global_index','view_in_capture','n_usable','usable_bits'],filters=[('capture_id','in',ids)]).to_pandas()
    if (rows.n_usable<=0).any() or rows.global_index.duplicated().any(): raise ValueError('Invalid frozen supported-view identities')
    rows['view_slot']=rows.view_in_capture.map(lambda v:f'supported view {int(v)}')
    mcols=['global_index','image_uid','source','embedding_file','sample_key','image_type','suffix','crop_version']
    manifest=pq.read_table(MANIFEST,columns=mcols,filters=[('global_index','in',rows.global_index.tolist())]).to_pandas()
    frames=rows.merge(manifest,on='global_index',validate='one_to_one')
    if len(frames)!=len(rows): raise ValueError('Missing exact canonical frame identity in manifest')
    frames.to_parquet(out/'frames.parquet',index=False)
    photos={}
    for row in positions.to_dict('records'):
        cid=int(row['capture_id']);source=int(row['source_code'])
        photos[cid]=dict(capture_id=cid,capture_key=str(row['capture_key']),e=float(row['capture_e']),n=float(row['capture_n']),group_id=int(row['group_id']),source_code=source,source=SOURCES[source],supported_views=int(row['n_supported_views']),canonical_views=int(row['n_canonical_views']),views=[],missing_views=[])
    counts=frames.groupby('capture_id').size().to_dict()
    for cid,p in photos.items():
        if counts.get(cid,0)!=p['supported_views']:raise ValueError(f'Frozen supported-view count differs for capture {cid}')
    for cid in ids:
        if cid not in photos: photos[cid]=dict(capture_id=cid,views=[],missing_views=[],unavailable='Capture ID absent from frozen release')
    cached={}
    if (WORK/'retrieval.jsonl').exists():
        for line in (WORK/'retrieval.jsonl').read_text().splitlines():
            r=json.loads(line)
            if 'global_index' in r and 'pixel_sha256' in r: cached[int(r['global_index'])]=r
    cached_meta=pd.read_parquet(WORK/'frames.parquet',columns=['global_index','image_uid','capture_id']).set_index('global_index') if (WORK/'frames.parquet').exists() else None
    catalog={int(p['capture_id']):p for p in readj(CATALOG)['records']} if CATALOG.exists() else {}

    def save_existing(row):
        gid=int(row.global_index);dest=frames_dir/f'{gid}.jpg';receipt=dest.with_suffix('.json')
        base=dict(capture_id=int(row.capture_id),global_index=gid,image_uid=str(row.image_uid),source=str(row.source),view_slot=str(row.view_slot),retained_patches=int(row.n_usable),suffix=str(row.suffix),image_type=str(row.image_type),crop_version=scalar(row.crop_version))
        if receipt.exists() and dest.exists():
            rec=readj(receipt)
            if any(rec.get(k)!=base[k] for k in ('capture_id','global_index','image_uid')) or sha(dest)!=rec['image_sha256']: raise ValueError(f'Local photo receipt changed for {gid}')
            return rec
        src=WORK/f'{gid}.jpg';r=cached.get(gid)
        if r and src.exists() and cached_meta is not None and gid in cached_meta.index:
            identity=cached_meta.loc[gid]
            if str(identity.image_uid)!=str(row.image_uid) or int(identity.capture_id)!=int(row.capture_id): raise ValueError(f'Cached image UID mismatch for {gid}')
            if r.get('identity_status') not in ('identical','equivalent_not_identical'): return None
            digest=sha(src);record=catalog.get(int(row.capture_id),{})
            if record.get('global_index')==gid and record.get('thumbnail_sha256') and digest!=record['thumbnail_sha256']: raise ValueError('Catalog thumbnail checksum mismatch')
            shutil.copyfile(src,dest)
            rec={**base,'file':f'images/{gid}.jpg','image_sha256':digest,'raw_member_sha256':r['pixel_sha256'],'identity_status':r['identity_status'],'archive':r['tar'],'retrieval':'existing canonical-identity receipt and matching capture/image UID','image_transform':'existing complete-view display thumbnail'}
            dump(receipt,rec);return rec
        return None

    found={};todo=[]
    for row in frames.itertuples():
        rec=save_existing(row)
        if rec:found[int(row.global_index)]=rec
        else:todo.append(row)
    failures={}
    def extract(item):
        embedding,records=item;wanted={corpus_tars.member_name(r):r for r in records};result={};errors={}
        if len(wanted)!=len(records): raise ValueError('Distinct requested frames share an archive member')
        try:
            # Regular tar iteration seeks over unrequested JPEG bytes, and only
            # decodes exact requested names. No filename glob or spatial fallback.
            archive,path,status=corpus_tars.open_tar(embedding_file=embedding)
            with archive:
                for member in archive:
                    r=wanted.pop(member.name,None)
                    if r is None:continue
                    gid=int(r.global_index);raw=archive.extractfile(member).read()
                    with Image.open(io.BytesIO(raw)) as image:
                        photo=ImageOps.exif_transpose(image).convert('RGB');photo.thumbnail((768,768),Image.Resampling.LANCZOS)
                        dest=frames_dir/f'{gid}.jpg';photo.save(dest,quality=92)
                    rec=dict(capture_id=int(r.capture_id),global_index=gid,image_uid=str(r.image_uid),source=str(r.source),view_slot=str(r.view_slot),retained_patches=int(r.n_usable),suffix=str(r.suffix),image_type=str(r.image_type),crop_version=scalar(r.crop_version),file=f'images/{gid}.jpg',image_sha256=sha(dest),raw_member_sha256=hashlib.sha256(raw).hexdigest(),identity_status=status,archive=str(path),member=member.name,retrieval='corpus_tars.open_tar + exact manifest member',image_transform='full view, EXIF orientation, contained within 768px, JPEG92')
                    dump(dest.with_suffix('.json'),rec);result[gid]=rec
                    if not wanted:break
            for r in wanted.values(): errors[int(r.global_index)]='Exact member absent from canonical archive'
        except Exception as exc:
            for r in records:
                if int(r.global_index) not in result: errors[int(r.global_index)]=str(exc)
        return result,errors
    if cached_only:
        failures={int(r.global_index):'Not in existing image cache; archive recovery disabled' for r in todo}
    elif todo:
        grouped={}
        for row in todo:grouped.setdefault(row.embedding_file,[]).append(row)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i,(result,errors) in enumerate(pool.map(extract,grouped.items())):
                found.update(result);failures.update(errors)
                print(json.dumps({'archives_complete':i+1,'archives_total':len(grouped),'views_recovered':len(found),'unavailable_views':len(failures)}),flush=True)
    for row in frames.sort_values(['capture_id','global_index']).itertuples():
        cid,gid=int(row.capture_id),int(row.global_index)
        if gid in found:
            found[gid]['usable_bits_hex']=f'{int(row.usable_bits):016x}'
            photos[cid]['views'].append(found[gid])
        else:photos[cid]['missing_views'].append({'global_index':gid,'image_uid':str(row.image_uid),'reason':failures.get(gid,'Unavailable')})
    panoramas=readj(PANORAMAS/'profiles.json').get('panoramas',{}) if (PANORAMAS/'profiles.json').exists() else {}
    for cid,p in photos.items():
        panorama=panoramas.get(str(cid))
        if panorama and set(panorama['global_indices']).issubset({v['global_index'] for v in p['views']}):
            if abs(panorama['east']-p['e'])>.02 or abs(panorama['north']-p['n'])>.02:raise ValueError('Panorama capture coordinates mismatch')
            src=PANORAMAS/Path(panorama['file']).name
            if src.exists() and sha(src)==panorama['image_sha256']:
                dest=frames_dir/f'panorama_{cid}.webp';shutil.copyfile(src,dest)
                p['panorama']={**panorama,'file':str(dest.relative_to(out)),'orientation':'provider-relative, not guaranteed north','note':'Existing geometric stitch, supported equatorial band; all constituent IDs shown below'}
        p['resolved_views']=len(p['views'])
        p['identity_status_counts']=dict(Counter(v['identity_status'] for v in p['views']))
    return photos


def metrics(item):
    ignore={'label','capture_id','photo','comparisons','candidates','e','n','capture_e','capture_n','source','source_code','group_id','global_index'}
    pairs=[(k,v) for k,v in item.items() if k not in ignore and isinstance(v,(str,int,float,bool))]
    return '<dl>'+''.join(f'<dt>{esc(k.replace("_"," "))}</dt><dd>{esc(format(v,".6g") if isinstance(v,float) else v)}</dd>' for k,v in pairs)+'</dl>' if pairs else ''


def mask_html(v):
    if not v.get('usable_bits_hex'):return ''
    bits=int(v['usable_bits_hex'],16)
    cells=''.join(f'<rect x="{i%8*10}" y="{i//8*10}" width="9" height="9" fill="{"#bddfc7" if (bits>>i)&1 else "#333"}"/>' for i in range(64))
    return '<details><summary>Retained locations in the model crop</summary><svg viewBox="0 0 80 80" width="100" height="100" role="img" aria-label="Eight by eight retained cell positions, light means retained">'+cells+'</svg><br>Light cells contributed to this capture profile. This is the model crop grid, not an overlay on the full context photograph.</details>'


def photo_html(p):
    images=[]
    if p.get('panorama'):
        pano=p['panorama'];images.append(f'<figure class="panorama"><a href="{esc(pano["file"])}"><img src="{esc(pano["file"])}" loading="lazy" alt="Existing panorama of capture {p["capture_id"]}"></a><figcaption>{esc(pano["note"])}. Orientation: {esc(pano["orientation"])}.</figcaption></figure>')
    views=[]
    for v in p['views']:
        identity='Original archive identity' if v['identity_status']=='identical' else 'Equivalent corrected archive, not identical original encoding pixels'
        views.append(f'<figure><a href="{esc(v["file"])}"><img src="{esc(v["file"])}" loading="lazy" alt="Capture {p["capture_id"]}, frame {v["global_index"]}"></a><figcaption>Frame {v["global_index"]} · {esc(v["view_slot"])} · {v["retained_patches"]}/64 admitted patches<br>{identity}{mask_html(v)}<details><summary>Exact image identity</summary><code>{esc(v["image_uid"])}</code><br>File SHA256: <code>{v["image_sha256"]}</code><br>Raw member SHA256: <code>{v["raw_member_sha256"]}</code><br>{esc(v["retrieval"])}</details></figcaption></figure>')
    images.append('<div class="views">'+''.join(views)+'</div>')
    if p.get('missing_views'):images.append('<p class="missing">Unavailable exact frames: '+', '.join(str(v['global_index']) for v in p['missing_views'])+'. No substitute images were chosen.</p>')
    if not p['views']:images.append('<p class="missing">Exact photograph unavailable. '+esc(p.get('unavailable','See retrieval status in REVIEW.json.'))+'</p>')
    return ''.join(images)


def card(item,photos,title,query=None):
    if item.get('capture_id') is None:
        return f'<article class="capture"><h4>{esc(title)} · no supported match</h4><p class="missing">No eligible counterpart was supplied for this condition. This is missing support, not evidence of uniqueness.</p>{metrics(item)}</article>'
    p=photos[item['capture_id']];same_metadata(item,p)
    geo=''
    if query and all(k in p and k in query for k in ('e','n')):
        distance=math.hypot(p['e']-query['e'],p['n']-query['n'])/1000
        supplied=item.get('geographic_distance_km')
        if supplied is not None and abs(float(supplied)-distance)>.002:raise ValueError('Supplied geographic distance differs from exact capture coordinates')
        item['geographic_distance_km']=distance
        same_group=(p.get('group_id',-1)>=0 and query.get('group_id',-2)>=0 and p['group_id']==query['group_id'])
        geo=f'<span>{distance:.2f} km from query</span><span>{"SAME acquisition group" if same_group else "Different recorded groups" if p.get("group_id",-1)>=0 and query.get("group_id",-1)>=0 else "Acquisition independence unknown"}</span>'
    coordinates=f'{p["e"]:.1f}, {p["n"]:.1f} · EPSG:2056' if 'e' in p else 'Coordinates unavailable'
    return f'<article class="capture"><h4>{esc(title)} · capture {p["capture_id"]}</h4><div class="tags"><span>{esc(p.get("source","source unavailable"))}</span><span>Group {esc(p.get("group_id","unknown"))}</span><span>{coordinates}</span>{geo}</div>{metrics(item)}{photo_html(p)}</article>'


CSS='''*{box-sizing:border-box}html{color-scheme:dark}body{margin:0;background:#080808;color:#eee;font:15px/1.5 Arial,sans-serif}main{max-width:1600px;padding:32px;margin:auto}h1{font-size:36px;line-height:1.1;font-weight:500}h2{font-size:28px}h3{font-size:20px}h4{font-size:17px;font-weight:500;margin:0 0 12px}a{color:#bcded2}header p{max-width:1000px;color:#bbb}.notice{border:1px solid #555;padding:18px;background:#141414}.query{border-top:1px solid #777;padding-top:28px;margin-top:50px}.capture{padding:20px;background:#111;border:1px solid #363636;min-width:0}.query>.capture{background:#17211d}.candidates{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr));gap:18px;margin:20px 0}.views{display:flex;flex-wrap:wrap;gap:12px}.views figure{flex:1 1 210px;max-width:460px}.views img{height:235px;max-width:100%;object-fit:contain}.panorama img{width:100%;max-height:270px;object-fit:contain}figure{margin:0 0 14px}figcaption{font-size:12px;color:#bbb;overflow-wrap:anywhere}code{font-size:11px;overflow-wrap:anywhere}.tags{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:12px}.tags span{font-size:12px;padding:4px 8px;border:1px solid #4a4a4a}dl{display:grid;grid-template-columns:1fr 1fr;font-size:13px;gap:3px 18px;padding:12px 0;border-block:1px solid #333}dt{color:#aaa}dd{margin:0;overflow-wrap:anywhere}.missing{color:#e8bd88}nav{display:flex;gap:14px;flex-wrap:wrap}details{margin:10px 0}summary{cursor:pointer}footer{margin-top:45px;color:#aaa}@media(max-width:700px){main{padding:18px}.views figure{max-width:none}.views img{height:auto;width:100%}}'''


def build(input_path,out,cached_only=False,workers=2):
    input_path,out=Path(input_path).resolve(),Path(out).resolve()
    if out.is_relative_to(ROOT/'webapp') or out.is_relative_to(ROOT/'webapp_v2') or 'cloudflare_' in str(out):raise ValueError('Local review only: output may not be a public site directory')
    if out.exists() and any(out.iterdir()) and not (out/'REVIEW.json').exists() and not (out/'INPUT.json').exists():raise ValueError('Refusing to overwrite an unrelated output directory')
    data=readj(input_path);ids=normalise(data);out.mkdir(parents=True,exist_ok=True)
    old=readj(out/'INPUT.json') if (out/'INPUT.json').exists() else None
    if old is not None and old!=readj(input_path):raise ValueError('Input changed; use a new output directory')
    shutil.copyfile(input_path,out/'INPUT.json')
    freeze=readj(RELEASE/'release/freeze.json');model=freeze['primary']
    if data.get('model') and data['model']!=model:raise ValueError('Review model differs from frozen capture/row release')
    photos=recover(ids,out,cached_only,workers)
    sections=[]
    for index,q in enumerate(data['queries']):
        query=photos[q['capture_id']]
        blocks=[card(q,photos,'Query')]
        for comparison in q['comparisons']:
            candidates=comparison['candidates']
            blocks.append(f'<h3>{esc(comparison.get("label","Supplied matches"))}</h3>'+metrics(comparison)+'<div class="candidates">'+''.join(card(c,photos,f'Match {i+1}',query) for i,c in enumerate(candidates))+'</div>')
        sections.append(f'<section class="query" id="q{index}"><h2>Query {index+1} · capture {q["capture_id"]}</h2>'+''.join(blocks)+'</section>')
    report={'schema':SCHEMA,'local_only':True,'model':model,'metric':data.get('metric'),'selection':data.get('selection'),'input_sha256':sha(input_path),'producer_sha256':sha(__file__),'all_input_queries_and_candidates_retained':True,'unique_captures':len(ids),'captures_with_photos':sum(bool(p['views']) for p in photos.values()),'resolved_views':sum(len(p['views']) for p in photos.values()),'unavailable_views':sum(len(p['missing_views']) for p in photos.values()),'photos':list(photos.values()),'queries':data['queries'],'source_bindings':{'freeze_sha256':sha(RELEASE/'release/freeze.json'),'views':str(RELEASE/'views.parquet'),'captures':str(RELEASE/'captures.parquet'),'manifest':str(MANIFEST)},'display':'All supplied matches remain in their input order. Photographs show complete context, including image parts excluded analytically. Each scored capture may combine multiple supported canonical views; all recovered supported views are shown. No neighboring photograph substitutes for a missing exact identity.'}
    dump(out/'REVIEW.json',report)
    nav=''.join(f'<a href="#q{i}">{i+1}: {q["capture_id"]}</a>' for i,q in enumerate(data['queries']))
    page=f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Direct visual-profile matches · local review</title><style>{CSS}</style></head><body><main><header><p>Local photographic evidence</p><h1>Direct visual-profile matches</h1><p>{esc(data.get("metric","Supplied direct-profile comparisons"))}</p><p><strong>Selection:</strong> {esc(data.get("selection","Not supplied. This review preserves the input order without choosing examples."))}</p><div class="notice">{esc(report["display"])}<br>{report["captures_with_photos"]}/{len(ids)} exact captures illustrated; {report["resolved_views"]} constituent views recovered, {report["unavailable_views"]} unavailable. These photographs illustrate measured retrievals; they do not independently validate human-perceived equivalence.</div><p><a href="INPUT.json">Original measurements</a> · <a href="REVIEW.json">Image identities and retrieval receipts</a></p><nav>{nav}</nav></header>'+''.join(sections)+'</main></body></html>'
    (out/'index.html').write_text(page)
    print(json.dumps({'review':str(out/'index.html'),'captures_with_photos':report['captures_with_photos'],'unique_captures':len(ids),'resolved_views':report['resolved_views'],'unavailable_views':report['unavailable_views']},indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--cached-only',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.workers<1:parser.error('--workers must be positive')
    build(args.input,args.output or args.input.parent/'photographic_review',args.cached_only,args.workers)
