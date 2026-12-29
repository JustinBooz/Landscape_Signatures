#!/usr/bin/env python3
"""Bind expansion JPEGs to extractor items and canonical pixel QC.

This post-render adapter does not inspect images for scientific content. It
computes the registered crop-artifact flags and writes metadata-only feature
catalogs after an extractor run; feature tensors are never deserialized here.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

REPO=Path(__file__).resolve().parents[3]
RF=REPO/'scripts/archive_ingestion/reproject_fix.py'
EXPECTED={'dino':4096,'aim':4096,'vjepa2':1664}

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())
def binding(p):
    p=Path(p); return {'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha_file(p)}
def load(p): return json.loads(Path(p).read_text())
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def safe_uid(uid): return re.sub(r'[^A-Za-z0-9_.-]+','_',uid)

def views(args):
    out=Path(args.out);plan=load(Path(args.collection)/'plan.json');render_path=Path(args.collection)/'render_receipt.json';render=load(render_path)
    if render.get('complete')!=len(plan.get('captures',[])) or render.get('not_complete')!=0:
        raise ValueError('render receipt is incomplete; no extractor manifest emitted')
    sys.path.insert(0,str(REPO/'scripts/archive_ingestion'))
    from reproject_fix import crop_qc_flags
    captures={c['key']:c for c in plan['captures']}; flat=[]; qrows=[]; items=[]; quartet_rows=[]
    for rec in render['records']:
        if rec.get('status')!='complete': continue
        c=captures[rec['key']]; p=Path(args.collection)/'rendered'/f"google_{c['id']}.json"; m=load(p)
        if m.get('status')!='complete' or len(m.get('views',[]))!=8: raise ValueError(f'incomplete expected eight-view record: {p}')
        flags_by_phase={}; rows_by_phase={}
        for v in m['views']:
            image=Path(v['path']); got=binding(image)
            if got['sha256']!=v['sha256']: raise ValueError(f'view SHA mismatch: {image}')
            phase=v['phase']; i=int(v['view_index']); variant=f"eq{m['target_equirectangular'][0]}_fov64"
            uid=f"{rec['key']}|{variant}|{phase}|v{i}"
            row={'uid':uid,'capture_key':rec['key'],'variant':variant,'phase':phase,'view_index':i,
                 'path':str(image.resolve()),'sha256':got['sha256'],'width':v['width'],'height':v['height'],
                 'fov_deg':64,'equirectangular_width':m['target_equirectangular'][0],
                 'pixels_per_degree':m['target_equirectangular'][0]/360.0,
                 'degrees_per_pixel':360.0/m['target_equirectangular'][0],
                 'rendered_view_binding':got,'per_panorama_manifest':binding(p)}
            flat.append(row);items.append({'uid':uid,'path':row['path'],'sha256':row['sha256']})
            with Image.open(image) as im:
                if im.size!=(518,518): raise ValueError(f'view dimensions mismatch: {image}')
                flags=crop_qc_flags(np.asarray(im.convert('RGB')))
            flags_by_phase.setdefault(phase,[]).append((i,flags));rows_by_phase.setdefault(phase,[]).append(row)
        for phase in ('phase0','phase45'):
            fs=[v for _,v in sorted(flags_by_phase.get(phase,[]))]
            if len(fs)!=4: raise ValueError(f'{rec["key"]} {phase}: expected four QC rows')
            qrows.append({'capture_key':rec['key'],'variant':f"eq{m['target_equirectangular'][0]}_fov64",'phase':phase,
                          'qc_flags_by_view':fs,'any_magenta_glitch':any('magenta_glitch' in f for f in fs),
                          'per_panorama_manifest':binding(p)})
    for edge in plan['edges']:
        keys=edge.get('keys',[])
        selected=[r for r in flat if r['capture_key'] in keys and r['phase']=='phase0']
        widths={r['equirectangular_width'] for r in selected}
        if len(keys)!=4 or len({r['capture_key'] for r in selected})!=4 or len(widths)!=1:
            raise ValueError(f"quartet {edge.get('quartet_id')} lacks four uniquely bound equal-canvas captures")
        quartet_rows.append({'quartet_id':edge.get('quartet_id'),'keys':edge.get('keys'),
                             'label':edge.get('label'),'scale':edge.get('scale'),'stl_type':edge.get('stl_type'),
                             'datepair':edge.get('datepair'),'cell_bindings':{'cells_5km':edge.get('cells_5km'),'cells_20km':edge.get('cells_20km')},
                             'distance_m':edge.get('between_place_distance_m')})
    flat.sort(key=lambda r:(r['capture_key'],r['variant'],r['phase'],r['view_index']))
    items.sort(key=lambda r:r['uid'])
    flat_path=out/'views_flat.jsonl';flat_path.parent.mkdir(parents=True,exist_ok=True)
    flat_path.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in flat))
    item_path=out/'extractor_items.json';dump(item_path,{'schema':'panorama_frozen_encoder_items_v1','items':items})
    qc_path=out/'pixel_qc.json';dump(qc_path,{'schema':'matched_view_pixel_qc_expansion_v1','rule_source':'scripts/archive_ingestion/reproject_fix.py::crop_qc_flags',
        'rule_source_binding':binding(RF),'render_binding':binding(render_path),'rows':qrows,
        'counts':{'capture_phase_variants':len(qrows),'any_magenta_glitch':sum(r['any_magenta_glitch'] for r in qrows)}})
    receipt={'schema':'panorama_expansion_view_manifest_v1','plan_binding':binding(Path(args.collection)/'plan.json'),
        'render_receipt_binding':binding(render_path),'source_bindings':{'collector':binding(REPO/'scripts/landscape_qualification/national/panorama_expansion_collect.py'),'qc_rule':binding(RF)},
        'files':{'views_flat':binding(flat_path),'extractor_items':binding(item_path),'pixel_qc':binding(qc_path)},
        'capture_count':len({r['capture_key'] for r in flat}),'view_rows':len(flat),'quartets':quartet_rows,
        'effective_resolution_definition':'equirectangular source pixels per degree = width/360; degrees per pixel = 360/width. Perspective output is interpolated.'}
    dump(out/'manifest_receipt.json',receipt)
    print(json.dumps({'views':len(flat),'captures':receipt['capture_count'],'qc_glitch':str(qc_path),'items':str(item_path)}))

def feature_catalog(args):
    runp=Path(args.run_dir)/args.model/'run.json'; run=load(runp)
    if run.get('model')!=args.model or run.get('status') not in ('complete','completed'):
        raise ValueError('run.json must match model and be complete')
    if int(run.get('completed_rows',-1))!=int(run.get('total_rows',-2)):
        raise ValueError('run row count incomplete')
    manifestp=Path(run['manifest']); manifest=load(manifestp)
    if sha_file(manifestp)!=run.get('manifest_sha256'): raise ValueError('extractor manifest binding changed')
    items=manifest.get('items',[]); out=[]
    for item in items:
        uid=item['uid']; fp=Path(args.run_dir)/args.model/'features'/(safe_uid(uid)+'.pt');sp=fp.with_suffix('.json')
        side=load(sp)
        if side.get('uid')!=uid or side.get('model')!=args.model or side.get('version_key')!=run['version_key']:
            raise ValueError(f'feature sidecar binding mismatch: {uid}')
        fh,sh=sha_file(fp),sha_file(sp)
        if side.get('feature_sha256')!=fh or side.get('input_sha256')!=item.get('sha256'):
            raise ValueError(f'feature or input hash mismatch: {uid}')
        bits=uid.rsplit('|',3)
        if len(bits)!=4 or not bits[3].startswith('v'): raise ValueError(f'bad deterministic UID: {uid}')
        capture,variant,phase,vindex=bits
        out.append({'model':args.model,'capture_key':capture,'variant':variant,'phase':phase,'view_index':int(vindex[1:]),
            'uid':uid,'image_path':str(Path(item['path']).resolve()),'image_sha256':item['sha256'],
            'feature_path':str(fp.resolve()),'feature_sha256':fh,'feature_sidecar_path':str(sp.resolve()),
            'feature_sidecar_sha256':sh,'run_json_path':str(runp.resolve()),'version_key':run['version_key'],
            'manifest_sha256':run['manifest_sha256'],'model_dim':EXPECTED[args.model],
            'stored_dtype':side.get('stored_dtype',side.get('dtype')),'inference_dtype':side.get('inference_dtype')})
    dest=Path(args.out);dump(dest,{'schema':'panorama_expansion_feature_catalog_v1','model':args.model,
        'run_json_binding':binding(runp),'extractor_manifest_binding':binding(manifestp),'rows':out})
    print(json.dumps({'model':args.model,'rows':len(out),'out':str(dest),'run_status':run['status']}))

def overview(args):
    base=Path(args.collection);plan=load(base/'plan.json')
    render_path=base/'render_receipt.json'
    full=load(render_path)
    if full.get('complete')!=len(plan.get('captures',[])) or full.get('not_complete')!=0:
        render_path=base/'render_receipt_prefix64.json'
        if not render_path.exists(): raise ValueError('no complete full or preserved prefix render receipt')
    render=load(render_path)
    complete={r['key'] for r in render.get('records',[]) if r.get('status')=='complete'}
    roster=[c for c in plan['captures'] if c['key'] in complete]
    if args.limit: roster=roster[:args.limit]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for c in roster:
        mp=base/'rendered'/f"google_{c['id']}.json";m=load(mp)
        vs=sorted([v for v in m['views'] if v['phase']=='phase0'],key=lambda v:v['view_index'])
        if len(vs)!=4: raise ValueError(f'prefix panorama has incomplete phase0 views: {c["key"]}')
        rows.append((c,m,vs))
    page_rows=[]
    for start in range(0,len(rows),args.per_page):
        chunk=rows[start:start+args.per_page]; page=Image.new('RGB',(4*192,(args.per_page)*224),(248,248,248));draw=ImageDraw.Draw(page)
        for j,(c,m,vs) in enumerate(chunk):
            y=j*224; meta=c['metadata']; obs=meta.get('metadata',meta)
            date=obs.get('capture_date',{}); date=date.get('value','unknown') if isinstance(date,dict) else str(date)
            draw.text((0,y+2),f"{c['key']} | {date}",fill=(0,0,0))
            for i,v in enumerate(vs):
                if sha_file(v['path'])!=v['sha256']: raise ValueError('overview input hash mismatch')
                with Image.open(v['path']) as im: thumb=im.convert('RGB').resize((192,192),Image.Resampling.LANCZOS)
                page.paste(thumb,(i*192,y+24))
        dest=out/f"overview_{start//args.per_page:03d}.jpg";page.save(dest,'JPEG',quality=90,subsampling=0)
        page_rows.append({'binding':binding(dest),'captures':[{'key':c['key'],'date':(c['metadata'].get('capture_date',{}).get('value') if isinstance(c['metadata'].get('capture_date'),dict) else c['metadata'].get('capture_date'))} for c,_,_ in chunk]})
    receipt={'schema':'panorama_expansion_overview_v1','render_receipt_binding':binding(render_path),
        'plan_binding':binding(base/'plan.json'),'count':len(rows),'per_page':args.per_page,
        'pages':page_rows}
    dump(out/'overview_receipt.json',receipt);print(json.dumps({'panoramas':len(rows),'pages':len(receipt['pages']),'receipt':str(out/'overview_receipt.json')}))

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('views');a.add_argument('--collection',required=True);a.add_argument('--out',required=True)
    b=sub.add_parser('feature-catalog');b.add_argument('--run-dir',required=True);b.add_argument('--model',required=True,choices=EXPECTED);b.add_argument('--out',required=True)
    c=sub.add_parser('overview');c.add_argument('--collection',required=True);c.add_argument('--out',required=True);c.add_argument('--per-page',type=int,default=8);c.add_argument('--limit',type=int)
    x=ap.parse_args();views(x) if x.cmd=='views' else feature_catalog(x) if x.cmd=='feature-catalog' else overview(x)
if __name__=='__main__': main()
