#!/usr/bin/env python3
"""Resumable, source-bound Google panorama collection and matched rendering.

This adapter is intentionally Google-only: upstream resolves exact pano IDs and
freezes comparison edges. It retains original tile responses and emits matched
64-degree 518px perspective views at a common equirectangular bandwidth.
"""
from __future__ import annotations

import argparse, fcntl, hashlib, importlib.util, io, json, math, os, signal, sqlite3, time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/collection')
TRANSPORT = REPO / 'scripts/zug_wsl/acquisition.py'
RENDERER = REPO / 'scripts/landscape_qualification/national/panorama_matched_views.py'
RF_SOURCE = REPO / 'scripts/archive_ingestion/reproject_fix.py'
TARGET_W, TARGET_H, VIEW = 1664, 832, 518
YAW0 = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]

def digest(data: bytes) -> str: return hashlib.sha256(data).hexdigest()
def file_hash(path: Path) -> str: return digest(path.read_bytes())
def save(path: Path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n'); os.replace(tmp, path)
def read_bound(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), {'path': str(Path(path).resolve()), 'sha256': digest(raw), 'bytes': len(raw)}
def runtime():
    spec = importlib.util.spec_from_file_location('retained_acquisition', TRANSPORT)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def input_captures(obj):
    """Accept the frozen handoff (captures mapping) or selected_metadata catalog."""
    raw = obj.get('captures') if isinstance(obj, dict) else None
    if raw is None and isinstance(obj, dict):
        raw = {p.get('key', f"{p['provider']}:{p['id']}"): p for p in obj.get('panoramas', [])}
    if isinstance(raw, list): raw = {r.get('key', f"{r['provider']}:{r['id']}"): r for r in raw}
    if not isinstance(raw, dict): raise ValueError('Input needs captures mapping/list or panoramas list')
    out = {}
    bindings=[]
    for key, row in raw.items():
        provider = row.get('provider', 'google')
        if provider != 'google': continue
        pid = row.get('id') or row.get('panoid') or row.get('a_id')
        if not pid: raise ValueError(f'Google capture lacks exact ID: {key}')
        meta = row.get('metadata', row)
        sizes = meta.get('image_sizes') or meta.get('metadata', {}).get('image_sizes')
        tile = meta.get('tile_size') or meta.get('metadata', {}).get('tile_size') or {'x': 512, 'y': 512}
        if not sizes: raise ValueError(f'Exact capture {pid} has no image_sizes')
        # Use the largest supported level no wider than 1664 when available;
        # otherwise the smallest available level is retained and recorded.
        norm = []
        for z, s in enumerate(sizes):
            w, h = int(s.get('x', s.get('width'))), int(s.get('y', s.get('height')))
            if w > 0 and h > 0: norm.append((z, w, h))
        if not norm: raise ValueError(f'No valid native dimensions for {pid}')
        under = [v for v in norm if v[1] <= TARGET_W and v[2] <= TARGET_H and v[1] == 2*v[2]]
        z, w, h = max(under, key=lambda v: v[1]) if under else min(norm, key=lambda v: v[1])
        tw, th = int(tile.get('x', 512)), int(tile.get('y', 512))
        out[str(key)] = {'key': str(key), 'provider': 'google', 'id': str(pid), 'metadata': row,
                         'zoom': z, 'width': w, 'height': h, 'tile_width': tw, 'tile_height': th,
                         'asset_count': math.ceil(w/tw)*math.ceil(h/th),
                         'render_width': min(TARGET_W, w), 'render_height': min(TARGET_H, h),
                         'native_level_under_target': bool(under), 'image_sizes': norm}
        sb=row.get('source_binding') or row.get('binding') or row.get('detail_wire')
        if sb and sb.get('path') and sb.get('sha256'): bindings.append({'key':str(key),**sb})
    return out, bindings

def edge_ids(edge):
    if isinstance(edge.get('keys'),list):
        return [str(k).removeprefix('google:') for k in edge['keys']]
    found=[]
    for side in ('a','b'):
        item=edge.get(side,{})
        for field in ('id','panoid','a_id','b_id'):
            value=item.get(field)
            if value is not None and str(value) not in found: found.append(str(value))
    return found

def plan(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out/'plan.json').exists(): raise RuntimeError('Plan already frozen; use fetch/render to resume')
    source, binding = read_bound(args.input)
    captures, capture_bindings = input_captures(source)
    # Bind edge references without turning them into a candidate filter; every
    # exact capture is retained once and every declared edge remains explicit.
    edges = source.get('quartets', source.get('greedy_disjoint_contrast_edges', source.get('edges', [])))
    ids = set(captures)
    for edge in edges:
        refs=edge_ids(edge)
        if 'keys' in edge and (len(refs)!=4 or len(set(refs))!=4):
            raise ValueError(f"Quartet {edge.get('quartet_id')} must have four unique capture keys")
        for pid in refs:
            if f'google:{pid}' not in ids and pid not in ids:
                raise ValueError(f'Edge references unbound capture {pid}')
    forecast=sum(c['asset_count'] for c in captures.values())
    if forecast>args.max_requests:
        raise ValueError(f'Frozen request forecast {forecast} exceeds declared cap {args.max_requests}')
    caps = {'requests': args.max_requests, 'response_bytes': args.max_bytes,
            'single_response_bytes': args.max_response_bytes, 'wall_seconds': args.wall_seconds,
            'min_free_gib': 40, 'rps': 2, 'automatic_retries': False}
    files = [Path(__file__), TRANSPORT, RENDERER, RF_SOURCE]
    p = {'schema':'panorama_expansion_collection_plan_v1','input_binding':binding,
         'source_bindings':[{'path':str(f.resolve()),'sha256':file_hash(f)} for f in files],
         'capture_metadata_bindings':capture_bindings,'captures':list(captures.values()), 'edges':edges,
         'rendering':{'target_equirectangular':[TARGET_W,TARGET_H], 'common_width':'per-edge minimum native width, capped at 1664; no upsampling for lower native levels',
                      'perspective_pixels':[VIEW,VIEW], 'fov_deg':64, 'phase_yaws_deg':[0,90,180,270],
                      'phase45_yaws_deg':[45,135,225,315], 'jpeg':{'quality':90,'subsampling':0},
                      'sampling_note':'518px outputs are interpolated perspective views, not 518 independent native samples.'},
         'limits':caps,'request_forecast':forecast,
         'resolution_sensitivity':{'enabled':False,'fraction':0,
             'selection':None,'status':'disabled; no high-resolution sensitivity assets requested in this collection'} }
    save(out/'plan.json',p); (out/'source_frozen.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'plan':str(out/'plan.json'),'captures':len(captures),'edges':len(edges),'request_forecast':p['request_forecast']}))

def fetch(args):
    out=Path(args.out); p,pb=read_bound(out/'plan.json')
    assert file_hash(Path(__file__))==p['source_bindings'][0]['sha256']
    assert file_hash(TRANSPORT)==p['source_bindings'][1]['sha256']
    b=p['input_binding']; assert file_hash(Path(b['path']))==b['sha256']
    for binding in p['capture_metadata_bindings']:
        assert file_hash(Path(binding['path']))==binding['sha256'], f"capture metadata changed: {binding['path']}"
    lock=(out/'fetch.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(out/'request_ledger.sqlite'); db.row_factory=sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text); create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    mod=runtime(); lim=p['limits']
    session=mod.Session(db,out,SimpleNamespace(max_requests=lim['requests'],max_gib=lim['response_bytes']/2**30,
        response_mib=lim['single_response_bytes']/2**20,min_free_gib=lim['min_free_gib'],retries=1,rps=lim['rps']))
    session.context='panorama_expansion_original_tiles'; first=time.time()
    db.execute("insert or ignore into state values('first_epoch',?)",(str(first),)); db.commit()
    started=float(db.execute("select value from state where key='first_epoch'").fetchone()[0])
    remaining=lim['wall_seconds']-(time.time()-started)
    if remaining<=0: raise TimeoutError('Frozen cumulative wall cap already exhausted')
    def expire(*_): raise TimeoutError('Frozen collection wall cap')
    signal.signal(signal.SIGALRM,expire); signal.alarm(max(1,math.ceil(remaining)))
    from urllib.parse import urlencode
    from PIL import Image
    done=[]; failures=[]; stop=None
    try:
        for c in p['captures']:
            dest=out/'panoramas'/f"google_{c['id']}.json"
            old=json.loads(dest.read_text()) if dest.exists() else None
            if old and old.get('complete'):
                for a in old['assets']: assert file_hash(Path(a['path']))==a['sha256']
                done.append(c['key']); continue
            rec={'key':c['key'],'id':c['id'],'zoom':c['zoom'],'dimensions':[c['width'],c['height']],
                 'tile_size':[c['tile_width'],c['tile_height']],'assets':old.get('assets',[]) if old else [],'complete':False}
            have={(a['x'],a['y']) for a in rec['assets']}; save(dest,rec); session.provider='google'
            for x in range(math.ceil(c['width']/c['tile_width'])):
                for y in range(math.ceil(c['height']/c['tile_height'])):
                    if (x,y) in have: continue
                    url='https://streetviewpixels-pa.googleapis.com/v1/tile?'+urlencode({'cb_client':'maps_sv.tactile','panoid':c['id'],'x':x,'y':y,'zoom':c['zoom']})
                    data=session.get(url).content
                    with Image.open(io.BytesIO(data)) as im:
                        fmt,size=im.format,im.size; im.verify()
                    if fmt!='JPEG' or size!=(c['tile_width'],c['tile_height']): raise ValueError('Tile format/dimension mismatch')
                    rec['assets'].append({'x':x,'y':y,'path':str(session.last_path),'sha256':digest(data),'bytes':len(data),'width':size[0],'height':size[1],'format':fmt,'original_response_bytes':True})
                    save(dest,rec)
            rec['complete']=len(rec['assets'])==c['asset_count']; save(dest,rec)
            if rec['complete']: done.append(c['key'])
            else: failures.append({'key':c['key'],'reason':'incomplete tile grid retained'})
            save(out/'progress.json',{'plan_sha256':pb['sha256'],'done':done,'current':c['key'],'requests':session.budget_attempts,'charged_bytes':session.budget_bytes})
    except Exception as exc:
        stop={'class':type(exc).__name__,'message':str(exc)[:180] if isinstance(exc,(AssertionError,TimeoutError,mod.Stop,mod.Deferred)) else 'Provider response/verification failure; inspect request ledger.'}
    finally:
        signal.alarm(0)
        receipt={'plan_sha256':pb['sha256'],'finished_epoch':time.time(),'wall_seconds_process':time.time()-first,
                 'requests':session.budget_attempts,'charged_bytes':session.budget_bytes,'completed':done,'failures':failures,'stop':stop}
        save(out/'fetch_receipt.json',receipt); print(json.dumps(receipt))
    return 0 if stop is None and not failures else 2

def import_rf():
    import sys
    sys.path.insert(0,str(REPO/'scripts/archive_ingestion'))
    import reproject_fix as RF
    return RF

def render(args):
    out=Path(args.out); p,pb=read_bound(out/'plan.json')
    for binding in p['source_bindings']:
        assert file_hash(Path(binding['path']))==binding['sha256'], f"source changed: {binding['path']}"
    RF=import_rf(); yaws=YAW0
    records=[]
    # Edge members determine the comparison-specific bandwidth; unpaired inputs
    # are still rendered at their own available width, never excluded by size.
    common={}
    bykey={c['key']:c for c in p['captures']}; byid={c['id']:c for c in p['captures']}
    for edge in p['edges']:
        members=[]
        for pid in edge_ids(edge):
            c=bykey.get(f'google:{pid}') or byid.get(str(pid))
            if c: members.append(c)
        if members:
            width=min(TARGET_W,min(c['width'] for c in members))
            for c in members: common[c['key']]=min(common.get(c['key'],TARGET_W),width)
    render_captures = p['captures'][:args.limit] if args.limit else p['captures']
    for c in render_captures:
        mp=out/'panoramas'/f"google_{c['id']}.json"
        if args.reuse_manifest:
            old=Path(args.reuse_manifest)/'panoramas'/f"google_{c['id']}.json"
            if old.exists(): mp=old
        m,mb=read_bound(mp)
        assets=m.get('assets',[])
        if not m.get('complete') and not m.get('reused_manifest'):
            records.append({'key':c['key'],'status':'not_complete'}); continue
        if m.get('reused_manifest'):
            m,mb=read_bound(m['reused_manifest']); assets=m['assets']
        w,h=c['width'],c['height']; tw,th=c['tile_width'],c['tile_height']
        # A retained smoke input can have an older zoom than the new plan.
        # Bind its actual dimensions; normal fresh fetches use planned values.
        if args.reuse_manifest and (m.get('width') or m.get('dimensions')):
            dims=m.get('dimensions') or [m.get('width'),m.get('height')]
            if dims and dims[0] and dims[1]:
                w,h=int(dims[0]),int(dims[1])
                ts=m.get('tile_size') or [tw,th]
                if isinstance(ts,dict): tw,th=int(ts['x']),int(ts['y'])
                else: tw,th=map(int,ts)
        elif args.reuse_manifest and m.get('source_zoom') is not None:
            sizes=m.get('metadata',{}).get('metadata',{}).get('image_sizes',[])
            z=int(m['source_zoom'])
            if 0<=z<len(sizes): w,h=int(sizes[z]['x']),int(sizes[z]['y'])
            first=assets[0] if assets else {}
            tw,th=int(first.get('width',tw)),int(first.get('height',th))
        expected={(x,y) for x in range(math.ceil(w/tw)) for y in range(math.ceil(h/th))}
        if {(a['x'],a['y']) for a in assets}!=expected: records.append({'key':c['key'],'status':'bad_grid'}); continue
        target=min(common.get(c['key'],TARGET_W),w); target_h=target//2
        equi=Image.new('RGB',(w,h))
        for a in assets:
            raw=Path(a['path']).read_bytes(); assert digest(raw)==a['sha256']
            with Image.open(io.BytesIO(raw)) as im:
                im.load(); equi.paste(im.convert('RGB'),(a['x']*tw,a['y']*th))
        if (w,h)!=(target,target_h): equi=equi.resize((target,target_h),Image.Resampling.LANCZOS)
        views=[]
        for phase,offset in (('phase0',0.0),('phase45',math.pi/4)):
            for i,yaw in enumerate(yaws):
                im=RF.equi_to_pers(equi,yaw+offset,64.0)
                if im.size!=(VIEW,VIEW): raise ValueError(f'projection shape {im.size}')
                buf=io.BytesIO(); im.save(buf,'JPEG',quality=90,subsampling=0); data=buf.getvalue()
                path=out/'views'/f"google_{c['id']}__{phase}__v{i}.jpg"; path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.jpg.tmp'); tmp.write_bytes(data); os.replace(tmp,path)
                pix=im.convert('RGB'); magenta=sum(1 for r,g,b in pix.getdata() if r>=240 and b>=240 and g<=20)
                views.append({'phase':phase,'view_index':i,'path':str(path),'sha256':digest(data),'bytes':len(data),
                    'width':VIEW,'height':VIEW,'input_manifest_sha256':mb['sha256'],'input_asset_hashes':[a['sha256'] for a in assets],
                    'source_equirectangular':[target,target_h],'effective_horizontal_bandwidth_deg':360.0*target/w,
                    'magenta_pixel_count':magenta,'fov_deg':64,'yaw_deg':(i*90+offset*180/math.pi)%360})
        sheet=Image.new('RGB',(VIEW*2,VIEW*2),(20,20,20))
        for i,v in enumerate(views[:4]):
            with Image.open(v['path']) as im: sheet.paste(im,(i%2*VIEW,i//2*VIEW))
        sp=out/'contact_sheets'/f"google_{c['id']}__phase0.png"; sp.parent.mkdir(parents=True,exist_ok=True); sheet.save(sp)
        rec={'key':c['key'],'id':c['id'],'status':'complete','input_manifest':mb,'plan_sha256':pb['sha256'],
             'target_equirectangular':[target,target_h],'views':views,'contact_sheet':str(sp),
             'sampling_note':'Perspective pixels are interpolated; they are not independent native samples.'}
        save(out/'rendered'/f"google_{c['id']}.json",rec); records.append({'key':c['key'],'status':'complete','views':len(views)})
    summary={'schema':'panorama_expansion_render_v1','plan_sha256':pb['sha256'],'renderer_sha256':file_hash(Path(__file__)),
             'records':records,'complete':sum(r['status']=='complete' for r in records),'not_complete':sum(r['status']!='complete' for r in records)}
    save(out/'render_receipt.json',summary); print(json.dumps({'summary':str(out/'render_receipt.json'),'complete':summary['complete'],'not_complete':summary['not_complete']}))

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    for name in ('plan','fetch','render'):
        q=sub.add_parser(name); q.add_argument('--input'); q.add_argument('--out',default=str(BASE));
        if name=='plan':
            q.add_argument('--max-requests',type=int,default=5000);q.add_argument('--max-bytes',type=int,default=4*2**30);q.add_argument('--max-response-bytes',type=int,default=32*2**20);q.add_argument('--wall-seconds',type=int,default=3600)
        if name=='render': q.add_argument('--reuse-manifest'); q.add_argument('--limit',type=int)
    a=ap.parse_args()
    if a.cmd=='plan':
        if not a.input: ap.error('plan requires --input')
        plan(a)
    elif a.cmd=='fetch': raise SystemExit(fetch(a))
    else: render(a)
if __name__=='__main__': main()
