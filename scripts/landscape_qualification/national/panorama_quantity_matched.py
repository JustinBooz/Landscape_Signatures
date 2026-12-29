#!/usr/bin/env python3
"""Finite quantity-first collection. Original responses retained; render gate explicit.

The metadata-only selection is frozen separately. No image/embedding outcome enters
selection, and equal provider zoom numbers are not treated as equal resolution.
"""
from __future__ import annotations
import argparse, fcntl, io, json, math, os, signal, sqlite3, time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from panorama_original_bytes_pilot import BASE, REPO, digest, now, read_bound, runtime, save

OUT = BASE / 'panorama_quantity_matched_20261229'
OLD = BASE / 'panorama_original_bytes_pilot_20261229'
HELPER = REPO / 'scripts/landscape_qualification/national/panorama_original_bytes_pilot.py'


def plan():
    assert not (OUT/'plan.json').exists(), 'Already frozen'
    catalog, binding = read_bound(OUT/'selected_metadata.json')
    panoramas = []
    for original in catalog['panoramas']:
        p = dict(original)
        assert p['metadata']['position_checks']['eligible_position']
        retained = OLD/'panoramas'/f"{p['provider']}_{p['id']}.json"
        old = json.loads(retained.read_text()) if retained.exists() else {}
        if old.get('complete'):
            p.update(reuse_manifest=str(retained), reuse_sha256=digest(retained.read_bytes()), asset_count=0)
        elif p['provider'] == 'google':
            m = p['metadata']['metadata']
            options = [(z,s) for z,s in enumerate(m['image_sizes']) if s['x']>=3328 and s['y']>=1664]
            assert options, 'No supported input level; no silent upsampling'
            z,s = min(options, key=lambda t:t[1]['x']*t[1]['y'])
            tile = m['tile_size']
            p.update(zoom=z, width=s['x'], height=s['y'], tile_width=tile['x'], tile_height=tile['y'],
                     asset_count=math.ceil(s['x']/tile['x'])*math.ceil(s['y']/tile['y']))
        else:
            assert p['provider']=='apple'
            p.update(zoom=2, faces=[0,1,2,3], asset_count=4,
                     render_status='Requires own calibrated lens metadata and common supported field of view before comparisons')
        panoramas.append(p)
    # Complete the closest primary repeat pairs first, then broaden the sites.
    order = []
    for group in ['google_primary','apple_primary','crossprovider','google_other_month']:
        pairs = sorted(catalog['pair_groups'][group], key=lambda p:(p['actual_distance_m'],p['seed_id']))
        for pair in pairs:
            assert pair['actual_distance_m']<=10
            keys = pair['members']
            for key in keys:
                if key not in order: order.append(key)
    assert set(order)=={p['key'] for p in panoramas}
    panoramas.sort(key=lambda p:order.index(p['key']))
    forecast = sum(p['asset_count'] for p in panoramas)
    assert forecast<=5000
    source=Path(__file__).read_bytes(); (OUT/'source_frozen.py').write_bytes(source)
    p = {'schema':'quantity_matched_collection_v1','frozen_at':now(),'catalog_binding':binding,
         'source_sha256':digest(source),'helper_sha256':digest(HELPER.read_bytes()),
         'transport_sha256':digest((REPO/'scripts/zug_wsl/acquisition.py').read_bytes()),
         'panoramas':panoramas,'forecast_requests':forecast,
         'limits':{'requests':5000,'response_bytes':2*2**30,'one_response_bytes':16*2**20,
                   'wall_seconds':2700,'min_free_gib':40,'rps':2,'max_attempts_per_request':2,'automatic_retries':False},
         'comparison_gate':{'google_equirectangular_pixels':[3328,1664],
             'google_resampling':'Pillow LANCZOS RGB, crop padded source tiles to metadata dimensions first',
             'perspective_pixels':[518,518],
             'field_of_view':'At most72 degrees, reduced identically for every member when calibrated Apple support requires it; no90-degree Apple path',
             'orientation':'Same world-referenced directions and camera-attitude correction within comparison',
             'apple_inputs':'zoom2 horizontal faces, or retained zoom0 originals resampled through the same calibrated recipe',
             'not_claimed':'Equal output pixels do not remove optical, exposure, compression or provider differences',
             'sampling':'Equal angular bandwidth before matching; perspective interpolation is explicit, not a claim of518 independent native samples',
             'status':'Acquisition only. No feature extraction or scientific comparison until common rendering is bound.'},
         'preservation':'Original lower-level provider responses stored once; reuse completed native inputs. Preserve stopped partial native batch.'}
    save(OUT/'plan.json',p)
    print(json.dumps({'panoramas':len(panoramas),'reused':sum('reuse_manifest' in p for p in panoramas),'forecast_requests':forecast,'plan':str(OUT/'plan.json')}))


def fetch():
    p,binding=read_bound(OUT/'plan.json')
    assert digest(Path(__file__).read_bytes())==p['source_sha256']
    assert digest(HELPER.read_bytes())==p['helper_sha256']
    assert digest((REPO/'scripts/zug_wsl/acquisition.py').read_bytes())==p['transport_sha256']
    b=p['catalog_binding']; assert digest(Path(b['path']).read_bytes())==b['sha256']
    lock=(OUT/'fetch.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(OUT/'request_ledger.sqlite'); db.row_factory=sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text);create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    lim=p['limits']; mod=runtime()
    session=mod.Session(db,OUT,SimpleNamespace(max_requests=lim['requests'],max_gib=lim['response_bytes']/2**30,
        response_mib=lim['one_response_bytes']/2**20,min_free_gib=lim['min_free_gib'],retries=lim['max_attempts_per_request'],rps=lim['rps']))
    session.context='quantity_matched_original'; started=time.monotonic(); complete=[]; failures=[]; stop=None
    db.execute("insert or ignore into state values('collection_started_epoch',?)",(str(time.time()),));db.commit()
    first=float(db.execute("select value from state where key='collection_started_epoch'").fetchone()[0])
    remaining=lim['wall_seconds']-(time.time()-first)
    def expired(*_): raise TimeoutError('Quantity collection wall ceiling or stop signal')
    signal.signal(signal.SIGALRM,expired);signal.signal(signal.SIGTERM,expired)
    if remaining<=0: raise TimeoutError('Collection wall ceiling already exhausted')
    signal.alarm(max(1,math.ceil(remaining)))
    from PIL import Image
    from streetlevel import lookaround
    import pillow_heif
    pillow_heif.register_heif_opener(); auth=lookaround.Authenticator()
    try:
        for pano in p['panoramas']:
            try:
                path=OUT/'panoramas'/f"{pano['provider']}_{pano['id']}.json"
                prior=json.loads(path.read_text()) if path.exists() else None
                if 'reuse_manifest' in pano:
                    q=Path(pano['reuse_manifest']);assert digest(q.read_bytes())==pano['reuse_sha256']
                    prior=json.loads(q.read_text()); assert prior['complete']
                if prior and prior.get('complete'):
                    for asset in prior['assets']: assert digest(Path(asset['path']).read_bytes())==asset['sha256']
                    if 'reuse_manifest' in pano: save(path,{'key':pano['key'],'complete':True,'reused_manifest':pano['reuse_manifest'],'assets':prior['assets']})
                    complete.append(pano['key']);continue
                rec={'key':pano['key'],'metadata':pano['metadata'],'source_zoom':pano['zoom'],
                     'expected_assets':pano['asset_count'],'assets':[],'complete':False}
                save(path,rec);session.provider=pano['provider']
                specs=([{'face':f} for f in pano['faces']] if pano['provider']=='apple' else
                       [{'x':x,'y':y} for x in range(math.ceil(pano['width']/pano['tile_width'])) for y in range(math.ceil(pano['height']/pano['tile_height']))])
                for spec in specs:
                    if pano['provider']=='apple':
                        pid,build=map(int,pano['id'].split('_'))
                        data=lookaround.get_panorama_face((pid,build),spec['face'],pano['zoom'],auth,session=session)
                    else:
                        data=session.get('https://streetviewpixels-pa.googleapis.com/v1/tile?'+urlencode({'cb_client':'maps_sv.tactile','panoid':pano['id'],'x':spec['x'],'y':spec['y'],'zoom':pano['zoom']})).content
                    try:
                        with Image.open(io.BytesIO(data)) as im:
                            width,height=im.size;fmt=im.format;im.verify()
                        if pano['provider']=='google': assert fmt=='JPEG' and (width,height)==(pano['tile_width'],pano['tile_height'])
                        else: assert fmt in ('HEIF','HEIC') and min(width,height)>=518
                    except Exception:
                        rel=str(Path(session.last_path).relative_to(OUT))
                        bad=db.execute('select key,attempt,provider from requests where path=? order by attempt desc limit 1',(rel,)).fetchone()
                        if bad: session.invalidate_response(SimpleNamespace(_zug_request_key=bad['key'],_zug_attempt=bad['attempt'],_zug_provider=bad['provider']),'Image format/dimensions failed')
                        raise
                    rec['assets'].append({**spec,'path':str(session.last_path),'sha256':digest(data),'bytes':len(data),'width':width,'height':height,'format':fmt,'original_response_bytes':True})
                    save(path,rec)
                    save(OUT/'progress.json',{'at':now(),'pid':os.getpid(),'elapsed_seconds':time.time()-first,
                         'current':pano['key'],'current_assets':len(rec['assets']),'complete_panoramas':complete,
                         'planned_panoramas':len(p['panoramas']),'requests':session.budget_attempts,'charged_bytes':session.budget_bytes,'plan_sha256':binding['sha256']})
                rec['complete']=len(rec['assets'])==rec['expected_assets'];save(path,rec);complete.append(pano['key'])
            except (mod.Stop,mod.Deferred,TimeoutError):
                raise
            except Exception as exc:
                failure={'key':pano['key'],'class':type(exc).__name__,'reason':'Per-panorama fetch or verification failed; see retained status. No automatic retry.'}
                failures.append(failure);save(OUT/'failures'/f"{pano['provider']}_{pano['id']}.json",failure)
                continue
    except Exception as exc:
        stop={'class':type(exc).__name__,'message':str(exc)[:180] if isinstance(exc,(AssertionError,TimeoutError,mod.Stop,mod.Deferred)) else 'Request failed; retained transport status identifies failure without credentials.'}
    finally:
        signal.alarm(0)
        receipt={'finished_at':now(),'wall_seconds_this_process':time.monotonic()-started,
                 'elapsed_seconds_since_first_start':time.time()-first,'plan_sha256':binding['sha256'],
                 'complete_panoramas':complete,'requests':session.budget_attempts,'charged_bytes':session.budget_bytes,
                 'all_planned_complete':len(complete)==len(p['panoramas']) and stop is None,'stop_reason':stop,'failed_panoramas':failures,
                 'comparison_ready':False,'next':'Apply bound common resolution/FOV/orientation rendering before feature comparisons'}
        save(OUT/'receipt.json',receipt);print(json.dumps(receipt))
    return 0 if stop is None and not failures else 2


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plan',action='store_true');ap.add_argument('--fetch',action='store_true');args=ap.parse_args()
    if args.plan: plan()
    elif args.fetch: raise SystemExit(fetch())
    else: ap.error('Choose --plan or --fetch')
