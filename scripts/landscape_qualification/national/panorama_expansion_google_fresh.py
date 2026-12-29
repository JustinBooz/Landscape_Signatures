#!/usr/bin/env python3
"""Fresh-cell Google metadata discovery with exact near-reference resolution.

One outcome-blind anchor frame, one persistent 2000-request/256-MiB/30-minute
envelope. Coverage, exact current detail, and <=10 m neighbor-ID detail all
share the ledger. No imagery, model features, or prior numerical effects read.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from pyproj import Transformer
from streetlevel import streetview
from streetlevel.streetview.util import is_third_party_panoid

import panorama_expansion_google as prior
from apple_google_repeat_harvest import load_geo, position_check, date_record

SEEDS = prior.OUT.parent / 'fresh_geographic_seeds.json'
OUT = prior.OUT.parent / 'google_fresh_r1'
MAX_ATTEMPTS = 2000
MAX_BYTES = 256 * 2**20
MAX_SECONDS = 1800


def now():
    return dt.datetime.now(dt.timezone.utc)


def binding(path):
    p = Path(path)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': prior.sha(p)}


def make_plan():
    frame = json.loads(SEEDS.read_text())
    if frame.get('schema') != 'fresh_geographic_panorama_search_frame_v1':
        raise RuntimeError('unrecognized root geographic frame')
    seeds = sorted(frame['seeds'], key=lambda s: (s['round'], int(s['stl_type']), s['area_id'], s['seed_id']))
    created = now()
    plan = {'schema': 'google_fresh_metadata_plan_v1', 'created_utc': created.isoformat(),
            'deadline_utc': (created + dt.timedelta(seconds=MAX_SECONDS)).isoformat(),
            'source_sha256': prior.sha(__file__), 'seed_frame': binding(SEEDS),
            'pilot_r3_graph': binding(prior.R3), 'seeds': seeds,
            'caps': {'http_attempts': MAX_ATTEMPTS, 'response_bytes': MAX_BYTES, 'wall_seconds': MAX_SECONDS,
                     'one_response_mib': 4, 'rps': 2.0, 'min_free_gib': 40},
            'sampling': 'One nearest official Google current ID within 150m per outcome-blind anchor, then exact-ID resolve every near neighbor/link/historical reference <=10m subject to the one fixed envelope. Actual camera positions rechecked; no resolution eligibility floor.'}
    prior.put(OUT / 'plan.json', plan)
    return plan


def time_left(plan):
    return (dt.datetime.fromisoformat(plan['deadline_utc']) - now()).total_seconds()


def exact_record(p, stl_type, tr, geo, wire, source_seed):
    check = position_check(p.lon, p.lat, stl_type, tr, *geo[:4])
    if not check['eligible_position'] or not getattr(p, 'image_sizes', None) or p.tile_size is None:
        return None
    return {'id': str(p.id), 'stl_type': int(stl_type), 'E': check['E'], 'N': check['N'],
        'lat': float(p.lat), 'lon': float(p.lon), 'capture_date': date_record(p.date),
        'image_sizes': [{'width': int(z.x), 'height': int(z.y)} for z in p.image_sizes],
        'tile_size': {'width': int(p.tile_size.x), 'height': int(p.tile_size.y)},
        'heading_radians': p.heading, 'provider_source': p.source,
        'eligible_position': True, 'exact_id_verified': True,
        'detail_wire': wire, 'source_seed': source_seed}


def near_refs(p, stl_type, tr):
    E, N = tr.transform(p.lon, p.lat)
    out = {}
    for family, arr in (('neighbors', p.neighbors or []), ('links', [z.pano for z in (p.links or [])]),
                        ('historical', p.historical or [])):
        for z in arr:
            if z.lat is None or z.lon is None or not z.id or is_third_party_panoid(str(z.id)):
                continue
            e, n = tr.transform(z.lon, z.lat)
            d = math.dist((E, N), (e, n))
            if d <= 10:
                out.setdefault(str(z.id), []).append({'parent_id': str(p.id), 'stl_type': int(stl_type),
                    'family': family, 'listed_distance_m': d, 'listed_EN': [e, n]})
    return out


def run(plan):
    spec = importlib.util.spec_from_file_location('zug_acquisition', prior.REPO / 'scripts/zug_wsl/acquisition.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / 'request_ledger.sqlite')
    db.row_factory = sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text); create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    session = mod.Session(db, OUT, SimpleNamespace(max_requests=MAX_ATTEMPTS, max_gib=MAX_BYTES/2**30,
        response_mib=4, min_free_gib=40, retries=2, rps=2.0))
    tr = Transformer.from_crs(4326,2056,always_xy=True)
    geo = load_geo()
    exposure, _, _ = prior.previous_exposure()
    progress_path = OUT / 'progress.json'
    state = {'schema':'google_fresh_progress_v1', 'plan_sha256':prior.sha(OUT/'plan.json'),
             'stage':'anchors', 'anchor_results':[], 'reference_results':[], 'observations':{}, 'reference_contexts':{}}
    if progress_path.exists():
        state = json.loads(progress_path.read_text())
        if state['plan_sha256'] != prior.sha(OUT/'plan.json'):
            raise RuntimeError('plan changed on resume')
    done_anchors = {r['seed_id'] for r in state['anchor_results']}
    detail_ids = {r['id'] for r in state['observations'].values()}
    active_start = time.monotonic()
    stopped = False
    for seed in plan['seeds']:
        if seed['seed_id'] in done_anchors:
            continue
        if time_left(plan) <= 0 or db.execute('select count(*) from requests').fetchone()[0] >= MAX_ATTEMPTS:
            stopped = True; break
        row = {'seed_id':seed['seed_id'], 'stl_type':int(seed['stl_type']), 'status':'running'}
        try:
            session.context='google_fresh_coverage';session.provider='google'
            tile=streetview.get_coverage_tile_by_latlon(seed['lat'],seed['lon'],session=session)
            row['coverage_wire']=binding(session.last_path)
            near=[]
            for q in tile:
                if getattr(q,'is_third_party',False):continue
                e,n=tr.transform(q.lon,q.lat)
                d=math.dist((e,n),(seed['E'],seed['N']))
                if d<=150 and str(q.id) not in exposure:near.append((d,str(q.id)))
            near.sort();row['official_within150m']=len(near)
            # A single nearest exact detail per anchor, balanced across the frame.
            for _,pid in near:
                if pid in detail_ids:continue
                session.context='google_fresh_detail';session.provider='google'
                p=streetview.find_panorama_by_id(pid,download_depth=False,locale='en',session=session)
                detail_ids.add(pid)
                if p is None or str(p.id)!=pid:continue
                wire=binding(session.last_path)
                rec=exact_record(p,int(seed['stl_type']),tr,geo,wire,seed['seed_id'])
                if rec is not None and pid not in exposure:
                    state['observations'][f"{seed['stl_type']}:{pid}"]=rec
                    for rid,ctxs in near_refs(p,int(seed['stl_type']),tr).items():
                        if rid not in exposure:
                            state['reference_contexts'].setdefault(rid,[]).extend(ctxs)
                    row['current_id']=pid;row['exact_detail_wire']=wire
                break
            row['status']='complete'
        except (mod.Stop,mod.Deferred) as ex:
            row['status']='budget_or_cooldown_stop';row['error']=type(ex).__name__+': '+str(ex)[:160]
            stopped=True
        except Exception as ex:
            row['status']='failed';row['error']=type(ex).__name__+': '+str(ex)[:160]
        state['anchor_results'].append(row)
        prior.put(progress_path,state)
        if stopped:break
    if not stopped:
        state['stage']='references';prior.put(progress_path,state)
        done_refs={r['requested_id'] for r in state['reference_results']}
        ids=sorted(state['reference_contexts'],key=lambda pid:(min(z['listed_distance_m'] for z in state['reference_contexts'][pid]),pid))
        for pid in ids:
            if pid in done_refs:continue
            if time_left(plan)<=0 or db.execute('select count(*) from requests').fetchone()[0]>=MAX_ATTEMPTS:
                stopped=True;break
            row={'requested_id':pid,'status':'running'}
            try:
                session.context='google_fresh_detail';session.provider='google'
                p=streetview.find_panorama_by_id(pid,download_depth=False,locale='en',session=session)
                if p is None or str(p.id)!=pid:
                    row['status']='not_found_or_id_mismatch'
                else:
                    wire=binding(session.last_path)
                    row['status']='resolved';row['wire']=wire
                    for typ in sorted({z['stl_type'] for z in state['reference_contexts'][pid]}):
                        rec=exact_record(p,int(typ),tr,geo,wire,None)
                        if rec is not None and pid not in exposure:
                            state['observations'][f'{typ}:{pid}']=rec
            except (mod.Stop,mod.Deferred) as ex:
                row['status']='budget_or_cooldown_stop';row['error']=type(ex).__name__+': '+str(ex)[:160]
                stopped=True
            except Exception as ex:
                row['status']='failed';row['error']=type(ex).__name__+': '+str(ex)[:160]
            state['reference_results'].append(row)
            prior.put(progress_path,state)
            if stopped:break
    inventory=prior.pair_inventory(state['observations'],plan)
    inventory['qualification']='Exact own Google detail metadata only; image and tunnel/pixel QC pending.'
    prior.put(OUT/'contrast_candidates.json',inventory)
    attempts,bytes_=db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
    receipt={'schema':'google_fresh_metadata_receipt_v1','source_sha256':prior.sha(__file__),
        'plan_sha256':prior.sha(OUT/'plan.json'),'progress_sha256':prior.sha(progress_path),
        'candidate_sha256':prior.sha(OUT/'contrast_candidates.json'),
        'status':'complete' if len(state['anchor_results'])==len(plan['seeds']) and len(state['reference_results'])==len(state['reference_contexts']) else 'partial',
        'anchors_total':len(plan['seeds']),'anchors_attempted':len(state['anchor_results']),
        'anchors_with_current':sum(bool(r.get('current_id')) for r in state['anchor_results']),
        'reference_ids_discovered':len(state['reference_contexts']), 'reference_ids_attempted':len(state['reference_results']),
        'exact_observations':len(state['observations']),'http_attempts':attempts,'response_bytes':bytes_,
        'active_seconds':time.monotonic()-active_start,'deadline_utc':plan['deadline_utc'],
        'candidate_counts':inventory['counts']}
    prior.put(OUT/'receipt.json',receipt)
    return receipt


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('plan','run'),required=True);a=ap.parse_args()
    if a.mode=='plan':
        p=make_plan();print(json.dumps({'anchors':len(p['seeds']),'deadline':p['deadline_utc']}))
    else:
        p=json.loads((OUT/'plan.json').read_text())
        if p['source_sha256']!=prior.sha(__file__) or p['seed_frame']['sha256']!=prior.sha(SEEDS):
            raise RuntimeError('source/seed frame changed')
        if time_left(p)<=0:raise RuntimeError('frozen 30-minute deadline expired')
        print(json.dumps(run(p)))


if __name__=='__main__':main()
