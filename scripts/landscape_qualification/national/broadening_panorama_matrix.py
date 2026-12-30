#!/usr/bin/env python3
"""Bounded metadata-only panorama candidate matrix from named saved catalogs.

No network, pixels, features, or effect scores are accessed. A provider ID is the
only merge key. Ten metres is an inclusive distance between recorded metadata positions.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import pathlib
import resource
import time

ROOT = pathlib.Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
FILES = {
    'compact': 'apple_google_repeat_harvest_20261229/compact_candidates_v1.json',
    'resolved': 'apple_google_repeat_harvest_20261229/resolved_google_repeat_candidates_v1.json',
    'old_seeds': 'apple_google_repeat_harvest_20261229/seeds.json',
    'coverage': 'apple_google_repeat_harvest_20261229/metadata_coverage_all186_v1.json',
    'allocation': 'panorama_repeat_expansion_20261229/global_allocation.json',
    'fresh_seeds': 'panorama_repeat_expansion_20261229/fresh_geographic_seeds.json',
    'exposed': 'panorama_repeat_expansion_20261229/prior_effect_exposed_captures.json',
    'plan': 'panorama_quantity_matched_20261229/plan.json',
    'selected': 'panorama_quantity_matched_20261229/selected_metadata.json',
    'flat': 'panorama_quantity_matched_20261229/other_provider_repeat_flat_catalog.jsonl',
    'receipt': 'panorama_quantity_matched_20261229/catalog_receipt.json',
}
MAX_READ = 24 * 1024 * 1024
MAX_OUTPUT = 8 * 1024 * 1024


def date_interval(value):
    if isinstance(value, dict):
        precision, value = value.get('precision'), value.get('value')
    else:
        precision = None
    if not value:
        return {'value': None, 'precision': 'missing', 'start': None, 'end': None}
    s = str(value)
    if precision == 'month' or (precision is None and len(s) == 7):
        y, m = map(int, s[:7].split('-'))
        a = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
        b = dt.datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=dt.timezone.utc)
        precision = 'month'
    elif precision == 'year' or (precision is None and len(s) == 4):
        y = int(s[:4]); a = dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc)
        b = dt.datetime(y + 1, 1, 1, tzinfo=dt.timezone.utc); precision = 'year'
    else:
        a = dt.datetime.fromisoformat(s.replace('Z', '+00:00'))
        if a.tzinfo is None: a = a.replace(tzinfo=dt.timezone.utc)
        a = a.astimezone(dt.timezone.utc)
        b = a if precision == 'instant' or 'T' in s else a + dt.timedelta(days=1)
        precision = 'instant' if b == a else 'day'
    return {'value': s, 'precision': precision, 'start': a.isoformat(), 'end': b.isoformat()}


def parsed(d, field):
    return dt.datetime.fromisoformat(d[field]) if d.get(field) else None


def temporal(a, b):
    a0, a1, b0, b1 = parsed(a, 'start'), parsed(a, 'end'), parsed(b, 'start'), parsed(b, 'end')
    if not all((a0, a1, b0, b1)):
        return {'classification': 'unknown', 'min_gap_days': None, 'max_gap_days': None}
    lo = max(0.0, (max(a0, b0) - min(a1, b1)).total_seconds() / 86400)
    hi = max(abs((a1-b0).total_seconds()), abs((b1-a0).total_seconds())) / 86400
    same_month = a0.month == b0.month if a['precision'] != 'year' and b['precision'] != 'year' else None
    def season(x): return ('winter', 'spring', 'summer', 'autumn')[(x.month % 12)//3]
    same_season = season(a0) == season(b0) if a['precision'] != 'year' and b['precision'] != 'year' else None
    klass = 'short_gap_certain_le30d' if hi <= 30 else ('short_gap_possible_le30d' if lo <= 30 else ('longer_same_season' if same_season else 'different_season'))
    return {'classification': klass, 'min_gap_days': round(lo, 6), 'max_gap_days': round(hi, 6),
            'same_calendar_month': same_month, 'same_season': same_season,
            'near_contemporaneous_certain_le30d': hi <= 30,
            'near_contemporaneous_possible_le30d': lo <= 30}


def dist(a, b): return math.hypot(a['E']-b['E'], a['N']-b['N'])


def cell(c, width): return f"{math.floor(c['E']/width)}:{math.floor(c['N']/width)}"


def write_json(p, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode()
    if len(raw) > MAX_OUTPUT: raise RuntimeError(f'output budget: {p} {len(raw)} bytes')
    p.write_bytes(raw)
    return len(raw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', type=pathlib.Path, required=True)
    args = ap.parse_args(); t0 = time.monotonic(); args.output.mkdir(parents=True, exist_ok=True)
    sizes = {k: (ROOT/v).stat().st_size for k,v in FILES.items()}
    if sum(sizes.values()) > MAX_READ: raise RuntimeError('named source bytes exceed read allowance')
    source = {}; hashes = {}; read_bytes = 0
    for name, rel in FILES.items():
        raw = (ROOT/rel).read_bytes(); read_bytes += len(raw)
        hashes[name] = {'path': str(ROOT/rel), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        source[name] = [json.loads(x) for x in raw.splitlines() if x.strip()] if name == 'flat' else json.loads(raw)
    captures = {}; issues = []; pair_sources = collections.defaultdict(list); memberships = collections.defaultdict(set)
    exposure = set(source['exposed']['capture_keys'])

    def add(key, E, N, date, types, origin, seed_ids=(), status='candidate', provider=None):
        provider = provider or key.split(':', 1)[0]
        if key != provider + ':' + key.split(':',1)[-1]:
            issues.append({'key': key, 'kind': 'provider_key_inconsistent', 'source': origin})
        if not all(math.isfinite(float(v)) for v in (E,N)): return
        dat = date_interval(date)
        row = {'key': key, 'provider': provider, 'provider_id': key.split(':',1)[-1],
               'E': float(E), 'N': float(N), 'capture_date': dat, 'mapped_stl_types': sorted(set(types)),
               'mapped_type_provenance': [], 'source_refs': [], 'seed_ids': [],
               'exposure_status': 'prior_effect_exposed' if key in exposure else status}
        old = captures.get(key)
        if old:
            if dist(old,row) > 0.01: issues.append({'key': key, 'kind': 'coordinate_conflict', 'distance_m': dist(old,row), 'sources': [old['source_refs'][0],origin]})
            if old['capture_date'] != dat: issues.append({'key': key, 'kind': 'date_conflict', 'dates': [old['capture_date'],dat], 'source': origin})
            old['mapped_stl_types'] = sorted(set(old['mapped_stl_types']) | set(types))
            old['exposure_status'] = 'prior_effect_exposed' if key in exposure or old['exposure_status']=='prior_effect_exposed' else old['exposure_status']
            row = old
        else: captures[key] = row
        if origin not in row['source_refs']: row['source_refs'].append(origin)
        for ty in types:
            provenance = {'stl_type': ty, 'source': origin}
            if provenance not in row['mapped_type_provenance']: row['mapped_type_provenance'].append(provenance)
        row['seed_ids'] = sorted(set(row['seed_ids']) | set(seed_ids))

    selected = source['selected']
    plan_by_key = {p['key']:p for p in source['plan']['panoramas']}
    selected_keys = {p['key'] for p in selected['panoramas']}
    if set(plan_by_key) != selected_keys:
        issues.append({'kind':'plan_selected_key_set_conflict','plan_only':sorted(set(plan_by_key)-selected_keys),
                       'selected_only':sorted(selected_keys-set(plan_by_key))})
    for p in selected['panoramas']:
        m = p['metadata']; typ = p.get('eligible_requested_stl_types') or p.get('requested_stl_types') or []
        add(p['key'],m['E'],m['N'],m.get('capture_date'),typ,'selected_metadata:panoramas',
            [s['seed_id'] for s in p.get('source_bindings',[]) if s.get('seed_id')], 'selected_catalog')
        for binding in p.get('source_bindings',[]):
            ref={'source':'selected_metadata:source_bindings','kind':binding.get('kind'),
                 'seed_id':binding.get('seed_id'),'field':binding.get('field'),
                 'path':binding.get('path'),'sha256':binding.get('sha256')}
            if ref not in captures[p['key']]['source_refs']: captures[p['key']]['source_refs'].append(ref)
        prior=plan_by_key.get(p['key'])
        if prior:
            pm=prior['metadata']
            if math.hypot(float(pm['E'])-float(m['E']),float(pm['N'])-float(m['N'])) > .01 or date_interval(pm.get('capture_date')) != date_interval(m.get('capture_date')):
                issues.append({'kind':'plan_selected_metadata_conflict','key':p['key']})
    allocation = source['allocation']
    for key,p in allocation['captures'].items():
        add(key,p['E'],p['N'],p['capture_date'],[p['stl_type']], 'global_allocation:captures', status='effect_exposed_development')
        ref={'source':'global_allocation:source_binding','path':p.get('source_binding',{}).get('path'),
             'sha256':p.get('source_binding',{}).get('sha256')}
        if ref not in captures[key]['source_refs']:captures[key]['source_refs'].append(ref)
    for line in source['flat']:
        for place in ('place_a','place_b'):
            for p in line[place]['sources']:
                key = p['provider'] + ':' + str(p['provider_id'])
                add(key,p['E'],p['N'],p.get('captured_at'),p.get('actual_stl_types',[]),
                    'other_provider_repeat_flat_catalog:' + line['contrast_id'],line[place].get('seed_ids',[]),'selected_flat_catalog')
    def register(a,b, label, ref, reported=None, seed=None, ty=None):
        if a == b: return
        key = tuple(sorted((a,b)))
        if a not in captures or b not in captures:
            issues.append({'kind':'pair_missing_capture','pair':key,'source':ref}); return
        d = dist(captures[a],captures[b])
        if reported is not None and abs(d-float(reported)) > 0.05:
            issues.append({'kind':'pair_distance_mismatch','pair':key,'recomputed_m':d,'reported_m':reported,'source':ref})
        if d > 10.0000001:
            issues.append({'kind':'pair_over_10m','pair':key,'distance_m':d,'source':ref}); return
        item = {'source':ref,'label':label,'seed_id':seed,'stl_type':ty}
        if item not in pair_sources[key]: pair_sources[key].append(item)
        if seed: memberships[key].add(seed)
    for group, records in selected['pair_groups'].items():
        for row in records:
            register(*row['members'], group, 'selected_metadata:pair_groups:'+row['group_id'],
                     row.get('actual_distance_m'),row.get('seed_id'),row.get('stl_type'))
    expected={'google_primary':len(source['resolved']['primary_pairs']),
              'google_other_month':len(source['resolved']['other_month_pairs']),
              'apple_primary':len(source['compact']['apple_temporal_primary_pairs']),
              'crossprovider':len(source['compact']['nearest_crossprovider_by_seed'])}
    for group,n in expected.items():
        if len(selected['pair_groups'][group]) != n:
            issues.append({'kind':'pair_source_count_conflict','group':group,'selected':len(selected['pair_groups'][group]),'source':n})
    for row in allocation['quartets']:
        keys = row['keys']
        for a,b,off in ((keys[0],keys[1],row['repeat_offsets_m'][0]),(keys[2],keys[3],row['repeat_offsets_m'][1])):
            register(a,b,'effect_exposed_expansion_quartet','global_allocation:quartet:'+row['quartet_id'],off,ty=row['stl_type'])
    for line in source['flat']:
        for place in ('place_a','place_b'):
            ids = line[place]['capture_ids']; pro = line[place]['provider']
            if len(ids)==2: register(pro+':'+str(ids[0]),pro+':'+str(ids[1]),'selected_flat_repeat',
                                     'other_provider_repeat_flat_catalog:'+line['contrast_id']+':'+place,
                                     line[place]['offset_m'],ty=line['stl_type'])
    # A grid enumerates nearby actual positions without a dense distance matrix.
    buckets=collections.defaultdict(list)
    for k,c in captures.items(): buckets[(math.floor(c['E']/10),math.floor(c['N']/10))].append(k)
    for k,c in captures.items():
        x,y=math.floor(c['E']/10),math.floor(c['N']/10)
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for other in buckets.get((x+dx,y+dy),[]):
                    if k >= other: continue
                    if dist(c,captures[other]) <= 10.0000001:
                        register(k,other,'geometric_metadata_candidate','computed:actual_EPSG2056_positions')
    # Connected components encode dependence; complete-link greedy groups are bounded places.
    adj=collections.defaultdict(set)
    for a,b in pair_sources: adj[a].add(b);adj[b].add(a)
    components=[]; seen=set(); place_rows=[]
    for start in sorted(adj):
        if start in seen: continue
        stack=[start]; seen.add(start); comp=[]
        while stack:
            x=stack.pop();comp.append(x)
            for n in adj[x]:
                if n not in seen:seen.add(n);stack.append(n)
        comp=sorted(comp); component_id=f'C{len(components):04d}'
        components.append({'component_id':component_id,'capture_keys':comp,'capture_count':len(comp),
                           'diameter_m':round(max((dist(captures[a],captures[b]) for i,a in enumerate(comp) for b in comp[i+1:]),default=0),3)})
        groups=[]
        for k in comp:
            placed=False
            for g in groups:
                if all(dist(captures[k],captures[z]) <= 10.0000001 for z in g):g.append(k);placed=True;break
            if not placed:groups.append([k])
        for g in groups:
            if len(g)<2:continue
            dates=[captures[k]['capture_date'] for k in g if captures[k]['capture_date']['start']]
            ordered=sorted(dates,key=lambda d:d['end']); distinct=0; last=None
            for d in ordered:
                if last is None or parsed(d,'start')>last:distinct+=1;last=parsed(d,'end')
            cx=sum(captures[k]['E'] for k in g)/len(g);cy=sum(captures[k]['N'] for k in g)/len(g)
            place_rows.append({'place_id':f'P{len(place_rows):04d}','component_id':component_id,'capture_keys':g,
                               'diameter_m':round(max(dist(captures[a],captures[b]) for i,a in enumerate(g) for b in g[i+1:]),3),
                               'center_EN':[cx,cy],'cell_5km':cell({'E':cx,'N':cy},5000),
                               'cell_20km':cell({'E':cx,'N':cy},20000),
                               'providers':sorted({captures[k]['provider'] for k in g}),
                               'types':sorted({t for k in g for t in captures[k]['mapped_stl_types']}),
                               'seed_ids':sorted({s for k in g for s in captures[k]['seed_ids']}),
                               'certain_distinct_date_intervals':distinct,
                               'effect_exposed':any(captures[k]['exposure_status'] in ('prior_effect_exposed','effect_exposed_development') for k in g)})
    pairs=[]
    for (a,b),refs in sorted(pair_sources.items()):
        ca,cb=captures[a],captures[b]; gap=temporal(ca['capture_date'],cb['capture_date'])
        pairs.append({'a':a,'b':b,'distance_m':round(dist(ca,cb),6),'temporal':gap,
                      'same_provider':ca['provider']==cb['provider'],
                      'shared_mapped_types':sorted(set(ca['mapped_stl_types']) & set(cb['mapped_stl_types'])),
                      'source_refs':refs,'seed_ids':sorted(memberships[(a,b)]),
                      'effect_exposed':ca['exposure_status'] in ('prior_effect_exposed','effect_exposed_development') or cb['exposure_status'] in ('prior_effect_exposed','effect_exposed_development')})
    counts={}
    for field, fn in {
        'provider':lambda c:[c['provider']],
        'mapped_type':lambda c:[str(t) for t in c['mapped_stl_types']],
        'year':lambda c:[c['capture_date']['start'][:4] if c['capture_date']['start'] else 'unknown'],
        'season':lambda c:[('winter','spring','summer','autumn')[(int(c['capture_date']['start'][5:7])%12)//3] if c['capture_date']['start'] and c['capture_date']['precision']!='year' else 'unknown'],
        'cell_5km':lambda c:[cell(c,5000)],'cell_20km':lambda c:[cell(c,20000)],
    }.items():
        q=collections.Counter(v for c in captures.values() for v in fn(c));counts[field]=dict(sorted(q.items()))
    bins=collections.Counter()
    for p in pairs:
        d=p['distance_m']; bins['0-1m' if d<=1 else '1-5m' if d<=5 else '5-10m']+=1
    counts['pair_offset_bin']=dict(sorted(bins.items()))
    joint=collections.Counter()
    for p in pairs:
        ca,cb=captures[p['a']],captures[p['b']]
        prov='+'.join(sorted({ca['provider'],cb['provider']}))
        off='0-1m' if p['distance_m']<=1 else '1-5m' if p['distance_m']<=5 else '5-10m'
        for ty in p['shared_mapped_types'] or ['unshared']:
            joint[(prov,str(ty),p['temporal']['classification'],off)]+=1
    counts['pair_provider_type_time_offset']=[{'provider_pair':a,'shared_type':b,'time_class':c,'offset_bin':d,'count':n}
                                               for (a,b,c,d),n in sorted(joint.items())]
    counts['pair_time_class']=dict(collections.Counter(p['temporal']['classification'] for p in pairs))
    counts['crossprovider_near_contemporaneous_certain']=sum(not p['same_provider'] and p['temporal']['near_contemporaneous_certain_le30d'] for p in pairs)
    counts['crossprovider_near_contemporaneous_possible']=sum(not p['same_provider'] and p['temporal']['near_contemporaneous_possible_le30d'] for p in pairs)
    counts['places_3plus_distinct_date_intervals']=sum(p['certain_distinct_date_intervals']>=3 for p in place_rows)
    counts['unique_capture_count']=len(captures);counts['unique_pair_count']=len(pairs)
    counts['unique_place_count']=len(place_rows);counts['dependence_component_count']=len(components)
    counts['effect_exposed_expansion_quartets']=len(allocation['quartets'])
    counts['selected_pair_group_occurrences']=sum(len(v) for v in selected['pair_groups'].values())
    # Support rankings are metadata proxies, not allocation or sufficiency decisions.
    recommended=sorted(place_rows,key=lambda p:(len(p['providers'])>1,p['certain_distinct_date_intervals'],len(p['capture_keys'])),reverse=True)
    recommendations=[]
    for p in recommended[:30]:
        recommendations.append({'place_id':p['place_id'],'seed_ids':p['seed_ids'],'types':p['types'],
                                'providers':p['providers'],'certain_distinct_date_intervals':p['certain_distinct_date_intervals'],
                                'effect_exposed':p['effect_exposed'],'cell_5km':p['cell_5km'],
                                'priority_proxy':'crossprovider_and_longitudinal' if len(p['providers'])>1 and p['certain_distinct_date_intervals']>=3 else 'crossprovider' if len(p['providers'])>1 else 'longitudinal'})
    fresh=source['fresh_seeds']['seeds']; old=source['old_seeds']['seeds']
    covered={(t,cell(c,5000)) for c in captures.values() for t in c['mapped_stl_types']}
    missing=[]
    for s in fresh+old:
        tag=(s['stl_type'],cell(s,5000))
        if tag not in covered:missing.append({'stl_type':tag[0],'cell_5km':tag[1],'seed_id':s['seed_id']})
    missing=list({(x['stl_type'],x['cell_5km']):x for x in missing}.values())
    covered_cell_count=collections.Counter(t for t,_ in covered)
    missing.sort(key=lambda x:(covered_cell_count[x['stl_type']],x['stl_type'],x['cell_5km']))
    for x in missing:
        x['covered_5km_cells_for_type_in_selected_catalogs']=covered_cell_count[x['stl_type']]
        x['priority_proxy']='sparse_type_geographic_coverage'
    matrix={'schema':'broadening_panorama_metadata_candidate_matrix_v1','rule':'actual EPSG:2056 positions <=10m; complete-link place diameter <=10m',
            'captures':list(sorted(captures.values(),key=lambda c:c['key'])),'pairs':pairs,'places':place_rows,'dependence_components':components,
            'inconsistent_metadata':issues}
    summary={'schema':'broadening_panorama_metadata_summary_v1','counts':counts,'source_hashes':hashes,
             'measured_source_bytes_read':read_bytes,'measured_runtime_seconds':round(time.monotonic()-t0,3),
             'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             'inconsistent_metadata_count':len(issues),'allocation_recommendations':recommendations,
             'missing_type_5km_seed_cells_metadata_proxy':missing[:100],
             'missing_type_5km_seed_cell_count':len(missing),
             'limitations':['Saved catalogs are selected and cannot establish population absence.',
                            'Provider-keyed IDs establish capture identity; month or build IDs do not establish campaign or independent visit identity.',
                            'Mapped type is source metadata; no photograph content, effect, model, or image was examined.',
                            'Greedy complete-link groups depend on sorted capture order; components expose residual spatial dependence.',
                            'Expansion quartets are prior effect-exposed development evidence, not independent confirmation.',
                            'A month-precision date interval cannot establish a <=30-day gap unless its maximum gap is <=30 days.']}
    out1=write_json(args.output/'matrix.json',matrix);out2=write_json(args.output/'summary.json',summary)
    md=['# Panorama metadata candidate matrix','',f"{len(captures)} unique provider-keyed captures, {len(pairs)} <=10 m pairs, {len(place_rows)} bounded-diameter places, {len(components)} capture/place graph fragments (acquisition connections unknown).",'',
        f"Short gap certain <=30 d: {counts['pair_time_class'].get('short_gap_certain_le30d',0)} pairs; possible only: {counts['pair_time_class'].get('short_gap_possible_le30d',0)}. Crossprovider near-contemporaneous certain: {counts['crossprovider_near_contemporaneous_certain']}; possible: {counts['crossprovider_near_contemporaneous_possible']}.",'',
        f"Three or more certainly distinct date intervals (not certified independent visits): {counts['places_3plus_distinct_date_intervals']} places. Expansion quartets already effect-exposed: {len(allocation['quartets'])}.",'',
        f"Source bytes read once: {read_bytes}; runtime: {summary['measured_runtime_seconds']} s; max RSS: {summary['max_rss_kib']} KiB; recorded inconsistencies: {len(issues)}.",'',
        'The selected catalogs are selection-biased metadata proxies. Missing seed cells do not demonstrate absent imagery. Provider identity, capture date, campaign independence, and landscape effects are distinct. See summary.json for source hashes and limitations.','']
    (args.output/'summary.md').write_text('\n'.join(md));
    print(json.dumps({'capture_count':len(captures),'pair_count':len(pairs),'place_count':len(place_rows),'component_count':len(components),'issues':len(issues),'read_bytes':read_bytes,'output_bytes':out1+out2,'runtime_s':round(time.monotonic()-t0,3)}))

if __name__=='__main__': main()
