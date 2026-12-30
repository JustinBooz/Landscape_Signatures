#!/usr/bin/env python3
"""One-pass retained-panoramas census and <=10 m metadata neighbor support.

The billion-byte source is streamed once. --analyze-only reuses retained.jsonl
after a diagnosed analysis failure; it never rereads the source candidate stream.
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

import numpy as np
from scipy.spatial import cKDTree

SOURCE = pathlib.Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/other_panorama_sources_full_20261229')
MAX_SOURCE_BYTES = 1300 * 1024 * 1024
MAX_OUTPUT_BYTES = 30 * 1024 * 1024


def stamp(s):
    if not s:return None
    try:
        v=dt.datetime.fromisoformat(str(s).replace('Z','+00:00'))
        return v.replace(tzinfo=dt.timezone.utc) if v.tzinfo is None else v.astimezone(dt.timezone.utc)
    except (ValueError,TypeError):return None


def gap_bin(days):
    if days is None:return 'unknown_date'
    if days < 1:return '<1d_recorded'
    if days <= 30:return '1-30d_recorded'
    if days < 365:return '>30-<365d_recorded'
    return '>=365d_recorded'


def canonical(raw,line_number):
    provider=raw.get('provider'); ident=raw.get('provider_id')
    if provider is None or ident is None:raise ValueError('missing provider/id')
    E,N=float(raw['lv95_e']),float(raw['lv95_n'])
    if not (math.isfinite(E) and math.isfinite(N)):raise ValueError('nonfinite position')
    return {'key':str(provider)+':'+str(ident),'provider':str(provider),'provider_id':str(ident),
            'eligible_geography':True,'is_pano':True,
            'E':E,'N':N,'captured_at':raw.get('captured_at'),'sequence_id':str(raw['sequence_id']) if raw.get('sequence_id') is not None else None,
            'creator_id':str(raw['creator_id']) if raw.get('creator_id') is not None else None,
            'actual_stl_types':sorted(set(map(int,raw.get('actual_stl_types') or []))),
            'stl_type_seed_memberships':[], 'seed_ids':[],
            'reserved_distance_m':raw.get('reserved_distance_m'),'human_site_distance_m':raw.get('human_site_distance_m'),
            'source_lines':[line_number]}


def merge(c,raw,line_number,issues):
    ty=int(raw['stl_type']) if raw.get('stl_type') is not None else None
    seed=raw.get('seed_id')
    ref={'seed_id':seed,'stl_type':ty,'source_line':line_number}
    if ref not in c['stl_type_seed_memberships']:c['stl_type_seed_memberships'].append(ref)
    if seed is not None:c['seed_ids']=sorted(set(c['seed_ids'])|{seed})
    if len(c['source_lines'])==0 or c['source_lines'][-1]!=line_number:c['source_lines'].append(line_number)
    if ty is not None and ty not in c['actual_stl_types']:
        issues.append({'key':c['key'],'kind':'seed_type_not_in_actual_types','line':line_number,'stl_type':ty})


def source_pass(out):
    path=SOURCE/'candidates.jsonl'; expected=(SOURCE/'final.json').stat().st_size+(SOURCE/'matched_pairs.jsonl').stat().st_size+path.stat().st_size
    if expected>MAX_SOURCE_BYTES:raise RuntimeError('source allowance exceeded before read')
    t0=time.monotonic(); digest=hashlib.sha256(); captures={}; issues=[]
    stats=collections.Counter(); read_bytes=0
    with path.open('rb') as f:
        for lineno,line in enumerate(f,1):
            read_bytes+=len(line);digest.update(line);stats['rows']+=1
            try: raw=json.loads(line)
            except (json.JSONDecodeError,UnicodeDecodeError):stats['malformed_json']+=1;continue
            if raw.get('eligible_geography') is not True or raw.get('is_pano') is not True:
                stats['skipped_ineligible_or_nonpano']+=1;continue
            stats['eligible_occurrences']+=1
            try: v=canonical(raw,lineno)
            except (ValueError,KeyError,TypeError,OverflowError) as ex:
                stats['malformed_eligible']+=1
                if len(issues)<100:issues.append({'kind':'malformed_eligible','line':lineno,'error':str(ex)})
                continue
            key=v['key']; old=captures.get(key)
            if old:
                stats['duplicate_provider_id_occurrences']+=1
                for fld in ('E','N','captured_at','sequence_id','creator_id','reserved_distance_m','human_site_distance_m'):
                    if old[fld]!=v[fld] and (fld not in ('E','N') or abs(old[fld]-v[fld])>0.01):
                        issues.append({'key':key,'kind':'metadata_conflict','field':fld,'line':lineno,'first':old[fld],'again':v[fld]})
                if old['actual_stl_types'] != v['actual_stl_types']:
                    issues.append({'key':key,'kind':'actual_type_conflict','line':lineno,'first':old['actual_stl_types'],'again':v['actual_stl_types']})
                    old['actual_stl_types']=sorted(set(old['actual_stl_types'])|set(v['actual_stl_types']))
                c=old
            else:captures[key]=v;c=v
            merge(c,raw,lineno,issues)
    retained=out/'retained.jsonl'
    with retained.open('w') as f:
        for c in sorted(captures.values(),key=lambda x:x['key']):f.write(json.dumps(c,sort_keys=True,separators=(',',':'))+'\n')
    receipt={'schema':'other_sources_retained_pass_v1','source_path':str(path),'source_bytes':read_bytes,
             'source_sha256':digest.hexdigest(),'source_rows':stats['rows'],'stats':dict(stats),
             'unique_captures':len(captures),'issues':issues,'source_pass_seconds':round(time.monotonic()-t0,3),
             'source_pass_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (out/'retained_receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    return captures,receipt


def analyze(out,captures,receipt):
    t0=time.monotonic(); rows=sorted(captures.values(),key=lambda x:x['key']); bykey={x['key']:x for x in rows}
    h=hashlib.sha256(); meta={}
    for name in ('final.json','matched_pairs.jsonl'):
        p=SOURCE/name; raw=p.read_bytes(); h.update(raw)
        meta[name]={'path':str(p),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
        if name=='final.json':final=json.loads(raw)
        else: saved_pairs=[json.loads(x) for x in raw.splitlines() if x.strip()]
    pts=np.asarray([(x['E'],x['N']) for x in rows],dtype=np.float64)
    tree=cKDTree(pts); pair_counts=collections.Counter(); cross_counts=collections.Counter();
    pair_file=out/'nearby_support.jsonl'; written=0; omitted=0; unique_pairs=set(); saved_keys=set()
    for x in saved_pairs:
        a=x.get('provider_a','')+':'+str(x.get('id_a'));b=x.get('provider_b','')+':'+str(x.get('id_b'))
        saved_keys.add(tuple(sorted((a,b))))
    with pair_file.open('w') as f:
        for i,a in enumerate(rows):
            for j in tree.query_ball_point(pts[i],r=10.0000001):
                if j<=i:continue
                b=rows[j]; d=math.hypot(a['E']-b['E'],a['N']-b['N'])
                if d>10.0000001:continue
                pair=(a['key'],b['key']);unique_pairs.add(pair)
                ta,tb=stamp(a['captured_at']),stamp(b['captured_at'])
                days=abs((ta-tb).total_seconds())/86400 if ta and tb else None
                same=a['provider']==b['provider']; bothseq=bool(a['sequence_id']) and bool(b['sequence_id'])
                if not same:kind='crossprovider_'+gap_bin(days);cross_counts[kind]+=1
                elif bothseq and a['sequence_id']==b['sequence_id']:kind='same_sequence_nearby_frames'
                elif not bothseq:kind='unknown_sequence_'+gap_bin(days)
                else:kind='distinct_sequence_'+gap_bin(days)
                pair_counts[kind]+=1
                payload={'a':a['key'],'b':b['key'],'distance_m':round(d,6),'recorded_gap_days':round(days,6) if days is not None else None,
                         'support_kind':kind,'shared_actual_types':sorted(set(a['actual_stl_types'])&set(b['actual_stl_types'])),
                         'saved_pair_listed':tuple(sorted(pair)) in saved_keys}
                line=json.dumps(payload,separators=(',',':'))+'\n'
                if written+len(line.encode()) <= 20*1024*1024:f.write(line);written+=len(line.encode())
                else:omitted+=1
    # Deduplicated capture coverage. Multiple seed memberships are never counted as extra captures.
    provider=collections.Counter(); year=collections.Counter(); typ=collections.Counter(); cell5=collections.Counter(); joint=collections.Counter(); seq=collections.Counter()
    for c in rows:
        p=c['provider']; provider[p]+=1; y=stamp(c['captured_at']);yr=str(y.year) if y else 'unknown'
        year[(p,yr)]+=1; cell=f"{math.floor(c['E']/5000)}:{math.floor(c['N']/5000)}";cell5[(p,cell)]+=1
        seq[(p,'present' if c['sequence_id'] else 'missing')]+=1
        for t in c['actual_stl_types']:
            typ[(p,t)]+=1;joint[(p,yr,t,cell)]+=1
    cells_by_type=collections.defaultdict(set)
    for (p,yr,t,cell),n in joint.items():cells_by_type[(p,t)].add(cell)
    saved_present=sum(pair in unique_pairs for pair in saved_keys)
    summary={'schema':'other_sources_full_eligible_panorama_matrix_v1','source_receipt':'retained_receipt.json',
             'other_source_hashes':meta,'final_receipt':{'status':final.get('status'),'eligible_panoramic_rows':final.get('eligible_panoramic_rows'),
               'eligible_unique_provider_ids':final.get('eligible_unique_provider_ids'),'source_status_counts':final.get('source_status_counts')},
             'counts':{'eligible_occurrences':receipt['stats'].get('eligible_occurrences',0),'unique_captures':len(rows),
                       'provider':dict(sorted(provider.items())),'provider_year':[{'provider':p,'year':y,'count':n} for (p,y),n in sorted(year.items())],
                       'provider_type':[{'provider':p,'type':t,'count':n,'distinct_5km_cells':len(cells_by_type[(p,t)])} for (p,t),n in sorted(typ.items())],
                       'provider_5km_cell':[{'provider':p,'cell_5km':cell,'count':n} for (p,cell),n in sorted(cell5.items())],
                       'provider_year_type_5km':[{'provider':p,'year':y,'type':t,'cell_5km':cell,'count':n} for (p,y,t,cell),n in sorted(joint.items())],
                       'sequence_metadata':[{'provider':p,'status':s,'count':n} for (p,s),n in sorted(seq.items())],
                       'nearby_pair_support':dict(sorted(pair_counts.items())),'crossprovider_recorded_gap_bins':dict(sorted(cross_counts.items())),
                       'nearby_pair_count':len(unique_pairs),'pair_rows_written':len(unique_pairs)-omitted,'pair_rows_omitted_by_20MiB_cap':omitted,
                       'saved_pair_count':len(saved_pairs),'saved_unique_pair_count':len(saved_keys),'saved_pairs_recovered_within_10m':saved_present},
             'analysis_seconds':round(time.monotonic()-t0,3),'analysis_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             'limitations':['Recorded ISO timestamps are metadata precision, not certified acquisition time.',
                            'Sequence ID is a metadata marker, not proof of independent visit or campaign.',
                            'Nearby captures can be dependent across providers and sequences; geographic pairs are support candidates only.',
                            'The saved source search stopped partially for Bing and Panoramax, and search coverage is selected; absence is not population absence.',
                            'No photographs, model outputs, effects, requests or new collection were used.']}
    summary_path=out/'summary.json';summary_path.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    md=['# Full saved other-source panorama metadata support','',
        f"Eligible occurrences: {receipt['stats'].get('eligible_occurrences',0):,}; unique provider IDs: {len(rows):,}; recomputed <=10 m pairs: {len(unique_pairs):,}.",'',
        f"Source stream: {receipt['source_bytes']:,} bytes in {receipt['source_pass_seconds']} s. Analysis: {summary['analysis_seconds']} s. Captured metadata conflicts: {len(receipt['issues'])}.",'',
        'Near-neighbor bins and deduplicated provider/year/type/5 km coverage are in summary.json. Retained capture metadata are in retained.jsonl; pair support is in nearby_support.jsonl.','',
        'All gap bins use recorded dates only. Same-sequence frames and different-sequence records are candidate metadata relationships; neither establishes campaign independence. Partial source collection and selective geography prevent population absence claims.','']
    (out/'summary.md').write_text('\n'.join(md))
    total=sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    if total>MAX_OUTPUT_BYTES:raise RuntimeError(f'output budget exceeded: {total}')
    print(json.dumps({'eligible_occurrences':receipt['stats'].get('eligible_occurrences',0),'unique_captures':len(rows),
                      'pairs':len(unique_pairs),'issues':len(receipt['issues']),'source_bytes':receipt['source_bytes'],
                      'source_s':receipt['source_pass_seconds'],'analysis_s':summary['analysis_seconds'],'output_bytes':total}))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--analyze-only',action='store_true');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.analyze_only:
        receipt=json.loads((args.output/'retained_receipt.json').read_text())
        captures={r['key']:r for r in (json.loads(x) for x in (args.output/'retained.jsonl').open())}
    else:captures,receipt=source_pass(args.output)
    analyze(args.output,captures,receipt)

if __name__=='__main__':main()
