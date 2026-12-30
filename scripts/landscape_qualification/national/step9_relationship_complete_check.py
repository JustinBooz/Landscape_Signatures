#!/usr/bin/env python3
"""Independent bounded CPU check of the frozen Step 9 completion checkpoints.

Run each stage only after its producer and analysis have finished. This checker
does not import the producer or analysis modules or read image/model payloads.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_relationship_completion_20261230')
OUT = ROOT/'independent'
STAGES = {'development': (384, 1089, 447), 'repeat': (828, 2065, 1247)}
COLS = ('angular_separation_rad','source_elevation_rad','target_elevation_rad',
        'cos_delta_azimuth','sin_delta_azimuth','attention',
        'attention_x_angular_separation','attention_x_source_elevation',
        'attention_x_target_elevation','attention_x_cos_delta_azimuth',
        'attention_x_sin_delta_azimuth','touch_fraction','attention_x_touch',
        'depth_order_x_sin_delta_azimuth','occlusion_order_x_sin_delta_azimuth')
METRICS = ('repeat_contrast','same_place_distance','within_visit_between_place_distance',
           'cross_visit_between_place_distance')
DEGEN = {'sin_delta_azimuth':'algebraically_zero',
         'target_elevation_rad':'duplicate_source_elevation'}
MAX_JSON = 100*1024**2
MAX_HASH_BYTES = 8*1024**3  # coordinator-admitted combined source-file integrity read


def digest(path):
    path=Path(path)
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def read(path, limit=MAX_JSON):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>limit:
        raise ValueError(f'missing or oversized named JSON: {path}')
    return json.loads(path.read_text())


def eq(a,b,where, tol=1e-10, abs_tol=None):
    if a is None or b is None:
        if a is not b:raise AssertionError(f'{where}: null mismatch {a} {b}')
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        if not math.isclose(a,b,rel_tol=tol,abs_tol=tol if abs_tol is None else abs_tol):
            raise AssertionError(f'{where}: {a} != {b}')
    elif a!=b:raise AssertionError(f'{where}: {a} != {b}')


def support_matrix():
    # Independent rectangle intersections: native rounded 518-pixel grid by
    # original 8x8 cells. Rows are patches, columns are source cells.
    native=np.rint(np.arange(34)*518/33)
    source=np.arange(9)*518/8
    axis=np.maximum(0,np.minimum(native[1:,None],source[None,1:])-
                    np.maximum(native[:-1,None],source[None,:-1]))
    weights=np.empty((1089,64),np.float64)
    for r in range(33):
        for c in range(33):
            weights[r*33+c]=np.outer(axis[r],axis[c]).reshape(64)/((native[r+1]-native[r])*(native[c+1]-native[c]))
    return weights


def bits(mask):
    return format(sum(int(v)<<i for i,v in enumerate(mask)), '016x')


def masks_and_plan(plan, stage, weights):
    units=[u for u in plan['units'] if u['dataset']==stage]
    n, old_expected, new_expected=STAGES[stage]
    eq(len(units),n,'unit count')
    if len({u['unit_id'] for u in units})!=n:raise AssertionError('duplicate unit ID')
    counts=Counter(); identity=set(); old_bytes=0
    for u in units:
        if len(u['faces'])!=4 or sorted(u['pending_slots'])!=[i for i,f in enumerate(u['faces']) if f['eligible']]:
            raise AssertionError(f'{u["unit_id"]}: slots')
        old=Path(u['old_unit_path'])
        receipt=read(u['old_receipt']['path'],100_000)
        if digest(u['old_receipt']['path'])!=u['old_receipt']['sha256'] or receipt['statuses']!=u['old_statuses']:
            raise AssertionError('old receipt changed')
        input_doc=read(u['input_json']['path'],100_000)
        if digest(u['input_json']['path'])!=u['input_json']['sha256'] or receipt['input_sha256']!=u['input_json']['sha256']:
            raise AssertionError('old input changed')
        if input_doc.get('capture_key',u['capture_key'])!=u['capture_key']:
            raise AssertionError('capture key changed')
        identity.add((u['capture_key'],u['width'],u['phase_deg']))
        for i,f in enumerate(u['faces']):
            if f['input_face']['slot']!=i or f['input_face']['source_width']!=u['width']:
                raise AssertionError('input face order/width')
            if f['status']!=u['old_statuses'][i]:raise AssertionError('old status join')
            meta=read(f['old_teacher_json']['path'],100_000)
            if digest(f['old_teacher_json']['path'])!=f['old_teacher_json']['sha256'] or meta['status']!=f['status']:
                raise AssertionError('old teacher metadata changed')
            npz=Path(f['old_teacher_npz']['path'])
            if not npz.is_file() or npz.stat().st_size!=f['old_teacher_npz']['bytes'] or npz.stat().st_size>3*1024**2:
                raise AssertionError('old NPZ changed/oversized')
            old_bytes+=npz.stat().st_size
            with np.load(npz,allow_pickle=False) as z:
                mm={k:np.asarray(z[k],bool) for k in ('E','C','U','invalid')}
            if any(m.shape!=(64,) or bits(m)!=f['mask_bits'][k] for k,m in mm.items()):
                raise AssertionError('mask member differs from frozen plan')
            if np.any(sum(m.astype(np.uint8) for m in mm.values())!=1):raise AssertionError('mask partition')
            supported=int(((weights[:,mm['E']].sum(axis=1))>=.5).sum())
            e,uncertain=int(mm['E'].sum()),int(mm['U'].sum())
            candidate=e>=8 and supported>=8
            if (e,uncertain,supported)!=(f['E_count'],f['U_count'],f['native_support_count']):
                raise AssertionError('independent E/U/support count differs')
            if f['eligible']!=(f['status']=='mask_excluded' and candidate):
                raise AssertionError('E-supported admission differs')
            if not Path(f['old_graph']['path']).is_file() or Path(f['old_graph']['path']).stat().st_size!=f['old_graph']['bytes']:
                raise AssertionError('old graph path/size changed')
            counts[f['status']]+=1
    eq(counts['measured'],old_expected,'old measured')
    eq(counts['mask_excluded'],new_expected,'old excluded')
    eq(len(identity),n,'capture/width/phase unit identity')
    return units,dict(counts),old_bytes


def vec(part,yaw):
    cells=part['cells']
    if not cells:return None
    if any(not isinstance(c,int) or c<0 or c>=1089 for c in cells):raise AssertionError('part cell out of range')
    x=1.; y=2*(sum(c%33 for c in cells)/len(cells)+.5)/33-1
    z=1-2*(sum(c//33 for c in cells)/len(cells)+.5)/33
    norm=math.sqrt(x*x+y*y+z*z); x/=norm;y/=norm;z/=norm
    a=math.radians(yaw)
    return (x*math.cos(a)-y*math.sin(a),x*math.sin(a)+y*math.cos(a),z)


def fixture(graph,yaw):
    g=graph['graph'];parts={p['id']:p for p in g['parts'] if p.get('level')==3}
    if g['grid']['n']!=33 or set(parts)!={f'p3.{i}' for i in range(8)}:raise AssertionError('fixture graph parts')
    rays={k:vec(p,yaw) for k,p in parts.items() if p['cells']}
    rr=g['part_relations']['items'];pairs={frozenset((r['a'],r['b'])) for r in rr}
    if len(rr)!=28 or pairs!={frozenset(p) for p in itertools.combinations(sorted(parts),2)}:
        raise AssertionError('fixture relation universe')
    vals=defaultdict(list);cats={k:Counter() for k in ('depth','occlusion','touch')}
    depth={'a_nearer':1,'b_nearer':-1,'indeterminate':0}
    occ={'a_occludes_b':1,'b_occludes_a':-1,'none':0,'undetermined':0}
    for r in rr:
        a,b=r['a'],r['b']
        if not r['both_present'] or a not in rays or b not in rays:
            for k in cats:cats[k]['unknown']+=2
            continue
        cats['depth'][r['relative_depth'] or 'unknown']+=2
        cats['occlusion'][r['occlusion'] or 'unknown']+=2
        cats['touch'][str(r['touch']).lower() if r['touch'] is not None else 'unknown']+=2
        for src,dst,sign,att in ((a,b,1,r['attention_a_to_b']),(b,a,-1,r['attention_b_to_a'])):
            p,q=rays[src],rays[dst]
            azp,azq=math.atan2(p[1],p[0]),math.atan2(q[1],q[0])
            delta=math.atan2(math.sin(azq-azp),math.cos(azq-azp))
            base={'angular_separation_rad':math.acos(max(-1,min(1,sum(s*t for s,t in zip(p,q))))),
                  'source_elevation_rad':math.atan2(p[2],math.hypot(*p[:2])),
                  'target_elevation_rad':math.atan2(q[2],math.hypot(*q[:2])),
                  'cos_delta_azimuth':math.cos(delta),'sin_delta_azimuth':math.sin(delta)}
            for k,v in base.items():vals[k].append(v)
            if att is not None and math.isfinite(float(att)):
                vals['attention'].append(float(att))
                for k,v in base.items():vals['attention_x_'+k.replace('_rad','')].append(float(att)*v)
                if r['touch'] is not None:vals['attention_x_touch'].append(float(att)*float(r['touch']))
            if r['touch'] is not None:vals['touch_fraction'].append(float(r['touch']))
            if r['relative_depth'] is not None:vals[COLS[-2]].append(depth[r['relative_depth']]*sign*math.sin(delta))
            if r['occlusion'] is not None:vals[COLS[-1]].append(occ[r['occlusion']]*sign*math.sin(delta))
    return {c:(sum(vals[c])/len(vals[c]) if vals[c] else None,len(vals[c])) for c in COLS}, {k:dict(v) for k,v in cats.items()}


def check_stage(stage,plan,weights):
    units,status,old_bytes=masks_and_plan(plan,stage,weights)
    run=read(ROOT/'measurement'/f'{stage}_run_receipt.json',100_000)
    if run['status']!='complete' or run['plan_sha256']!=digest(ROOT/'plan.json'):raise AssertionError('producer stage incomplete')
    target=ROOT/'analysis'/stage
    files={name:target/name for name in ('metadata.json','faces.json','four_view.json','eight_view.json','support.json','result.json','summary.json')}
    for path in files.values():
        if not path.is_file() or path.stat().st_size>MAX_JSON:raise ValueError(f'analysis artifact missing/oversized: {path}')
    if sum(path.stat().st_size for path in files.values())>MAX_JSON:
        raise ValueError('stage analysis read allowance exceeds 100 MiB')
    docs={k:read(v) for k,v in files.items()}
    md=docs['metadata.json'];faces=docs['faces.json']['rows'];fours=docs['four_view.json']['rows'];eights=docs['eight_view.json']['rows'];res=docs['result.json'];supp=docs['support.json']
    if md['plan_sha256']!=digest(ROOT/'plan.json') or md['columns']!=list(COLS):raise AssertionError('analysis binding/columns')
    if (len(faces),len(fours),len(eights))!=(4*len(units),len(units),192 if stage=='development' else 414):
        raise AssertionError('analysis face/four/eight counts')
    if supp['face_provenance']!={'archived_strict':status['measured'],'new_E_supported':status['mask_excluded']}:
        raise AssertionError('face provenance counts')
    for field, key in (('E_counts','E_count'),('U_counts','U_count'),('native_support_counts','native_support_count')):
        expected={str(k):v for k,v in Counter(f[key] for u in units for f in u['faces']).items()}
        if {str(k):v for k,v in supp[field].items()}!=expected:raise AssertionError(f'{field} distribution')
    umap={u['unit_id']:u for u in units};fmap={(f['unit_id'],f['slot']):f for f in faces}
    if len(fmap)!=len(faces):raise AssertionError('duplicate face row')
    hash_cache={};hash_bytes=0
    def hash_check(path,expected):
        nonlocal hash_bytes
        path=Path(path)
        if path not in hash_cache:
            size=path.stat().st_size
            if hash_bytes+size>MAX_HASH_BYTES:raise ValueError('coordinator-admitted 8 GiB source-hash allowance exceeded')
            hash_cache[path]=digest(path);hash_bytes+=size
        if hash_cache[path]!=expected:raise AssertionError(f'full output SHA-256 differs: {path}')
    fixture_candidates=defaultdict(list);graph_bytes=0
    for u in units:
        receipt=None
        if u['pending_slots']:
            receipt=read(ROOT/'measurement'/stage/u['unit_id']/'receipt.json',100_000)
            if receipt['status']!='complete' or receipt['plan_sha256']!=md['plan_sha256'] or receipt['unit_id']!=u['unit_id']:
                raise AssertionError('new unit receipt')
            if sorted(x['slot'] for x in receipt['new_faces'])!=u['pending_slots']:
                raise AssertionError('new face receipt slots')
            expected_reuse={i for i,f in enumerate(u['faces']) if f['status']=='measured'}
            if {x['slot'] for x in receipt['reused_measured_faces']}!=expected_reuse:raise AssertionError('reused slots')
            for old in receipt['reused_measured_faces']:
                f=u['faces'][old['slot']]
                if old['teacher_json']!=f['old_teacher_json']['path'] or old['teacher_npz']!=f['old_teacher_npz']['path'] or old['graph_json']!=f['old_graph']['path']:
                    raise AssertionError('recycled old path differs')
            for entry in receipt['new_faces']:
                slot=entry['slot'];f=u['faces'][slot]
                base=ROOT/'measurement'/stage/u['unit_id']/f'f{slot}'
                for name,h in entry['sha256'].items():
                    path=base/name
                    if not path.is_file():raise AssertionError('new output missing')
                    hash_check(path,h)
                meta=read(base/'teacher.json',100_000)
                if meta['status']!='measured':raise AssertionError('new teacher status')
                npz=base/'teacher.npz'
                if npz.stat().st_size>3*1024**2:raise AssertionError('new NPZ oversized')
                with np.load(npz,allow_pickle=False) as z:
                    mm={k:np.asarray(z[k],bool) for k in ('E','C','U','invalid')}
                    labels=z['labels']
                if any(bits(mm[k])!=f['mask_bits'][k] for k in mm):raise AssertionError('new teacher masks differ')
                supported=weights[:,mm['E']].sum(axis=1)>=.5
                if labels.shape!=(4,1089) or np.any(labels[:,~supported]!=255):raise AssertionError('labels escape support')
        for slot,f in enumerate(u['faces']):
            row=fmap[u['unit_id'],slot]
            path=(ROOT/'measurement'/stage/u['unit_id']/f'f{slot}'/'graph.json') if f['eligible'] else Path(f['old_graph']['path'])
            if row['graph_path']!=str(path.resolve()):raise AssertionError('graph path join')
            bound=md['graph_bindings'][str(path.resolve())]
            if bound['bytes']!=path.stat().st_size:raise AssertionError('analysis graph size binding')
            hash_check(path,bound['sha256'])
            graph_bytes+=path.stat().st_size
            if f['eligible']:
                entry=next(x for x in receipt['new_faces'] if x['slot']==slot)
                if entry['sha256']['graph.json']!=bound['sha256']:raise AssertionError('new graph hash receipt/analysis binding')
            elif path.stat().st_size!=f['old_graph']['bytes']:raise AssertionError('old graph size')
            provenance='new_E_supported' if f['eligible'] else 'archived_strict'
            if row['provenance']!=provenance or row['capture_key']!=u['capture_key'] or row['width']!=u['width'] or row['phase_deg']!=u['phase_deg']:
                raise AssertionError('face identity/provenance join')
            for c in COLS:
                value,denom=row['columns'][c],row['denominators'][c]
                if not isinstance(denom,int) or not 0<=denom<=56 or (value is None)!=(denom==0):
                    raise AssertionError('observed denominator/null contract')
            fixture_candidates[(provenance,u['width'],u['phase_deg'])].append((u,slot,row,path))
    eq(md['graph_files'],len(faces),'graph files');eq(md['graph_bytes'],graph_bytes,'graph bytes')
    # Deterministic breadth across new/old, width and phase without scanning all graphs.
    fixtures=[]
    for provenance in ('archived_strict','new_E_supported'):
        groups=[sorted(v,key=lambda x:(x[0]['unit_id'],x[1]))
                for k,v in sorted(fixture_candidates.items()) if k[0]==provenance]
        chosen=[]
        for rank in range(8):
            group=groups[rank%len(groups)]
            item=group[rank//len(groups)]
            chosen.append(item)
        fixtures.extend(chosen)
    if len(fixtures)<16:raise AssertionError('fewer than 16 breadth fixtures')
    for u,slot,row,path in fixtures:
        public=read(path,2*1024**2)
        if public['graph_status']!='measured_public_graph':raise AssertionError('fixture graph status')
        face=u['faces'][slot]['input_face']
        expected=f"crop_phase:{u['capture_key']}:yaw{face['yaw_deg']:05.1f}:w{u['width']}"
        if public['observation_id']!=expected or public['pixel_sha256']!=face['rgb_sha256']:
            raise AssertionError('fixture pixel/observation identity')
        metrics,cats=fixture(public,u['phase_deg']+90*slot)
        for c,(value,denom) in metrics.items():
            eq(value,row['columns'][c],f'fixture {c}',1e-9)
            eq(denom,row['denominators'][c],f'fixture denominator {c}')
        if row['categories']!=cats:raise AssertionError('fixture categories')
    # Every face contributes to one four-view and one eight-view estimator.
    fourmap={r['unit_id']:r for r in fours};eightmap={(r['capture_key'],r['width'],r['layout']):r for r in eights}
    if len(fourmap)!=len(fours) or len(eightmap)!=len(eights):raise AssertionError('capture duplicate')
    for u in units:
        r=fourmap[u['unit_id']]
        for c in COLS:
            ff=[fmap[u['unit_id'],i] for i in range(4)]
            vals=[f['columns'][c] for f in ff]
            expect=sum(vals)/4 if all(v is not None for v in vals) else None
            eq(expect,r['columns'][c],f'four {u["unit_id"]}/{c}')
            eq(sum(v is not None for v in vals),r['support'][c]['observed_faces'],'four support')
            eq(sum(f['denominators'][c] for f in ff if f['columns'][c] is not None),r['support'][c]['directed_observations'],'four denominators')
    groups=defaultdict(dict)
    for u in units:groups[u['capture_key'],u['width']][u['phase_deg']]=u
    for (key,width),phases in groups.items():
        layouts={'A':(0,45),'B':(22.5,67.5)} if stage=='development' else {'repeat':(0,45)}
        for label,pair in layouts.items():
            row=eightmap[key,width,label]
            if row['phases']!=list(pair):raise AssertionError('eight phases')
            for c in COLS:
                ff=[fmap[phases[phase]['unit_id'],i] for phase in pair for i in range(4)]
                vals=[f['columns'][c] for f in ff]
                expected=sum(vals)/8 if all(v is not None for v in vals) else None
                eq(expected,row['columns'][c],f'eight {key}/{c}')
                eq(sum(v is not None for v in vals),row['support'][c]['observed_faces'],'eight support')
                eq(sum(f['denominators'][c] for f in ff if f['columns'][c] is not None),row['support'][c]['directed_observations'],'eight denominators')
    for c in COLS:
        eq(sum(r['columns'][c] is not None for r in eights),supp['complete_eight_by_column'][c],'complete eight support')
    if stage=='development':check_development(res,eightmap)
    else:check_repeat(res,eightmap)
    report={'schema':'step9_relationship_independent_check/1','status':'pass','stage':stage,
            'plan_sha256':md['plan_sha256'],'units':len(units),'faces':len(faces),
            'old_status_counts':status,'fixtures':len(fixtures),'old_npz_container_bytes':old_bytes,
            'graph_bytes_bound':graph_bytes,'analysis_bytes':sum(p.stat().st_size for p in files.values()),
            'npz_decode_note':'selected E/C/U/invalid and new labels only; ZIP container read overhead unmeasured',
            'hash_scope':'all new teacher NPZ/JSON/graph outputs and all reused graph sources verified by streaming SHA-256; selected NPZ members decoded only',
            'unique_output_or_graph_bytes_hashed':hash_bytes,
            'hash_allowance_bytes':MAX_HASH_BYTES,
            'hash_expansion_reason':'coordinator clarified the prior 100 MiB was a decoded-member forecast, and admitted up to 8 GiB combined full-byte integrity reads'}
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'{stage}_check.json'
    if path.exists():raise RuntimeError(f'check already exists: {path}')
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    temp.replace(path)
    return report


def check_development(result,eight):
    rows=result['per_quartet'];agg=result['aggregate']
    if len(rows)!=24 or len(agg)!=30:raise AssertionError('development row count')
    for row in rows:
        keys=row['capture_keys'];width=row['width']
        if len(keys)!=4 or len(set(keys))!=4:raise AssertionError('development role keys')
        for c in COLS:
            values=[[eight[key,width,label]['columns'][c] for label in ('A','B')] for key in keys]
            shift=[(a-b)**2 if a is not None and b is not None else None for a,b in values]
            refs=[(values[i][j]-values[k][j])**2 if values[i][j] is not None and values[k][j] is not None else None
                  for j in (0,1) for i,k in ((0,2),(1,3))]
            out=row['columns'][c]
            eq(sum(x is not None for x in shift),out['phase_shift_supported'],'dev shift support')
            eq(sum(x is not None for x in refs),out['same_layout_reference_supported'],'dev ref support')
            n=sum(shift)/4 if all(x is not None for x in shift) else None
            d=sum(refs)/4 if all(x is not None for x in refs) else None
            eq(n,out['phase_shift_mean_squared'],'dev numerator');eq(d,out['same_layout_between_place_mean_squared'],'dev denominator')
            eq(n/d if n is not None and d is not None and d>0 else None,out['ratio'],'dev ratio')
    for a in agg:
        group=[r['columns'][a['column']] for r in rows if r['width']==a['width']]
        eligible=[r for r in group if r['ratio'] is not None]
        n=sum(r['phase_shift_mean_squared'] for r in eligible)/len(eligible) if eligible else None
        d=sum(r['same_layout_between_place_mean_squared'] for r in eligible)/len(eligible) if eligible else None
        eq(len(eligible),a['quartets_complete_positive_reference'],'dev aggregate support')
        eq(n,a['phase_shift_equal_quartet_mean_squared'],'dev aggregate N')
        eq(d,a['same_layout_reference_equal_quartet_mean_squared'],'dev aggregate D')
        eq(n/d if n is not None and d is not None and d>0 else None,a['ratio_of_equal_quartet_means'],'dev aggregate ratio')
        ratios=[r['ratio'] for r in eligible]
        status=('unavailable' if not ratios else 'consistently_below_1' if all(x<1 for x in ratios) else
                'consistently_at_or_above_1' if all(x>=1 for x in ratios) else 'mixed_across_quartets')
        eq(status,a['classification'],'dev classification')


def four_metrics(x,y,z,w):
    return {'repeat_contrast':(x-z)*(y-w),
            'same_place_distance':((x-y)**2+(z-w)**2)/2,
            'within_visit_between_place_distance':((x-z)**2+(y-w)**2)/2,
            'cross_visit_between_place_distance':((x-w)**2+(z-y)**2)/2}


def repeat_eq(a,b,where):
    eq(a,b,where,tol=1e-9,abs_tol=1e-14)


def check_repeat(result,eight):
    plan_path=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/analysis/plan.json')
    plan=read(plan_path,25*1024**2)
    rows=result['quartets'];strata=result['strata']
    if len(rows)!=10104 or len(strata)!=34 or len(plan['strata'])!=17:raise AssertionError('repeat row universe')
    expected={}
    for s in plan['strata']:
        pairs={p['pair_id']:p for p in s['repeat_pairs']}
        for selection in ('all_quartets','greedy_quartets'):
            for q in s[selection]:
                pa,pb=pairs[q['pair_a']],pairs[q['pair_b']]
                expected[s['stratum_id'],selection,q['pair_a'],q['pair_b']]=[
                    pa['early_key'],pa['late_key'],pb['early_key'],pb['late_key']]
    if len(expected)!=len(rows):raise AssertionError('repeat planned quartet count')
    groups=defaultdict(list)
    for row in rows:
        ident=(row['stratum_id'],row['selection'],row['pair_a'],row['pair_b'])
        if ident not in expected or row['capture_keys_iA_iB_jA_jB']!=expected.pop(ident):
            raise AssertionError('repeat roles/identity mismatch')
        keys=row['capture_keys_iA_iB_jA_jB']
        for c in COLS:
            vals=[eight[k,1024,'repeat']['columns'][c] for k in keys]
            out=row['columns'][c]
            if any(x is None for x in vals):
                if out['status']!='incomplete_column' or any(v is not None for v in out['metrics'].values()):
                    raise AssertionError('repeat missing value imputed')
                continue
            m=four_metrics(*vals)
            if out['status']!='complete' or out['complete_captures']!=4:raise AssertionError('repeat support')
            for name in METRICS:repeat_eq(m[name],out['metrics'][name],f'repeat {name}')
            repeat_eq(m['repeat_contrast'],m['cross_visit_between_place_distance']-m['same_place_distance'],'polarization')
            repeat_eq(0,out['polarization_residual'],'polarization residual')
            groups[row['stratum_id'],row['selection'],c].append((keys,row,m))
    if expected:raise AssertionError('repeat planned quartets missing')
    for s in strata:
        for c in COLS:
            items=groups[s['stratum_id'],s['selection'],c];out=s['columns'][c]
            eq(len(items),out['quartets'],'stratum quartets')
            eq(len({k for keys,_,_ in items for k in keys}),out['distinct_captures'],'stratum captures')
            eq(len({p for _,r,_ in items for p in (r['pair_a'],r['pair_b'])}),out['distinct_repeat_pairs'],'stratum pairs')
            for m in METRICS:
                val=sum(x[m] for _,_,x in items)/len(items) if items else None
                repeat_eq(val,out['means'][m],f'stratum {m}')
    def weighted(rows,keys,parent,children,count_name,supported_name):
        grouped=defaultdict(list)
        for row in rows:grouped[tuple(row[k] for k in keys)].append(row)
        for out in parent:
            group=grouped[tuple(out[k] for k in keys)]
            for c in COLS:
                eligible=[r['columns'][c] for r in group if r['columns'][c][supported_name]]
                eq(len(group),out['columns'][c][count_name],'weighted total')
                eq(len(eligible),out['columns'][c][children],'weighted support')
                for m in METRICS:
                    x=sum(r['means'][m] for r in eligible)/len(eligible) if eligible else None
                    repeat_eq(x,out['columns'][c]['means'][m],'weighted mean')
    # Stratum means -> date means -> area means -> arm/selection grand means.
    date=result['equal_date_within_area'];area=result['equal_area'];grand=result['equal_area_grand']
    if len(grand)!=4:raise AssertionError('repeat grand count')
    dgroups=defaultdict(list)
    for s in strata:dgroups[s['arm'],s['selection'],s['area_id'],s['ordered_datepair']].append(s)
    for r in date:
        group=dgroups[r['arm'],r['selection'],r['area_id'],r['ordered_datepair']]
        for c in COLS:
            vals=[x['columns'][c] for x in group if x['columns'][c]['quartets']]
            eq(len(group),r['columns'][c]['strata_total'],'date total')
            eq(len(vals),r['columns'][c]['strata_supported'],'date support')
            for m in METRICS:repeat_eq(sum(x['means'][m] for x in vals)/len(vals) if vals else None,r['columns'][c]['means'][m],'date mean')
    agroups=defaultdict(list)
    for r in date:agroups[r['arm'],r['selection'],r['area_id']].append(r)
    for r in area:
        group=agroups[r['arm'],r['selection'],r['area_id']]
        for c in COLS:
            vals=[x['columns'][c] for x in group if x['columns'][c]['strata_supported']]
            eq(len(group),r['columns'][c]['datepairs_total'],'area dates')
            eq(len(vals),r['columns'][c]['datepairs_supported'],'area supported')
            for m in METRICS:repeat_eq(sum(x['means'][m] for x in vals)/len(vals) if vals else None,r['columns'][c]['means'][m],'area mean')
    for r in grand:
        group=[x for x in area if x['arm']==r['arm'] and x['selection']==r['selection']]
        for c in COLS:
            vals=[x['columns'][c] for x in group if x['columns'][c]['datepairs_supported']]
            eq(len(group),r['columns'][c]['areas_total'],'grand areas')
            eq(len(vals),r['columns'][c]['areas_supported'],'grand support')
            for m in METRICS:repeat_eq(sum(x['means'][m] for x in vals)/len(vals) if vals else None,r['columns'][c]['means'][m],'grand mean')
    strict_root=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_relationship_support_20261230/readout')
    strict=read(strict_root/'captures.json',1024**2)
    if len(strict['rows'])!=56:raise AssertionError('strict capture count')
    strict_keys={r['capture_key'] for r in strict['rows']}
    for r in strict['rows']:
        for c in COLS:repeat_eq(r['columns'][c],eight[r['capture_key'],1024,'repeat']['columns'][c],'strict 56 unchanged')
    old_quartets=read(strict_root/'quartets.json',8*1024**2)
    old={(r['stratum_id'],r['selection'],r['pair_a'],r['pair_b'],r['column']):r
         for r in old_quartets['rows'] if r['kind']=='relationship'}
    strict_counts=Counter()
    for row in rows:
        if not set(row['capture_keys_iA_iB_jA_jB'])<=strict_keys:continue
        for c in COLS:
            key=row['stratum_id'],row['selection'],row['pair_a'],row['pair_b'],c
            if key not in old:raise AssertionError('old strict quartet absent')
            if row['columns'][c]['status']!='complete':raise AssertionError('old strict quartet incomplete')
            for m in METRICS:repeat_eq(old[key]['metrics'][m],row['columns'][c]['metrics'][m],'old strict quartet unchanged')
            strict_counts[row['selection'],c]+=1
    for selection,n in (('all_quartets',9),('greedy_quartets',5)):
        for c in COLS:eq(strict_counts[selection,c],n,'old strict quartet count')


def development_integrity_only(plan):
    """Supplement an already passed numerical check without replaying arithmetic."""
    preliminary=OUT/'development_check.json'
    prior=read(preliminary,100_000)
    if (prior['status']!='pass' or prior['stage']!='development' or
            prior['plan_sha256']!=digest(ROOT/'plan.json') or
            prior.get('unique_output_or_graph_bytes_hashed') is not None):
        raise AssertionError('preliminary development PASS binding differs')
    analysis=read(ROOT/'analysis/development/metadata.json',2*1024**2)
    if analysis['plan_sha256']!=prior['plan_sha256']:
        raise AssertionError('analysis/plan/preliminary binding differs')
    role_path=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_crop_phase_20261230/role_binding.json')
    roles=read(role_path,100_000)
    result=read(ROOT/'analysis/development/result.json',2*1024**2)
    if len(roles['quartets'])!=12 or len(result['per_quartet'])!=24 or roles['quartet_role_order']!=['iA','iB','jA','jB']:
        raise AssertionError('development role universe differs')
    plan_roles=defaultdict(dict)
    for u in plan['units']:
        if u['dataset']!='development':continue
        key=u['qi'],u['width']
        if u['ci'] in plan_roles[key] and plan_roles[key][u['ci']]!=u['capture_key']:
            raise AssertionError('plan phase capture role changed')
        plan_roles[key][u['ci']]=u['capture_key']
    for row in result['per_quartet']:
        qi,w=row['quartet_index'],row['width']
        binding=roles['quartets'][qi]
        expected=[plan_roles[qi,w][ci] for ci in range(4)]
        if (row['quartet_id']!=binding['quartet_id'] or row['capture_keys']!=binding['keys'] or
                expected!=binding['keys'] or row['role_order']!=roles['quartet_role_order']):
            raise AssertionError('development role/capture join differs')
        eq(row['actual_separation_m'],binding['separation_m'],'development recorded separation',tol=1e-12,abs_tol=1e-12)
    total=0;hashed={};counts=Counter()
    def verify(path,expected,label):
        nonlocal total
        path=Path(path)
        if not path.is_file():raise AssertionError(f'missing {label}: {path}')
        if path not in hashed:
            size=path.stat().st_size
            if total+size>MAX_HASH_BYTES:raise ValueError('8 GiB coordinator-admitted combined hash allowance exceeded')
            hashed[path]=digest(path)
            total+=size
            counts[label]+=1
        if hashed[path]!=expected:raise AssertionError(f'{label} SHA-256 differs: {path}')
    units=[u for u in plan['units'] if u['dataset']=='development']
    if len(units)!=384:raise AssertionError('development unit universe')
    graph_paths=set()
    for u in units:
        receipt=None
        if u['pending_slots']:
            receipt=read(ROOT/'measurement/development'/u['unit_id']/'receipt.json',100_000)
            if (receipt['status']!='complete' or receipt['unit_id']!=u['unit_id'] or
                    receipt['plan_sha256']!=prior['plan_sha256'] or
                    sorted(x['slot'] for x in receipt['new_faces'])!=u['pending_slots']):
                raise AssertionError('unit receipt identity/binding differs')
            for entry in receipt['new_faces']:
                base=ROOT/'measurement/development'/u['unit_id']/f'f{entry["slot"]}'
                for name,expected in entry['sha256'].items():
                    verify(base/name,expected,'new_'+name)
            for entry in receipt['reused_measured_faces']:
                f=u['faces'][entry['slot']]
                if (entry['teacher_json']!=f['old_teacher_json']['path'] or
                        entry['teacher_npz']!=f['old_teacher_npz']['path'] or
                        entry['graph_json']!=f['old_graph']['path']):
                    raise AssertionError('old reused path differs')
        for slot,f in enumerate(u['faces']):
            path=(ROOT/'measurement/development'/u['unit_id']/f'f{slot}'/'graph.json') if f['eligible'] else Path(f['old_graph']['path'])
            resolved=str(path.resolve())
            binding=analysis['graph_bindings'].get(resolved)
            if binding is None or path.stat().st_size!=binding['bytes']:
                raise AssertionError('graph analysis binding/size differs')
            verify(path,binding['sha256'],'graph_source')
            graph_paths.add(resolved)
    if len(graph_paths)!=1536 or set(analysis['graph_bindings'])!=graph_paths:
        raise AssertionError('graph binding universe differs')
    report={'schema':'step9_relationship_development_integrity_supplement/1',
            'status':'pass','stage':'development','preliminary_pass_path':str(preliminary),
            'preliminary_pass_sha256':digest(preliminary),
            'plan_sha256':prior['plan_sha256'],
            'analysis_metadata_sha256':digest(ROOT/'analysis/development/metadata.json'),
            'development_result_sha256':digest(ROOT/'analysis/development/result.json'),
            'role_binding_sha256':digest(role_path),
            'role_rows_checked':24,
            'unique_files_hashed':len(hashed),'unique_bytes_hashed':total,
            'counts_by_first_hash_class':dict(counts),'coordinator_admitted_combined_hash_allowance_bytes':MAX_HASH_BYTES,
            'source_sha256':digest(Path(__file__)),
            'scope':'Full-byte output/graph integrity only; preliminary numerical development PASS was not replayed',
            'provenance_gap':'Successful preliminary checker source hash was not recorded before the later amendment; no byte-exact source snapshot is claimed'}
    target=OUT/'development_integrity_supplement.json'
    if target.exists():raise RuntimeError(f'integrity supplement already exists: {target}')
    tmp=target.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    tmp.replace(target)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=('development','repeat','all','development-integrity'))
    args=ap.parse_args()
    plan=read(ROOT/'plan.json',25*1024**2)
    binding=read(ROOT/'protocol_binding.json',100_000)
    if digest(binding['protocol'])!=binding['sha256'] or plan['schema']!='step9_relationship_completion_plan/1':
        raise AssertionError('protocol/plan binding')
    amendment=read(ROOT/'plan_amendment_002.json',100_000)
    if amendment.get('status')!='diagnosed_parity_retry_source_correction' or amendment.get('new_plan_sha256')!=digest(ROOT/'plan.json'):
        raise AssertionError('plan amendment binding requires inspection')
    parity=read(ROOT/'measurement/parity_receipt.json',100_000)
    if parity['status']!='pass' or parity['plan_sha256']!=digest(ROOT/'plan.json') or len(parity['units'])!=3:
        raise AssertionError('three-unit parity binding')
    if len(plan['units'])!=1212:raise AssertionError('plan unit universe')
    if args.stage=='development-integrity':
        print(json.dumps(development_integrity_only(plan),sort_keys=True))
        return
    weights=support_matrix()
    stages=STAGES if args.stage=='all' else (args.stage,)
    for stage in stages:print(json.dumps(check_stage(stage,plan,weights),sort_keys=True))


if __name__=='__main__':main()
