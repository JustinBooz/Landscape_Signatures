#!/usr/bin/env python3
"""Freeze image-qualified Step 9 comparisons from immutable metadata proposals.

Reuse qualified ERP batches by reference. No features or effects are inspected.
Photographic exclusions, exact duplicate observations and the prospective
source-pixelation sensitivity are recorded before GPU admission.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return {"path":str(Path(path).resolve()), "sha256":sha(path)}


def bound(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Bound input changed: {path}")


def save(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)


def freeze(plan_path, roster_path, batches, protocol_path, out):
    plan, roster = read(plan_path), read(roster_path)
    caps = {c['capture_key']:c for c in roster['captures']}
    if len(caps) != len(roster['captures']):
        raise ValueError('Duplicate roster key')
    plan_caps = {c['capture_key']:c for c in plan['captures']}
    if set(plan_caps)-set(caps):
        raise ValueError('Plan captures missing from acquisition roster')
    images, decisions, sources, unavailable = {}, {}, [], {}
    for index_path, eligibility_path in batches:
        idx, elig = read(index_path), read(eligibility_path)
        if (elig.get('status') != 'review_complete'
                or elig.get('root_review_required_capture_keys')
                or elig['bindings']['capture_index_sha256'] != sha(index_path)):
            raise ValueError('Complete bound photo adjudication required')
        decision_path = Path(elig['bindings']['decisions_path'])
        bound(decision_path, elig['bindings']['decisions_sha256'])
        for name in ('roster','geometry_manifest'):
            bound(idx['bindings'][name+'_path'], idx['bindings'][name+'_sha256'])
        dd = {r['capture_key']:r for r in elig['decisions']}
        if len(dd) != len(elig['decisions']) or set(dd) != {r['capture_key'] for r in idx['rows']}:
            raise ValueError('Photo decision population differs')
        for row in idx.get('geometry_attrition',[]):
            key=row['capture_key']
            if key in plan_caps:
                if key in unavailable or key in images:
                    raise ValueError('Repeated geometry attrition identity')
                unavailable[key]=row
        for row in idx['rows']:
            key = row['capture_key']
            if key not in plan_caps:
                continue
            if key in images or key in unavailable:
                raise ValueError('Same capture supplied by multiple geometry batches')
            c = caps[key]
            if row['provider'] != c['provider'] or row['source_metadata_sha256'] != c['metadata_sha256']:
                raise ValueError('Final roster and original geometry metadata differ')
            for name in ('erp','support','geometry_receipt','acquisition_receipt','source_metadata'):
                bound(row[name+'_path'],row[name+'_sha256'])
            if not isinstance(dd[key].get('severe_source_pixelation'),bool):
                raise ValueError('Every selected image needs an explicit pixelation flag')
            if dd[key].get('erp_sha256') != row['erp_sha256']:
                raise ValueError('Photographic judgment not bound to this ERP')
            with Image.open(row['erp_path']) as im:
                if im.mode != 'RGB' or im.size != (1024,512):
                    raise ValueError('Qualified ERP dimensions differ')
                rgb_hash = hashlib.sha256(np.asarray(im).tobytes()).hexdigest()
            acquired = read(row['acquisition_receipt_path'])
            asset_signature = hashlib.sha256(json.dumps([a['sha256'] for a in acquired['assets']],separators=(',',':')).encode()).hexdigest()
            images[key] = {**row,'decoded_rgb_sha256':rgb_hash,'source_asset_sequence_sha256':asset_signature}
            decisions[key] = dd[key]
        sources.append({'index':ref(index_path),'eligibility':ref(eligibility_path),'decisions':ref(decision_path)})
    if set(plan_caps)-(set(images)|set(unavailable)):
        raise ValueError(f"Unaccounted selected captures: {len(set(plan_caps)-(set(images)|set(unavailable)))}")
    kept, attrition, flagged_pairs = [], [], []
    for q in plan['quartets']:
        keys = [q[k] for k in ('ep','eq','lp','lq')]
        excluded = [k for k in keys if k in unavailable or decisions[k]['decision'] != 'eligible_exterior']
        duplicates = []
        for i,k in enumerate(keys):
            for j in range(i+1,4):
                other=keys[j]
                if k not in images or other not in images:
                    continue
                if any(images[k][field]==images[other][field] for field in ('decoded_rgb_sha256','source_asset_sequence_sha256')):
                    duplicates.append([k,other])
        if excluded or duplicates:
            attrition.append({'quartet_id':q['quartet_id'] if 'quartet_id' in q else q['id'],
                              'arm':q['arm'],'area_id':q['area_id'],
                              'photographic_or_geometry_ineligible':excluded,'exact_duplicate_observations':duplicates})
            continue
        q = dict(q)
        q['strata'] = list(q['strata'])
        if not any(decisions[k]['severe_source_pixelation'] for k in keys):
            q['strata'].append('no_severe_source_pixelation')
        for i,j in ((0,2),(1,3)):
            flags = [decisions[keys[n]]['severe_source_pixelation'] for n in (i,j)]
            if any(flags):
                flagged_pairs.append({'arm':q['arm'],'captures':[keys[i],keys[j]],'flags':flags})
        kept.append(q)
    if not kept:
        raise ValueError('No image-qualified comparisons; stop before inference')
    used = {q[k] for q in kept for k in ('ep','eq','lp','lq')}
    final_caps = [c for c in roster['captures'] if c['capture_key'] in used]
    bindings={'metadata_plan':ref(plan_path),'metadata_roster':ref(roster_path),
              'protocol':ref(protocol_path),'photo_batches':sources,'adapter':ref(__file__)}
    plan = dict(plan)
    plan['metadata_proposal_counts']=plan.pop('counts',{})
    plan.update(status='frozen',quartets=kept,captures=[plan_caps[c['capture_key']] for c in final_caps])
    plan['counts']={'quartets':len(kept),'captures':len(final_caps),'areas':len({q['area_id'] for q in kept}),
                    'quartets_by_arm':dict(Counter(q['arm'] for q in kept))}
    strata=plan['population_strata']
    if isinstance(strata,dict):
        strata=dict(strata);strata['no_severe_source_pixelation']='All four captures have complete prospective visual audit and no severe source pixelation flag.'
    elif isinstance(strata,list):
        strata=list(strata)+['no_severe_source_pixelation']
    else:raise ValueError('Unknown population strata contract')
    plan['population_strata']=strata
    plan['image_qualification_bindings']=bindings
    final_roster={**roster,'status':'image_qualified_frozen','captures':final_caps,'capture_count':len(final_caps),'image_qualification_bindings':bindings}
    input_rows=[{k:images[c['capture_key']][k] for k in ('capture_key','provider','erp_path','erp_sha256','support_path','support_sha256')} for c in final_caps]
    view_input={'schema':'step9_expansion_views/1','width':1024,'height':512,'captures':input_rows,'qualification_bindings':bindings}
    photo={'status':'review_complete','comparison_ready':True,'eligible_capture_keys':[c['capture_key'] for c in final_caps],
           'decisions':[decisions[c['capture_key']] for c in final_caps],'bindings':bindings}
    # Deduplicate the accounting of reused same-place pairs across quartets.
    pair_map={(p['arm'],*p['captures']):p for p in flagged_pairs}
    receipt={'status':'frozen_before_features','bindings':bindings,'metadata_quartet_count':len(read(plan_path)['quartets']),
             'retained_quartet_count':len(kept),'retained_capture_count':len(final_caps),
             'provider_counts':dict(Counter(c['provider'] for c in final_caps)),
             'photographic_and_duplicate_attrition':attrition,
             'geometry_attrition':list(unavailable.values()),
             'flagged_captures':[c['capture_key'] for c in final_caps if decisions[c['capture_key']]['severe_source_pixelation']],
             'flagged_same_place_pairs':list(pair_map.values()),
             'identity_records':[{k:images[c['capture_key']][k] for k in ('capture_key','decoded_rgb_sha256','source_asset_sequence_sha256')} for c in final_caps],
             'new_feature_effects_read':0}
    for name,value in [('analysis.json',plan),('roster.json',final_roster),('view_input.json',view_input),('photographic_eligibility.json',photo),('receipt.json',receipt)]:
        save(out/name,value)
    return {k:v for k,v in receipt.items() if k not in ('bindings','identity_records','flagged_same_place_pairs')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--roster',type=Path,required=True)
    p.add_argument('--batch',type=Path,nargs=2,action='append',required=True,metavar=('PHOTO_INDEX','ELIGIBILITY'))
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(freeze(a.plan,a.roster,a.batch,a.protocol,a.out),sort_keys=True))
