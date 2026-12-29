#!/usr/bin/env python3
"""Build normalized selected panorama catalog from frozen metadata receipts only."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path

BASE=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229')
OUT=BASE/'panorama_quantity_matched_20261229'
OUT.mkdir(parents=True,exist_ok=True)
DEC=json.JSONDecoder()

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def top_array(text,key):
    marker='"'+key+'":'; i=text.find(marker)
    if i<0:return []
    j=text.find('[',i+len(marker))
    if j<0:return []
    return DEC.raw_decode(text,j)[0]
def metadata_file(seed):return BASE/'metadata_v2'/f'{seed}.json'
def key(provider,pid):return f'{provider}:{pid}'
def eligible(row,stype):
    pc=row.get('position_checks') or {}
    return (pc.get('eligible_position') is True and pc.get('inside_requested_STL_type') is True and
            pc.get('STL_type_count_covering')==1 and pc.get('STL_type_ids_covering')==[stype])

resolved=json.loads((BASE/'resolved_google_repeat_candidates_v1.json').read_text())
compact=json.loads((BASE/'compact_candidates_v1.json').read_text())
source_specs=[
 ('google_primary','resolved_google_repeat_candidates_v1.json','primary_pairs','google'),
 ('google_other_month','resolved_google_repeat_candidates_v1.json','other_month_pairs','google'),
 ('apple_primary','compact_candidates_v1.json','apple_temporal_primary_pairs','apple'),
 ('crossprovider','compact_candidates_v1.json','nearest_crossprovider_by_seed','cross'),
]
# Pair groups preserve source row evidence and all capture memberships.
groups={k:[] for k,_,_,_ in source_specs}
needed={}
for group,fn,field,mode in source_specs:
    doc=resolved if fn.startswith('resolved') else compact
    for n,p in enumerate(doc[field]):
        sid=p['seed_id']; stype=int(p['stl_type']); gid=f'{group}:{sid}:{n:04d}'
        if mode=='google': refs=[('google',p['a_id']),('google',p['b_id'])]
        elif mode=='apple': refs=[('apple',p['a_id']),('apple',p['b_id'])]
        else: refs=[('apple',p['apple_id']),('google',p['google_id'])]
        group_row={'group_id':gid,'seed_id':sid,'stl_type':stype,'source_receipt':fn,'source_field':field,'pair_record':p,'members':[key(pr,pid) for pr,pid in refs]}
        groups[group].append(group_row)
        for pr,pid in refs:
            entry=needed.setdefault(key(pr,pid),{'provider':pr,'id':str(pid),'requested_stl_types':set(),'seed_ids':set(),'memberships':[]})
            entry['requested_stl_types'].add(stype);entry['seed_ids'].add(sid);entry['memberships'].append({'group':group,'group_id':gid,'seed_id':sid})

# Read each needed source JSON once; decode only its Apple and Google top-level arrays.
found={k:[] for k in needed}; bindings=[]; file_hashes={}
for sid in sorted({s for x in needed.values() for s in x['seed_ids']}):
    path=metadata_file(sid)
    if not path.exists():
        bindings.append({'seed_id':sid,'path':str(path),'missing':True});continue
    blob=path.read_bytes(); fh=sha_bytes(blob); file_hashes[str(path)]=fh
    text=blob.decode('utf-8'); seed_obj=DEC.raw_decode(text,text.find('{'))[0]['seed']
    bindings.append({'seed_id':sid,'path':str(path),'sha256':fh,'bytes':len(blob),'read_once':True})
    for field,provider in [('apple','apple'),('google','google')]:
        arr=top_array(text,field)
        for row in arr:
            pid=str(row.get('id'))
            k=key(provider,pid)
            if k in found and sid in needed[k]['seed_ids']:
                found[k].append({'row':row,'binding':{'kind':'metadata_v2_seed_file','seed_id':sid,'field':field,'path':str(path),'sha256':fh}})
    del arr,text,blob,seed_obj

# Resolve missing Google observations exclusively from the already saved exact-ID enrichment receipt.
res_path=BASE/'google_neighbor_resolution_v1.json'; rb=res_path.read_bytes(); res_sha=sha_bytes(rb); res=json.loads(rb)
for r in res.get('results',[]):
    if r.get('status')!='ok' or not r.get('record'):continue
    pid=str(r['record'].get('id'));k=key('google',pid)
    if k not in needed:continue
    contexts=r.get('contexts') or []
    context_seeds={c.get('seed_id') for c in contexts}
    if context_seeds & needed[k]['seed_ids']:
        found[k].append({'row':r['record'],'binding':{'kind':'google_exact_id_neighbor_resolution','path':str(res_path),'sha256':res_sha,'requested_id':r.get('requested_id'),'wire':r.get('wire'),'contexts':contexts}})

panos=[];issues=[]
for k,req in sorted(needed.items()):
    records=found[k]
    if not records:
        issues.append({'key':k,'issue':'missing_observation','seed_ids':sorted(req['seed_ids'])});continue
    records=sorted(records,key=lambda x:(x['binding'].get('path',''),x['binding'].get('seed_id','')))
    chosen=records[0]['row']; conflicts=[]
    for other in records[1:]:
        r=other['row']
        sig=lambda x:(x.get('E'),x.get('N'),x.get('capture_date'),x.get('heading_radians'),x.get('position_checks'))
        if sig(r)!=sig(chosen):conflicts.append({'binding':other['binding'],'different_fields':'position/date/heading/checks'})
    if conflicts:issues.append({'key':k,'issue':'conflicting_duplicate_observations','count':len(conflicts),'details':conflicts})
    stypes=sorted(req['requested_stl_types']); valid_types=[]
    for st in stypes:
        if eligible(chosen,st):valid_types.append(st)
        else:issues.append({'key':k,'issue':'requested_STL_eligibility_conflict','stl_type':st,'position_checks':chosen.get('position_checks')})
    panos.append({'provider':req['provider'],'id':req['id'],'key':k,'metadata':chosen,
        'source_bindings':[x['binding'] for x in records], 'requested_stl_types':stypes,'eligible_requested_stl_types':valid_types,
        'pair_memberships':sorted(req['memberships'],key=lambda x:(x['group'],x['group_id']))})

# Validate pair geometries from actual normalized observations; preserve rows and issue any failure.
bykey={x['key']:x for x in panos}
for gname,rows in groups.items():
    for g in rows:
        members=[bykey.get(m) for m in g['members']]
        if any(m is None for m in members):continue
        a,b=members
        if not (eligible(a['metadata'],g['stl_type']) and eligible(b['metadata'],g['stl_type'])):
            issues.append({'group_id':g['group_id'],'issue':'pair_member_not_uniquely_eligible','stl_type':g['stl_type']})
        try:d=math.hypot(float(a['metadata']['E'])-float(b['metadata']['E']),float(a['metadata']['N'])-float(b['metadata']['N']))
        except Exception:d=float('inf')
        if not d<=10.0:issues.append({'group_id':g['group_id'],'issue':'pair_distance_over_10m_or_missing_coordinates','distance_m':d})
        g['actual_distance_m']=d

out={'schema':'selected_panorama_metadata_catalog_v1','selection_sources':[
    {'path':str(BASE/'resolved_google_repeat_candidates_v1.json'),'sha256':sha_bytes((BASE/'resolved_google_repeat_candidates_v1.json').read_bytes())},
    {'path':str(BASE/'compact_candidates_v1.json'),'sha256':sha_bytes((BASE/'compact_candidates_v1.json').read_bytes())},
    {'path':str(res_path),'sha256':res_sha}],
    'panoramas':panos,'pair_groups':groups,'bindings':bindings,'issues':issues,
    'counts':{'unique_requested':len(needed),'catalogued':len(panos),'missing':sum(i['issue']=='missing_observation' for i in issues),
              'google_primary_groups':len(groups['google_primary']),'google_other_month_groups':len(groups['google_other_month']),
              'apple_primary_groups':len(groups['apple_primary']),'crossprovider_groups':len(groups['crossprovider'])}}
path=OUT/'selected_metadata.json';path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps({'output':str(path),'counts':out['counts'],'issue_count':len(issues),'issue_kinds':sorted({i['issue'] for i in issues})}))
