"""Separate 10–20 m repeat-displacement sensitivity roster; frozen Task 2 stays untouched."""
import collections
import gzip
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_repeat_overlap_20261228')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/comprehensive_repeat_roster_20261229')
OLD = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/roster.jsonl')
PROTOCOL = Path('/home/jubooz/landscape_signatures/v2/task2_panorama_protocol_20261229.json')
FILES = {
    'roles_edges': ROOT/'candidate_roles_actual_v1_operation/run/candidate_edge_roles.parquet',
    'roles_endpoints': ROOT/'candidate_roles_actual_v1_operation/run/candidate_endpoints.parquet',
    'views': ROOT/'candidate_views_actual_v1_operation/run/candidate_views.jsonl.gz',
    'funnel': ROOT/'next_metadata_scope/funnel/corrected_v1/run/all_edges.jsonl.gz',
    'type_edges': ROOT/'candidate_types/actual_v2_operation/run/edges.jsonl.gz',
    'type_endpoints': ROOT/'candidate_types/actual_v2_operation/run/endpoints.jsonl.gz',
}
EXPECTED = {
    'roles_edges':'06ed98d02ad76da187e7f464c7889b889d6c116809ba39947a1bde25c4f85df5',
    'roles_endpoints':'a2099cc2d5b77d199b3766e298127bc257dc9bfc75ae15605352b6ed2888afb5',
    'views':'855b4a9efcbe3a3fcf31b63da2b1a385ec75bc42effd5e209f2cb5b45c10a935',
    'funnel':'53a55dafade91f935e82a6bcfb7e9a3c57d3d4c857f1b59381e1354459b9f625',
    'type_edges':'ad7bd727525711058e6ef6bd0834015ce2c51d5034619875014784257ebac818',
    'type_endpoints':'3a5e1f3a0a291326156b78e3750ae49c211928950081e88e610b5971f0deef94',
}
LOGICAL_READ = 0

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def jsonl(path):
    global LOGICAL_READ
    with gzip.open(path,'rt') as f:
        for line in f:
            LOGICAL_READ+=len(line.encode())
            if LOGICAL_READ>64*1024*1024: raise RuntimeError('decoded logical read cap exceeded')
            yield json.loads(line)

def dump(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')

def write_lines(path,rows):
    with path.open('w') as f:
        for row in rows: f.write(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n')

def find_root(parents,x):
    while parents[x]!=x:
        parents[x]=parents[parents[x]]; x=parents[x]
    return x

def main():
    t0=time.monotonic()
    cpu0=time.process_time()
    assert digest(PROTOCOL)=='d91261429d34b029ddbf3185b78b1a782cdd696f6a807dd930f68fddb883867f'
    spec=json.loads(PROTOCOL.read_text())
    assert spec['schema']=='task2_panorama_protocol/1'
    input_hash={}
    for name,p in FILES.items():
        assert p.is_file() and p.stat().st_size<3_000_000,(name,p)
        h=digest(p); assert h==EXPECTED[name],(name,h); input_hash[name]=h
    assert sum(p.stat().st_size for p in FILES.values())<6_000_000
    roles=pq.read_table(FILES['roles_edges']).to_pylist()
    ends={r['capture_id']:r for r in pq.read_table(FILES['roles_endpoints']).to_pylist()}
    global LOGICAL_READ
    LOGICAL_READ+=FILES['roles_edges'].stat().st_size+FILES['roles_endpoints'].stat().st_size
    funnel=list(jsonl(FILES['funnel']))
    types=list(jsonl(FILES['type_edges']))
    coords={r['capture_id']:r for r in jsonl(FILES['type_endpoints'])}
    assert len(roles)==len(funnel)==len(types)==13675 and len(ends)==len(coords)==6633
    for i,(r,f,t) in enumerate(zip(roles,funnel,types)):
        assert f['edge_index']==t['edge_index']==i
        assert (r['id_a'],r['id_b'])==(f['id_a'],f['id_b'])==(t['id_a'],t['id_b'])
    views=collections.defaultdict(list)
    for v in jsonl(FILES['views']): views[v['capture_id']].append(v)
    expected={tuple(x) for x in spec['views']['expected_suffix_image_type_set']}
    sig={}; manifest={}; view_bad={}
    for cid,ep in ends.items():
        vv=views.get(cid,[])
        if len(vv)!=4 or ep['n_supported_views']!=4:
            view_bad[cid]='not_four_views'; continue
        slotmap={v['view_slot']:v for v in vv}
        if len(slotmap)!=4:
            view_bad[cid]='view_slot_mismatch'; continue
        geometry=[]; cameras=set(); valid=True
        for slot in sorted(slotmap):
            v=slotmap[slot]; m=v['original_metadata']
            pair=(m['suffix'],m['image_type'])
            geometry.append((m['suffix'],m['image_type'],m['fov'],m['fov_variant']))
            cameras.add(tuple(x if x not in (None,'') else '<unknown>' for x in (m['camera_type'],m['camera_make'],m['camera_model'])))
            if (pair not in expected or m['fov']!=90.0 or v['support_status']!=0 or v['row_role']!=0 or v['n_views_capture']!=4
                or set(v['banks'])!={'7b','aim','vjepa2'}
                or any(v['banks'][b]['image_uid']!=v['image_uid'] for b in ('7b','aim','vjepa2'))): valid=False
        if not valid or len(set((a,b) for a,b,_,_ in geometry))!=4 or len(cameras)!=1:
            view_bad[cid]='native_or_geometry_mismatch'; continue
        cam=next(iter(cameras))
        sig[cid]=(cam,tuple(geometry))
        manifest[cid]=[{'view_slot':s,'image_uid':slotmap[s]['image_uid'],
                        'original_metadata':slotmap[s]['original_metadata'],
                        'banks':slotmap[s]['banks']} for s in sorted(slotmap)]
    screening=[]; rejected=[]; reasons=collections.Counter()
    for i,(r,f,t) in enumerate(zip(roles,funnel,types)):
        a,b=r['id_a'],r['id_b']; why=[]
        if not (a!=b and r['seq_a']!=r['seq_b'] and r['creator_id']>0 and 10<r['distance_m']<=20
                and f['chronological_a_before_b'] and f['separation_at_least_365_days']
                and f['same_calendar_month'] and f['measured_intersection']): why.append('repeat_screen')
        if not (t['in_scope'] and t['same_unique_type'] and t['type_status_a']==t['type_status_b']=='unique'):
            why.append('type_or_scope')
        if not (r['capture_track_a']==r['capture_track_b']==0 and r['territory_role_a']==r['territory_role_b']=='train'
                and r['group_all_in_train_a'] and r['group_all_in_train_b']
                and not r['group_unknown_member_coordinate_a'] and not r['group_unknown_member_coordinate_b']
                and r['group_min_dist_reserved_m_a']>0 and r['group_min_dist_reserved_m_b']>0): why.append('protection')
        if a in view_bad or b in view_bad or a not in sig or b not in sig: why.append('views')
        if a not in coords or b not in coords: why.append('coordinates')
        if why:
            rejected.append({'edge_index':i,'id_A':a,'id_B':b,'reasons':why})
            reasons.update(why); continue
        ea,eb=ends[a],ends[b]
        # Numeric sequence keys must bind consistently to the retained strings.
        mx=(coords[a]['e']+coords[b]['e'])/2; my=(coords[a]['n']+coords[b]['n'])/2
        cam_a,geom_a=sig[a]; cam_b,geom_b=sig[b]
        if geom_a!=geom_b:
            rejected.append({'edge_index':i,'id_A':a,'id_B':b,'reasons':['between_visit_geometry']})
            reasons['between_visit_geometry']+=1; continue
        block=(r['seq_a'],r['seq_b'],r['creator_id'],t['type_a'],cam_a,cam_b,geom_a)
        screening.append({'place_id':f'{a}:{b}','edge_index':i,'id_A':a,'id_B':b,
            'capture_key_A':ea['capture_key'],'capture_key_B':eb['capture_key'],
            'sequence_A':r['seq_a'],'sequence_B':r['seq_b'],
            'sequence_id_A':ea['sequence_id'],'sequence_id_B':eb['sequence_id'],
            'date_ms_A':f['date_ms_a'],'date_ms_B':f['date_ms_b'],
            'creator':r['creator_id'],'type':t['type_a'],'group_A':r['group_id_a'],'group_B':r['group_id_b'],
            'panel_A':r['panel_a'],'panel_B':r['panel_b'],
            'development_only_A':r['development_only_a'],'development_only_B':r['development_only_b'],
            'dev_sample_A':r['dev_sample_a'],'dev_sample_B':r['dev_sample_b'],
            'repeat_displacement_m':r['distance_m'],'midpoint_E':mx,'midpoint_N':my,
            'min_reserved_distance_m':min(r['group_min_dist_reserved_m_a'],r['group_min_dist_reserved_m_b']),
            'camera_signature_A':cam_a,'camera_signature_B':cam_b,'view_geometry_signature':geom_a,
            'known_hardware':all(x!='<unknown>' for x in cam_a[1:]+cam_b[1:]),
            '_block':block})
    # Verify the numeric sequence keys against their endpoint string bindings.
    seq_ids={}
    for p in screening:
        for side in ('A','B'):
            key=p['sequence_'+side]; val=p['sequence_id_'+side]
            assert key not in seq_ids or seq_ids[key]==val,(key,val)
            seq_ids[key]=val
        assert p['sequence_id_A']!=p['sequence_id_B']
    screening.sort(key=lambda p:(p['repeat_displacement_m'],p['id_A'],p['id_B']))
    old_places=[json.loads(line) for line in OLD.read_text().splitlines()]
    assert len(old_places)==335 and digest(OLD)=='d308b1d7e372d9b0058e758220b78dd088932b3636310b90fab6a9a598253904'
    old_caps={cid for q in old_places for cid in (q['id_A'],q['id_B'])}
    old_tree=cKDTree([(q['midpoint_E'],q['midpoint_N']) for q in old_places])
    used_caps=set(); grid=collections.defaultdict(list); places=[]
    for p in screening:
        a,b=p['id_A'],p['id_B']; x,y=p['midpoint_E'],p['midpoint_N']; cell=(math.floor(x/20),math.floor(y/20))
        nearby=(q for dx in (-1,0,1) for dy in (-1,0,1) for q in grid[(cell[0]+dx,cell[1]+dy)])
        if a in old_caps or b in old_caps: reason='frozen_capture_overlap'
        elif old_tree.query((x,y),k=1)[0]<=20: reason='frozen_midpoint_overlap'
        elif a in used_caps or b in used_caps: reason='capture_reuse'
        elif any((x-q['midpoint_E'])**2+(y-q['midpoint_N'])**2<=400 for q in nearby): reason='place_neighborhood_overlap'
        else: reason=None
        if reason:
            rejected.append({'edge_index':p['edge_index'],'id_A':a,'id_B':b,'reasons':[reason]}); reasons[reason]+=1
        else:
            places.append(p); used_caps.update((a,b)); grid[cell].append(p)
    # Spatial tree queries avoid any all-pairs distance matrix.
    byblock=collections.defaultdict(list)
    for p in places: byblock[p['_block']].append(p)
    feasible=[]; candidate_pairs=0
    for block,pp in byblock.items():
        if len(pp)<2: continue
        tree=cKDTree([(p['midpoint_E'],p['midpoint_N']) for p in pp])
        for i,j in tree.query_pairs(r=1000.0,output_type='set'):
            candidate_pairs+=1
            u,v=pp[i],pp[j]
            d=math.hypot(u['midpoint_E']-v['midpoint_E'],u['midpoint_N']-v['midpoint_N'])
            if d>=100: feasible.append((d,min(u['place_id'],v['place_id']),max(u['place_id'],v['place_id'])))
            if len(feasible)>50000: raise RuntimeError('feasible edge cap exceeded')
    feasible.sort()
    paired=set(); contrasts=[]
    place_by_id={p['place_id']:p for p in places}
    for d,u,v in feasible:
        if u in paired or v in paired: continue
        paired.update((u,v))
        contrasts.append({'contrast_id':len(contrasts),'place_1':u,'place_2':v,'midpoint_separation_m':d,
                          'type':place_by_id[u]['type']})
    assert len(used_caps)==2*len(places)
    assert len(paired)==2*len(contrasts)
    assert len(rejected)+len(places)==len(roles)
    assert all(p['id_A'] not in old_caps and p['id_B'] not in old_caps and old_tree.query((p['midpoint_E'],p['midpoint_N']),k=1)[0]>20 for p in places)
    for c in contrasts:
        u,v=place_by_id[c['place_1']],place_by_id[c['place_2']]
        assert (u['sequence_A'],u['sequence_B'],u['creator'],u['type'],u['camera_signature_A'],u['camera_signature_B'],u['view_geometry_signature'])==(v['sequence_A'],v['sequence_B'],v['creator'],v['type'],v['camera_signature_A'],v['camera_signature_B'],v['view_geometry_signature'])
        assert 100<=c['midpoint_separation_m']<=1000
    # Conservative connected components over all selected places.
    parent={p['place_id']:p['place_id'] for p in places}
    def union(a,b):
        a=find_root(parent,a); b=find_root(parent,b)
        if a!=b: parent[max(a,b)]=min(a,b)
    first={}
    for p in places:
        pid=p['place_id']
        keys=[('g',p['group_A']),('g',p['group_B']),('s',p['sequence_A']),('s',p['sequence_B']),
              ('creator',p['creator']),('spatial',math.floor(p['midpoint_E']/10000),math.floor(p['midpoint_N']/10000))]
        for key in keys:
            if key in first: union(pid,first[key])
            else: first[key]=pid
    components=collections.defaultdict(list)
    for p in places: components[find_root(parent,p['place_id'])].append(p['place_id'])
    component_sizes=sorted((len(v) for v in components.values()),reverse=True)
    comp_id={pid:root for root,pids in components.items() for pid in pids}
    for p in places:
        p['component_id']=comp_id[p['place_id']]
        p['paired']=p['place_id'] in paired
        p['spatial_block_10km']=[math.floor(p['midpoint_E']/10000),math.floor(p['midpoint_N']/10000)]
        del p['_block']
    strata=[]
    for block,pp in sorted(byblock.items(),key=lambda kv:repr(kv[0])):
        n=len(pp); participating=sum(p['place_id'] in paired for p in pp)
        strata.append({'ordered_sequence_pair':list(block[:2]),'creator':block[2],'type':block[3],
                       'camera_signature_A':block[4],'camera_signature_B':block[5],
                       'view_geometry_signature':block[6], 'places':n,'participating_places':participating,
                       'factorial_permutation_cardinality':str(math.factorial(n)),
                       'usable_for_B_correspondence':participating>=4})
    OUT.mkdir(parents=True,exist_ok=True)
    assert set(p.name for p in OUT.iterdir()) <= {'failed_import.json'}
    write_lines(OUT/'roster.jsonl',places)
    write_lines(OUT/'common_view_manifest.jsonl',({'capture_id':cid,'views':manifest[cid]} for cid in sorted(used_caps)))
    write_lines(OUT/'contrast_graph.jsonl',contrasts)
    write_lines(OUT/'exclusion_ledger.jsonl',sorted(rejected,key=lambda x:x['edge_index']))
    write_lines(OUT/'strata.jsonl',strata)
    reserve=sorted(p['min_reserved_distance_m'] for p in places)
    def q(f):
        if not reserve: return None
        pos=f*(len(reserve)-1); lo=math.floor(pos); hi=math.ceil(pos)
        return reserve[lo]+(reserve[hi]-reserve[lo])*(pos-lo)
    effective=(len(places)**2/sum(n*n for n in component_sizes)) if component_sizes else 0
    summary={'schema':'task2_panorama_roster_summary/1','protocol_sha256':digest(PROTOCOL),
      'source_sha256':digest(Path(__file__)),'input_sha256':input_hash,
      'counts':{'input_edges':len(roles),'screened_edges':len(screening),'selected_places':len(places),
                'participating_places':len(paired),'unpaired_places':len(places)-len(paired),
                'contrasts':len(contrasts),'feasible_contrast_edges':len(feasible),
                'within_1000m_pairs_before_100m_screen':candidate_pairs,
                'types':dict(sorted(collections.Counter(p['type'] for p in places).items())),
                'strata':len(strata),'creators':len({p['creator'] for p in places}),
                'participating_types':dict(sorted(collections.Counter(p['type'] for p in places if p['paired']).items())),
                'participating_creators':len({p['creator'] for p in places if p['paired']}),
                'components':len(components),'component_sizes':component_sizes,
                'effective_component_count_kish':effective,
                'largest_component_share':component_sizes[0]/len(places) if places else None,
                'rejection_reasons':dict(sorted(reasons.items()))},
      'min_reserved_distance_m':reserve[0] if reserve else None,
      'min_reserved_distance_quantiles_m':{'q0':q(0),'q25':q(.25),'q50':q(.5),'q75':q(.75),'q100':q(1)},
      'inference_status':'descriptive_sensitivity_only','feature_reads':0,'old_frozen_roster_sha256':digest(OLD),'old_frozen_places':335,'selection_priority':'frozen <=10 m places and contrasts retain all priority; new panel 10<displacement<=20 m uses only nonoverlapping captures and >20 m midpoint from old places','displacement_interpretation':'GPS/position robustness sensitivity; 10-20 m is not guaranteed to be identical landscape place',
      'limitations':['recorded sequence IDs are not certified independent campaigns','pitch and historical pixel equality unavailable']}
    dump(OUT/'summary.json',summary)
    outputs={p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in OUT.iterdir() if p.is_file()}
    receipt={'schema':'task2_panorama_roster_receipt/1','summary':summary,'outputs':outputs,
             'wall_seconds':time.monotonic()-t0,'input_file_bytes':sum(p.stat().st_size for p in FILES.values()),
             'logical_decompressed_read_bytes':LOGICAL_READ,
             'cpu_seconds':time.process_time()-cpu0,
             'max_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
             'attempt_history':['system_python_import_failed_before_inputs','root_authorized_conda_environment_correction'],
             'startup_exception_receipt':'/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_startup_20261229/root_authorization.json',
             'output_bytes':sum(v['bytes'] for v in outputs.values())}
    assert LOGICAL_READ<64*1024*1024 and receipt['cpu_seconds']<60 and receipt['wall_seconds']<180 and receipt['max_rss_bytes']<2_147_483_648
    assert receipt['output_bytes']<16_777_216
    dump(OUT/'receipt.json',receipt)
    print(json.dumps({'output':str(OUT),'counts':summary['counts'],'wall_seconds':receipt['wall_seconds'],'output_bytes':receipt['output_bytes']},default=str))

def joint_only():
    """Complete conservative old+new dependence accounting without rereading candidate tables."""
    old_graph=OLD.parent/'contrast_graph.jsonl'
    completion_path=ROOT/'candidate_views_actual_v1_operation/run/completion.json'
    completion=json.loads(completion_path.read_text())
    assert completion['diagnostics']['supported_canonical_views']==26523
    assert all(completion['diagnostics']['banks'][b]['matched_uid_count']==26523 and completion['diagnostics']['banks'][b]['missing_uid_count']==0 and completion['diagnostics']['banks'][b]['duplicate_uid_count']==0 for b in ('7b','aim','vjepa2'))
    assert digest(OLD)=='d308b1d7e372d9b0058e758220b78dd088932b3636310b90fab6a9a598253904'
    assert digest(old_graph)=='9dafdca545eeab7463f009462181f8a24eb29963cf09d38917f2de80e83067a3'
    old=[json.loads(line) for line in OLD.read_text().splitlines()]
    new=[json.loads(line) for line in (OUT/'roster.jsonl').read_text().splitlines()]
    old_edges=[json.loads(line) for line in old_graph.read_text().splitlines()]
    new_edges=[json.loads(line) for line in (OUT/'contrast_graph.jsonl').read_text().splitlines()]
    assert (len(old),len(new),len(old_edges),len(new_edges))==(335,132,135,48)
    manifests=[json.loads(line) for line in (OUT/'common_view_manifest.jsonl').read_text().splitlines()]
    assert len(manifests)==264 and len({m['capture_id'] for m in manifests})==264
    for m in manifests:
        assert len(m['views'])==4
        for v in m['views']:
            assert set(v['banks'])=={'7b','aim','vjepa2'}
            assert all(v['banks'][b]['image_uid']==v['image_uid'] for b in ('7b','aim','vjepa2'))
    old_ids={p['place_id'] for p in old}; new_ids={p['place_id'] for p in new}
    assert not old_ids&new_ids
    old_caps={x for p in old for x in (p['id_A'],p['id_B'])}
    new_caps={x for p in new for x in (p['id_A'],p['id_B'])}
    assert not old_caps&new_caps and len(new_caps)==2*len(new)
    tree=cKDTree([(p['midpoint_E'],p['midpoint_N']) for p in old])
    min_distance=min(tree.query((p['midpoint_E'],p['midpoint_N']),k=1)[0] for p in new)
    assert min_distance>20
    allp=old+new
    parent={p['place_id']:p['place_id'] for p in allp}
    def union(a,b):
        a=find_root(parent,a);b=find_root(parent,b)
        if a!=b:parent[max(a,b)]=min(a,b)
    seen={}
    for p in allp:
        pid=p['place_id']
        keys=[('group',p['group_A']),('group',p['group_B']),('seq',p['sequence_A']),('seq',p['sequence_B']),
              ('creator',p['creator']),('spatial',math.floor(p['midpoint_E']/10000),math.floor(p['midpoint_N']/10000))]
        for k in keys:
            if k in seen:union(pid,seen[k])
            else:seen[k]=pid
    comps=collections.defaultdict(list)
    for p in allp:comps[find_root(parent,p['place_id'])].append(p['place_id'])
    cid={pid:root for root,pids in comps.items() for pid in pids}
    joint=[]
    for root,pids in comps.items():
        o=sum(pid in old_ids for pid in pids); n=sum(pid in new_ids for pid in pids)
        joint.append({'component_id':root,'old_places':o,'new_places':n,'total_places':len(pids),
                      'old_contrasts':sum(cid[e['place_1']]==root for e in old_edges),
                      'new_contrasts':sum(cid[e['place_1']]==root for e in new_edges)})
    joint.sort(key=lambda x:(-x['total_places'],x['component_id']))
    assert sum(x['old_places'] for x in joint)==335 and sum(x['new_places'] for x in joint)==132
    assert sum(x['old_contrasts'] for x in joint)==135 and sum(x['new_contrasts'] for x in joint)==48
    new_only=sum(x['new_contrasts'] for x in joint if x['old_places']==0)
    linked=sum(x['new_contrasts'] for x in joint if x['old_places']>0)
    summary={'schema':'comprehensive_repeat_joint_support/1','old_frozen_places':335,'new_nonoverlapping_places':132,
        'joint_distinct_places':467,'old_frozen_contrasts':135,'new_nonoverlapping_contrasts':48,'joint_disjoint_contrasts':183,
        'minimum_old_to_new_midpoint_distance_m':min_distance,'capture_overlap_count':0,
        'component_count':len(joint),'component_sizes':[x['total_places'] for x in joint],
        'components':joint,'new_contrasts_in_components_linked_to_old':linked,
        'new_contrasts_in_components_without_old':new_only,
        'inference_status':'descriptive_sensitivity; components count shared creator/sequence/group/10km spatial block conservatively',
        'old_roster_sha256':digest(OLD),'old_contrast_graph_sha256':digest(old_graph),
        'new_roster_sha256':digest(OUT/'roster.jsonl'),'new_contrast_graph_sha256':digest(OUT/'contrast_graph.jsonl'),
        'new_manifest_capture_count':264,'new_manifest_view_count':1056,'candidate_view_completion_sha256':digest(completion_path),
        'binding_scope':'Native exact UID and bank row bindings checked in candidate_views; source completion certified 26523 matched UID rows in each bank. Raw original-row table was not reread in this 64 MiB panel budget.'}
    dump(OUT/'joint_support_summary.json',summary)
    ss=json.loads((OUT/'summary.json').read_text())
    ss['source_sha256']=digest(Path(__file__))
    ss['joint_support_summary_sha256']=digest(OUT/'joint_support_summary.json')
    ss['joint_component_count']=len(joint)
    ss['new_contrasts_in_components_without_old']=new_only
    dump(OUT/'summary.json',ss)
    receipt=json.loads((OUT/'receipt.json').read_text())
    receipt['summary']=ss
    receipt['outputs']={q.name:{'bytes':q.stat().st_size,'sha256':digest(q)} for q in OUT.iterdir() if q.is_file() and q.name!='receipt.json'}
    receipt['output_bytes']=sum(v['bytes'] for v in receipt['outputs'].values())
    receipt['postprocessing_metadata_bytes_cumulative']=2*(OLD.stat().st_size+old_graph.stat().st_size+(OUT/'roster.jsonl').stat().st_size+(OUT/'contrast_graph.jsonl').stat().st_size)+(OUT/'common_view_manifest.jsonl').stat().st_size+completion_path.stat().st_size
    receipt['decoded_read_budget_note']='Main selector logged gzip decoded bytes; joint postprocessing separately read small JSONL files. Total below 64 MiB.'
    dump(OUT/'receipt.json',receipt)
    print(json.dumps({'joint':summary,'receipt':str(OUT/'receipt.json')}))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--joint-only': joint_only()
    else: main()
