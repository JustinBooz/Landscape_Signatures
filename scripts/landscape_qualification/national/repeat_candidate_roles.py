"""Candidate-only repeat-edge partition and territory metadata join.

This is a metadata qualification instrument. It retains every shared-support
candidate and never reads views, features, images or outcomes. A join result
does not select an E2 population or grant access to protected outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from graph_pipeline.explanatory_axes.multilevel import schema as S
from . import capture_availability as A
from . import repeat_shared_support as U

ROOT=Path(__file__).resolve().parents[3]
STAGE=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
SHARED=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_repeat_overlap_20261228/shared_support_actual_v1_operation/run')
DEFAULT_OUT=SHARED.parent.parent/'candidate_roles_actual_v1'
SCOPE='repeat_candidate_partition_group_territory_metadata_only'
CAPS=A.Caps(max_wall_seconds=600,max_cpu_seconds=120,max_rss_bytes=2<<30,
            max_read_bytes=5<<28,max_output_bytes=8<<20,
            max_histogram_keys=50000,max_batch_bytes=64<<20)
SOURCE={
 'partition':('captures_partition.parquet','receipts/partitions.done.json','capture_id',
              ('capture_id','capture_key','group_id','population','capture_supported','capture_track',
               'development_only','panel','dev_sample','dev_sample_rank','half','track_hash',
               'identity_stratum','source_code','coord_basis','n_supported_views','sequence_id','creator_id')),
 'capture_territory':('territories/capture_territory.parquet','receipts/territories.done.json','capture_id',
                      ('capture_id','territory','role')),
 'group_territory':('territories/group_territory.parquet','receipts/territories.done.json','group_id',
                    ('group_id','territory_mask','all_in_train','unknown_member_coordinate',
                     'min_dist_reserved_m','n_territories','capture_track')),
}
TYPES={
 'partition':{'capture_id':'int64','capture_key':'string','group_id':'int64','population':'bool',
              'capture_supported':'bool','capture_track':'int8','development_only':'bool','panel':'bool',
              'dev_sample':'bool','dev_sample_rank':'int64','half':'int8','track_hash':'int8',
              'identity_stratum':'int8','source_code':'int8','coord_basis':'int8',
              'n_supported_views':'int8','sequence_id':'string','creator_id':'int64'},
 'capture_territory':{'capture_id':'int64','territory':'int8','role':'large_string'},
 'group_territory':{'group_id':'int64','territory_mask':'int64','all_in_train':'bool',
                    'unknown_member_coordinate':'bool','min_dist_reserved_m':'double',
                    'n_territories':'int8','capture_track':'int8'},
}

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def _require(ok,message):
    if not ok:raise A.Refusal(message)

def _snapshot(path):
    s=Path(path).stat(follow_symlinks=False)
    _require(stat.S_ISREG(s.st_mode) and not Path(path).is_symlink(),'source is not regular non-symlink file')
    return A._identity(s)

def _small(path,guard,sha=None):
    raw,identity=U._read_bound(Path(path),guard,expected_sha=sha)
    return raw,identity

def _sources(stage,guard):
    """Read only small receipts; return exact accepted source bindings."""
    receipt_paths={name:stage/name for name in ('receipts/partitions.done.json','receipts/territories.done.json')}
    receipt_raw={name:_small(path,guard)[0] for name,path in receipt_paths.items()}
    receipts={name:json.loads(raw) for name,raw in receipt_raw.items()}
    bound={}
    for name,(relative,receipt_name,_,columns) in SOURCE.items():
        path=stage/relative
        entry=receipts[receipt_name].get('products',{}).get(str(path))
        _require(isinstance(entry,dict) and entry.get('path')==str(path),'missing exact producer product binding')
        _require(_snapshot(path)[2:4]==[entry['bytes'],entry['mtime_ns']],'source size/time differs from accepted producer')
        _require(len(entry.get('sha256',''))==64,'producer source SHA missing')
        counts=receipts['receipts/partitions.done.json']['counts']
        expected_rows=counts['groups'] if name=='group_territory' else counts['population_captures']
        bound[name]={'path':str(path),'sha256':entry['sha256'],'bytes':entry['bytes'],
                     'mtime_ns':entry['mtime_ns'],'rows':expected_rows,'columns':list(columns)}
    territory_json=stage/'territories/territories.json'
    entry=receipts['receipts/territories.done.json'].get('products',{}).get(str(territory_json))
    _require(entry and entry.get('sha256'),'territory role-tree binding absent')
    bound['territories_json']={'path':str(territory_json),'sha256':entry['sha256'],
                                'bytes':entry['bytes'],'mtime_ns':entry['mtime_ns']}
    return bound,receipts,{name:hashlib.sha256(raw).hexdigest() for name,raw in receipt_raw.items()}

def _read_projected(name,binding,ids,guard):
    """Pinned full hash plus bounded projection, retaining target IDs only."""
    path=Path(binding['path']);fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd);identity=A._identity(s)
        _require(stat.S_ISREG(s.st_mode) and s.st_size==binding['bytes'] and s.st_mtime_ns==binding['mtime_ns'],'source identity/size drift')
        reader=A._Reader(fd,s.st_size,guard)
        parquet=pq.ParquetFile(reader,pre_buffer=False)
        _require(parquet.metadata.num_row_groups>0,'empty source row-group structure')
        _require(parquet.metadata.num_rows==binding['rows'],f'{name} row cardinality differs from accepted receipt')
        schema=parquet.schema_arrow
        for col,typ in TYPES[name].items():
            _require(schema.names.count(col)==1 and str(schema.field(col).type)==typ,f'{name}.{col} schema mismatch')
            i=schema.get_field_index(col)
            _require(parquet.metadata.schema.column(i).path==col,f'{name}.{col} nested projection refused')
        projected=sum(parquet.metadata.row_group(g).column(schema.get_field_index(col)).total_compressed_size
                      for g in range(parquet.metadata.num_row_groups) for col in binding['columns'])
        _require(guard.hash_bytes+guard.parquet_bytes+s.st_size+projected+CAPS.max_output_bytes<=CAPS.max_read_bytes,
                 'full hash plus projection/readback forecast exceeds cap')
        digest=hashlib.sha256()
        for offset in range(0,s.st_size,1<<20):
            size=min(1<<20,s.st_size-offset);guard.charge(size,'hash')
            block=os.pread(fd,size,offset)
            _require(len(block)==size,'source shortened during hash')
            digest.update(block)
        _require(digest.hexdigest()==binding['sha256'],'source full SHA differs from accepted receipt')
        reader.phase='projected'
        retained={};offset=0
        key=SOURCE[name][2]
        for batch in parquet.iter_batches(batch_size=65536,columns=list(binding['columns']),use_threads=False):
            guard.check();guard.peak_batch_bytes=max(guard.peak_batch_bytes,batch.nbytes)
            _require(batch.nbytes<=CAPS.max_batch_bytes,'decoded batch exceeds cap')
            batch_ids=batch.column(batch.schema.get_field_index(key)).to_numpy(zero_copy_only=False)
            _require(np.array_equal(batch_ids,np.arange(offset,offset+len(batch),dtype=np.int64)),f'{name} ID ordinal/duplicate conflict')
            lo,hi=np.searchsorted(ids,[offset,offset+len(batch)])
            if hi>lo:
                selected=batch.take(pa.array(ids[lo:hi]-offset)).to_pylist()
                for row in selected:
                    rid=row[key]
                    _require(type(rid) is int and rid not in retained,f'{name} selected ID duplicate')
                    retained[rid]=row
            offset+=len(batch)
        _require(offset==parquet.metadata.num_rows,f'{name} row cardinality differs from footer')
        _require(len(retained)==len(ids),f'{name} missing candidate IDs')
        _require(A._identity(os.fstat(fd))==identity and _snapshot(path)==identity,f'{name} source identity drift after projection')
        return retained,{'rows':offset,'projected_footer_bytes':projected,'source_sha256':digest.hexdigest(),
                         'source_identity':identity}
    finally:os.close(fd)

def _bool(row,key):
    value=row.get(key)
    _require(type(value) is bool,f'{key} missing/nonboolean')
    return value

def join_candidates(edges,captures,territories,groups,territory_roles):
    """Pure candidate-only join and validation; works with generated dictionaries."""
    _require(edges.dtype==U.EDGE_DTYPE and edges.ndim==1,'candidate edge schema mismatch')
    ids=set(map(int,edges['id_a']))|set(map(int,edges['id_b']))
    _require(set(captures)==ids and set(territories)==ids,'missing or extra capture endpoint metadata')
    joined={};group_ids=set()
    for cid in sorted(ids):
        cap=captures[cid];terr=territories[cid]
        _require(cap.get('capture_id')==cid and terr.get('capture_id')==cid,'conflicting capture identity')
        gid=cap.get('group_id')
        _require(type(gid) is int and gid>=0,'missing group_id')
        _require(isinstance(cap.get('capture_key'),str) and cap['capture_key'],'capture key missing')
        _require(_bool(cap,'population') and _bool(cap,'capture_supported'),'candidate outside producer population/support')
        track=cap.get('capture_track')
        _require(type(track) is int and 0<=track<4,'capture track missing/unsupported')
        for k in ('development_only','panel','dev_sample'):_bool(cap,k)
        _require(cap['panel']==cap['development_only'],'panel/development marker conflict')
        _require(not cap['development_only'] or track==S.TRACK_CODE['fit'],'development-only capture outside fit track')
        _require(not cap['dev_sample'] or track==S.TRACK_CODE['fit'],'dev_sample outside fit track')
        _require(type(cap.get('dev_sample_rank')) is int,'dev_sample rank missing')
        _require(cap['dev_sample_rank']>=-1 and (not cap['dev_sample'] or cap['dev_sample_rank']>=0),
                 'dev_sample/rank conflict')
        _require(type(cap.get('source_code')) is int and 0<=cap['source_code']<len(S.SOURCES),'source code invalid')
        _require(type(cap.get('identity_stratum')) is int and 0<=cap['identity_stratum']<len(S.STRATA),'identity stratum invalid')
        _require(type(cap.get('coord_basis')) is int and 0<=cap['coord_basis']<len(S.COORD_BASIS),'coordinate basis invalid')
        _require(type(cap.get('n_supported_views')) is int and cap['n_supported_views']>0,'supported-view count invalid')
        territory=terr.get('territory');role=terr.get('role')
        _require(type(territory) is int and -1<=territory<len(territory_roles),'territory code invalid')
        _require(role==('unknown' if territory==-1 else territory_roles[territory]),'capture territory/role conflict')
        joined[cid]={**cap,'territory':territory,'territory_role':role}
        group_ids.add(gid)
    _require(set(groups)==group_ids,'missing or extra dependence-group metadata')
    for gid,g in groups.items():
        _require(g.get('group_id')==gid,'conflicting group identity')
        mask=g.get('territory_mask');count=g.get('n_territories')
        _require(type(mask) is int and 0<=mask<(1<<len(territory_roles)),'group territory mask invalid')
        _require(type(count) is int and count==mask.bit_count(),'group territory count conflict')
        _bool(g,'all_in_train');_bool(g,'unknown_member_coordinate')
        distance=g.get('min_dist_reserved_m')
        _require(type(distance) in (float,int) and not np.isnan(distance) and distance>=0,'reserved distance invalid')
        _require(type(g.get('capture_track')) is int and 0<=g['capture_track']<4,'group capture track invalid')
        train_mask=sum(1<<i for i,r in enumerate(territory_roles) if r=='train')
        _require(g['all_in_train']==((mask&~train_mask)==0),'group all_in_train/role mask conflict')
    for cid,row in joined.items():
        g=groups[row['group_id']]
        _require(row['capture_track']==g['capture_track'],'capture/group track conflict')
        if row['territory']==-1:_require(g['unknown_member_coordinate'],'unknown capture missing group unknown flag')
        else:_require(bool(g['territory_mask']&(1<<row['territory'])),'capture territory absent from group mask')
        row.update(group_territory_mask=g['territory_mask'],group_all_in_train=g['all_in_train'],
                   group_unknown_member_coordinate=g['unknown_member_coordinate'],
                   group_min_dist_reserved_m=g['min_dist_reserved_m'],group_n_territories=g['n_territories'])
    edge_rows=[];role_intersections=Counter();group_relation=Counter();geo_roles=Counter()
    group_role=Counter();group_panel=Counter();group_dev_sample=Counter()
    for edge in edges:
        a,b=int(edge['id_a']),int(edge['id_b'])
        _require(a!=b,'self edge')
        ca,cb=joined[a],joined[b]
        _require(ca['capture_track']==int(edge['track_a']) and cb['capture_track']==int(edge['track_b']),'edge/partition track conflict')
        _require(int(ca['development_only'])==int(edge['dev_a']) and int(cb['development_only'])==int(edge['dev_b']),'edge/partition development flag conflict')
        _require(ca['creator_id']==int(edge['creator_id'])==cb['creator_id'],'edge/partition creator conflict')
        same=ca['group_id']==cb['group_id']
        relation='same' if same else 'different'
        role=f"{S.CAPTURE_TRACK[ca['capture_track']]}|{S.CAPTURE_TRACK[cb['capture_track']]}"
        role_intersections[role]+=1;group_relation[relation]+=1
        group_role[f'{relation}|{role}']+=1
        group_panel[f"{relation}|{int(ca['panel'])}|{int(cb['panel'])}"]+=1
        group_dev_sample[f"{relation}|{int(ca['dev_sample'])}|{int(cb['dev_sample'])}"]+=1
        geo_roles[f"{ca['territory_role']}|{cb['territory_role']}"]+=1
        row={k:edge[k].item() for k in edge.dtype.names}
        row.update(group_id_a=ca['group_id'],group_id_b=cb['group_id'],same_dependence_group=same,
                   capture_track_a=ca['capture_track'],capture_track_b=cb['capture_track'],
                   panel_a=ca['panel'],panel_b=cb['panel'],development_only_a=ca['development_only'],
                   development_only_b=cb['development_only'],dev_sample_a=ca['dev_sample'],dev_sample_b=cb['dev_sample'],
                   territory_a=ca['territory'],territory_b=cb['territory'],
                   territory_role_a=ca['territory_role'],territory_role_b=cb['territory_role'],
                   group_territory_mask_a=ca['group_territory_mask'],group_territory_mask_b=cb['group_territory_mask'],
                   group_all_in_train_a=ca['group_all_in_train'],group_all_in_train_b=cb['group_all_in_train'],
                   group_unknown_member_coordinate_a=ca['group_unknown_member_coordinate'],
                   group_unknown_member_coordinate_b=cb['group_unknown_member_coordinate'],
                   group_min_dist_reserved_m_a=ca['group_min_dist_reserved_m'],
                   group_min_dist_reserved_m_b=cb['group_min_dist_reserved_m'])
        edge_rows.append(row)
    return joined,edge_rows,{'candidate_edges':len(edge_rows),'unique_endpoints':len(ids),
                             'dependence_group_relation':dict(group_relation),
                             'capture_track_pairs_chronological':dict(role_intersections),
                             'dependence_group_by_capture_track':dict(group_role),
                             'dependence_group_by_panel_flags':dict(group_panel),
                             'dependence_group_by_dev_sample_flags':dict(group_dev_sample),
                             'territory_role_pairs_chronological':dict(geo_roles),
                             'panel_both':sum(r['panel_a'] and r['panel_b'] for r in edge_rows),
                             'dev_sample_both':sum(r['dev_sample_a'] and r['dev_sample_b'] for r in edge_rows),
                             'development_only_both':sum(r['development_only_a'] and r['development_only_b'] for r in edge_rows)}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',action='store_true');p.add_argument('--run',action='store_true')
    p.add_argument('--admission',type=Path);p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    a=p.parse_args(argv)
    if a.plan or not a.run:
        print(json.dumps({'scope':SCOPE,'actual_run_requires':'root-bound exact admission JSON',
                          'sources':{k:v[0] for k,v in SOURCE.items()},'candidate_input':str(SHARED/'candidate_edges.npy'),
                          'caps':vars(CAPS),'no_e2_selection':True},indent=2))
        return 0
    _require(a.admission is not None and a.admission.is_file(),'root-bound admission required')
    _require(not a.out.exists() and a.out.parent.is_dir(),'output must be a new directory')
    guard=A.Guard(CAPS)
    edge_blob,_=_small(SHARED/'candidate_edges.npy',guard)
    completion_blob,_=_small(SHARED/'completion.json',guard)
    completion=json.loads(completion_blob)
    _require(hashlib.sha256(edge_blob).hexdigest()==completion['output_sha256']['candidate_edges.npy'],'shared candidate edge hash mismatch')
    import io
    edges=np.load(io.BytesIO(edge_blob),allow_pickle=False)
    _require(edges.dtype==U.EDGE_DTYPE and edges.ndim==1 and len(edges)==completion.get('candidate_edges',len(edges)),'shared edge schema mismatch')
    _require(len(edges)>0 and len(edges)<=50000,'candidate edge count outside finite plan')
    _require(np.all(edges['id_a']>=0) and np.all(edges['id_b']>=0),'negative candidate ID')
    ids=np.unique(np.r_[edges['id_a'],edges['id_b']]).astype(np.int64)
    bindings,receipts,receipt_hashes=_sources(STAGE,guard)
    terr_blob,_=_small(bindings['territories_json']['path'],guard,bindings['territories_json']['sha256'])
    tree=json.loads(terr_blob)
    roles=[leaf['role'] for leaf in tree['territories']]
    _require(len(roles)==5 and set(roles)<=set(('train','validation','challenge')),'unsupported territory role tree')
    expected={'approved':True,'scope':SCOPE,'out':str(a.out.absolute()),'candidate_edges_sha256':completion['output_sha256']['candidate_edges.npy'],
              'shared_completion_sha256':hashlib.sha256(completion_blob).hexdigest(),
              'sources':bindings,'receipt_sha256':receipt_hashes,
              'code_sha256':hashlib.sha256(_small(__file__,guard)[0]).hexdigest(),
              'helper_sha256':hashlib.sha256(_small(A.__file__,guard)[0]).hexdigest(),
              'shared_support_sha256':hashlib.sha256(_small(U.__file__,guard)[0]).hexdigest(),
              'schema_sha256':hashlib.sha256(_small(S.__file__,guard)[0]).hexdigest(),
              'caps':vars(CAPS)}
    admission_blob,_=_small(a.admission,guard)
    _require(json.loads(admission_blob)==expected,'exact root admission binding differs')
    captures,pcost=_read_projected('partition',bindings['partition'],ids,guard)
    territories,tcost=_read_projected('capture_territory',bindings['capture_territory'],ids,guard)
    group_ids=np.unique(np.array([r['group_id'] for r in captures.values()],dtype=np.int64))
    _require(np.all(group_ids>=0),'negative candidate group ID')
    groups,gcost=_read_projected('group_territory',bindings['group_territory'],group_ids,guard)
    endpoints,edge_rows,summary=join_candidates(edges,captures,territories,groups,roles)
    summary.update(schema='repeat_candidate_roles_metadata_only_v1',scope=SCOPE,
                   input_sha256={'shared_completion':expected['shared_completion_sha256'],
                                 'candidate_edges':expected['candidate_edges_sha256']},
                   source_bindings=bindings,source_scan={'partition':pcost,'capture_territory':tcost,'group_territory':gcost},
                   admission_sha256=hashlib.sha256(admission_blob).hexdigest(),
                   interpretation='Candidate-only partition/group/territory evidence; no E2 selection, geographic permission or outcome access')
    # Output-size refusal is checked before publishing completion. Candidate-only
    # tables remain small; the guard tracks actual output readback as well.
    a.out.mkdir(mode=0o700)
    pq.write_table(pa.Table.from_pylist(list(endpoints.values())),a.out/'candidate_endpoints.parquet',compression='zstd')
    pq.write_table(pa.Table.from_pylist(edge_rows),a.out/'candidate_edge_roles.parquet',compression='zstd')
    (a.out/'summary.json').write_text(json.dumps(summary,sort_keys=True,allow_nan=False)+'\n')
    names=('candidate_endpoints.parquet','candidate_edge_roles.parquet','summary.json')
    size=sum((a.out/name).stat().st_size for name in names)
    _require(size<=CAPS.max_output_bytes,'candidate output cap exceeded')
    hashes={}
    for name in names:
        path=a.out/name
        guard.charge(path.stat().st_size,'hash')
        hashes[name]=_sha(path)
    for name,binding in bindings.items():
        earlier=({'partition':pcost,'capture_territory':tcost,'group_territory':gcost}.get(name) or {}).get('source_identity')
        if earlier is not None:
            _require(_snapshot(binding['path'])==earlier,'source changed before completion')
        else:
            _require(_snapshot(binding['path'])[2:4]==[binding['bytes'],binding['mtime_ns']],'role tree changed before completion')
    marker={'schema':'repeat_candidate_roles_completion_v1','output_sha256':hashes,
            'output_bytes':size,'admission_sha256':summary['admission_sha256'],
            'cost':guard.cost(),'no_outcome_access':True}
    body=(json.dumps(marker,sort_keys=True,allow_nan=False)+'\n').encode()
    _require(size+len(body)<=CAPS.max_output_bytes,'completion exceeds output cap')
    (a.out/'completion.json.tmp').write_bytes(body)
    os.replace(a.out/'completion.json.tmp',a.out/'completion.json')
    print(json.dumps({'complete':True,'candidate_edges':len(edges),'out':str(a.out)}))
    return 0

if __name__=='__main__':raise SystemExit(main())
