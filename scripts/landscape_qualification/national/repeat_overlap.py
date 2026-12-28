"""Admission-bound, metadata-only spatial/time overlap census for Mapillary CH captures.

All distance and time cutoffs are exploratory diagnostics, not independence or E2
inclusion rules. No source is opened on import. A reviewed exact-source admission
is required to invoke the CLI; generated fixtures use the same path.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from graph_pipeline.explanatory_axes.multilevel import schema as S
from . import capture_availability as A

COLUMNS = ('capture_id','source_code','capture_supported','capture_e','capture_n',
           'coord_basis','sequence_id','census_matched','date_basis',
           'census_captured_at','creator_id','capture_track','development_only')
TYPES = {name:A.TYPES[name] for name in COLUMNS}
EARLIEST_MS = 946_684_800_000
AS_OF_MS = 1_790_985_599_999
DAY_MS = 86_400_000
RADII = (5,10,20)
DAYS = (1,30,365)
SOURCE_CODE = S.SOURCE_CODE['mapillary_pano_ch']
SCOPE = 'national_mapillary_pano_ch_repeat_overlap_metadata_only'
BATCH_ROWS = 16384
QUERY_ROWS = 4096
HARD = dict(max_wall_seconds=600,max_cpu_seconds=120,max_rss_bytes=2<<30,
            max_read_bytes=5<<28,max_output_bytes=64<<20,
            max_scratch_bytes=128<<20,max_pairs=2_000_000,
            max_batch_bytes=64<<20)

Refusal = A.Refusal

class PairRefusal(Refusal):
    def __init__(self,message,spatial):
        super().__init__(message)
        self.spatial=spatial

@dataclass(frozen=True)
class Limits:
    max_wall_seconds:int=HARD['max_wall_seconds']
    max_cpu_seconds:int=HARD['max_cpu_seconds']
    max_rss_bytes:int=HARD['max_rss_bytes']
    max_read_bytes:int=HARD['max_read_bytes']
    max_output_bytes:int=HARD['max_output_bytes']
    max_scratch_bytes:int=HARD['max_scratch_bytes']
    max_pairs:int=HARD['max_pairs']
    max_batch_bytes:int=HARD['max_batch_bytes']
    def __post_init__(self):
        for name,ceiling in HARD.items():
            value=getattr(self,name)
            if type(value) is not int or not 0<value<=ceiling:
                raise ValueError(f'{name} must be positive and <= {ceiling}')


def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def _sha_output_capped(path,guard,readback):
    h=hashlib.sha256()
    expected_size=path.stat().st_size
    if guard.hash_bytes+guard.parquet_bytes+readback[0]+expected_size>guard.caps.max_read_bytes:
        raise Refusal('Combined source and output SHA readback cap exceeded')
    counted=0
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):
            counted+=len(block)
            readback[0]+=len(block)
            h.update(block)
            guard.check()
    if counted!=expected_size:raise Refusal('Output changed during SHA readback')
    return h.hexdigest()


def _bulk_cost(guard,readback):
    cost=guard.cost()
    cost['output_sha_readback_bytes']=readback
    cost['combined_bulk_read_bytes']=cost['combined_logical_read_bytes']+readback
    cost['combined_bulk_read_definition']='full source hash + Parquet logical reads + output SHA readback'
    return cost


def _admission(path,source,sha,rows,output,limits):
    path=Path(path)
    if path.stat().st_size>16<<10: raise Refusal('Admission receipt exceeds small-file cap')
    value=json.loads(path.read_text())
    expected=dict(approved=True,scope=SCOPE,source=str(source.absolute()),
                  expected_sha256=sha,expected_rows=rows,
                  output_dir=str(output.absolute()),limits=vars(limits),
                  code_sha256=_sha(__file__))
    if value!=expected: raise Refusal('Admission does not match exact scope/source/code/limits/output')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _label(value,labels):
    return 'null' if value is None else labels[value] if type(value) is int and 0<=value<len(labels) else 'invalid'


def _bool(value):
    return 'true' if value is True else 'false' if value is False else 'null'


def _roles(row):
    return (_label(row['capture_track'],S.CAPTURE_TRACK),
            _bool(row['development_only']),_bool(row['capture_supported']))


def _add_role(counter,row):
    counter['track:'+_roles(row)[0]]+=1
    counter['development:'+_roles(row)[1]]+=1
    counter['support:'+_roles(row)[2]]+=1


def _scan_batch(batch,state,guard,limits):
    if batch.schema.names!=list(COLUMNS):raise Refusal('Projected column order changed')
    if batch.nbytes>limits.max_batch_bytes:raise Refusal('Decoded batch exceeds cap')
    guard.peak_batch_bytes=max(guard.peak_batch_bytes,batch.nbytes)
    arrays=[batch.column(i).to_pylist() for i in range(len(COLUMNS))]
    for values in zip(*arrays):
        row=dict(zip(COLUMNS,values))
        if type(row['capture_id']) is not int or row['capture_id']!=state['rows']:
            raise Refusal('Global capture IDs are not contiguous from zero')
        state['rows']+=1
        _add_role(state['roles_all'],row)
        state['sources'][_label(row['source_code'],S.SOURCES)]+=1
        if row['source_code']!=SOURCE_CODE:continue
        state['source_rows']+=1
        _add_role(state['roles_source'],row)
        seq=row['sequence_id'].strip() if isinstance(row['sequence_id'],str) else ''
        coords=(type(row['capture_e']) is float and type(row['capture_n']) is float and
                math.isfinite(row['capture_e']) and math.isfinite(row['capture_n']) and
                row['coord_basis'] in (0,1))
        checks=(('supported',row['capture_supported'] is True),
                ('finite_own_or_census_coords',coords),
                ('nonempty_sequence',bool(seq)),
                ('census_matched',row['census_matched'] is True),
                ('census_date_basis',row['date_basis']==1),
                ('plausible_census_timestamp',type(row['census_captured_at']) is int and
                 EARLIEST_MS<=row['census_captured_at']<=AS_OF_MS))
        first_failed=None
        for name,ok in checks:
            state['criteria'][name+(':pass' if ok else ':fail')]+=1
            if not ok and first_failed is None:first_failed=name
        if first_failed is not None:
            state['first_exclusion'][first_failed]+=1
            continue
        state['eligible']+=1
        _add_role(state['roles_eligible'],row)
        code=state['seq_codes'].setdefault(seq,len(state['seq_codes']))
        state['data']['id'].append(row['capture_id'])
        state['data']['e'].append(row['capture_e'])
        state['data']['n'].append(row['capture_n'])
        state['data']['time'].append(row['census_captured_at'])
        state['data']['seq'].append(code)
        creator=row['creator_id']
        state['data']['creator'].append(creator if type(creator) is int and creator>0 else -1)
        track=row['capture_track']
        state['data']['track'].append(track if type(track) is int and 0<=track<len(S.CAPTURE_TRACK) else len(S.CAPTURE_TRACK))
        dev=row['development_only']
        state['data']['dev'].append(1 if dev is True else 0 if dev is False else 2)
    guard.check()


def _empty_pair_summary():
    return {str(r):dict(universe='distinct_sequence_only',spatial_pairs=0,sequence={'same':0,'distinct':0},
                        time_at_least_days={str(d):0 for d in DAYS},
                        distinct_sequence_time_at_least_days={str(d):0 for d in DAYS},
                        calendar_year_month={'same':0,'different':0},
                        calendar_month_of_year={'same':0,'different':0},
                        creator={'same_available':0,'different_available':0,'one_unavailable':0,'both_unavailable':0},
                        track_pairs={},development_pairs={},support_pairs={'true|true':0}) for r in RADII}


def _pair_summary(index_pairs,data,guard):
    result=_empty_pair_summary()
    pos=data['pos'];times=data['time'];seq=data['seq'];creator=data['creator']
    track=data['track'];dev=data['dev'];month=times.astype('datetime64[ms]').astype('datetime64[M]').astype(np.int64)
    month_of_year=month%12
    for start in range(0,len(index_pairs),65536):
        pair=index_pairs[start:start+65536]
        i,j=pair[:,0],pair[:,1]
        distance=np.hypot(pos[i,0]-pos[j,0],pos[i,1]-pos[j,1])
        delta=np.abs(times[i]-times[j])
        same_seq=seq[i]==seq[j]
        same_month=month[i]==month[j]
        same_month_of_year=month_of_year[i]==month_of_year[j]
        ci,cj=creator[i],creator[j]
        available_i,available_j=ci>0,cj>0
        same_creator=available_i&available_j&(ci==cj)
        different_creator=available_i&available_j&(ci!=cj)
        one_missing=available_i^available_j
        both_missing=~available_i&~available_j
        for radius in RADII:
            keep=distance<=radius
            out=result[str(radius)]
            count=int(np.count_nonzero(keep));out['spatial_pairs']+=count
            out['sequence']['same']+=int(np.count_nonzero(keep&same_seq))
            out['sequence']['distinct']+=int(np.count_nonzero(keep&~same_seq))
            for days in DAYS:
                time_ok=delta>=days*DAY_MS
                out['time_at_least_days'][str(days)]+=int(np.count_nonzero(keep&time_ok))
                out['distinct_sequence_time_at_least_days'][str(days)]+=int(np.count_nonzero(keep&~same_seq&time_ok))
            out['calendar_year_month']['same']+=int(np.count_nonzero(keep&same_month))
            out['calendar_year_month']['different']+=int(np.count_nonzero(keep&~same_month))
            out['calendar_month_of_year']['same']+=int(np.count_nonzero(keep&same_month_of_year))
            out['calendar_month_of_year']['different']+=int(np.count_nonzero(keep&~same_month_of_year))
            for name,flag in (('same_available',same_creator),('different_available',different_creator),
                              ('one_unavailable',one_missing),('both_unavailable',both_missing)):
                out['creator'][name]+=int(np.count_nonzero(keep&flag))
            ti,tj=track[i],track[j]
            tlo,thi=np.minimum(ti,tj),np.maximum(ti,tj)
            di,dj=dev[i],dev[j]
            dlo,dhi=np.minimum(di,dj),np.maximum(di,dj)
            for raw,target,labels in ((tlo*5+thi,out['track_pairs'],S.CAPTURE_TRACK+['invalid']),
                                      (dlo*3+dhi,out['development_pairs'],['false','true','null'])):
                selected=raw[keep]
                if len(selected):
                    vals,counts=np.unique(selected,return_counts=True)
                    width=5 if target is out['track_pairs'] else 3
                    for value,n in zip(vals,counts):
                        key=labels[int(value)//width]+'|'+labels[int(value)%width]
                        target[key]=target.get(key,0)+int(n)
            out['support_pairs']['true|true']+=count
        guard.check()
    return result


def _arrays(data):
    ids=np.asarray(data['id'],dtype=np.int64)
    pos=np.column_stack((np.asarray(data['e'],dtype=np.float64),np.asarray(data['n'],dtype=np.float64))) if len(ids) else np.empty((0,2),np.float64)
    result=dict(id=ids,pos=pos,time=np.asarray(data['time'],dtype=np.int64),
                seq=np.asarray(data['seq'],dtype=np.int32),creator=np.asarray(data['creator'],dtype=np.int64),
                track=np.asarray(data['track'],dtype=np.int8),dev=np.asarray(data['dev'],dtype=np.int8))
    return result


def _sequence_pair_proxy(index_pairs,data,limits,guard):
    """Exact route-overlap proxy, bounded independently of the edge guard.

    An exact endpoint/sequence lookup is retained even if this optional aggregate
    reaches its scratch allowance. A sequence pair is not a verified visit pair.
    """
    groups={}
    memberships=0
    reserve=index_pairs.nbytes+32*len(index_pairs)
    allowance=max(0,limits.max_scratch_bytes-reserve)
    ids,seq=data['id'],data['seq']
    for k,(i,j) in enumerate(index_pairs):
        a,b=int(seq[i]),int(seq[j])
        if a==b:continue
        key=(a,b) if a<b else (b,a)
        entry=groups.get(key)
        if entry is None:
            entry=[0,set()]
            groups[key]=entry
        entry[0]+=1
        before=len(entry[1])
        entry[1].add(int(ids[i]));entry[1].add(int(ids[j]))
        memberships+=len(entry[1])-before
        # Conservative Python-container allowance; do not let a high-cardinality
        # route proxy compromise the bounded core census.
        if 256*len(groups)+96*memberships>allowance:
            return dict(status='omitted_scratch_cap',distinct_sequence_pairs_seen=len(groups),
                        exact_endpoint_sequence_lookup='eligible_sequence.npy',
                        sequence_keys='sequence_keys.json')
        if k%65536==0:guard.check()
    edge_hist=Counter();endpoint_hist=Counter()
    for edges,endpoints in groups.values():
        edge_hist[edges]+=1;endpoint_hist[len(endpoints)]+=1
    return dict(status='complete',distinct_sequence_pairs=len(groups),
                edge_count_distribution=dict(sorted((str(k),v) for k,v in edge_hist.items())),
                distinct_endpoint_count_distribution=dict(sorted((str(k),v) for k,v in endpoint_hist.items())),
                exact_endpoint_sequence_lookup='eligible_sequence.npy',
                sequence_keys='sequence_keys.json',
                interpretation='Route-overlap proxy only; not verified campaigns or independent places')


def _spatial_counts(tree,data,guard):
    n=len(data['id'])
    if n<2:return {str(r):dict(total=0,same_sequence=0,distinct_sequence=0) for r in RADII}
    total_ordered=tree.count_neighbors(tree,np.asarray(RADII,dtype=np.float64),cumulative=True)
    if np.any((total_ordered-n)%2):raise Refusal('Spatial self-count parity differs')
    total=(total_ordered-n)//2
    same=np.zeros(len(RADII),dtype=np.int64)
    order=np.argsort(data['seq'],kind='stable')
    _,starts,counts=np.unique(data['seq'][order],return_index=True,return_counts=True)
    for group_number,(start,count) in enumerate(zip(starts,counts)):
        if count<2:continue
        positions=data['pos'][order[start:start+count]]
        group_tree=cKDTree(positions,balanced_tree=True,compact_nodes=True)
        ordered=group_tree.count_neighbors(group_tree,np.asarray(RADII,dtype=np.float64),cumulative=True)
        if np.any((ordered-count)%2):raise Refusal('Same-sequence self-count parity differs')
        same+=(ordered-count)//2
        if group_number%256==0:guard.check()
    guard.check()
    if np.any(same>total):raise Refusal('Same-sequence count exceeds total')
    return {str(r):dict(total=int(total[k]),same_sequence=int(same[k]),
                        distinct_sequence=int(total[k]-same[k])) for k,r in enumerate(RADII)}


def _pairs(data,guard,limits):
    n=len(data['id'])
    if n<2:
        empty=np.empty((0,2),np.int64)
        return empty,_empty_pair_summary(),_spatial_counts(None,data,guard),_sequence_pair_proxy(empty,data,limits,guard)
    tree=cKDTree(data['pos'],balanced_tree=True,compact_nodes=True)
    guard.check()
    spatial=_spatial_counts(tree,data,guard)
    retained_count=spatial['20']['distinct_sequence']
    if retained_count>limits.max_pairs:
        raise PairRefusal('Distinct-sequence 20 m pair cap exceeded before edge materialization',spatial)
    retained=np.empty((retained_count,2),dtype=np.int64)
    write=0
    for start in range(0,n,QUERY_ROWS):
        stop=min(start+QUERY_ROWS,n)
        query=data['pos'][start:stop]
        lengths=tree.query_ball_point(query,r=20,p=2,eps=0,workers=1,return_length=True)
        # Python neighbor lists have substantial overhead. This conservative
        # estimate bounds one batch plus the retained index array.
        batch_scratch=retained.nbytes+int(np.sum(lengths,dtype=np.int64))*64+(stop-start)*128
        if batch_scratch>limits.max_scratch_bytes:
            raise PairRefusal('Dense query-batch scratch cap exceeded before neighbor materialization',spatial)
        del lengths
        guard.check()
        neighbors=tree.query_ball_point(query,r=20,p=2,eps=0,workers=1,return_sorted=True)
        for local,indices in enumerate(neighbors):
            i=start+local
            for j in indices:
                if j<=i or data['seq'][i]==data['seq'][j]:continue
                if write>=retained_count:raise Refusal('Enumerated distinct-sequence edges exceed exact count')
                retained[write,0]=i;retained[write,1]=j;write+=1
        del neighbors
        guard.check()
    if write!=retained_count:raise Refusal('Enumerated distinct-sequence edges differ from exact count')
    summary=_pair_summary(retained,data,guard)
    for r in RADII:
        if summary[str(r)]['spatial_pairs']!=spatial[str(r)]['distinct_sequence']:
            raise Refusal('Retained radius count differs from exact spatial count')
    proxy=_sequence_pair_proxy(retained,data,limits,guard)
    retained[:,0]=data['id'][retained[:,0]]
    retained[:,1]=data['id'][retained[:,1]]
    return retained,summary,spatial,proxy


def _publish_pair_refusal(output_dir,exc,state,source,identity,digest,admission_sha,limits,guard):
    diagnostic=dict(schema='national_mapillary_ch_repeat_overlap_preflight_refusal/2',
                    status='refused_before_retained_pair_publication',reason=str(exc),
                    scope=SCOPE,source=str(source.absolute()),output_dir=str(output_dir.absolute()),
                    expected_rows=state['rows'],source_identity=identity,
                    source_sha256=digest,code_sha256=_sha(__file__),admission_sha256=admission_sha,
                    counted_rows=state['rows'],source_scope_rows=state['source_rows'],
                    eligible=state['eligible'],
                    criteria=dict(sorted(state['criteria'].items())),
                    first_exclusion=dict(sorted(state['first_exclusion'].items())),
                    role_counts={name:dict(sorted(state[key].items())) for name,key in
                                 (('all','roles_all'),('source_scope','roles_source'),('eligible','roles_eligible'))},
                    spatial_unordered_pairs=exc.spatial,limits=vars(limits),
                    cost=_bulk_cost(guard,0),
                    interpretation='Metadata preflight only; no repeat or independent visit qualification')
    payload=(json.dumps(diagnostic,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(payload)>limits.max_output_bytes:raise Refusal('Preflight diagnostic output cap exceeded')
    output_dir.mkdir(mode=0o700)
    tmp=output_dir/'preflight_refusal.json.tmp'
    with tmp.open('xb') as handle:
        handle.write(payload);handle.flush();os.fsync(handle.fileno())
    os.replace(tmp,output_dir/'preflight_refusal.json')


def run(source,expected_sha256,expected_rows,output_dir,admission,limits=Limits()):
    if not isinstance(limits,Limits):raise ValueError('Explicit Limits required')
    if type(expected_rows) is not int or expected_rows<=0:raise ValueError('Positive exact row count required')
    if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('Lowercase SHA-256 required')
    source,output_dir=Path(source),Path(output_dir)
    if output_dir.exists() or not output_dir.parent.is_dir():raise Refusal('Output must be a new directory')
    admission_sha=_admission(admission,source,expected_sha256,expected_rows,output_dir,limits)
    guard=A.Guard(limits)
    fd=os.open(source,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):raise Refusal('Expected regular source')
        identity=A._identity(st)
        def check():
            if A._identity(os.fstat(fd))!=identity or A._identity(os.stat(source,follow_symlinks=False))!=identity:
                raise Refusal('Source identity drift')
            guard.check()
        check()
        if st.st_size>limits.max_read_bytes:raise Refusal('Full hash exceeds logical read cap')
        reader=A._Reader(fd,st.st_size,guard)
        parquet=pq.ParquetFile(reader,pre_buffer=False)
        check()
        if parquet.metadata.num_rows!=expected_rows or parquet.metadata.num_row_groups<=0:
            raise Refusal('Exact footer row count/row groups differ')
        names=parquet.schema_arrow.names
        if any(names.count(c)!=1 or str(parquet.schema_arrow.field(c).type)!=TYPES[c] for c in COLUMNS):
            raise Refusal('Projected primitive schema differs')
        for c in COLUMNS:
            i=parquet.schema_arrow.get_field_index(c)
            if parquet.metadata.schema.column(i).path!=c:raise Refusal('Nested/shifted physical projection refused')
        projected=sum(parquet.metadata.row_group(i).column(parquet.schema_arrow.get_field_index(c)).total_compressed_size
                      for i in range(parquet.metadata.num_row_groups) for c in COLUMNS)
        if st.st_size+reader.footer_bytes+projected>limits.max_read_bytes:
            raise Refusal('Hash plus projected pages exceed logical read cap')
        digest=hashlib.sha256();pos=0
        while pos<st.st_size:
            size=min(1<<20,st.st_size-pos)
            guard.charge(size,'hash')
            block=os.pread(fd,size,pos)
            if len(block)!=size:raise Refusal('Source shortened during hash')
            digest.update(block);pos+=size
        check()
        if digest.hexdigest()!=expected_sha256:raise Refusal('Full source SHA-256 differs')
        reader.phase='projected'
        state=dict(rows=0,source_rows=0,eligible=0,sources=Counter(),criteria=Counter(),
                   first_exclusion=Counter(),roles_all=Counter(),roles_source=Counter(),roles_eligible=Counter(),
                   seq_codes={},data={k:[] for k in ('id','e','n','time','seq','creator','track','dev')})
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS,columns=list(COLUMNS),use_threads=False):
            check();_scan_batch(batch,state,guard,limits);check()
        if state['rows']!=expected_rows:raise Refusal('Complete global capture count differs')
        check()
        data=_arrays(state['data']);state['data'].clear()
        try:
            id_pairs,pair_summary,spatial,sequence_proxy=_pairs(data,guard,limits)
        except PairRefusal as exc:
            check()
            _publish_pair_refusal(output_dir,exc,state,source,identity,digest.hexdigest(),admission_sha,limits,guard)
            raise
        retained_count=spatial['20']['distinct_sequence']
        if len(id_pairs)!=retained_count:raise Refusal('Retained pair count differs')
        cost=_bulk_cost(guard,0);cost['parquet_footer_logical_bytes']=reader.footer_bytes
        cost['parquet_projected_logical_bytes']=guard.parquet_bytes-reader.footer_bytes
        result=dict(schema='national_mapillary_ch_repeat_overlap/2',scope=SCOPE,
                    interpretation='Exploratory recorded-metadata overlap; month-of-year is a seasonal-match diagnostic, not equal acquisition conditions or an E2 inclusion criterion',
                    source=str(source),source_identity=identity,source_sha256=digest.hexdigest(),
                    admission_sha256=admission_sha,expected_rows=expected_rows,counted_rows=state['rows'],
                    projection=list(COLUMNS),batch_rows=BATCH_ROWS,projected_footer_compressed_bytes=projected,
                    eligibility=dict(total=state['rows'],source_scope=state['source_rows'],eligible=state['eligible'],
                                     outside_source=state['rows']-state['source_rows'],
                                     criteria=dict(sorted(state['criteria'].items())),
                                     first_exclusion=dict(sorted(state['first_exclusion'].items()))),
                    source_buckets=dict(sorted(state['sources'].items())),
                    role_counts={name:dict(sorted(state[key].items())) for name,key in
                                 (('all','roles_all'),('source_scope','roles_source'),('eligible','roles_eligible'))},
                    sequence_categories=len(state['seq_codes']),sequence_category_rule='nonblank trim; first capture-ID occurrence',
                    pairs=dict(retained_universe='distinct_sequence_only',
                               unordered_spatial_pairs=spatial,
                               retained_distinct_sequence_20m=retained_count,by_radius=pair_summary,
                               by_radius_universe='distinct-sequence pairs only; all/same/distinct spatial denominators are in unordered_spatial_pairs',
                               retained_order='ascending (capture_id_1,capture_id_2), each ID exact int64',
                               retained_file='pair_ids.npy',sequence_pair_proxy=sequence_proxy),limits=vars(limits),
                    cost=cost,cost_scope='through scan and pair aggregation, before output publication')
        summary=(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        pair_bytes=128+id_pairs.nbytes
        eligible_lookup=np.column_stack((data['id'],data['seq'].astype(np.int64)))
        sequence_keys=[None]*len(state['seq_codes'])
        for name,code in state['seq_codes'].items():sequence_keys[code]=name
        keys_bytes=(json.dumps(sequence_keys,ensure_ascii=False,separators=(',',':'))+'\n').encode()
        if len(summary)+pair_bytes+eligible_lookup.nbytes+128+len(keys_bytes)+8192>limits.max_output_bytes:
            raise Refusal('Output cap exceeded before publication')
        if guard.hash_bytes+guard.parquet_bytes+pair_bytes+eligible_lookup.nbytes+128>limits.max_read_bytes:
            raise Refusal('Combined source and output SHA readback cap exceeded before publication')
        check()
        output_dir.mkdir(mode=0o700)
        pair_path=output_dir/'pair_ids.npy'
        with pair_path.open('xb') as handle:
            np.save(handle,id_pairs,allow_pickle=False);handle.flush();os.fsync(handle.fileno())
        lookup_path=output_dir/'eligible_sequence.npy'
        with lookup_path.open('xb') as handle:
            np.save(handle,eligible_lookup,allow_pickle=False);handle.flush();os.fsync(handle.fileno())
        keys_path=output_dir/'sequence_keys.json'
        with keys_path.open('xb') as handle:
            handle.write(keys_bytes);handle.flush();os.fsync(handle.fileno())
        summary_path=output_dir/'summary.json'
        with summary_path.open('xb') as handle:
            handle.write(summary);handle.flush();os.fsync(handle.fileno())
        check()
        readback=[0]
        pair_sha=_sha_output_capped(pair_path,guard,readback)
        lookup_sha=_sha_output_capped(lookup_path,guard,readback)
        completion=dict(schema='national_mapillary_ch_repeat_overlap_completion/2',
                        pair_ids_sha256=pair_sha,summary_sha256=hashlib.sha256(summary).hexdigest(),
                        pair_ids_bytes=pair_path.stat().st_size,summary_bytes=len(summary),
                        eligible_sequence_sha256=lookup_sha,eligible_sequence_bytes=lookup_path.stat().st_size,
                        sequence_keys_sha256=hashlib.sha256(keys_bytes).hexdigest(),sequence_keys_bytes=len(keys_bytes),
                        cost=_bulk_cost(guard,readback[0]),cost_scope='through committed outputs and SHA readback; final receipt publication follows')
        complete=(json.dumps(completion,sort_keys=True,separators=(',',':'))+'\n').encode()
        if len(complete)+pair_path.stat().st_size+lookup_path.stat().st_size+len(keys_bytes)+len(summary)>limits.max_output_bytes:
            raise Refusal('Final output cap exceeded')
        tmp=output_dir/'completion.json.tmp'
        with tmp.open('xb') as handle:
            handle.write(complete);handle.flush();os.fsync(handle.fileno())
        check()
        os.replace(tmp,output_dir/'completion.json')
        return result
    finally:
        os.close(fd)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','expected_sha256','expected_rows','output_dir','admission'):
        parser.add_argument('--'+name.replace('_','-'),required=True,type=int if name=='expected_rows' else str)
    for name,default in HARD.items():parser.add_argument('--'+name.replace('_','-'),type=int,default=default)
    a=parser.parse_args(argv)
    limits=Limits(**{name:getattr(a,name) for name in HARD})
    result=run(a.source,a.expected_sha256,a.expected_rows,a.output_dir,a.admission,limits)
    print(json.dumps(dict(output_dir=a.output_dir,counted_rows=result['counted_rows'],
                          eligible=result['eligibility']['eligible'],
                          retained_distinct_sequence_pairs_20m=result['pairs']['retained_distinct_sequence_20m'])))

if __name__=='__main__':main()
