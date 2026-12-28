"""Admission-bound streaming metadata overlap census; no retained pair bank.

Only distinct-sequence nearby pairs enter time/control diagnostics. Distance and
calendar cutoffs are exploratory feasibility diagnostics, not E2 inclusion rules.
No production input is opened on import.
"""
from __future__ import annotations
from array import array
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from graph_pipeline.explanatory_axes.multilevel import schema as S
from . import capture_availability as A
from . import repeat_overlap as R

SCOPE='national_mapillary_ch_repeat_overlap_stream_metadata_only'
QUERY_ROWS=4096
RADII=R.RADII
DAYS=R.DAYS
HARD=dict(max_wall_seconds=600,max_cpu_seconds=120,max_rss_bytes=2<<30,
          max_read_bytes=5<<28,max_output_bytes=64<<20,max_scratch_bytes=128<<20,
          max_processed_pairs=8_000_000,max_batch_bytes=64<<20)
Refusal=A.Refusal

@dataclass(frozen=True)
class Limits:
    max_wall_seconds:int=HARD['max_wall_seconds']
    max_cpu_seconds:int=HARD['max_cpu_seconds']
    max_rss_bytes:int=HARD['max_rss_bytes']
    max_read_bytes:int=HARD['max_read_bytes']
    max_output_bytes:int=HARD['max_output_bytes']
    max_scratch_bytes:int=HARD['max_scratch_bytes']
    max_processed_pairs:int=HARD['max_processed_pairs']
    max_batch_bytes:int=HARD['max_batch_bytes']
    def __post_init__(self):
        for key,cap in HARD.items():
            value=getattr(self,key)
            if type(value) is not int or not 0<value<=cap:
                raise ValueError(f'{key} must be positive and <= {cap}')


def _admission(path,source,sha,rows,output,limits):
    path=Path(path)
    if path.stat().st_size>16<<10:raise Refusal('Admission receipt exceeds small-file cap')
    expected=dict(approved=True,scope=SCOPE,source=str(source.absolute()),
                  expected_sha256=sha,expected_rows=rows,output_dir=str(output.absolute()),
                  limits=vars(limits),code_sha256=R._sha(__file__),
                  repeat_overlap_sha256=R._sha(R.__file__),
                  capture_availability_sha256=R._sha(A.__file__),
                  schema_sha256=R._sha(S.__file__))
    if json.loads(path.read_text())!=expected:raise Refusal('Exact stream admission binding differs')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _empty_summary():
    result=R._empty_pair_summary()
    for out in result.values():
        out['universe']='distinct_sequence_only'
        out['time_control_joint_at_least_days']={str(d):dict(same_month_of_year=0,
            same_available_creator=0,both=0,track_pairs={},development_pairs={}) for d in DAYS}
    return result


def _aggregate(pair,data,month,month_of_year,summary,endpoints):
    if not len(pair):return
    pos=data['pos'];times=data['time'];creator=data['creator'];track=data['track'];dev=data['dev']
    i,j=pair[:,0],pair[:,1]
    distance=np.hypot(pos[i,0]-pos[j,0],pos[i,1]-pos[j,1])
    delta=np.abs(times[i]-times[j])
    ci,cj=creator[i],creator[j]
    both=(ci>0)&(cj>0)
    creator_flags=dict(same_available=both&(ci==cj),different_available=both&(ci!=cj),
                       one_unavailable=(ci>0)^(cj>0),both_unavailable=(ci<=0)&(cj<=0))
    same_year_month=month[i]==month[j]
    same_month_of_year=month_of_year[i]==month_of_year[j]
    ti,tj=track[i],track[j]
    track_code=np.minimum(ti,tj)*5+np.maximum(ti,tj)
    di,dj=dev[i],dev[j]
    dev_code=np.minimum(di,dj)*3+np.maximum(di,dj)
    for r in RADII:
        key=str(r);keep=distance<=r;out=summary[key]
        n=int(np.count_nonzero(keep));out['spatial_pairs']+=n
        out['sequence']['distinct']+=n
        out['support_pairs']['true|true']+=n
        for days in DAYS:
            valid=keep&(delta>=days*R.DAY_MS)
            count=int(np.count_nonzero(valid))
            out['time_at_least_days'][str(days)]+=count
            out['distinct_sequence_time_at_least_days'][str(days)]+=count
            joint=out['time_control_joint_at_least_days'][str(days)]
            joint['same_month_of_year']+=int(np.count_nonzero(valid&same_month_of_year))
            joint['same_available_creator']+=int(np.count_nonzero(valid&creator_flags['same_available']))
            joint['both']+=int(np.count_nonzero(valid&same_month_of_year&creator_flags['same_available']))
            for code,target,labels,width in ((track_code,joint['track_pairs'],S.CAPTURE_TRACK+['invalid'],5),
                                              (dev_code,joint['development_pairs'],['false','true','null'],3)):
                counts=np.bincount(code[valid],minlength=width*width)
                for value,amount in enumerate(counts):
                    if amount:
                        name=labels[value//width]+'|'+labels[value%width]
                        target[name]=target.get(name,0)+int(amount)
            if count:
                endpoint_mask=endpoints[key][str(days)]
                endpoint_mask[i[valid]]=True;endpoint_mask[j[valid]]=True
        for label,flag in (('calendar_year_month',same_year_month),('calendar_month_of_year',same_month_of_year)):
            same=int(np.count_nonzero(keep&flag))
            out[label]['same']+=same;out[label]['different']+=n-same
        for label,flag in creator_flags.items():out['creator'][label]+=int(np.count_nonzero(keep&flag))
        for code,target,labels,width in ((track_code,out['track_pairs'],S.CAPTURE_TRACK+['invalid'],5),
                                          (dev_code,out['development_pairs'],['false','true','null'],3)):
            counts=np.bincount(code[keep],minlength=width*width)
            for value,count in enumerate(counts):
                if count:
                    name=labels[value//width]+'|'+labels[value%width]
                    target[name]=target.get(name,0)+int(count)


def _stream_pairs(data,guard,limits):
    n=len(data['id'])
    summary=_empty_summary()
    # Persistent stream working arrays: nine endpoint masks and two int64 month
    # vectors. Source metadata and KDTree remain under the overall RSS guard.
    persistent_scratch=n*(len(RADII)*len(DAYS)+2*8)
    if persistent_scratch>limits.max_scratch_bytes:
        raise Refusal('Persistent stream scratch cap exceeded')
    endpoints={str(r):{str(d):np.zeros(n,dtype=np.bool_) for d in DAYS} for r in RADII}
    if n<2:
        spatial=R._spatial_counts(None,data,guard)
        return spatial,summary,{str(r):{str(d):0 for d in DAYS} for r in RADII},0
    tree=cKDTree(data['pos'],balanced_tree=True,compact_nodes=True)
    guard.check()
    spatial=R._spatial_counts(tree,data,guard)
    expected=spatial['20']['distinct_sequence']
    if expected>limits.max_processed_pairs:
        raise R.PairRefusal('Distinct-sequence processed-pair ceiling exceeded before enumeration',spatial)
    month=data['time'].astype('datetime64[ms]').astype('datetime64[M]').astype(np.int64)
    month_of_year=month%12
    processed=0
    # Construct ascending, nonoverlapping top-level ranges without keeping pairs.
    pending=list(reversed([(start,min(start+QUERY_ROWS,n),0) for start in range(0,n,QUERY_ROWS)]))
    while pending:
        start,stop,depth=pending.pop()
        query=data['pos'][start:stop]
        lengths=tree.query_ball_point(query,r=20,p=2,eps=0,workers=1,return_length=True)
        # Python neighbor lists, batch index pairs, and vector temporaries. No global pair bank.
        estimate=persistent_scratch+int(np.sum(lengths,dtype=np.int64))*96+(stop-start)*128
        if estimate>limits.max_scratch_bytes:
            if stop-start>1 and depth<12:
                middle=(start+stop)//2
                pending.append((middle,stop,depth+1))
                pending.append((start,middle,depth+1))
                del lengths
                guard.check()
                continue
            raise R.PairRefusal('Single-row dense stream scratch cap exceeded before neighbor materialization',spatial)
        del lengths
        guard.check()
        neighbors=tree.query_ball_point(query,r=20,p=2,eps=0,workers=1,return_sorted=True)
        flat=array('q')
        for local,indices in enumerate(neighbors):
            i=start+local
            for j in indices:
                if j>i and data['seq'][i]!=data['seq'][j]:
                    flat.append(i);flat.append(j)
        del neighbors
        pair=np.frombuffer(flat,dtype=np.int64).reshape(-1,2)
        processed+=len(pair)
        if processed>expected:raise Refusal('Streamed pairs exceed exact distinct count')
        _aggregate(pair,data,month,month_of_year,summary,endpoints)
        del pair,flat
        guard.check()
    if processed!=expected:raise Refusal('Streamed pairs differ from exact distinct count')
    for r in RADII:
        if summary[str(r)]['spatial_pairs']!=spatial[str(r)]['distinct_sequence']:
            raise Refusal('Streamed radius count differs from exact spatial count')
    endpoint_counts={str(r):{str(d):int(np.count_nonzero(endpoints[str(r)][str(d)])) for d in DAYS} for r in RADII}
    return spatial,summary,endpoint_counts,processed


def _cost(guard,readback=0):
    value=R._bulk_cost(guard,readback)
    return value


def _write_refusal(output,exc,state,source,identity,sha,admission_sha,limits,guard):
    diagnostic=dict(schema='national_repeat_stream_preflight_refusal/1',status='refused',reason=str(exc),
                    source=str(source.absolute()),output_dir=str(output.absolute()),source_identity=identity,
                    source_sha256=sha,expected_rows=state['rows'],admission_sha256=admission_sha,
                    code_sha256=R._sha(__file__),repeat_overlap_sha256=R._sha(R.__file__),
                    capture_availability_sha256=R._sha(A.__file__),schema_sha256=R._sha(S.__file__),
                    limits=vars(limits),eligible=state['eligible'],source_scope=state['source_rows'],
                    criteria=dict(sorted(state['criteria'].items())),
                    first_exclusion=dict(sorted(state['first_exclusion'].items())),
                    role_counts={name:dict(sorted(state[key].items())) for name,key in
                                 (('all','roles_all'),('source_scope','roles_source'),('eligible','roles_eligible'))},
                    spatial_unordered_pairs=exc.spatial,cost=_cost(guard))
    payload=(json.dumps(diagnostic,sort_keys=True,separators=(',',':'))+'\n').encode()
    if len(payload)>limits.max_output_bytes:raise Refusal('Refusal diagnostic output cap exceeded')
    output.mkdir(mode=0o700)
    tmp=output/'preflight_refusal.json.tmp'
    with tmp.open('xb') as handle:
        handle.write(payload);handle.flush();os.fsync(handle.fileno())
    os.replace(tmp,output/'preflight_refusal.json')


def run(source,expected_sha256,expected_rows,output_dir,admission,limits=Limits()):
    if not isinstance(limits,Limits):raise ValueError('Explicit stream Limits required')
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
        if parquet.metadata.num_rows!=expected_rows or parquet.metadata.num_row_groups<=0:raise Refusal('Exact footer rows/group count differs')
        names=parquet.schema_arrow.names
        if any(names.count(c)!=1 or str(parquet.schema_arrow.field(c).type)!=R.TYPES[c] for c in R.COLUMNS):
            raise Refusal('Projected primitive schema differs')
        for c in R.COLUMNS:
            i=parquet.schema_arrow.get_field_index(c)
            if parquet.metadata.schema.column(i).path!=c:raise Refusal('Nested/shifted projection refused')
        projected=sum(parquet.metadata.row_group(i).column(parquet.schema_arrow.get_field_index(c)).total_compressed_size
                      for i in range(parquet.metadata.num_row_groups) for c in R.COLUMNS)
        if st.st_size+reader.footer_bytes+projected>limits.max_read_bytes:raise Refusal('Hash plus projected pages exceed logical read cap')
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
        for batch in parquet.iter_batches(batch_size=R.BATCH_ROWS,columns=list(R.COLUMNS),use_threads=False):
            check();R._scan_batch(batch,state,guard,limits);check()
        if state['rows']!=expected_rows:raise Refusal('Complete global capture count differs')
        check()
        data=R._arrays(state['data']);state['data'].clear()
        try:
            spatial,pair_summary,endpoint_counts,processed=_stream_pairs(data,guard,limits)
        except R.PairRefusal as exc:
            check();_write_refusal(output_dir,exc,state,source,identity,digest.hexdigest(),admission_sha,limits,guard)
            raise
        sequence_keys=[None]*len(state['seq_codes'])
        for name,code in state['seq_codes'].items():sequence_keys[code]=name
        keys_bytes=(json.dumps(sequence_keys,ensure_ascii=False,separators=(',',':'))+'\n').encode()
        counts=dict(schema='national_mapillary_ch_repeat_stream/1',scope=SCOPE,
                    interpretation='Distinct-sequence recorded-metadata overlap only; exploratory, not independent visits or E2 inclusion',
                    source=str(source.absolute()),source_identity=identity,source_sha256=digest.hexdigest(),
                    admission_sha256=admission_sha,expected_rows=expected_rows,counted_rows=state['rows'],
                    projection=list(R.COLUMNS),batch_rows=R.BATCH_ROWS,query_rows=QUERY_ROWS,
                    projected_footer_compressed_bytes=projected,
                    eligibility=dict(total=state['rows'],source_scope=state['source_rows'],eligible=state['eligible'],
                                     outside_source=state['rows']-state['source_rows'],
                                     criteria=dict(sorted(state['criteria'].items())),
                                     first_exclusion=dict(sorted(state['first_exclusion'].items()))),
                    source_buckets=dict(sorted(state['sources'].items())),
                    role_counts={name:dict(sorted(state[key].items())) for name,key in
                                 (('all','roles_all'),('source_scope','roles_source'),('eligible','roles_eligible'))},
                    sequence_categories=len(sequence_keys),sequence_rule='nonblank trim; first capture-ID occurrence',
                    pairs=dict(universe='distinct_sequence_only',spatial_unordered_pairs=spatial,
                               processed_distinct_sequence_20m=processed,by_radius=pair_summary,
                               unique_participating_endpoints_time_at_least_days=endpoint_counts,
                               no_pair_bank=True),capsule=dict(file='eligible_metadata.npz',sequence_keys='sequence_keys.json',
                               arrays={'id':'int64','e':'float64','n':'float64','time':'int64','seq':'int32',
                                       'creator':'int64','track':'int8','dev':'int8'},
                               coordinate_system='EPSG:2056'),limits=vars(limits),cost=_cost(guard),
                    cost_scope='through stream aggregation, before output publication')
        summary=(json.dumps(counts,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        capsule_arrays=dict(id=data['id'],e=data['pos'][:,0],n=data['pos'][:,1],time=data['time'],
                            seq=data['seq'],creator=data['creator'],track=data['track'],dev=data['dev'])
        capsule_bound=sum(a.nbytes+512 for a in capsule_arrays.values())
        if capsule_bound+len(keys_bytes)+len(summary)+8192>limits.max_output_bytes:
            raise Refusal('Capsule and summary output cap exceeded before publication')
        if guard.hash_bytes+guard.parquet_bytes+capsule_bound>limits.max_read_bytes:
            raise Refusal('Combined source and capsule SHA readback cap exceeded before publication')
        check();output_dir.mkdir(mode=0o700)
        capsule_path=output_dir/'eligible_metadata.npz'
        with capsule_path.open('xb') as handle:
            np.savez(handle,**capsule_arrays);handle.flush();os.fsync(handle.fileno())
        keys_path=output_dir/'sequence_keys.json'
        with keys_path.open('xb') as handle:
            handle.write(keys_bytes);handle.flush();os.fsync(handle.fileno())
        summary_path=output_dir/'summary.json'
        with summary_path.open('xb') as handle:
            handle.write(summary);handle.flush();os.fsync(handle.fileno())
        readback=[0]
        capsule_sha=R._sha_output_capped(capsule_path,guard,readback)
        completion=dict(schema='national_mapillary_ch_repeat_stream_completion/1',
                        capsule_sha256=capsule_sha,capsule_bytes=capsule_path.stat().st_size,
                        sequence_keys_sha256=hashlib.sha256(keys_bytes).hexdigest(),sequence_keys_bytes=len(keys_bytes),
                        summary_sha256=hashlib.sha256(summary).hexdigest(),summary_bytes=len(summary),
                        cost=_cost(guard,readback[0]),cost_scope='through output SHA readback; marker publication follows')
        complete=(json.dumps(completion,sort_keys=True,separators=(',',':'))+'\n').encode()
        if len(complete)+capsule_path.stat().st_size+len(keys_bytes)+len(summary)>limits.max_output_bytes:
            raise Refusal('Final output cap exceeded')
        tmp=output_dir/'completion.json.tmp'
        with tmp.open('xb') as handle:
            handle.write(complete);handle.flush();os.fsync(handle.fileno())
        check();os.replace(tmp,output_dir/'completion.json')
        return counts
    finally:
        os.close(fd)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','expected_sha256','expected_rows','output_dir','admission'):
        p.add_argument('--'+name.replace('_','-'),required=True,type=int if name=='expected_rows' else str)
    for name,default in HARD.items():p.add_argument('--'+name.replace('_','-'),type=int,default=default)
    a=p.parse_args(argv)
    limits=Limits(**{name:getattr(a,name) for name in HARD})
    result=run(a.source,a.expected_sha256,a.expected_rows,a.output_dir,a.admission,limits)
    print(json.dumps(dict(output_dir=str(a.output_dir),counted_rows=result['counted_rows'],
                          eligible=result['eligibility']['eligible'],
                          processed_distinct_sequence_20m=result['pairs']['processed_distinct_sequence_20m'])))

if __name__=='__main__':main()
