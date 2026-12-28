"""Bounded, outcome-blind support census from a completed metadata capsule.

All radii, time gaps and grid cells are exploratory diagnostics, not E2 rules.
The interval test concerns only captures retained in the capsule; it does not
establish complete campaigns, independent visits, or separated places.
"""
from __future__ import annotations

from array import array
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from graph_pipeline.explanatory_axes.multilevel import schema as S
from . import capture_availability as A
from . import repeat_overlap as R
from . import repeat_stream as T

SCOPE='national_mapillary_ch_shared_recorded_sequence_support'
HARD=dict(max_wall_seconds=180,max_cpu_seconds=60,max_rss_bytes=1<<30,
          max_read_bytes=128<<20,max_output_bytes=16<<20,max_scratch_bytes=128<<20,
          max_processed_pairs=8_000_000,max_candidate_edges=50_000)
QUERY_ROWS=4096
FIELDS={'id':np.dtype('int64'),'e':np.dtype('float64'),'n':np.dtype('float64'),
        'time':np.dtype('int64'),'seq':np.dtype('int32'),'creator':np.dtype('int64'),
        'track':np.dtype('int8'),'dev':np.dtype('int8')}
EDGE_DTYPE=np.dtype([('id_a','<i8'),('id_b','<i8'),('distance_m','<f8'),
                     ('seq_a','<i4'),('seq_b','<i4'),('creator_id','<i8'),
                     ('track_a','i1'),('track_b','i1'),('dev_a','i1'),('dev_b','i1')])
GROUP_DTYPE=np.dtype([('seq_a','<i4'),('seq_b','<i4'),('edges_by_radius','<i4',(3,)),
                      ('devboth_by_radius','<i4',(3,)),('unique_a','<i4'),('unique_b','<i4'),
                      ('unique_creators','<i4'),('a_grid_cells','<i4'),
                      ('track_all','<i4',(25,)),('track_devboth','<i4',(25,)),
                      ('development_all','<i4',(9,))])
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
    max_candidate_edges:int=HARD['max_candidate_edges']
    def __post_init__(self):
        for name,cap in HARD.items():
            x=getattr(self,name)
            if type(x) is not int or not 0<x<=cap:raise ValueError(f'{name} outside hard ceiling')

def _sha_bytes(blob):return hashlib.sha256(blob).hexdigest()

def _read_bound(path,guard,expected_size=None,expected_sha=None):
    path=Path(path)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):raise Refusal('Input must be a regular file')
        identity=A._identity(st)
        if expected_size is not None and st.st_size!=expected_size:raise Refusal('Input byte size differs from completion')
        if st.st_size>guard.caps.max_read_bytes:raise Refusal('Input exceeds read cap')
        out=bytearray()
        for offset in range(0,st.st_size,1<<20):
            size=min(1<<20,st.st_size-offset)
            guard.charge(size,'hash')
            block=os.pread(fd,size,offset)
            if len(block)!=size:raise Refusal('Input shortened during read')
            out.extend(block)
        if A._identity(os.fstat(fd))!=identity or A._identity(os.stat(path,follow_symlinks=False))!=identity:
            raise Refusal('Input identity drift during read')
        blob=bytes(out)
        if expected_sha is not None and _sha_bytes(blob)!=expected_sha:raise Refusal('Input SHA-256 differs from completion')
        return blob,identity
    finally:os.close(fd)

def _check_identity(path,identity):
    if A._identity(os.stat(path,follow_symlinks=False))!=identity:raise Refusal('Input identity drift before publication')

def _admission(path,input_dir,output_dir,limits,expected_capsule_sha,expected_keys_sha,expected_completion_sha,expected_rows,guard):
    if Path(path).stat().st_size>16<<10:raise Refusal('Admission too large')
    code_files=dict(code_sha256=Path(__file__),repeat_stream_sha256=Path(T.__file__),
                    repeat_overlap_sha256=Path(R.__file__),capture_availability_sha256=Path(A.__file__),
                    schema_sha256=Path(S.__file__))
    code_identity={};code_hash={}
    for name,code_path in code_files.items():
        blob,identity=_read_bound(code_path,guard)
        code_hash[name]=_sha_bytes(blob);code_identity[code_path]=identity
    expected=dict(approved=True,scope=SCOPE,input_dir=str(input_dir.absolute()),
                  output_dir=str(output_dir.absolute()),expected_capsule_sha256=expected_capsule_sha,
                  expected_sequence_keys_sha256=expected_keys_sha,
                  expected_completion_sha256=expected_completion_sha,expected_rows=expected_rows,
                  limits=vars(limits),**code_hash)
    raw,identity=_read_bound(path,guard)
    if json.loads(raw)!=expected:raise Refusal('Exact shared-support admission binding differs')
    return _sha_bytes(raw),identity,code_identity

def _decode(capsule_blob,keys_blob,completion,expected_rows):
    with zipfile.ZipFile(io.BytesIO(capsule_blob)) as archive:
        members=archive.infolist()
        if len(members)!=len(FIELDS) or {z.filename for z in members}!={k+'.npy' for k in FIELDS}:
            raise Refusal('Capsule members differ')
        if any(z.compress_type!=zipfile.ZIP_STORED or z.file_size!=z.compress_size or z.flag_bits&1 for z in members):
            raise Refusal('Capsule requires uncompressed unencrypted arrays')
        if sum(z.file_size for z in members)>len(capsule_blob):raise Refusal('Capsule logical sizes exceed file')
    keys=json.loads(keys_blob)
    if not isinstance(keys,list) or any(not isinstance(x,str) or not x or x!=x.strip() for x in keys) or len(set(keys))!=len(keys):
        raise Refusal('Sequence keys invalid')
    with np.load(io.BytesIO(capsule_blob),allow_pickle=False) as capsule:
        if set(capsule.files)!=set(FIELDS):raise Refusal('Capsule arrays differ')
        data={k:capsule[k] for k in FIELDS}
    n=len(data['id'])
    if n!=expected_rows:raise Refusal('Eligible row count differs from admission')
    for name,arr in data.items():
        if arr.dtype!=FIELDS[name] or arr.ndim!=1 or len(arr)!=n:raise Refusal(f'Capsule {name} primitive shape/type differs')
    if n:
        if data['id'][0]<0 or np.any(data['id'][1:]<=data['id'][:-1]):raise Refusal('Capture IDs not strictly increasing')
        if not np.isfinite(data['e']).all() or not np.isfinite(data['n']).all():raise Refusal('Nonfinite coordinates')
        if np.any((data['time']<R.EARLIEST_MS)|(data['time']>R.AS_OF_MS)):raise Refusal('Timestamp outside producer bounds')
        if not keys or np.any((data['seq']<0)|(data['seq']>=len(keys))):raise Refusal('Sequence code invalid')
        if np.any((data['creator']<=0)&(data['creator']!=-1)):raise Refusal('Creator sentinel invalid')
        if np.any((data['track']<0)|(data['track']>4)):raise Refusal('Track code invalid')
        if np.any((data['dev']<0)|(data['dev']>2)):raise Refusal('Development code invalid')
    codes,first=np.unique(data['seq'],return_index=True)
    if len(keys)!=len(codes) or not np.array_equal(codes,np.arange(len(keys),dtype=np.int32)):
        raise Refusal('Sequence key coverage differs')
    if len(first)>1 and np.any(first[1:]<=first[:-1]):
        raise Refusal('Sequence code order differs from producer first-occurrence rule')
    return data,keys

def _empty_counts():
    return {str(r):dict(spatial_distinct=0,excluded_overlap=0,excluded_under_365_days=0,
                         excluded_creator=0,excluded_month=0,candidate_all_roles=0,
                         candidate_development_true_at_both=0,track_pairs_all={},
                         track_pairs_development_true_at_both={},development_pairs={}) for r in R.RADII}

def _cost(guard,readback=0):
    result=guard.cost()
    result['input_validation_read_bytes']=result.pop('full_hash_bytes')
    result.pop('parquet_logical_read_bytes')
    result['output_sha_readback_bytes']=readback
    result['combined_bulk_read_bytes']=result['input_validation_read_bytes']+readback
    result['combined_bulk_read_definition']='admission plus capsule/keys/completion validation reads plus output SHA readback'
    return result

def _candidate_stage(data,keys,guard,limits):
    n=len(data['id']);pos=np.column_stack((data['e'],data['n']))
    seq=data['seq'];time=data['time']
    mins=np.full(len(keys),np.iinfo(np.int64).max,dtype=np.int64)
    maxs=np.full(len(keys),np.iinfo(np.int64).min,dtype=np.int64)
    np.minimum.at(mins,seq,time);np.maximum.at(maxs,seq,time)
    months=time.astype('datetime64[ms]').astype('datetime64[M]').astype(np.int64)%12
    persistent=pos.nbytes+mins.nbytes+maxs.nbytes+months.nbytes
    if persistent>limits.max_scratch_bytes:raise Refusal('Persistent pair-stage scratch cap exceeded')
    tree=cKDTree(pos,balanced_tree=True,compact_nodes=True) if n>=2 else None
    spatial=R._spatial_counts(tree,{'id':data['id'],'pos':pos,'seq':seq},guard)
    expected=spatial['20']['distinct_sequence']
    if expected>limits.max_processed_pairs:raise Refusal('Distinct spatial pair ceiling exceeded before enumeration')
    counts=_empty_counts();edges=[];groups={};processed=0
    pending=list(reversed([(a,min(a+QUERY_ROWS,n),0) for a in range(0,n,QUERY_ROWS)]))
    while pending:
        start,stop,depth=pending.pop()
        retained_scratch=len(edges)*256+len(groups)*2048
        if persistent+retained_scratch>limits.max_scratch_bytes:
            raise Refusal('Retained candidate/group scratch estimate exceeds cap')
        lengths=tree.query_ball_point(pos[start:stop],r=20,p=2,eps=0,workers=1,return_length=True)
        estimate=persistent+retained_scratch+int(np.sum(lengths,dtype=np.int64))*96+(stop-start)*128
        if estimate>limits.max_scratch_bytes:
            if stop-start>1 and depth<12:
                mid=(start+stop)//2;pending.extend(((mid,stop,depth+1),(start,mid,depth+1)))
                guard.check();continue
            raise Refusal('Single-row dense scratch cap exceeded before neighbors')
        guard.check()
        neighbors=tree.query_ball_point(pos[start:stop],r=20,p=2,eps=0,workers=1,return_sorted=True)
        flat=array('q')
        for offset,js in enumerate(neighbors):
            i=start+offset
            for j in js:
                if j>i and seq[i]!=seq[j]:flat.append(i);flat.append(j)
        pair=np.frombuffer(flat,dtype=np.int64).reshape(-1,2)
        processed+=len(pair)
        if processed>expected:raise Refusal('Enumerated distinct pairs exceed exact preflight')
        if len(pair):
            ii,jj=pair[:,0],pair[:,1]
            distance=np.hypot(pos[ii,0]-pos[jj,0],pos[ii,1]-pos[jj,1])
            nonoverlap=(maxs[seq[ii]]<mins[seq[jj]])|(maxs[seq[jj]]<mins[seq[ii]])
            gap=np.abs(time[ii]-time[jj])>=365*R.DAY_MS
            same_creator=(data['creator'][ii]>0)&(data['creator'][ii]==data['creator'][jj])
            same_month=months[ii]==months[jj]
            candidate=nonoverlap&gap&same_creator&same_month
            bothdev=(data['dev'][ii]==1)&(data['dev'][jj]==1)
            track_code=data['track'][ii].astype(np.int16)*5+data['track'][jj]
            dev_code=data['dev'][ii].astype(np.int16)*3+data['dev'][jj]
            labels=list(S.CAPTURE_TRACK)+['invalid']
            for radius in R.RADII:
                near=distance<=radius;bucket=counts[str(radius)]
                bucket['spatial_distinct']+=int(np.count_nonzero(near))
                bucket['excluded_overlap']+=int(np.count_nonzero(near&~nonoverlap))
                bucket['excluded_under_365_days']+=int(np.count_nonzero(near&nonoverlap&~gap))
                bucket['excluded_creator']+=int(np.count_nonzero(near&nonoverlap&gap&~same_creator))
                bucket['excluded_month']+=int(np.count_nonzero(near&nonoverlap&gap&same_creator&~same_month))
                selected=near&candidate
                bucket['candidate_all_roles']+=int(np.count_nonzero(selected))
                bucket['candidate_development_true_at_both']+=int(np.count_nonzero(selected&bothdev))
                for codes,mask,target,width,names in (
                        (track_code,selected,bucket['track_pairs_all'],5,labels),
                        (track_code,selected&bothdev,bucket['track_pairs_development_true_at_both'],5,labels),
                        (dev_code,selected,bucket['development_pairs'],3,['false','true','null'])):
                    for code,amount in enumerate(np.bincount(codes[mask],minlength=width*width)):
                        if amount:
                            name=names[code//width]+'|'+names[code%width]
                            target[name]=target.get(name,0)+int(amount)
            selected_indices=np.flatnonzero(candidate)
            if len(edges)+len(selected_indices)>limits.max_candidate_edges:
                raise Refusal('Candidate edge ceiling exceeded before retention')
            for index in selected_indices:
                i=int(ii[index]);j=int(jj[index]);dist=float(distance[index])
                a,b=(i,j) if maxs[seq[i]]<mins[seq[j]] else (j,i)
                both_development=bool(bothdev[index])
                edges.append((int(data['id'][a]),int(data['id'][b]),dist,int(seq[a]),int(seq[b]),
                              int(data['creator'][a]),int(data['track'][a]),int(data['track'][b]),
                              int(data['dev'][a]),int(data['dev'][b])))
                key=(int(seq[a]),int(seq[b]))
                group=groups.setdefault(key,dict(radius=[0,0,0],devradius=[0,0,0],a=set(),b=set(),
                                                 creator=set(),grid=set(),track=np.zeros(25,np.int32),
                                                 trackdev=np.zeros(25,np.int32),dev=np.zeros(9,np.int32)))
                group['a'].add(int(data['id'][a]));group['b'].add(int(data['id'][b]))
                group['creator'].add(int(data['creator'][a]))
                group['grid'].add((int(np.floor(pos[a,0]/50)),int(np.floor(pos[a,1]/50))))
                tc=int(data['track'][a])*5+int(data['track'][b]);dc=int(data['dev'][a])*3+int(data['dev'][b])
                group['track'][tc]+=1;group['dev'][dc]+=1
                if both_development:group['trackdev'][tc]+=1
                for k,r in enumerate(R.RADII):
                    if dist<=r:
                        group['radius'][k]+=1
                        if both_development:group['devradius'][k]+=1
            if persistent+len(edges)*256+len(groups)*2048>limits.max_scratch_bytes:
                raise Refusal('Retained candidate/group scratch estimate exceeds cap')
        guard.check()
    if processed!=expected:raise Refusal('Enumerated distinct pairs differ from exact preflight')
    for r in R.RADII:
        if counts[str(r)]['spatial_distinct']!=spatial[str(r)]['distinct_sequence']:
            raise Refusal('Radius spatial count differs from exact preflight')
    edge_array=np.array(edges,dtype=EDGE_DTYPE)
    if len(edge_array):edge_array.sort(order=['seq_a','seq_b','id_a','id_b'])
    group_array=np.empty(len(groups),dtype=GROUP_DTYPE)
    for ix,(key,g) in enumerate(sorted(groups.items())):
        group_array[ix]=(key[0],key[1],g['radius'],g['devradius'],len(g['a']),len(g['b']),
                         len(g['creator']),len(g['grid']),g['track'],g['trackdev'],g['dev'])
    return edge_array,group_array,counts,spatial,processed

def run(input_dir,output_dir,admission,expected_capsule_sha256,expected_sequence_keys_sha256,
        expected_completion_sha256,expected_rows,limits=Limits()):
    input_dir=Path(input_dir);output_dir=Path(output_dir)
    if output_dir.exists() or not output_dir.parent.is_dir():raise Refusal('Output must be a new directory')
    if input_dir.resolve()==output_dir.resolve():raise Refusal('Input and output differ')
    if type(expected_rows) is not int or expected_rows<0:raise ValueError('Exact nonnegative eligible rows required')
    for value in (expected_capsule_sha256,expected_sequence_keys_sha256,expected_completion_sha256):
        if len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Lowercase input SHA-256 required')
    guard=A.Guard(limits)
    admission_sha,admission_id,code_identity=_admission(admission,input_dir,output_dir,limits,expected_capsule_sha256,
                                                       expected_sequence_keys_sha256,expected_completion_sha256,expected_rows,guard)
    completion_blob,completion_id=_read_bound(input_dir/'completion.json',guard,expected_sha=expected_completion_sha256)
    completion=json.loads(completion_blob)
    if completion.get('schema')!='national_mapillary_ch_repeat_stream_completion/1':raise Refusal('Incomplete or wrong producer')
    if completion.get('capsule_sha256')!=expected_capsule_sha256 or completion.get('sequence_keys_sha256')!=expected_sequence_keys_sha256:
        raise Refusal('Admission producer input SHA differs')
    for name in ('capsule_bytes','sequence_keys_bytes'):
        if type(completion.get(name)) is not int or completion[name]<0:raise Refusal('Producer byte count invalid')
    capsule_blob,capsule_id=_read_bound(input_dir/'eligible_metadata.npz',guard,
                                        completion['capsule_bytes'],completion['capsule_sha256'])
    keys_blob,keys_id=_read_bound(input_dir/'sequence_keys.json',guard,
                                  completion['sequence_keys_bytes'],completion['sequence_keys_sha256'])
    data,keys=_decode(capsule_blob,keys_blob,completion,expected_rows)
    del capsule_blob
    edges,groups,counts,spatial,processed=_candidate_stage(data,keys,guard,limits)
    summary=dict(schema='national_shared_recorded_sequence_support/1',scope=SCOPE,
                 interpretation='Recorded-catalog interval and route-overlap support only; no independent visits or E2 selection',
                 input_dir=str(input_dir.absolute()),capsule_sha256=expected_capsule_sha256,
                 producer_completion_sha256=_sha_bytes(completion_blob),sequence_keys_sha256=_sha_bytes(keys_blob),
                 admission_sha256=admission_sha,eligible_rows=expected_rows,sequence_categories=len(keys),
                 interval_rule='strictly nonoverlapping min/max timestamps among retained capsule captures only',
                 candidate_rule='distinct sequences; within 20m; >=365 days; same positive creator; same month of year; nonoverlapping retained intervals',
                 grid_rule='A endpoint floor(E/50),floor(N/50) in EPSG:2056; support indicator only',
                 spatial_unordered_pairs=spatial,processed_distinct_20m=processed,
                 by_radius=counts,candidate_edges=len(edges),sequence_pair_groups=len(groups),
                 creator_groups=len(set(int(x) for x in edges['creator_id'])),
                 unique_endpoints_a=len(set(int(x) for x in edges['id_a'])),
                 unique_endpoints_b=len(set(int(x) for x in edges['id_b'])),
                 limits=vars(limits),cost=_cost(guard),cost_scope='before output publication')
    body=(json.dumps(summary,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    bound=edges.nbytes+groups.nbytes+len(body)+4096
    if bound>limits.max_output_bytes:raise Refusal('Prepublication output cap exceeded')
    if guard.hash_bytes+bound>limits.max_read_bytes:raise Refusal('Input and output readback cap exceeded')
    for path,identity in ((Path(admission),admission_id),(input_dir/'completion.json',completion_id),(input_dir/'eligible_metadata.npz',capsule_id),
                          (input_dir/'sequence_keys.json',keys_id)):_check_identity(path,identity)
    for path,identity in code_identity.items():_check_identity(path,identity)
    guard.check();output_dir.mkdir(mode=0o700)
    for name,arr in (('candidate_edges.npy',edges),('sequence_pair_groups.npy',groups)):
        with (output_dir/name).open('xb') as handle:np.save(handle,arr,allow_pickle=False);handle.flush();os.fsync(handle.fileno())
    with (output_dir/'summary.json').open('xb') as handle:handle.write(body);handle.flush();os.fsync(handle.fileno())
    readback=[0]
    hashes={name:R._sha_output_capped(output_dir/name,guard,readback) for name in
            ('candidate_edges.npy','sequence_pair_groups.npy','summary.json')}
    output_bytes=sum((output_dir/name).stat().st_size for name in hashes)
    marker=dict(schema='national_shared_recorded_sequence_support_completion/1',
                input_completion_sha256=_sha_bytes(completion_blob),capsule_sha256=expected_capsule_sha256,
                sequence_keys_sha256=_sha_bytes(keys_blob),admission_sha256=admission_sha,
                output_sha256=hashes,output_bytes=output_bytes,
                cost=_cost(guard,readback[0]))
    marker_blob=(json.dumps(marker,sort_keys=True,separators=(',',':'))+'\n').encode()
    if output_bytes+len(marker_blob)>limits.max_output_bytes:raise Refusal('Final output cap exceeded')
    for path,identity in ((Path(admission),admission_id),(input_dir/'completion.json',completion_id),(input_dir/'eligible_metadata.npz',capsule_id),
                          (input_dir/'sequence_keys.json',keys_id)):_check_identity(path,identity)
    for path,identity in code_identity.items():_check_identity(path,identity)
    with (output_dir/'completion.json.tmp').open('xb') as handle:
        handle.write(marker_blob);handle.flush();os.fsync(handle.fileno())
    guard.check();os.replace(output_dir/'completion.json.tmp',output_dir/'completion.json')
    return summary

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input_dir','output_dir','admission','expected_capsule_sha256',
                 'expected_sequence_keys_sha256','expected_completion_sha256','expected_rows'):
        parser.add_argument('--'+name.replace('_','-'),required=True,type=int if name=='expected_rows' else str)
    for name,value in HARD.items():parser.add_argument('--'+name.replace('_','-'),type=int,default=value)
    a=parser.parse_args(argv)
    limits=Limits(**{name:getattr(a,name) for name in HARD})
    result=run(a.input_dir,a.output_dir,a.admission,a.expected_capsule_sha256,
               a.expected_sequence_keys_sha256,a.expected_completion_sha256,a.expected_rows,limits)
    print(json.dumps(dict(candidate_edges=result['candidate_edges'],sequence_pair_groups=result['sequence_pair_groups'])))

if __name__=='__main__':main()
