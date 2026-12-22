#!/usr/bin/env python
"""Materialize full native Mapillary capture metadata with exact identity joins.

Metadata preparation only: no pair selection, image/embedding/code extraction, semantic
labels or claim of independent views. All selected manifest rows remain, including
missing/invalid census metadata and duplicate physical images. Use the shared RAM gate
for the production full run. --limit-native-rows is a separately receipted pilot.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO=Path(__file__).resolve().parents[2]
GP=REPO/'graph_pipeline'
GLOBAL=GP/'outputs_v2_7b/global_atom_landscape_20260923'
DEFAULT_OUT=GP/'outputs_v2_7b/landscape_content_separation_20260923/capture_metadata'
MANIFEST=GP/'outputs_v2_7b/manifest.parquet'
CENSUS=GP/'outputs/mapillary_offroad_census/census_images.parquet'
DECODE=GP/'outputs_v2_7b/landscape_signal_index_20260923/patch_decode_valid.npy'
SOURCES=['mapillary_expansion','mapillary_sequence']
EARLIEST_MS=946684800000
AS_OF_MS=1790207999999  # 2026-09-23 23:59:59.999 UTC, recorded fixed plausibility bound
BATCH=250000
MAN_COLS=['global_index','image_uid','source','mapillary_image_id','pano_id','capture_date',
 'camera_type','camera_make','camera_model','lv95_easting','lv95_northing','lat','lon','embedding_file',
 'row_index_in_file','sample_key','image_type','fov','crop_version']

def ident(p,hash_content=False):
    p=Path(p);st=p.stat();d=dict(path=str(p),bytes=st.st_size,mtime_ns=st.st_mtime_ns)
    if hash_content:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
        d['sha256']=h.hexdigest()
    return d

def atomic_json(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def atomic_parquet(p,t):
    tmp=p.with_suffix(p.suffix+'.tmp');pq.write_table(t,tmp,compression='zstd');tmp.replace(p)

def parse_ids(values):
    """Exact decimal ID parsing; malformed/overflowing/null IDs become unknown.

    Strings are never routed through float. Leading zeros are accepted as decimal
    notation and remain available in the original physical_image_id text column.
    """
    text=pc.cast(values,pa.string())
    digits=pc.fill_null(pc.match_substring_regex(text,r'^[0-9]+$'),False)
    stripped=pc.replace_substring_regex(text,r'^0+','')
    stripped=pc.if_else(pc.equal(stripped,''),'0',stripped)
    length=pc.utf8_length(stripped)
    bounded=pc.or_(pc.less(length,20),pc.and_(pc.equal(length,20),pc.less_equal(stripped,'18446744073709551615')))
    valid=pc.and_(digits,pc.fill_null(bounded,False))
    number=pc.cast(pc.if_else(valid,stripped,None),pa.uint64(),safe=True)
    valid=pc.and_(valid,pc.fill_null(pc.greater(number,pa.scalar(0,type=pa.uint64())),False))
    return pc.if_else(valid,number,None),valid

def validity(sequence,creator,heading,timestamp):
    seq=pc.and_(pc.is_valid(sequence),pc.fill_null(pc.not_equal(sequence,''),False))
    creator_valid=pc.and_(pc.is_valid(creator),pc.fill_null(pc.greater(creator,pa.scalar(0,type=creator.type)),False))
    heading_valid=pc.fill_null(pc.and_(pc.is_finite(heading),pc.and_(pc.greater_equal(heading,0),pc.less_equal(heading,360))),False)
    time_valid=pc.fill_null(pc.and_(pc.greater_equal(timestamp,EARLIEST_MS),pc.less_equal(timestamp,AS_OF_MS)),False)
    return dict(sequence_valid=seq,creator_valid=creator_valid,heading_valid=heading_valid,
      heading_zero=pc.and_(heading_valid,pc.fill_null(pc.or_(pc.equal(heading,0),pc.equal(heading,360)),False)),
      captured_at_valid=time_valid)

def exact_lookup(keys,sorted_ids):
    valid=pc.is_valid(keys).to_numpy(zero_copy_only=False)
    numeric=pc.fill_null(keys,0).to_numpy(zero_copy_only=False)
    pos=np.searchsorted(sorted_ids,numeric)
    found=valid&(pos<len(sorted_ids))
    valid_pos=np.flatnonzero(found)
    found[valid_pos]=sorted_ids[pos[valid_pos]]==numeric[valid_pos]
    return pa.array(pos,mask=~found,type=pa.int64()),found

def filtered_batches(columns,limit=0):
    offset=0;selected=0
    f=pq.ParquetFile(MANIFEST)
    for batch_id,batch in enumerate(f.iter_batches(batch_size=BATCH,columns=columns)):
        t=pa.Table.from_batches([batch]);n=len(t)
        if 'global_index' in columns:
            assert np.array_equal(t['global_index'].to_numpy(),np.arange(offset,offset+n,dtype=np.int64)),'manifest positional identity mismatch'
        offset+=n
        t=t.filter(pc.is_in(t['source'],value_set=pa.array(SOURCES)))
        if limit:t=t.slice(0,max(0,limit-selected))
        selected+=len(t)
        if len(t):yield batch_id,t
        if limit and selected>=limit:break

def census_lookup():
    c=pq.read_table(CENSUS,columns=['id','sequence_id','creator_id','captured_at','compass_angle'])
    # Preserve integer representation of provider IDs, including values >2**53.
    c=c.set_column(0,'id',pc.cast(c['id'],pa.uint64(),safe=True))
    order=pc.sort_indices(c,sort_keys=[('id','ascending')]);c=c.take(order).combine_chunks();del order
    ids=c['id'].to_numpy();assert not np.any(ids[1:]<=ids[:-1]),'Census physical IDs must be unique and sorted'
    assert c['id'].null_count==0 and np.all(ids>0)
    c=c.rename_columns(['census_physical_id','sequence_id','creator_id','captured_at_ms','compass_angle_deg'])
    return c,ids

def collect_membership(out,key,limit):
    receipt=out/'membership.done.json';target=out/'physical_counts.parquet'
    if receipt.exists():
        r=json.loads(receipt.read_text());assert r['input_key']==key
        assert ident(target,True)==r['output'];return pq.read_table(target),r['metrics']
    ids=[];uids=[];sources=Counter();total=0;invalid=0;nulluids=0
    for _,t in filtered_batches(['global_index','image_uid','source','mapillary_image_id'],limit):
        physical,valid=parse_ids(t['mapillary_image_id']);ids.append(physical);uids.append(t['image_uid'])
        total+=len(t);invalid+=len(t)-int(pc.sum(pc.cast(valid,pa.int64())).as_py())
        nulluids+=t['image_uid'].null_count
        vc=pc.value_counts(t['source'])
        for item in vc.to_pylist():sources[item['values']]+=item['counts']
    assert total>0,'No selected native rows'
    uid=pa.chunked_array([arr for ch in uids for arr in ch.chunks]);uniqueuids=pc.count_distinct(uid).as_py()
    assert nulluids==0 and uniqueuids==total,'Selected native image_uid must be unique and nonnull'
    del uid,uids
    chunks=[arr for ch in ids for arr in (ch.chunks if isinstance(ch,pa.ChunkedArray) else [ch])]
    values=pc.value_counts(pa.chunked_array(chunks));counts=pa.Table.from_arrays([values.field('values'),values.field('counts')],names=['physical_id_u64','manifest_row_count'])
    counts=counts.filter(pc.is_valid(counts['physical_id_u64'])).sort_by([('physical_id_u64','ascending')]).combine_chunks()
    v=counts['manifest_row_count'].to_numpy();metrics=dict(native_rows=total,unique_image_uids=int(uniqueuids),missing_image_uids=nulluids,
      invalid_physical_id_rows=invalid,unique_valid_physical_images=len(counts),duplicate_physical_images=int((v>1).sum()),
      rows_belonging_to_duplicate_physical_images=int(v[v>1].sum()),extra_rows_after_one_per_physical=int(np.maximum(v-1,0).sum()),
      native_source_counts=dict(sources))
    atomic_parquet(target,counts);atomic_json(receipt,dict(input_key=key,metrics=metrics,output=ident(target,True)))
    print('Membership:',json.dumps(metrics),flush=True)
    return counts,metrics

def transform(t,census,census_ids,physical_counts,sidecars):
    physical,physical_valid=parse_ids(t['mapillary_image_id']);pos,found=exact_lookup(physical,census_ids)
    joined=census.take(pos)
    # Confirm successful joins independently in Arrow, never infer missing = negative.
    eq=pc.fill_null(pc.equal(physical,joined['census_physical_id']),False).to_numpy()
    assert np.array_equal(found,eq)
    t=t.append_column('physical_image_id',pc.cast(t['mapillary_image_id'],pa.string()))
    t=t.append_column('physical_id_u64',physical).append_column('physical_id_valid',physical_valid)
    for name in joined.column_names:t=t.append_column(name,joined[name])
    t=t.append_column('census_matched',pa.array(found))
    flags=validity(joined['sequence_id'],joined['creator_id'],joined['compass_angle_deg'],joined['captured_at_ms'])
    for name,arr in flags.items():t=t.append_column(name,arr)
    heading=pc.if_else(flags['heading_valid'],pc.if_else(pc.equal(joined['compass_angle_deg'],360),0,joined['compass_angle_deg']),None)
    t=t.append_column('heading_normalized_deg',heading)
    cp,known=exact_lookup(physical,physical_counts['physical_id_u64'].to_numpy())
    assert np.array_equal(known,physical_valid.to_numpy())
    multiplicity=pc.fill_null(physical_counts['manifest_row_count'].take(cp),0)
    t=t.append_column('physical_manifest_row_count',multiplicity)
    t=t.append_column('duplicate_physical_image',pc.greater(multiplicity,1))
    gi=t['global_index'].to_numpy();stl,place,placeids,decode=sidecars
    t=t.append_column('stl_type',pa.array(stl[gi]))
    t=t.append_column('adaptive_cell_id',pa.array(placeids[place[gi]],type=pa.int64()))
    t=t.append_column('patch_decode_valid',pa.array(decode[gi]))
    coords=pc.and_(pc.is_finite(t['lv95_easting']),pc.is_finite(t['lv95_northing']))
    t=t.append_column('coordinates_valid',pc.fill_null(coords,False))
    return t

def counts_for(t):
    out=dict(rows=len(t),min_global_index=int(pc.min(t['global_index']).as_py()),max_global_index=int(pc.max(t['global_index']).as_py()))
    for name in ['physical_id_valid','census_matched','sequence_valid','creator_valid','heading_valid','heading_zero','captured_at_valid','duplicate_physical_image','patch_decode_valid','coordinates_valid']:
        out[name]=int(pc.sum(pc.cast(t[name],pa.int64())).as_py())
    out['nulls']={name:t[name].null_count for name in t.column_names}
    out['source_rows']={r['values']:r['counts'] for r in pc.value_counts(t['source']).to_pylist()}
    return out

def battery():
    checks=[]
    def yes(name,test):assert test,name;checks.append(name)
    text=pa.array(['9007199254740993','18446744073709551615','00012','0',None,'1.0','-1','18446744073709551616'])
    ids,valid=parse_ids(text)
    yes('exact uint64 above float precision and leading zero',ids.to_pylist()[:3]==[9007199254740993,18446744073709551615,12])
    yes('missing malformed zero and overflow remain invalid',valid.to_pylist()==[True,True,True,False,False,False,False,False])
    target=np.array([12,9007199254740993,18446744073709551615],np.uint64);pos,found=exact_lookup(ids,target)
    yes('exact join no float coercion or accidental missing match',pos.to_pylist()==[1,2,0,None,None,None,None,None])
    f=validity(pa.array(['s','',None,'t','u','v','w']),pa.array([1,0,None,3,4,5,6],type=pa.uint64()),
      pa.array([0.,360.,-1.,4294967296.,np.nan,359.,None]),pa.array([EARLIEST_MS,AS_OF_MS,0,AS_OF_MS+1,None,EARLIEST_MS-1,EARLIEST_MS+1],type=pa.int64()))
    yes('heading invalid sentinels and nonfinite preserved unknown',f['heading_valid'].to_pylist()==[True,True,False,False,False,True,False])
    yes('zero and 360 heading separately badged',f['heading_zero'].to_pylist()==[True,True,False,False,False,False,False])
    yes('timestamp plausibility bounds and missing',f['captured_at_valid'].to_pylist()==[True,True,False,False,False,False,True])
    yes('unknown sequence and creator not independence evidence',f['sequence_valid'].to_pylist()[:3]==[True,False,False] and f['creator_valid'].to_pylist()[:3]==[True,False,False])
    duplicates=pc.value_counts(pa.array([12,12,13],type=pa.uint64()))
    yes('duplicate physical image count retains rows',duplicates.field('counts').to_pylist()==[2,1])
    tiny=pa.Table.from_pydict(dict(global_index=[0,1,2],image_uid=['u0','u1','u2'],source=['mapillary_expansion']*3,
      mapillary_image_id=['12','12','17'],lv95_easting=[1.,2.,3.],lv95_northing=[1.,2.,3.]))
    census=pa.Table.from_pydict(dict(census_physical_id=pa.array([12],type=pa.uint64()),sequence_id=['seq'],creator_id=pa.array([8],type=pa.uint64()),captured_at_ms=[EARLIEST_MS+1],compass_angle_deg=[10.]))
    physical=pa.Table.from_pydict(dict(physical_id_u64=pa.array([12,17],type=pa.uint64()),manifest_row_count=[2,1]))
    joined=transform(tiny,census,np.array([12],np.uint64),physical,(np.array([1,2,3],np.uint8),np.array([0,1,2]),np.array([2**60+1,2**60+2,2**60+3],np.int64),np.array([True,False,True])))
    yes('join cardinality duplicate rows and unknown census retained',len(joined)==3 and joined['census_matched'].to_pylist()==[True,True,False] and joined['duplicate_physical_image'].to_pylist()==[True,True,False])
    yes('int64 adaptive cells and decode flags exact',joined['adaptive_cell_id'].to_pylist()==[2**60+1,2**60+2,2**60+3] and joined['patch_decode_valid'].to_pylist()==[True,False,True])
    yes('missing census metadata stays null',joined['sequence_id'].to_pylist()==['seq','seq',None])
    return dict(status='PASS',checks=len(checks),tests=checks,code=ident(__file__,True))

def run(out,limit):
    out.mkdir(parents=True,exist_ok=True);(out/'parts').mkdir(exist_ok=True);start=time.time()
    inputs=[ident(p,h) for p,h in [(MANIFEST,False),(CENSUS,False),(GLOBAL/'stl.npy',True),(GLOBAL/'place.npy',True),
      (GLOBAL/'place_ids.npy',True),(DECODE,True),(GLOBAL/'complete.json',True),(__file__,True)]]
    config=dict(inputs=inputs,native_sources=SOURCES,limit_native_rows=limit,manifest_batch_size=BATCH,
                earliest_captured_at_ms=EARLIEST_MS,as_of_captured_at_ms=AS_OF_MS)
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();complete=out/'complete.json'
    if complete.exists():
        old=json.loads(complete.read_text());assert old['input_key']==key,'Input drift: use separate output generation'
        for p in old['outputs']:assert ident(p['path'],True)==p,'Output drift'
        print('Already complete',out);return
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config,'Input/config drift'
    else:atomic_json(out/'config.json',config)
    atomic_json(out/'certificate.json',battery())
    physical,member=collect_membership(out,key,limit)
    census,census_ids=census_lookup()
    sidecars=tuple(np.load(p,mmap_mode='r') for p in [GLOBAL/'stl.npy',GLOBAL/'place.npy',GLOBAL/'place_ids.npy',DECODE])
    assert len(sidecars[0])==len(sidecars[1])==len(sidecars[3])==pq.ParquetFile(MANIFEST).metadata.num_rows
    parts=[];stats=[]
    for batch_id,t in filtered_batches(MAN_COLS,limit):
        part=out/'parts'/f'batch-{batch_id:04d}.parquet';receipt=part.with_suffix('.done.json')
        if receipt.exists():
            old=json.loads(receipt.read_text());assert old['input_key']==key and old['batch_id']==batch_id
            assert ident(part,True)==old['output'];s=old['metrics']
            assert s['rows']==len(t) and s['min_global_index']==int(pc.min(t['global_index']).as_py()) and s['max_global_index']==int(pc.max(t['global_index']).as_py())
        else:
            joined=transform(t,census,census_ids,physical,sidecars);s=counts_for(joined)
            atomic_parquet(part,joined);atomic_json(receipt,dict(input_key=key,batch_id=batch_id,metrics=s,output=ident(part,True)))
            print(f'Checkpoint {batch_id}: {len(t):,} rows; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.2f} GiB',flush=True)
        parts.append(part);stats.append(s)
    assert sum(s['rows'] for s in stats)==member['native_rows']
    dest=out/'frames.parquet';tmp=dest.with_suffix('.parquet.tmp');writer=None
    for part in parts:
        t=pq.read_table(part)
        if writer is None:writer=pq.ParquetWriter(tmp,t.schema,compression='zstd')
        writer.write_table(t)
    writer.close();tmp.replace(dest)
    assert pq.ParquetFile(dest).metadata.num_rows==member['native_rows']
    # Exact final cardinalities from projected columns, not approximate sketches.
    seq=pq.read_table(dest,columns=['sequence_id','creator_id','image_uid'])
    uniqueuids=int(pc.count_distinct(seq['image_uid']).as_py());assert uniqueuids==member['native_rows']
    metrics={name:sum(s[name] for s in stats) for name in stats[0] if name not in ['nulls','source_rows','min_global_index','max_global_index']}
    nulls={name:sum(s['nulls'][name] for s in stats) for name in stats[0]['nulls']}
    for p in inputs:assert ident(p['path'],'sha256' in p)==p,'Inputs changed during run'
    report=dict(scope='Full native Mapillary metadata' if not limit else 'Pilot: first selected native manifest rows',
      independent_view_claim=False,input_key=key,membership=member,metrics=metrics,null_counts=nulls,
      unique_sequence_values=int(pc.count_distinct(seq['sequence_id']).as_py()),unique_creator_values=int(pc.count_distinct(seq['creator_id']).as_py()),
      final_unique_image_uids=uniqueuids,census_rows=len(census),parts=len(parts),
      code_checks=battery()['checks'],peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
      elapsed_seconds=time.time()-start,software=dict(numpy=np.__version__,pyarrow=pa.__version__),
      qualifications=['All selected manifest rows retained, including decode failures and census misses.',
       'Duplicate physical images retained and flagged; they are not independent captures.',
       'Sequence/creator are provider identifiers, not validated physical equipment identities.',
       'Heading outside [0,360] or nonfinite is invalid; zero/360 retained with a separate ambiguity badge.',
       'Capture time validity is a recorded plausibility range, not evidence of distinct independent visits.',
       'STL and adaptive place are contextual sidecars, not labels of photograph content.',
       'No near-view pairs or landscape scores are selected by this preparation.'])
    atomic_json(out/'summary.json',report)
    atomic_json(complete,dict(input_key=key,outputs=[ident(p,True) for p in [dest,out/'physical_counts.parquet',out/'summary.json',out/'certificate.json',out/'config.json']]))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--limit-native-rows',type=int,default=0);ap.add_argument('--test',action='store_true');a=ap.parse_args()
    if a.test:print(json.dumps(battery(),indent=2))
    else:
        assert a.limit_native_rows>=0
        run(a.out,a.limit_native_rows)
