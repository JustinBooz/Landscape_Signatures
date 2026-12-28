"""Candidate-only capture/view/native-manifest identity qualification.

Only an explicit, exact root admission can run the source scans. No encoder values,
images, outcomes, or original Parquet row groups are touched by ``--forecast``.
Native ``global_index`` is an index *within that bank*, never a cross-bank key.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from graph_pipeline.explanatory_axes.multilevel import schema as S
from scripts.landscape_qualification.national import capture_availability as A
from scripts.landscape_qualification.national import repeat_shared_support as U

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / 'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
INVENTORY = STAGE / 'receipts/inventory.done.json'
PARTITIONS = STAGE / 'receipts/partitions.done.json'
ORIGINAL = ROOT / 'graph_pipeline/outputs_v2_vitl/manifest.parquet'
BANK_INVENTORY = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_scene_bank_bindings_20261228/inventory.json')
SHARED = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_repeat_overlap_20261228/shared_support_actual_v1_operation/run')
BANKS = ('7b', 'aim', 'vjepa2')
SOURCE_COLUMNS = {
    'captures': ('capture_id','n_rows','n_canonical_views','n_supported_views','capture_supported','group_id','capture_track','development_only','dev_sample'),
    'rows': ('global_index','capture_id','view_slot','row_role','retained_bits','zero_code_bits','usable_bits','n_usable','support_status'),
    'views': ('global_index','capture_id','group_id','capture_track','n_usable','usable_bits','view_in_capture','n_views_capture','development_only','dev_sample'),
    'original': ('global_index','image_uid','sample_key','source','image_type','suffix','fov','fov_variant','camera_type','camera_make','camera_model','pano_id','mapillary_image_id','capture_date'),
    'bank': ('global_index','image_uid','embedding_file','file_index','row_index_in_file'),
}
# Bounds proposed for an *admitted* actual run, not permission to execute one.
HARD = dict(max_wall_seconds=1800,max_cpu_seconds=900,max_rss_bytes=4<<30,
            max_read_bytes=16<<30,max_output_bytes=64<<20,max_batch_bytes=64<<20)
BATCH_ROWS = 32768


def require(ok, reason):
    if not ok:
        raise A.Refusal(reason)


def sha256(path, guard=None):
    """Pinned, identity-checked whole-file SHA; meter every byte when guarded."""
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd);identity=A._identity(s)
        require(stat.S_ISREG(s.st_mode),'hash input nonregular')
        h=hashlib.sha256()
        for offset in range(0,s.st_size,1<<20):
            size=min(1<<20,s.st_size-offset)
            if guard:guard.charge(size,'hash')
            block=os.pread(fd,size,offset)
            require(len(block)==size,'hash input shortened')
            h.update(block)
        require(A._identity(os.fstat(fd))==identity and
                A._identity(Path(path).stat(follow_symlinks=False))==identity,
                'hash input identity changed')
        return h.hexdigest()
    finally:os.close(fd)


def exact_int(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f'{name} must be exact integer >= {minimum}')
    return value


def _bit_count(value):
    exact_int(value,'usable_bits')
    require(value < 1<<64,'usable_bits outside uint64')
    return value.bit_count()


def join_generated(captures, rows, views, originals, bank_rows):
    """Independent, small-record oracle path; records are plain Python dictionaries.

    ``rows`` contains *all* archive rows for candidate captures, including masked
    and duplicate exports. ``views`` contains their population-supported canonical
    views. ``originals`` is looked up by its own global_index; each bank by UID.
    """
    cap_ids=set(captures)
    require(bool(cap_ids),'no candidate captures')
    for cid,cap in captures.items():
        exact_int(cid,'capture_id')
        require(cap.get('capture_id')==cid,'capture identity conflict')
        for k in ('n_rows','n_canonical_views','n_supported_views'):
            exact_int(cap.get(k),k)
        require(cap['n_rows']>=cap['n_canonical_views']>=cap['n_supported_views']>0,
                'capture support cardinality conflict')
        require(cap.get('capture_supported') is True,'unsupported candidate capture')
        exact_int(cap.get('group_id'),'group_id')
        require(type(cap.get('capture_track')) is int and 0<=cap['capture_track']<4,'capture track invalid')
        require(type(cap.get('development_only')) is bool and type(cap.get('dev_sample')) is bool,'capture flags invalid')
    by_cap=defaultdict(list); by_gi={}
    for row in rows:
        cid=row.get('capture_id');gi=row.get('global_index')
        require(cid in cap_ids,'extra row capture')
        exact_int(gi,'row global_index')
        require(gi not in by_gi,'duplicate row global_index')
        role=row.get('row_role');status=row.get('support_status')
        require(type(role) is int and role in (0,1),'row role invalid')
        require(type(status) is int and 0<=status<len(S.SUPPORT_STATUS),'support status invalid')
        retained=row.get('retained_bits');zero=row.get('zero_code_bits');usable=row.get('usable_bits')
        _bit_count(retained);_bit_count(zero);n=_bit_count(usable)
        require(zero&~retained==0 and usable==retained&~zero,'row support bit identity conflict')
        require(row.get('n_usable')==n,'row usable count conflict')
        # The producer overwrites status with no_patch_data when all invalid
        # bits are set; that status can coexist with positive usable bits.
        require(status!=S.SUPPORT_CODE['supported'] or n>0,'supported row has no usable cells')
        require(isinstance(row.get('view_slot'),str) and row['view_slot'],'view slot missing')
        by_cap[cid].append(row);by_gi[gi]=row
    for cid,cap in captures.items():
        rr=by_cap[cid]
        require(len(rr)==cap['n_rows'],'candidate archive-row accounting conflict')
        require(sum(r['row_role']==0 for r in rr)==cap['n_canonical_views'],'candidate canonical-view accounting conflict')
        require(sum(r['row_role']==0 and r['support_status']==0 for r in rr)==cap['n_supported_views'],
                'candidate supported-view accounting conflict')
        slots=[r['view_slot'] for r in rr if r['row_role']==0]
        require(len(slots)==len(set(slots)),'duplicate canonical view slot')
    view_by_gi={};view_by_cap=defaultdict(list)
    for v in views:
        gi=v.get('global_index');cid=v.get('capture_id')
        exact_int(gi,'view global_index')
        require(cid in cap_ids and gi in by_gi and gi not in view_by_gi,'view identity missing/duplicate')
        r=by_gi[gi];cap=captures[cid]
        require(r['capture_id']==cid and r['row_role']==0 and r['support_status']==0,'view is not supported canonical row')
        for k in ('n_usable','usable_bits'):
            require(v.get(k)==r[k],f'view/row {k} conflict')
        for k in ('group_id','capture_track','development_only','dev_sample'):
            require(v.get(k)==cap[k],f'view/capture {k} conflict')
        require(v.get('n_views_capture')==cap['n_supported_views'],'view count/capture conflict')
        exact_int(v.get('view_in_capture'),'view_in_capture')
        view_by_gi[gi]=v;view_by_cap[cid].append(v)
    for cid,cap in captures.items():
        vv=view_by_cap[cid]
        require(len(vv)==cap['n_supported_views'],'canonical supported views missing')
        require(set(v['view_in_capture'] for v in vv)==set(range(len(vv))),'view ordinals missing/duplicate')
        require([v['global_index'] for v in sorted(vv,key=lambda x:x['view_in_capture'])]==
                sorted(v['global_index'] for v in vv),'view ordinal/global-index order conflict')
    require(set(originals)==set(by_gi),'original manifest row missing/extra')
    uids={};all_rows=[]
    for gi in sorted(by_gi):
        m=originals[gi];r=by_gi[gi]
        require(m.get('global_index')==gi,'original manifest identity conflict')
        uid=m.get('image_uid')
        require(isinstance(uid,str) and uid,'original image_uid missing')
        require(uid not in uids,'duplicate original image_uid among candidate rows')
        uids[uid]=gi
        all_rows.append({**r,**{f'original_{k}':v for k,v in m.items() if k!='global_index'},
                         'is_supported_population_view':gi in view_by_gi})
    wanted={originals[gi]['image_uid']:gi for gi in view_by_gi}
    joins={};diagnostics={}
    require(set(bank_rows)==set(BANKS),'all three native bank mappings required')
    for bank in BANKS:
        mapping=bank_rows[bank]
        require(set(mapping).issubset(wanted),'bank mapping includes noncandidate UID')
        missing=sorted(set(wanted)-set(mapping))
        bound={};seen_global=set();seen_location=set()
        for uid,match in mapping.items():
            require(isinstance(match,list) and len(match)==1,f'{bank} duplicate/ambiguous image_uid: {uid}')
            b=match[0]
            require(b.get('image_uid')==uid,f'{bank} UID/key conflict')
            exact_int(b.get('global_index'),f'{bank} global_index')
            exact_int(b.get('file_index'),f'{bank} file_index')
            exact_int(b.get('row_index_in_file'),f'{bank} row_index_in_file')
            require(isinstance(b.get('embedding_file'),str) and b['embedding_file'],f'{bank} embedding_file missing')
            require(b['global_index'] not in seen_global,f'{bank} conflicting native global_index')
            location=(b['embedding_file'],b['row_index_in_file'])
            require(location not in seen_location,f'{bank} conflicting native encoder row')
            seen_global.add(b['global_index']);seen_location.add(location)
            bound[uid]={k:b[k] for k in SOURCE_COLUMNS['bank']}
        joins[bank]=bound
        diagnostics[bank]={'matched_uid_count':len(bound),'missing_uid_count':len(missing),
                           'missing_uids':missing[:100],'duplicate_uid_count':0}
    return {'rows':all_rows,'views':[{**v,
                                    **{k:by_gi[gi][k] for k in ('view_slot','row_role','support_status',
                                                                   'retained_bits','zero_code_bits')},
                                    'image_uid':originals[gi]['image_uid'],
                                    'original_metadata':{k:originals[gi].get(k) for k in SOURCE_COLUMNS['original']
                                                         if k not in ('global_index','image_uid')},
                                    'banks':{bank:joins[bank].get(originals[gi]['image_uid']) for bank in BANKS}}
                                   for gi,v in sorted(view_by_gi.items())],
            'diagnostics':{'captures':len(captures),'archive_rows':len(rows),
                           'supported_canonical_views':len(views),'banks':diagnostics}}


def _small_json(path,guard=None):
    p=Path(path);require(p.stat().st_size<=2<<20,'small receipt too large')
    if guard:
        raw,_=U._read_bound(p,guard)
    else:raw=p.read_bytes()
    return json.loads(raw)


def historical_bindings(guard=None):
    """Derive fixed source identities from producer receipts and small inventory."""
    inventory=_small_json(INVENTORY,guard);partitions=_small_json(PARTITIONS,guard)
    bank_inventory=_small_json(BANK_INVENTORY,guard)
    prod={**inventory['products'],**partitions['products']}
    origin_input=_small_json(STAGE/'inputs.json',guard)
    input_entry=inventory['products'].get(str(STAGE/'inputs.json'))
    require(input_entry is not None and input_entry['sha256']==sha256(STAGE/'inputs.json',guard),
            'original input ledger differs from inventory producer receipt')
    require(origin_input['manifest']['path']==str(ORIGINAL),'producer original manifest path conflict')
    manifest_sha=origin_input['manifest']['sha256']
    paths={'captures':STAGE/'captures_partition.parquet','rows':STAGE/'rows.parquet',
           'views':STAGE/'views.parquet','original':ORIGINAL}
    bindings={}
    for name,path in paths.items():
        if name=='original':
            entry={'bytes':origin_input['manifest']['bytes'],'mtime_ns':origin_input['manifest']['mtime_ns'],
                   'sha256':manifest_sha}
            rows=inventory['counts']['rows']
        else:
            entry=prod[str(path)]
            rows=(inventory['counts']['rows'] if name=='rows' else
                  partitions['counts']['population_captures'] if name=='captures' else
                  partitions['counts']['views'])
        bindings[name]={'path':str(path),'bytes':entry['bytes'],'mtime_ns':entry['mtime_ns'],
                        'sha256':entry['sha256'],'rows':rows,'columns':SOURCE_COLUMNS[name]}
    for variant in bank_inventory['variants']:
        key=variant['variant'] if 'variant' in variant else variant['marker']['variant']
        bank=next((b for b in BANKS if key=={'7b':'7b_v2','aim':'aim_v2','vjepa2':'vjepa2_v2'}[b]),None)
        require(bank is not None,'unexpected bank inventory variant')
        m=variant['paths']['manifest'];marker=variant['marker']
        require(marker['manifest_size_bound']==m['bytes'] and marker['manifest_mtime_ns_bound']==m['mtime_ns'],
                f'{bank} marker/manifest stat conflict')
        for kind in ('alignment_marker','shape_sidecar','mmap'):
            item=variant['paths'][kind];p=Path(item['path']);s=p.stat(follow_symlinks=False)
            require(stat.S_ISREG(s.st_mode) and not p.is_symlink() and
                    s.st_size==item['bytes'] and s.st_mtime_ns==item['mtime_ns'] and
                    s.st_dev==item['device'] and s.st_ino==item['inode'],
                    f'{bank} {kind} identity drift')
        require(sha256(variant['paths']['alignment_marker']['path'],guard)==marker['sha256'],
                f'{bank} alignment marker content drift')
        require(sha256(variant['paths']['shape_sidecar']['path'],guard)==variant['shape_sidecar']['sha256'],
                f'{bank} shape sidecar content drift')
        shape=variant['shape_sidecar']['content']
        require(shape.get('complete') is True and shape.get('dtype')=='float16' and
                shape.get('shape')==[variant['manifest_footer']['rows'],variant['shape_expected_dim']] and
                variant['paths']['mmap']['bytes']==2*shape['shape'][0]*shape['shape'][1],
                f'{bank} shape/mmap contract conflict')
        bindings[bank]={'path':m['path'],'bytes':m['bytes'],'mtime_ns':m['mtime_ns'],
                        'sha256':None,'rows':variant['manifest_footer']['rows'],
                        'columns':SOURCE_COLUMNS['bank'],'marker_sha256':marker['sha256'],
                        'device':m['device'],'inode':m['inode'],
                        'footer_sha256':variant['manifest_footer']['footer_sha256']}
    require(set(bindings)==set(paths)|set(BANKS),'source binding set incomplete')
    return bindings


def inspect_headers(bindings, guard=None):
    """Footer/schema/stat only; never decodes row groups."""
    headers={}
    for name,b in bindings.items():
        p=Path(b['path']);s=p.stat(follow_symlinks=False)
        require(stat.S_ISREG(s.st_mode) and not p.is_symlink(),'source nonregular/symlink')
        require(s.st_size==b['bytes'] and s.st_mtime_ns==b['mtime_ns'],f'{name} source stat drift')
        if name in BANKS:
            require(s.st_dev==b['device'] and s.st_ino==b['inode'],f'{name} native manifest inode drift')
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:
            if guard:
                reader=A._Reader(fd,s.st_size,guard);f=pq.ParquetFile(reader,pre_buffer=False)
            else:
                # Standalone development forecast only; source footer is bounded by
                # the reader's 1 MiB footer cap even without an admitted guard.
                cap=SimpleNamespace(**HARD);g=A.Guard(cap)
                reader=A._Reader(fd,s.st_size,g);f=pq.ParquetFile(reader,pre_buffer=False)
            schema=f.schema_arrow
            if name in BANKS:
                reader.seek(s.st_size-8);tail=reader.read(8)
                require(tail[4:]==b'PAR1',f'{name} parquet trailer invalid')
                n=struct.unpack('<I',tail[:4])[0]
                require(0<n<=A.FOOTER_CAP-8,f'{name} footer size cap')
                reader.seek(s.st_size-8-n);footer=reader.read(n+8)
                require(hashlib.sha256(footer).hexdigest()==b['footer_sha256'],
                        f'{name} native footer differs from inventory')
            for col in b['columns']:
                require(schema.names.count(col)==1,f'{name}.{col} missing/duplicate')
                idx=schema.get_field_index(col)
                require(f.metadata.schema.column(idx).path==col,f'{name}.{col} nested projection refused')
            if b['rows'] is not None:require(f.metadata.num_rows==b['rows'],f'{name} row count drift')
            projected=sum(f.metadata.row_group(i).column(schema.get_field_index(c)).total_compressed_size
                          for i in range(f.metadata.num_row_groups) for c in b['columns'])
            headers[name]={'rows':f.metadata.num_rows,'row_groups':f.metadata.num_row_groups,
                           'footer_logical_bytes':reader.footer_bytes,'projected_compressed_bytes':projected,
                           'types':{c:str(schema.field(c).type) for c in b['columns']}}
        finally:os.close(fd)
    return headers


def forecast(bindings, headers):
    full_hash=sum(b['bytes'] for b in bindings.values())
    projection=sum(h['projected_compressed_bytes'] for h in headers.values())
    footers=sum(h['footer_logical_bytes'] for h in headers.values())
    # PyArrow may request overlapping pages and decode batches; reserve 25% read
    # slack. Include preflight and projected-scan footers, small receipts/code,
    # the candidate edge and the compressed-output SHA readback.
    native_bytes=sum(bindings[b]['bytes'] for b in BANKS)
    small_reserve=4<<20
    one_pass=full_hash+int(projection*1.25)+2*footers+small_reserve+2*HARD['max_output_bytes']
    return {'source_full_hash_bytes':full_hash,'projected_compressed_bytes':projection,
            'footer_logical_bytes_per_pass':footers,'footer_passes':2,
            'small_receipt_code_edge_read_reserve_bytes':small_reserve,
            'source_read_proposal_bytes':full_hash+int(projection*1.25)+2*footers+small_reserve,
            'output_and_readback_reserve_bytes':2*HARD['max_output_bytes'],
            'native_manifest_single_in_run_hash_bytes':native_bytes,
            'efficient_one_pass_read_proposal_bytes':one_pass,
            'avoidable_two_pass_read_proposal_bytes':one_pass+native_bytes,
            'native_manifest_historical_sha_status':'not present; new SHA is current-byte snapshot only',
            'caps_proposal':HARD}


def _read_projected(name,binding,headers,guard,targets,mode):
    """Pinned SHA then projected scan; only selected rows persist."""
    p=Path(binding['path']);fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd);identity=A._identity(s)
        require(stat.S_ISREG(s.st_mode) and s.st_size==binding['bytes'] and s.st_mtime_ns==binding['mtime_ns'],
                f'{name} source identity drift')
        reader=A._Reader(fd,s.st_size,guard);f=pq.ParquetFile(reader,pre_buffer=False)
        require(f.metadata.num_rows==headers['rows'],f'{name} row count drift')
        digest=hashlib.sha256()
        for offset in range(0,s.st_size,1<<20):
            size=min(1<<20,s.st_size-offset);guard.charge(size,'hash')
            block=os.pread(fd,size,offset);require(len(block)==size,f'{name} shortened during hash')
            digest.update(block)
        if binding['sha256'] is not None:
            require(digest.hexdigest()==binding['sha256'],f'{name} full SHA mismatch')
        reader.phase='projected';selected=[];offset=0
        cols=list(binding['columns'])
        for batch in f.iter_batches(batch_size=BATCH_ROWS,columns=cols,use_threads=False):
            guard.check();guard.peak_batch_bytes=max(guard.peak_batch_bytes,batch.nbytes)
            require(batch.nbytes<=guard.caps.max_batch_bytes,f'{name} decoded batch cap')
            if name in ('rows','original') or name in BANKS:
                gids=batch.column(batch.schema.get_field_index('global_index')).to_numpy(zero_copy_only=False)
                require(np.array_equal(gids,np.arange(offset,offset+len(batch),dtype=np.int64)),
                        f'{name} own global_index ordinal conflict')
            keys=batch.column(batch.schema.get_field_index(mode)).to_pylist()
            if name=='captures':
                require(keys==list(range(offset,offset+len(keys))),f'{name} ordinal ID conflict')
            take=[i for i,key in enumerate(keys) if key in targets]
            if take:selected.extend(batch.take(pa.array(take,type=pa.int32())).to_pylist())
            offset+=len(batch)
        require(offset==headers['rows'],f'{name} projected row count conflict')
        require(A._identity(os.fstat(fd))==identity and A._identity(p.stat(follow_symlinks=False))==identity,
                f'{name} source changed during read')
        return selected,digest.hexdigest()
    finally:os.close(fd)


def _admission(path,bindings,headers,edges_path,out,guard):
    a=_small_json(path,guard)
    require(a.get('schema')=='repeat_candidate_views_admission/1','admission schema mismatch')
    require(a.get('scope')=='candidate_capture_view_native_uid_metadata_only','admission scope mismatch')
    require(a.get('implementation_sha256')==sha256(Path(__file__),guard),'admission/code hash mismatch')
    require(a.get('source_sha256')=={k:b['sha256'] for k,b in bindings.items()},'admission/source SHA set mismatch')
    require(a.get('native_binding_policy')=='current_bytes_sha_during_run',
            'native current-byte binding policy not admitted')
    require(a.get('source_paths')=={k:b['path'] for k,b in bindings.items()},'admission/source path set mismatch')
    require(a.get('source_stat_bounds')=={k:{'bytes':b['bytes'],'mtime_ns':b['mtime_ns'],
                                                'device':b.get('device'),'inode':b.get('inode')}
                                          for k,b in bindings.items()},'admission/source stat bound mismatch')
    require(a.get('native_footer_sha256')=={k:bindings[k]['footer_sha256'] for k in BANKS},
            'admission/native footer digest mismatch')
    require(a.get('native_marker_sha256')=={k:bindings[k]['marker_sha256'] for k in BANKS},
            'admission/native alignment marker mismatch')
    require(a.get('small_binding_sha256')=={
                'inventory_receipt':sha256(INVENTORY,guard),'partitions_receipt':sha256(PARTITIONS,guard),
                'stage_inputs':sha256(STAGE/'inputs.json',guard),'bank_inventory':sha256(BANK_INVENTORY,guard),
                'edge_completion':sha256(SHARED/'completion.json',guard)},
            'admission/small binding receipt mismatch')
    require(a.get('candidate_edges_path')==str(edges_path) and a.get('output_dir')==str(out),
            'admission edge/output path mismatch')
    require(edges_path==SHARED/'candidate_edges.npy','candidate edge path differs from frozen producer output')
    caps=a.get('caps');require(type(caps) is dict and set(caps)==set(HARD),'admission caps missing')
    for k,v in caps.items():
        require(type(v) is int and 0<v<=HARD[k],f'admission {k} cap invalid')
    require(a.get('candidate_edges_sha256')==_small_json(SHARED/'completion.json',guard)['output_sha256']['candidate_edges.npy'],
            'candidate edge completion binding mismatch')
    require(a.get('edge_completion_sha256')==sha256(SHARED/'completion.json',guard),
            'edge completion receipt not bound')
    required=sum(b['bytes'] for b in bindings.values())+sum(h['footer_logical_bytes'] for h in headers.values())
    require(caps['max_read_bytes']>required,'admission read cap cannot cover source hashes')
    admitted=SimpleNamespace(**caps)
    guard.caps=admitted;guard.check()
    require(guard.hash_bytes+guard.parquet_bytes<=admitted.max_read_bytes,
            'preflight reads already exceed admitted cap')
    return admitted,a


class _CappedSink:
    """Count compressed bytes before every physical output write."""
    def __init__(self,file,state,cap):self.file,self.state,self.cap=file,state,cap
    def write(self,blob):
        require(self.state['bytes']+len(blob)<=self.cap,'compressed output byte cap exceeded')
        n=self.file.write(blob);self.state['bytes']+=n
        require(n==len(blob),'short compressed output write')
        return n
    def flush(self):return self.file.flush()


def _publish_outputs(out,result,receipt_base,guard,caps):
    """Write compressed records; atomically publish completion after total cap."""
    require(not out.exists(),'output directory already exists')
    out.mkdir(parents=True)
    state={'bytes':0};output_sha={};sizes={};readback=0
    for name,records in (('candidate_rows.jsonl.gz',result['rows']),
                         ('candidate_views.jsonl.gz',result['views'])):
        p=out/name
        with p.open('xb') as raw:
            sink=_CappedSink(raw,state,caps.max_output_bytes)
            with gzip.GzipFile(filename='',mode='wb',fileobj=sink,compresslevel=6,mtime=0) as gz:
                for record in records:
                    gz.write((json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
                    guard.check()
            raw.flush();os.fsync(raw.fileno())
        sizes[name]=p.stat().st_size
        require(sizes[name]<=state['bytes'],'compressed output size/account conflict')
        output_sha[name]=sha256(p,guard);readback+=sizes[name]
    receipt={**receipt_base,'output_sha256':output_sha,'output_file_bytes':sizes,
             'output_sha_readback_bytes':readback}
    cost=guard.cost();cost['output_sha_readback_bytes']=readback
    receipt['cost']=cost
    total=state['bytes']
    for _ in range(8):
        receipt['output_bytes']=total
        payload=(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        revised=state['bytes']+len(payload)
        if revised==total:break
        total=revised
    else:raise A.Refusal('completion byte-size fixed point failed')
    require(total<=caps.max_output_bytes,'total output including completion exceeds cap')
    tmp=out/'completion.json.tmp'
    with tmp.open('xb') as f:
        f.write(payload);f.flush();os.fsync(f.fileno())
    require(state['bytes']+tmp.stat().st_size==total,'completion byte accounting conflict')
    os.replace(tmp,out/'completion.json')
    return receipt


def run(admission_path,edges_path,out):
    guard=A.Guard(SimpleNamespace(**HARD))
    bindings=historical_bindings(guard);headers=inspect_headers(bindings,guard)
    # Producer markers lack historical manifest SHA. A single pinned full-file
    # pass inside this operation establishes each native *current-byte* SHA;
    # admission binds the exact stat, footer and marker instead.
    caps,admission=_admission(admission_path,bindings,headers,edges_path,out,guard)
    fcast=forecast(bindings,headers)
    require(fcast['efficient_one_pass_read_proposal_bytes']<=caps.max_read_bytes,
            'full-hash/projection/readback forecast exceeds admitted read cap')
    require(not out.exists(),'output directory already exists')
    edge_raw,edge_identity=U._read_bound(edges_path,guard,expected_sha=admission['candidate_edges_sha256'])
    # The edge file is small and its exact dtype is registered in the producer.
    import io
    edges=np.load(io.BytesIO(edge_raw),allow_pickle=False)
    require(edges.dtype==U.EDGE_DTYPE and edges.ndim==1 and len(edges)>0,'candidate edge format invalid')
    capture_ids=set(map(int,edges['id_a']))|set(map(int,edges['id_b']))
    caps_rows,cap_sha=_read_projected('captures',bindings['captures'],headers['captures'],guard,capture_ids,'capture_id')
    captures={r['capture_id']:r for r in caps_rows}
    require(set(captures)==capture_ids and len(captures)==len(caps_rows),'capture endpoint cardinality/duplicate conflict')
    rows,row_sha=_read_projected('rows',bindings['rows'],headers['rows'],guard,capture_ids,'capture_id')
    gis={r['global_index'] for r in rows}
    views,view_sha=_read_projected('views',bindings['views'],headers['views'],guard,capture_ids,'capture_id')
    originals_list,original_sha=_read_projected('original',bindings['original'],headers['original'],guard,gis,'global_index')
    originals={r['global_index']:r for r in originals_list}
    require(len(originals)==len(originals_list),'original global_index duplicate')
    wanted={originals[v['global_index']]['image_uid'] for v in views if v['global_index'] in originals}
    bank_rows={};actual_sha={'captures':cap_sha,'rows':row_sha,'views':view_sha,'original':original_sha}
    for bank in BANKS:
        matched,actual_sha[bank]=_read_projected(bank,bindings[bank],headers[bank],guard,wanted,'image_uid')
        by_uid=defaultdict(list)
        for r in matched:by_uid[r['image_uid']].append(r)
        bank_rows[bank]=by_uid
    result=join_generated(captures,rows,views,originals,bank_rows)
    base={'schema':'repeat_candidate_views_completion/1','scope':admission['scope'],
          'candidate_edges_sha256':admission['candidate_edges_sha256'],
          'admission_sha256':sha256(admission_path,guard),'source_sha256':actual_sha,
          'native_sha_status':'current pinned bytes, not historical producer SHA',
          'diagnostics':result['diagnostics'],'forecast':fcast,'edge_identity':edge_identity}
    return _publish_outputs(out,result,base,guard,caps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecast',action='store_true')
    p.add_argument('--admission',type=Path)
    p.add_argument('--candidate-edges',type=Path,default=SHARED/'candidate_edges.npy')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.forecast:
        require(a.admission is None and a.out is None,'forecast is inert')
        guard=A.Guard(SimpleNamespace(**HARD))
        b=historical_bindings(guard);h=inspect_headers(b,guard)
        print(json.dumps({'bindings':b,'headers':h,'forecast':forecast(b,h),
                          'preflight_cost':guard.cost()},indent=2,sort_keys=True))
    else:
        require(a.admission is not None and a.out is not None,'actual scan requires admission and output')
        print(json.dumps(run(a.admission,a.candidate_edges,a.out),sort_keys=True))


if __name__=='__main__':main()
