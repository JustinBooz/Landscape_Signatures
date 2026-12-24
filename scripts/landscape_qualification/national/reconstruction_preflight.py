"""Generated-only C1 roster/support/header preflight. Actual entry is disabled.

This produces closed metadata proposals, never feature permission or decoder
authentication. It reuses the qualified C0 snapshot/ownership machinery. ZIP
members are described from headers; pickle and tensor storages are never loaded.
"""
from __future__ import annotations
import ast
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import time

import pyarrow.parquet as pq
from . import visual_exposure as V
from . import reconstruction_weights as W

N,M,A=V.N,V.M,V.A
VERSION='c1_metadata_preflight_v2'
CONTRACT='vitl-patch8x8-int8-maxabs-v1'
PURPOSES=('capture_track_test','geographic_challenge','source_transfer','language','local_extensions')
LIMITS=dict(candidates=128,stat_paths=64,images=8,dense_files=4,dense_file_bytes=3<<30,
            fixture_bytes=8<<20,fixture_rows=1000,pack_bytes=4<<20,json_bytes=1<<20,
            header_bytes=1<<20,zip_members=64,header_io_bytes=16<<20,range_bytes=1<<20,
            protection_rows=50000,output_bytes=32<<20,process_rchar=6<<30,
            wall_seconds=600,cpu_seconds=450,own_rss_bytes=4<<30)
CLOSED=dict(feature_access_authorized=False,actual_operation_admitted=False,
            historical_decoder_authenticated=False,national_population_qualified=False,
            scientific_adoption=False,gate_B_complete=False,
            purpose_decisions='all_five_separately_required',source_hash_baseline_established=False)
require=V.require


def digest(value):return hashlib.sha256(N.encoded(value)).hexdigest()


def code_bindings():
    paths={Path(__file__),Path(V.__file__),Path(W.__file__),Path(N.__file__),Path(M.__file__),Path(A.__file__),Path(V.R.__file__)}
    return {str(p.resolve()):V.small(p) for p in sorted(paths)}


def operation_forecast(pack):
    c0=pack['files']['c0']['stat']['bytes'];core=pack['files']['core']['stat']['bytes']
    io=5*c0+3*core+(256<<20)
    return dict(observed=False,source_hash_bytes=c0,query_read_allowance_bytes=4*c0,
                core_hash_and_read_allowance_bytes=3*core,headers_small_receipts_output_closure_allowance_bytes=256<<20,
                io_allowance_bytes=io,assumed_io_bytes_per_second=20<<20,cpu_stream_allowance_seconds=240,
                forecast_with_1_30_seconds=1.3*(io/(20<<20)+240),process_rchar_hard_boundary_bytes=LIMITS['process_rchar'],
                c0_rows_streamed_twice=2*pack['counts']['observations'],core_rows_fully_reconciled=pack['counts']['observations'],
                candidate_window_sort_input_rows_upper=pack['counts']['observations'],
                temp_policy='memory_only; full core indexed TEMP table plus bounded shard/proposed tables and SQL sort',
                temp_sqlite_allocator_overhead='unmeasured; bounded by full process RSS, not inferred from output rows',
                query_amplification='forecast only; finite read/time ceilings fail rather than silently expand',
                attempt_limit=1,automatic_retry_or_resume=False,imports_final_receipt_cleanup='external process accounting required')


class Budget(V.Budget):
    def __init__(self,parent):
        super().__init__(parent);self.events=[];self.metadata_bytes=0;self.header_bytes=0
        self.touched={};self.stages={};self.dense_stats=0;self.core_rows=0;self.c0_rows=0;self.protection_rows=0
    def guard(self):
        super().guard()
        now=A.Audit.io_counters()
        require('rchar' in now and 'rchar' in self.io,'process read counter unavailable')
        require(now['rchar']-self.io['rchar']<=LIMITS['process_rchar'],'process read-character ceiling')
    def charge(self,key,start,size,kind):
        require(V.integer(start) and V.integer(size,0,LIMITS['range_bytes']),'invalid or oversized metadata range')
        self.metadata_bytes+=size
        if kind.startswith('zip_'):
            self.header_bytes+=size;require(self.header_bytes<=LIMITS['header_io_bytes'],'ZIP metadata byte ceiling')
        self.events.append(dict(file=key,offset=start,bytes=size,kind=kind))
        require(len(N.encoded(self.events))<=4<<20,'range audit exceeds budget')
    def costs(self):
        return dict(super().costs(),metadata_range_bytes=self.metadata_bytes,zip_metadata_bytes=self.header_bytes,
                    hash_counter_scope='C0 full snapshot hash only; code/receipt/core/output hashes remain included in whole-process I/O and CPU/time, not this counter',
                    dense_stat_paths=self.dense_stats,core_reconciled_rows=self.core_rows,c0_reconciled_rows=self.c0_rows,
                    protection_rows=self.protection_rows,stages=self.stages,
                    process_rchar_ceiling=LIMITS['process_rchar'],temp_tables='memory_only_included_in_RSS_and_query_cost',
                    actual_throughput_measured=False,final_receipt_and_cleanup_require_external_timing=True)


class Output(V.Output):
    ROLES={'generation.json':8<<20,'attempt_1.json':64<<10,'proposal.json':16<<20,'attempt_1_end.json':4<<20}
    def __init__(self,path,plan):
        self.proposal_identity=None;super().__init__(path,plan)
    def check(self):
        size=super().check();require(size<=LIMITS['output_bytes'],'preflight output ceiling')
        if self.proposal_identity is not None:require(N.ident(self.path/'proposal.json')==self.proposal_identity,'published proposal identity changed')
        return size


class Files:
    """Pinned metadata-only reads; payload identities are asserted, not rehashed."""
    def __init__(self,pack,budget):self.pack=pack;self.budget=budget;self.fds={};self.allowed={};self.pins={}
    def stat(self,key):
        require(key in self.pack['files'],'unlisted source key')
        rec=self.pack['files'][key];p=Path(rec['stat']['path'])
        require(p.is_absolute() and p.resolve(strict=True)==p,'source alias')
        require(N.ident(p)==rec['stat'] and M.mount_binding(p.parent,True)==rec['parent_mount'],'source identity/mount changed')
        self.pins[key]=rec;return rec['stat']
    def allow(self,key,start,size,kind):
        s=self.stat(key);require(V.integer(start) and V.integer(size,0,LIMITS['range_bytes']) and start+size<=s['bytes'],'range outside physical file')
        self.allowed.setdefault(key,set()).add((start,size,kind))
    def read(self,key,start,size,kind):
        require((start,size,kind) in self.allowed.get(key,set()),'unapproved metadata range')
        self.budget.guard();self.stat(key)
        if key not in self.fds:
            fd=os.open(self.pins[key]['stat']['path'],os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
            fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB);self.fds[key]=fd
        fd=self.fds[key];st=os.fstat(fd);old=self.pins[key]['stat']
        require((st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)==tuple(old[k] for k in ('device','inode','bytes','mtime_ns','ctime_ns')),'open source identity drift')
        self.budget.charge(key,start,size,kind);data=os.pread(fd,size,start)
        require(len(data)==size,'short metadata read');self.stat(key);return data
    def take(self,key,start,size,kind):self.allow(key,start,size,kind);return self.read(key,start,size,kind)
    def json(self,key,limit=None):
        size=self.stat(key)['bytes'];require(size<=(limit or LIMITS['json_bytes']),'JSON source exceeds ceiling')
        data=self.take(key,0,size,'json_metadata');require(hashlib.sha256(data).hexdigest()==self.pack['files'][key]['sha256'],'metadata JSON hash differs')
        return json.loads(data)
    def check(self):
        for key in list(self.pins):self.stat(key)
    def close(self):
        for fd in self.fds.values():os.close(fd)
        self.fds={}


def npy_header(files,key,dtype,length):
    prefix=files.take(key,0,10,'npy_header')
    require(prefix[:6]==b'\x93NUMPY' and prefix[6:8] in (b'\x01\x00',b'\x02\x00'),'unsupported NPY version')
    width=2 if prefix[6]==1 else 4;start=8+width
    size=struct.unpack('<H' if width==2 else '<I',prefix[8:10] if width==2 else files.take(key,8,4,'npy_header'))[0]
    require(size<=65536,'NPY header ceiling');h=ast.literal_eval(files.take(key,start,size,'npy_header').decode('latin1'))
    require(type(h) is dict and set(h)=={'descr','fortran_order','shape'} and h['descr']==dtype and h['fortran_order'] is False
            and type(h['shape']) is tuple and all(type(n) is int for n in h['shape']) and h['shape']==(length,),'NPY exact dtype/shape differs')
    offset=start+size;require(offset+length*8==files.stat(key)['bytes'],'NPY physical extent differs')
    return offset


def zip_header(files,key):
    """Read bounded directory/local headers, never a member's interpreted data."""
    size=files.stat(key)['bytes'];tail_start=max(0,size-65557)
    tail=files.take(key,tail_start,size-tail_start,'zip_footer_raw_window')
    pos=tail.rfind(b'PK\x05\x06');require(pos>=0 and len(tail)-pos>=22,'ZIP end directory missing')
    _,disk,cd_disk,nd,n,cd_size,cd_start,comment=struct.unpack('<4s4H2LH',tail[pos:pos+22])
    require(disk==cd_disk==0 and nd==n and n<65535 and 0<n<=LIMITS['zip_members'] and cd_size<0xffffffff and cd_start<0xffffffff,'unsupported ZIP directory')
    require(len(tail)-pos==22+comment and cd_size<=LIMITS['header_bytes'] and cd_start+cd_size<=tail_start+pos,'ZIP directory boundary')
    cd=files.take(key,cd_start,cd_size,'zip_central_directory');at=0;members=[];ranges=[]
    for _ in range(n):
        require(at+46<=len(cd),'truncated ZIP directory')
        fields=struct.unpack('<4s6H3L5H2L',cd[at:at+46])
        sig,_,_,flags,method,_,_,crc,compressed,uncompressed,nl,el,cl,disk,_,_,local=fields
        require(sig==b'PK\x01\x02' and not flags&1 and method==0 and disk==0 and compressed==uncompressed
                and max(compressed,uncompressed,local)<0xffffffff,'unsupported ZIP member')
        end=at+46+nl+el+cl;require(end<=len(cd) and nl>0,'ZIP member name extent')
        name=cd[at+46:at+46+nl].decode('utf8');require(not name.startswith('/') and '..' not in Path(name).parts,'unsafe ZIP member path')
        require(local+30<=cd_start,'local header outside member section')
        lh=files.take(key,local,30,'zip_local_header');ls,_,lf,lm,_,_,_,_,_,ln,le=struct.unpack('<4s5H3L2H',lh)
        require(ls==b'PK\x03\x04' and lf==flags and lm==method and ln==nl,'local/central ZIP fields differ')
        suffix=files.take(key,local+30,ln+le,'zip_local_name_extra')
        require(suffix[:ln]==name.encode('utf8'),'local ZIP member name differs')
        data_start=local+30+ln+le;data_end=data_start+uncompressed
        require(data_end<=cd_start,'ZIP data extends into directory')
        ranges.append((local,data_end));members.append(dict(name=name,bytes=uncompressed,data_offset=data_start,crc32=crc));at=end
    require(at==len(cd) and len({m['name'] for m in members})==n,'ZIP directory trailing/duplicate members')
    ordered=sorted(ranges);require(all(b<=c for (_,b),(c,_) in zip(ordered,ordered[1:])),'overlapping ZIP members')
    pk=[m for m in members if m['name'].endswith('/data.pkl')];require(len(pk)==1,'single Torch metadata member required')
    root=pk[0]['name'][:-len('data.pkl')];known={'data.pkl','byteorder','version','.data/serialization_id','.format_version','.storage_alignment'}
    metadata_bytes=0;storages=[]
    for m in members:
        require(m['name'].startswith(root),'ZIP has multiple roots');name=m['name'][len(root):]
        if name.startswith('data/') and name[5:].isdigit():storages.append(m)
        else:require(name in known,'unknown Torch member');metadata_bytes+=m['bytes']
    require(metadata_bytes<=LIMITS['header_bytes'],'Torch metadata size ceiling')
    return dict(file=key,physical_bytes=size,members=members,central_directory_bytes=cd_size,metadata_member_bytes=metadata_bytes,
                loader_allowance_bytes=cd_size+metadata_bytes+n*(30+65535+65535)+65557,
                tensor_storages=len(storages),pickle_deserialized=False,tensor_values_interpreted=False,feature_arrays_materialized=False,
                raw_footer_may_overlap_storage_bytes=True,tensor_dtype_shape_or_decoder_identity_qualified=False)


def validate_layout(layout,complete,layout_sha):
    require(complete.get('complete') is True and complete.get('layout_sha256')==layout_sha,'flat receipt/layout differs')
    for k in ('rows','tokens','nnz'):require(V.integer(layout.get(k)) and V.integer(complete.get(k)) and complete[k]==layout[k],'flat count domain')
    require(layout['tokens']==64*layout['rows'] and layout['index_dtype']=='uint16' and layout['value_dtype']=='float16_bits_uint16' and layout['pointer_dtype']=='int64','flat original format differs')
    parts={};last=(0,0,0)
    for p in layout['parts']:
        require(all(V.integer(p[k]) for k in ('row_start','row_end','token_start','token_end','nnz_start','nnz_end')),'flat part integer domain')
        require((p['row_start'],p['token_start'],p['nnz_start'])==last and p['row_end']>p['row_start'] and p['nnz_end']>=p['nnz_start']
                and p['token_start']==64*p['row_start'] and p['token_end']==64*p['row_end'],'flat continuity differs')
        stem=p['stem'];require(type(stem) is str and Path(stem).name==stem and stem not in parts,'flat part name')
        parts[stem]=p;last=(p['row_end'],p['token_end'],p['nnz_end'])
    require(last==(layout['rows'],layout['tokens'],layout['nnz']),'flat final boundary');return parts


CANDIDATES='''WITH base AS (
 SELECT o.global_index,o.image_uid,o.embedding_file,o.row_index_in_file,o.sample_key,o.image_type,o.source,
 o.array_row AS compact_array_row,p.city,r.canonical_row AS canonical_global_index,r.row_role,r.capture_id,
 c.capture_key,c.group_id,c.capture_track,c.development_only,r.view_slot,r.support_status,r.retained_bits,r.usable_bits,r.n_usable,
 g.group_key,m.coordinate_status,s.root_path
 FROM observations o JOIN candidates p USING(global_index) JOIN native_rows r USING(global_index)
 JOIN captures c USING(capture_id) JOIN groups_native g USING(group_id) JOIN match_keys m USING(global_index)
 JOIN geographic_reservations gr USING(global_index)
 JOIN temp.c1_core x USING(global_index) JOIN temp.c1_shards s ON s.stem=substr(o.embedding_file,1,length(o.embedding_file)-3)
 WHERE r.row_role=0 AND r.canonical_row=r.global_index AND c.capture_track=0 AND x.fit_direct=1
 AND gr.reservation='not_member_no_access_grant'
), shards AS (
 SELECT city,source,root_path,embedding_file,ROW_NUMBER() OVER(PARTITION BY city,source,root_path ORDER BY embedding_file) shard_rank
 FROM (SELECT DISTINCT city,source,root_path,embedding_file FROM base)
), ranked AS (
 SELECT b.*,s.shard_rank,ROW_NUMBER() OVER(PARTITION BY b.city,b.source,b.root_path,b.embedding_file
 ORDER BY b.capture_key,b.view_slot,b.image_uid,b.global_index) image_rank
 FROM base b JOIN shards s USING(city,source,root_path,embedding_file) WHERE s.shard_rank<=2)
SELECT * FROM ranked WHERE image_rank<=2 ORDER BY city,source,root_path,shard_rank,image_rank'''


def nominate(candidates,sizes):
    require(0<len(candidates)<=128 and len(sizes)<=64,'candidate/stat count ceiling')
    names={r['embedding_file'] for r in candidates};require(set(sizes)==names and all(V.integer(n,1) for n in sizes.values()),'exact positive file sizes required')
    file_rows={name:[r for r in candidates if r['embedding_file']==name][:2] for name in names}
    coverage={name:{k:{r[k] for r in file_rows[name]} for k in ('root_path','city','source')} for name in names}
    chosen=[];seen={k:set() for k in ('root_path','city','source')};total=0
    while len(chosen)<4:
        options=[name for name in names-set(chosen) if total+sizes[name]<=LIMITS['dense_file_bytes']]
        if not options:break
        def order(name):
            gain=tuple(-int(bool(coverage[name][k]-seen[k])) for k in ('root_path','city','source')) if chosen else (0,0,0)
            return (*gain,sizes[name],name)
        name=min(options,key=order);chosen.append(name);total+=sizes[name]
        for k in seen:seen[k]|=coverage[name][k]
    require(chosen,'no dense file fits finite budget')
    rows=[]
    for name in chosen:
        rows.extend(file_rows[name])
    require(len(rows)<=8 and len({r['global_index'] for r in rows})==len(rows),'duplicate/oversized nomination')
    actual={k:sorted({r[k] for r in rows}) for k in seen}
    gaps={k:sorted({r[k] for r in candidates}-set(actual[k])) for k in seen}
    return rows,dict(files=chosen,dense_bytes=total,covered=actual,omitted_candidate_strata=gaps,
                     national_sampling=False,repeat_capture_present=len({r['capture_id'] for r in rows})<len(rows))


def load_core(files,snapshot,budget):
    """Strict generated wrapper retained for the original generated entry."""
    end=files.json('core_end',4<<20);summary=files.json('core_summary',8<<20)
    require(end.get('status')=='complete' and end.get('scope')=='generated_fixture' and end.get('actual_metadata_acquired') is False,'complete generated core required')
    require(all(end.get(k)==v for k,v in V.CLOSED.items()) and all(summary.get(k)==v for k,v in V.CLOSED.items()),'core closed flags differ')
    core=files.stat('core');require(end['table']==summary['table'] and end['table']['stat']==core,'core table receipt identity differs')
    require(core['bytes']<=LIMITS['fixture_bytes'],'generated core size ceiling')
    return reconcile_core(files,snapshot,budget,end,summary)


def reconcile_core(files,snapshot,budget,end,summary,*,row_group_ceiling=None):
    """Common typed reconciliation, called only after a scope-specific wrapper."""
    core=files.stat('core')
    require(end['table']==summary['table'] and end['table']['stat']==core,'core table receipt identity differs')
    # Core is metadata, so a full integrity traversal is authorized here.
    data=bytearray();offset=0
    while offset<core['bytes']:
        size=min(LIMITS['range_bytes'],core['bytes']-offset);data.extend(files.take('core',offset,size,'core_metadata_hash'));offset+=size
    require(hashlib.sha256(data).hexdigest()==end['table']['sha256']==files.pack['files']['core']['sha256'],'core full metadata hash differs');del data
    db=snapshot.db;db.execute('PRAGMA query_only=OFF')  # mode=ro still rejects every persistent write; only TEMP is writable.
    fields=V.SCHEMA.names;db.execute('CREATE TEMP TABLE c1_core('+','.join(f+' INTEGER'+(' PRIMARY KEY' if f=='global_index' else ' NOT NULL') for f in fields)+')')
    row_digest=hashlib.sha256();last=-1
    with pq.ParquetFile(core['path'],memory_map=False,pre_buffer=False) as pf:
        metadata=json.loads(pf.schema_arrow.metadata[b'landscape_exposure'])
        expected=dict(version=V.VERSION,model_id=V.MODEL,c0_sha256=files.pack['files']['c0']['sha256'],identity_key=['c0_sha256','global_index'],
                      enum_dictionary=V.ENUMS,city_dictionary=['biel','zurich'],source_dictionary=A.SOURCE_NAMES,
                      protection_reference=dict(c0_path=files.pack['files']['c0']['stat']['path'],c0_sha256=files.pack['files']['c0']['sha256'],relations=list(V.PROTECTIONS),row_key='global_index'),**V.CLOSED)
        require(metadata==json.loads(N.encoded(expected)) and summary['metadata']==metadata,'exact core dictionary/source/closure differs')
        require(pf.schema_arrow.equals(V.SCHEMA.with_metadata({b'landscape_exposure':N.encoded(expected)}),check_metadata=True),'typed core schema differs')
        if row_group_ceiling is not None:
            core_envelope(pf.metadata,files.pack['counts']['observations'],row_group_ceiling)
        for batch in pf.iter_batches(batch_size=4096,use_threads=False):
            budget.guard()
            for row in batch.to_pylist():
                require(row['global_index']>last,'core duplicate/nonmonotonic key');last=row['global_index']
                row_digest.update(N.encoded(row));budget.core_rows+=1;require(budget.core_rows<=files.pack['counts']['observations'],'core rows exceed denominator')
                db.execute('INSERT INTO temp.c1_core VALUES ('+','.join('?' for _ in fields)+')',[row[f] for f in fields])
    require(budget.core_rows==files.pack['counts']['observations']==summary['rows'] and row_digest.hexdigest()==end['table']['logical_rows_sha256'],'core complete row/content binding differs')
    cursor=db.execute(V.QUERY)
    while True:
        budget.guard();batch=cursor.fetchmany(4096)
        if not batch:break
        for raw in batch:
            encoded=V.encode_row(V.project(raw));found=db.execute('SELECT * FROM temp.c1_core WHERE global_index=?',(encoded['global_index'],)).fetchone()
            require(found is not None and all(found[f]==encoded[f] for f in fields),'core/native exposure reconciliation differs')
            budget.c0_rows+=1
    require(budget.c0_rows==budget.core_rows,'C0/core coverage differs');files.check()


def core_envelope(metadata,rows,row_group_ceiling=4096):
    """Producer-bound footer checks before any Parquet page decoding."""
    require(metadata.num_rows==rows and metadata.num_row_groups<=(rows+4095)//4096 and
            all(0<metadata.row_group(i).num_rows<=row_group_ceiling and
                metadata.row_group(i).total_byte_size<=1<<20
                for i in range(metadata.num_row_groups)), 'core row-group/count envelope differs')


def protection_packet(db,rows,budget):
    db.execute('CREATE TEMP TABLE c1_proposed(global_index INTEGER PRIMARY KEY)')
    db.executemany('INSERT INTO temp.c1_proposed VALUES (?)',[(r['global_index'],) for r in rows]);packet={}
    for name in ('protected_memberships',*V.PROTECTIONS):
        query='SELECT p.* FROM '+name+' p'+(' ORDER BY purpose' if name=='policies' else ' JOIN temp.c1_proposed t USING(global_index)')
        result=[];cursor=db.execute(query)
        while True:
            budget.guard();batch=cursor.fetchmany(512)
            if not batch:break
            for r in batch:
                result.append(dict(r));budget.protection_rows+=1
                require(budget.protection_rows<=LIMITS['protection_rows'],'complete protection packet exceeds row ceiling')
            require(len(N.encoded(result))<=8<<20,'protection relation byte ceiling')
        packet[name]=result
    policies=packet['policies'];require(len(policies)==5 and {p['purpose'] for p in policies}==set(PURPOSES),'five policies absent/duplicate')
    require(all(p['feature_access_authorized']==0 for p in policies),'source policy grants unexpected access')
    for row in rows:
        ps=[p for p in packet['protected_memberships'] if p['global_index']==row['global_index']]
        require(len(ps)==5 and {p['purpose'] for p in ps}==set(PURPOSES) and all(p['feature_access_authorized']==0 for p in ps),'exact closed five-purpose closure differs')
    require(len(N.encoded(packet))<=12<<20,'complete protection packet byte ceiling');return packet


def discover_metadata(files,snapshot,budget,*,core_loader=load_core):
    """One complete reconciliation and namespace check before candidate discovery."""
    layout=files.json('layout');complete=files.json('complete');index=files.json('index')
    parts=validate_layout(layout,complete,files.pack['files']['layout']['sha256'])
    require(set(index)==set(parts) and len(set(index.values()))<=2,'exact bounded-root patch index required')
    require(all(type(p) is str and Path(p).is_absolute() for p in index.values()),'absolute patch roots required')
    require(complete.get('products',{}).get(files.pack['files']['indptr']['stat']['path'])==files.pack['files']['indptr']['sha256'],'pointer receipt identity differs')
    db=snapshot.db;core_loader(files,snapshot,budget)
    relation=db.execute("SELECT type FROM sqlite_master WHERE name='protected_memberships'").fetchone()
    require(relation is not None and relation[0]=='view','purpose relation producer kind differs')
    require(db.execute('SELECT count(DISTINCT image_uid) FROM observations').fetchone()[0]==files.pack['counts']['observations'],'duplicate observation UID')
    info={r[1]:r for r in db.execute('PRAGMA table_info(match_keys)')}
    require('global_index' in info and info['global_index'][5]==1,'match-key primary identity missing')
    require(db.execute('SELECT 1 FROM observations o JOIN native_rows r USING(global_index) LEFT JOIN match_keys m USING(global_index) WHERE m.global_index IS NULL OR m.canonical_global_index IS NOT r.canonical_row LIMIT 1').fetchone() is None,'match-key canonical/protection closure differs')
    require(db.execute('SELECT count(*) FROM geographic_reservations').fetchone()[0]==files.pack['counts']['observations']
            and db.execute('SELECT 1 FROM geographic_reservations GROUP BY global_index HAVING count(*)!=1 LIMIT 1').fetchone() is None
            and db.execute('SELECT 1 FROM observations o LEFT JOIN geographic_reservations gr USING(global_index) WHERE gr.global_index IS NULL LIMIT 1').fetchone() is None,
            'geographic reservation join is not one row per observation')
    db.execute('CREATE TEMP TABLE c1_shards(stem TEXT PRIMARY KEY,root_path TEXT NOT NULL)')
    db.executemany('INSERT INTO temp.c1_shards VALUES (?,?)',sorted(index.items()))
    # Namespace/domain checks precede filtering, so invalid rows cannot vanish.
    cursor=db.execute('SELECT global_index,image_uid,embedding_file,row_index_in_file,sample_key,image_type,source,array_row FROM observations ORDER BY global_index')
    while True:
        budget.guard();batch=cursor.fetchmany(4096)
        if not batch:break
        for row in batch:
            stem=row['embedding_file'][:-3] if type(row['embedding_file']) is str and row['embedding_file'].endswith('.pt') else None
            require(stem in parts and Path(row['embedding_file']).name==row['embedding_file'],'observation shard absent/unsafe')
            p=parts[stem];require(p['row_start']<=row['global_index']<p['row_end'] and row['row_index_in_file']==row['global_index']-p['row_start'],'native/global/shard-local identity differs')
            require(V.integer(row['array_row']) and type(row['sample_key']) is str and 0<len(row['sample_key'].encode())<=512 and row['image_type'] in ('img','img1','img2'),'original row identity domain differs')
    candidate_cursor=db.execute(CANDIDATES);candidates=[dict(r) for r in candidate_cursor.fetchmany(129)]
    require(0<len(candidates)<=128,'candidate query exceeds finite bound/empty');budget.guard()
    require(len({r['city'] for r in candidates})<=2 and len({r['source'] for r in candidates})<=8,'candidate domain expansion')
    names=sorted({r['embedding_file'] for r in candidates});require(len(names)<=64,'dense stat path ceiling')
    return dict(layout=layout,complete=complete,index=index,parts=parts,candidates=candidates,names=names)


def metadata_proposal(files,snapshot,budget,population_contract,capture_mass_policy):
    discovery=discover_metadata(files,snapshot,budget)
    candidates=discovery['candidates'];index=discovery['index'];sizes={}
    for name in discovery['names']:
        key='dense:'+name[:-3];rec=files.stat(key);budget.dense_stats+=1
        require(Path(rec['path'])==Path(index[name[:-3]])/(name[:-3]+'.vitl.patch8x8_1024.pt'),'dense path/index differs')
        sizes[name]=rec['bytes']
    rows,selection=nominate(candidates,sizes)
    return selected_metadata(files,snapshot,budget,population_contract,capture_mass_policy,discovery,rows,selection)


def selected_metadata(files,snapshot,budget,population_contract,capture_mass_policy,discovery,rows,selection,*,scope='generated_metadata_proposal_only'):
    """Unchanged selected support/header/weight consumers on the held snapshot."""
    layout,index,parts,candidates=(discovery[k] for k in ('layout','index','parts','candidates'))
    packet=protection_packet(snapshot.db,rows,budget)
    offsets={k:npy_header(files,k,'<i8' if k=='indptr' else '<u8',layout['tokens']+1 if k=='indptr' else layout['rows']) for k in ('primary','invalid','indptr')}
    expected={0:0,layout['tokens']:layout['nnz']}
    for row in rows:
        p=parts[row['embedding_file'][:-3]]
        for token,nnz in [(p['token_start'],p['nnz_start']),(p['token_end'],p['nnz_end'])]:
            require(token not in expected or expected[token]==nnz,'inconsistent CSR boundary');expected[token]=nnz
    for token,nnz in sorted(expected.items()):
        value=struct.unpack('<q',files.take('indptr',offsets['indptr']+8*token,8,'csr_global_part_boundary'))[0]
        require(value==nnz,'CSR global/part boundary differs')
    missing={};headers={};support=[]
    for ordinal,row in enumerate(rows):
        stem=row['embedding_file'][:-3];p=parts[stem];mk='missing:'+stem;dk='dense:'+stem
        if stem not in missing:
            require(Path(files.stat(mk)['path'])==Path(index[stem])/(stem+'.vitl.rows.json'),'missing ledger path/index differs')
            m=files.json(mk);miss=m.get('missing_rows')
            require(m.get('contract')==CONTRACT and m.get('rows')==p['row_end']-p['row_start'] and all(V.integer(m.get(k)) for k in ('rows','n_done','n_missing')),'missing ledger original row contract differs')
            require(type(miss) is list and all(V.integer(i,0,m['rows']-1) for i in miss) and len(miss)==len(set(miss))==m['n_missing'] and m['n_done']+m['n_missing']==m['rows'],'incomplete dense presence ledger')
            missing[stem]=m;headers[dk]=zip_header(files,dk)
        g=row['global_index'];masks={k:struct.unpack('<Q',files.take(k,offsets[k]+g*8,8,'selected_mask_uint64'))[0] for k in ('primary','invalid')}
        require(masks['primary']==V.bits(row['retained_bits']),'original primary/C0 retained bits differ')
        # Original multilevel.identity.row_support gives ALL64 invalid bits
        # final precedence as schema SUPPORT_CODE['no_patch_data'] == 2.
        # Partial invalid bits do not change that status or dense availability.
        require(masks['invalid']!=W.ALL_CELLS or row['support_status']==2,
                'selected all-invalid mask contradicts native no_patch_data support status')
        ptr=struct.unpack('<65q',files.take('indptr',offsets['indptr']+g*64*8,65*8,'selected_image_csr_pointers'))
        require(p['nnz_start']<=ptr[0]<=ptr[-1]<=p['nnz_end'] and all(0<=b-a<=32768 for a,b in zip(ptr,ptr[1:])),'selected CSR pointers invalid/outside part')
        present=row['row_index_in_file'] not in missing[stem]['missing_rows']
        support.append(dict(**row,ordinal=ordinal,primary_bits=masks['primary'],invalid_bits=masks['invalid'],
                            dense_present=present,present_bits=W.ALL_CELLS if present else 0,
                            nnz_per_cell=[b-a for a,b in zip(ptr,ptr[1:])],coefficient_range=[ptr[0],ptr[-1]],
                            coefficient_values_inspected=False,zero_target_status='unknown_without_dense_values',purpose_access='closed'))
    headers['parameters']=zip_header(files,'parameters')
    support_binding=digest(dict(rows=support,missing=missing,c0_sha256=files.pack['files']['c0']['sha256'],core_sha256=files.pack['files']['core']['sha256']))
    require(capture_mass_policy=='explicit_equal_unit_mass_per_selected_capture','explicit supported panel-mass policy required')
    capture_ids={};capture_keys={}
    for r in support:
        require(all(type(r[k]) is str and 0<len(r[k].encode())<=512 for k in ('capture_key','group_key')),'capture/group key missing')
        require(capture_ids.setdefault(r['capture_id'],r['capture_key'])==r['capture_key'] and capture_keys.setdefault(r['capture_key'],r['capture_id'])==r['capture_id'],'capture key/id mapping differs')
    masses={r['capture_key']:(1,1) for r in support};censuses={}
    for policy in ('all_original_cells','frozen_primary_mask'):
        records=[W.ImageSupport(r['ordinal'],r['image_uid'],r['capture_key'],W.ALL_CELLS if policy=='all_original_cells' else r['primary_bits'],r['present_bits']) for r in support]
        census=W.build_census(records,masses,population_id=population_contract,metadata_sha256=support_binding,support_policy=policy)
        censuses[policy]=dict(result=census,complete_result_sha256=digest(census))
    header_loads=2+2*len(rows);allowance=max(h['loader_allowance_bytes'] for h in headers.values())*header_loads
    numerical=sum((65664+1024+16+4*sum(r['nnz_per_cell'])) if r['dense_present'] else 16 for r in support)
    return dict(version=VERSION,scope=scope,population_contract=population_contract,
                capture_mass_policy=capture_mass_policy,selection=selection,candidates=candidates,roster=support,
                nomination_rule=dict(core_model_id=V.MODEL,canonical_own_rows=True,native_track=0,direct_fit_exposed=True,
                                     geographic_rule='not_member_no_access_grant',fit_labels_grant_no_purpose=True,
                                     sae_training_exposure_qualified=False,zero_primary_support_not_in_this_nomination=True),
                protection_packet=packet,complete_missing_ledgers=missing,headers=headers,censuses=censuses,
                source_touched={k:files.pack['files'][k] for k in sorted(files.pins)},range_audit=budget.events,
                forecast=dict(two_image_pass_selected_bytes=numerical*2,decoder_two_copies_bytes=268443648,
                              conservative_torch_loader_allowance_bytes=allowance,torch_loads_upper=header_loads,
                              historical_decoder_authentication=False,current_dense_full_hashes_computed=False,
                              exact_archive_member_mapping_to_tensors_qualified=False),**CLOSED)


def validate_pack(pack,out,pack_parent):
    require(pack.get('version')=='c1_generated_metadata_pack_v1' and pack.get('scope')=='generated_fixture_only','actual source entry is disabled')
    marker=pack.get('fixture_id');require(type(marker) is str and marker.startswith('generated:'),'generated provenance marker required')
    require(type(pack.get('files')) is dict and len(pack['files'])<=4100,'finite fixture inventory required')
    require({'c0','core','core_end','core_summary','layout','complete','index','primary','invalid','indptr','parameters'}<=set(pack['files']),'fixture source inventory incomplete')
    paths=[]
    for r in pack['files'].values():
        require(r.get('generated_fixture_id')==marker and type(r.get('sha256')) is str and len(r['sha256'])==64
                and all(c in '0123456789abcdef' for c in r['sha256']),'per-source generated provenance missing')
        p=Path(r['stat']['path']);require(p.is_absolute() and p.is_relative_to(pack_parent) and out!=p and not p.is_relative_to(out),'source/output overlap or outside generated pack');paths.append(str(p))
    require(len(set(paths))==len(paths),'aliased source inventory')
    require(pack['counts']['observations']<=LIMITS['fixture_rows'] and pack['files']['c0']['stat']['bytes']<=LIMITS['fixture_bytes'],'generated source ceiling')


def run_generated(pack_path,expected_sha,out,*,population_contract,capture_mass_policy):
    """Only explicit generated packs; actual preparation cannot enter this API."""
    require(all(os.environ.get(k)==v for k,v in V.REQUIRED_ENV.items()),'preflight requires one-thread/no-GPU environment')
    out=Path(out).absolute();budget=Budget(out.parent);budget.guard()
    available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    require(available>=V.LIMITS['entry_headroom_bytes'],'entry headroom below shared gate')
    require(type(population_contract) is str and 0<len(population_contract.encode())<=4096,'explicit population contract required')
    require(capture_mass_policy=='explicit_equal_unit_mass_per_selected_capture','explicit panel-mass policy required')
    pack_path=Path(pack_path).absolute();pb=V.small(pack_path,LIMITS['pack_bytes']);require(pb['sha256']==expected_sha,'fixture receipt digest differs')
    raw=pack_path.read_bytes();require(hashlib.sha256(raw).hexdigest()==expected_sha and N.ident(pack_path)==pb['stat'],'fixture receipt changed before parsing')
    pack=json.loads(raw);validate_pack(pack,out,pack_path.parent)
    require(not out.exists() and pack_path!=out and not pack_path.is_relative_to(out),'fresh disjoint output required')
    source=pack['files']['c0'];plan=V.make_plan(source['stat']['path'],out.parent,'generated_fixture',pack['counts'],source['sha256'],pack['fixture_id'])
    require(plan['source']['stat']==source['stat'],'fixture C0 identity differs')
    plan['preflight_code']=code_bindings();plan['pack_binding']=pb;plan['preflight_limits']=LIMITS
    plan['operation_forecast']=operation_forecast(pack)
    require(plan['operation_forecast']['forecast_with_1_30_seconds']<=LIMITS['wall_seconds'],'complete forecast exceeds finite attempt')
    owner=Output(out,plan);budget.owner=owner;snapshot=None;files=Files(pack,budget)
    try:
        generation=dict(version=VERSION,plan=plan,population_contract=population_contract,capture_mass_policy=capture_mass_policy,**CLOSED)
        gb=owner.write('generation.json',generation,8<<20)
        claim=owner.write('attempt_1.json',dict(version=VERSION,generation_sha256=gb['sha256'],attempt=1,**CLOSED),64<<10)
        budget.stages['admission_binding_ownership_seconds']=time.monotonic()-budget.start
        budget.phase='sealed_snapshot_and_hash';start=time.monotonic();snapshot=V.Snapshot(plan,budget);budget.source=snapshot
        snapshot.db.execute('PRAGMA mmap_size=0');require(snapshot.db.execute('PRAGMA mmap_size').fetchone()[0]==0,'SQLite mmap would evade read accounting')
        snapshot.verify();V.verify_schema(snapshot,plan)
        budget.stages['snapshot_hash_schema_seconds']=time.monotonic()-start
        budget.phase='core_reconciliation_query_support_headers';start=time.monotonic()
        proposal=metadata_proposal(files,snapshot,budget,population_contract,capture_mass_policy)
        budget.stages['core_query_support_header_seconds']=time.monotonic()-start
        budget.phase='closure';start=time.monotonic();files.check();snapshot.check();budget.guard()
        require(V.small(pack_path,LIMITS['pack_bytes'])==pb and code_bindings()==plan['preflight_code'],'pack/code changed at closure')
        require(owner.read('generation.json',8<<20)==(generation,gb),'generation changed')
        require(owner.read('attempt_1.json',64<<10)[1]==claim,'attempt claim changed')
        result=owner.write('proposal.json',proposal,16<<20);read,rb=owner.read('proposal.json',16<<20)
        require(read==proposal and rb==result,'complete proposal readback differs')
        owner.proposal_identity=result['stat'];files.check();snapshot.check()
        budget.stages['closure_and_result_readback_seconds']=time.monotonic()-start
        budget.guard();end=dict(status='complete',scope='generated_fixture_only',proposal=result,claim=claim,costs=budget.costs(),**CLOSED)
        owner.write('attempt_1_end.json',end,4<<20);return end
    except BaseException as error:
        try:owner.failure(dict(status='failed_closed',complete=False,error_type=type(error).__name__,error=str(error)[:2048],costs=budget.costs(),**CLOSED))
        except BaseException:pass
        raise
    finally:
        files.close();budget.source=None
        if snapshot:snapshot.close()
        owner.close()


def run_actual(*args,**kwargs):
    raise ValueError('Actual C1 metadata preflight is disabled; independent generated review and exact admission are required')
