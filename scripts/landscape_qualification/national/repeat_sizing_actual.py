"""Five-pass R2 metadata sizing; actual entry needs external exact-source admission.

Only aggregate receipts are durable. Generated fixtures use a distinct marked
entry. This measures complete selected capture closure, never features/images,
visits, place eligibility or scientific outcomes. Sampled guards are not hard
instantaneous memory limits or a guarantee about third-party Parquet decoding.
"""
from __future__ import annotations
import time
_IMPORT_WALL = time.monotonic()
_IMPORT_CPU = time.process_time()
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import resource
import sqlite3
import stat
import sys
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.landscape_qualification.national import repeat_sizing as S
R, J, A = S.R, S.J, S.J.A
VERSION = 'repeat_sizing_actual_v1'
FIXTURE_VERSION = 'generated_repeat_sizing_actual_v1'
LIMITS = dict(S.LIMITS)
FROZEN = dict(S.FROZEN, repeat_sizing='d8617117182c0aec19181207cea11cae16e298759c2a59c15e03b767fa57aa4f')
GUARD_PATH = S.ROOT.parent/'C2/guard_repair_v1/guarded_failure.py'
# Bound independently reviewed failure-only helper; no previous measurement runs.
GUARD_SHA = '14304b52b858777272d2816f01d6abf27cc7f3c519348771bffbf15b0a252e68'
CLOSED = dict(feature_access_authorized=False, raw_image_access_authorized=False,
              independent_visits_qualified=False, gate_B_complete=False, storage_fit_certified=False,
              archive_access_authorized=False, crop_access_authorized=False, mask_access_authorized=False,
              model_place_exposure='unknown_closed', purpose_access='unknown_closed')
COLUMNS = dict(captures=R.CAPTURE_COLUMNS, rows=R.ROW_COLUMNS, manifest=R.MANIFEST_COLUMNS)
KEYS = dict(captures='capture_id', rows='global_index', manifest='global_index')
TYPES = dict(captures=dict(capture_id='int64',capture_key='string',group_id='int64',source_code='int8',
    sequence_id='string',creator_id='int64',capture_track='int8',date_resolution='int8',date_basis='int8',
    season='int8',year='int16',census_captured_at='int64',census_matched='bool',n_rows='int16'),
    rows=dict(global_index='int64',capture_id='int64',canonical_row='int64',row_role='int8',source_code='int8',view_slot='string'),
    manifest=dict(global_index='int64',image_uid='large_string',embedding_file='large_string',row_index_in_file='int64',
    sample_key='large_string',image_type='large_string',source='large_string',pano_id='large_string',
    mapillary_image_id='string',capture_date='large_string'))
CITY_SQL = ('SELECT '+','.join('o.'+k for k in A.IDENTITY_FIELDS)+
    ',c.city,r.capture_id,r.canonical_row FROM observations o JOIN candidates c USING(global_index) '
    'JOIN native_rows r USING(global_index) ORDER BY o.global_index')
CAPTURE_SQL = 'SELECT '+','.join(R.CAPTURE_SHARED)+' FROM captures ORDER BY capture_id'
TEXT = dict(city_reference=[k for k in S.TABLES['city_reference'] if k not in ('global_index','row_index_in_file','capture_id','canonical_row')],
            capture_reference=['capture_key','sequence_id'], capture_exports=['view_slot'])
ROLE_BYTES = {'generation.json':1<<20,'census.json':4<<20,'result.json':4<<20,
              'census.commit.json':16<<10,'result.commit.json':16<<10,'failure.json':64<<10}
ROLE_BYTES.update({f'attempt_{i}{suffix}.json':(64 if suffix else 16)<<10 for i in (1,2) for suffix in ('','_end')})
PROJECTED_RG_BYTES = 256<<20
THREAD_ENV = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')


def require(ok, message):
    if not ok: raise ValueError(message)


def encoded(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def digest(value): return hashlib.sha256(encoded(value)).hexdigest()


def exact_path(path):
    p=Path(path).absolute();require(p==p.resolve(strict=True),'Symlink or aliased path denied');return p


def file_stat(path):
    p=exact_path(path);st=p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink==1,'Expected singly linked regular source/receipt')
    return A.stamp(p)


def mount_id(fd):
    for line in Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines():
        if line.startswith('mnt_id:'):return int(line.split()[1])
    raise ValueError('Linux mount identity unavailable')


def file_mount(path):
    fd=os.open(exact_path(path),os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:return mount_id(fd)
    finally:os.close(fd)


def directory(path):
    p=exact_path(path);fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd);return dict(device=s.st_dev,inode=s.st_ino,mount_id=mount_id(fd))
    finally:os.close(fd)


def small(path, expected=None):
    before=file_stat(path);require(before['bytes']<=2<<20,'Small binding exceeds 2 MiB')
    data=Path(path).read_bytes();require(file_stat(path)==before,'Small binding changed')
    result=dict(stat=before,sha256=hashlib.sha256(data).hexdigest())
    require(expected is None or result['sha256']==expected,'Reviewed helper/receipt hash differs')
    return result


def small_json(path):
    binding=small(path);value=json.loads(Path(path).read_text())
    require(file_stat(path)==binding['stat'],'Small JSON changed while parsing');return value,binding


def runtime_file(path):
    # Conda packages intentionally hardlink immutable files into their package
    # cache. Bind the link count and full bytes; input/output data stay single-link.
    p=exact_path(Path(path).resolve());st=p.stat()
    require(stat.S_ISREG(st.st_mode) and st.st_size<=32<<20,'Runtime binding exceeds small regular-file domain')
    before=dict(stat=A.stamp(p),links=st.st_nlink);data=p.read_bytes()
    require(dict(stat=A.stamp(p),links=p.stat().st_nlink)==before,'Runtime file changed')
    return dict(**before,sha256=hashlib.sha256(data).hexdigest())


def mapped_runtime_files():
    # Bind the actual loaded shared-library files as well as declared versions.
    # This is stat/mount identity, not a claim that every library byte was hashed.
    paths=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)==6 and parts[5].startswith('/') and '.so' in Path(parts[5]).name and (
                any(t in parts[5] for t in ('/pyarrow/','/numpy/','/numpy.libs/')) or
                Path(parts[5]).name.startswith(('libarrow','libparquet','libopenblas','libsqlite','libcrypto','libstdc++','libgcc_s','libc.','libm.','libpthread.','libdl.','librt.','_sqlite3.','_hashlib.','_json.'))):
            require(not parts[5].endswith(' (deleted)'),'Deleted mapped runtime library')
            paths.add(Path(parts[5]).resolve(strict=True))
    result={}
    for p in sorted(paths):
        st=p.stat();require(stat.S_ISREG(st.st_mode),'Mapped runtime is not regular')
        result[str(p)]=dict(stat=A.stamp(p),links=st.st_nlink,file_mount_id=file_mount(p))
    require(len(result)<=256,'Mapped computation runtime inventory exceeds finite bound')
    return result


def runtime():
    """Version + executable and distribution RECORD bindings, not a binary audit."""
    packages={}
    for name in ('numpy','pyarrow'):
        d=importlib.metadata.distribution(name)
        records=[p for p in d.files if p.name=='RECORD' and p.parent.name.endswith('.dist-info')]
        require(len(records)==1,'Runtime distribution RECORD identity unavailable')
        packages[name]=dict(version=d.version,record=runtime_file(d.locate_file(records[0])))
    return dict(python=sys.version,implementation=platform.python_implementation(),executable=runtime_file(Path(sys.executable).resolve()),
                sqlite=sqlite3.sqlite_version,sqlite_module=runtime_file(Path(sqlite3.__file__).resolve()),
                numpy=np.__version__,pyarrow=pa.__version__,packages=packages,platform=platform.platform(),
                machine=platform.machine(),mapped_computation_library_files=mapped_runtime_files(),thread_environment={k:os.environ.get(k) for k in THREAD_ENV},
                pyarrow_cpu_count=pa.cpu_count(),pyarrow_io_thread_count=pa.io_thread_count(),
                caveat='Executable and package RECORD declarations are fully hashed; mapped NumPy/Arrow/SQLite/hash/computation-library path/stat/mount identities are bound, but shared-library bytes are not independently full-hashed.')


def code_bindings():
    result={}
    for name,expected in FROZEN.items():
        p=Path(__file__).with_name(name if name.endswith('.py') else name+'.py');result[str(p)]=small(p,expected)
    for p in (Path(__file__),Path(__file__).parents[1]/'__init__.py',A.REPO/'scripts/one_off/_gated_run.sh',GUARD_PATH):
        result[str(p)]=small(p,GUARD_SHA if p==GUARD_PATH else None)
    require(GUARD_SHA is not None,'Reviewed failure helper identity not frozen')
    return result


def guard_module():
    small(GUARD_PATH,GUARD_SHA)
    name='_repeat_sizing_reviewed_guard'
    spec=importlib.util.spec_from_file_location(name,GUARD_PATH);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def header(path,name,generation=None):
    before=file_stat(path)
    with pq.ParquetFile(path,pre_buffer=False,thrift_string_size_limit=1<<20,thrift_container_size_limit=1<<20) as pf:
        metadata=pf.schema_arrow.metadata or {}
        if generation is None:
            require(not any(k in metadata for k in (b'qualification_kind',b'qualification_generation',R.FIXTURE_MARKER)),
                    'Generated markers cannot authorize actual data')
        else:
            require(metadata.get(b'qualification_kind')==b'generated_fixture' and
                    metadata.get(b'qualification_generation')==generation.encode(),'Generated source marker differs')
            require(before['bytes']<=S.LIMITS['fixture_bytes'] and pf.metadata.num_rows<=S.LIMITS['fixture_rows_per_source'],
                    'Generated source exceeds finite fixture domain')
        require({c:str(pf.schema_arrow.field(c).type) for c in COLUMNS[name]}==TYPES[name],'Exact projected native schema changed')
        for c in COLUMNS[name]:require(pf.schema.column(pf.schema_arrow.get_field_index(c)).path==c,'Nested/physical schema mapping differs')
        groups=[]
        for i in range(pf.metadata.num_row_groups):
            rg=pf.metadata.row_group(i);chunks=[rg.column(pf.schema_arrow.get_field_index(c)) for c in COLUMNS[name]]
            groups.append(dict(rows=rg.num_rows,compressed=sum(x.total_compressed_size for x in chunks),
                               uncompressed=sum(x.total_uncompressed_size for x in chunks)))
        require(max((g['uncompressed'] for g in groups),default=0)<=PROJECTED_RG_BYTES,'Encoded projected row group exceeds allowance')
        result=dict(rows=pf.metadata.num_rows,row_groups=groups,footer_bytes=pf.metadata.serialized_size,
                    schema=TYPES[name],columns=COLUMNS[name],nullable={c:pf.schema_arrow.field(c).nullable for c in COLUMNS[name]})
    require(file_stat(path)==before,'Source changed while reading header');return result


def cost_forecast(sources,bindings,runtime_binding):
    hashes=sum(v['stat']['bytes'] for v in sources.values())
    projected=sum(sum(g['compressed'] for g in sources[k]['header']['row_groups'])*n for k,n in (('captures',1),('rows',2),('manifest',2)))
    small_bytes=sum(v['stat']['bytes'] for v in bindings.values())
    # Six binding reads plus repeat footer/admission/report checks stay explicitly
    # inside the design's 64 MiB allowance; refuse rather than silently overflow.
    header_bytes=sum((v['header']['footer_bytes']+(128<<10))*5 for v in sources.values() if 'header' in v)
    require(6*small_bytes+header_bytes+(8<<20)<=64<<20,'Small/code/header allowance exceeded')
    runtime_bytes=runtime_binding['executable']['stat']['bytes']+runtime_binding['sqlite_module']['stat']['bytes']+sum(x['record']['stat']['bytes'] for x in runtime_binding['packages'].values())
    io=hashes+2*sources['c0']['stat']['bytes']+projected+(64<<20)+(32<<20)+6*runtime_bytes
    return dict(full_source_hash_bytes=hashes,c0_query_read_allowance_bytes=2*sources['c0']['stat']['bytes'],
        projected_passes=dict(captures=1,rows=2,manifest=2),projected_compressed_bytes=projected,
        small_receipt_header_source_code_io_allowance_bytes=64<<20,small_binding_six_read_bytes=6*small_bytes,
        footer_read_allowance_bytes=header_bytes,runtime_six_full_binding_read_bytes=6*runtime_bytes,output_write_and_readback_allowance_bytes=32<<20,
        total_charged_io_bytes=io,assumed_io_bytes_per_second=20<<20,assumed_cpu_stream_seconds=1200,
        forecast_with_1_30_seconds=1.30*(io/(20<<20)+1200),total_attempts=2,two_attempt_io_bytes=2*io,
        two_attempt_wall_seconds=4800,complete_throughput_measured=False,
        excludes='Later attachment table/index/checkpoint execution; preserved C0 remains allocated independently.')


def preflight_actual(output_parent):
    """Small source/receipt reads, stats and Parquet footers. No bodies/full hashes."""
    design=S.source_design_preflight(output_parent);sources={}
    for name,value in design['actual_sources'].items():
        p=Path(value['stat']['path']);entry=dict(stat=file_stat(p),sha256=value['expected_sha256'],parent=directory(p.parent),file_mount_id=file_mount(p))
        if name!='c0':entry['header']=header(p,name)
        sources[name]=entry
    bindings=dict(design['bindings']);bindings.update(code_bindings());rt=runtime()
    result=dict(version=VERSION,scope='actual_r2_sizing',generation='r2-sizing-20261223-v1',sources=sources,
        bindings=bindings,fixture_manifest=None,known_city_rows=design['known_city_rows'],known_selected_captures=design['known_selected_captures'],
        output_parent=str(exact_path(output_parent)),output_parent_identity=directory(output_parent),runtime=rt,limits=LIMITS,
        cost=cost_forecast(sources,bindings,rt),actual_rows_read=False,actual_full_hashes_read=False,**CLOSED)
    require(result['cost']['forecast_with_1_30_seconds']<=2400,'Complete forecast exceeds attempt wall allocation')
    return result


def preflight_generated(fixture_manifest,output_parent):
    p=exact_path(fixture_manifest);declaration,db=small_json(p)
    require(set(declaration)=={'version','scope','generation','sources','city_rows','selected_captures'} and
            declaration['version']==FIXTURE_VERSION and declaration['scope']=='generated_only' and
            isinstance(declaration['generation'],str) and declaration['generation'].startswith('generated:'),
            'Explicit generated sizing declaration required')
    require(set(declaration['sources'])==R.SOURCE_ROLES,'Exactly four generated metadata inputs required')
    sources={}
    for name,v in declaration['sources'].items():
        require(set(v)=={'file','sha256'} and Path(v['file']).name==v['file'] and R._sha256(v['sha256']),'Invalid generated source identity')
        q=exact_path(p.parent/v['file']);require(q.parent==p.parent,'Generated source escapes its root')
        entry=dict(stat=file_stat(q),sha256=v['sha256'],parent=directory(q.parent),file_mount_id=file_mount(q))
        require(entry['stat']['bytes']<=16<<20,'Generated file exceeds fixture size')
        if name!='c0':entry['header']=header(q,name,declaration['generation'])
        sources[name]=entry
    bindings=code_bindings();bindings[str(p)]=db;rt=runtime()
    return dict(version=VERSION,scope='generated_only',generation=declaration['generation'],sources=sources,bindings=bindings,
        fixture_manifest=str(p),known_city_rows=declaration['city_rows'],known_selected_captures=declaration['selected_captures'],
        output_parent=str(exact_path(output_parent)),output_parent_identity=directory(output_parent),runtime=rt,limits=LIMITS,
        cost=cost_forecast(sources,bindings,rt),actual_rows_read=False,actual_full_hashes_read=False,**CLOSED)


def disabled_admission(plan,output_name='repeat_sizing_actual'):
    return dict(version=VERSION,approved=False,reviewer='',scope=plan['scope'],plan=plan,output_name=output_name,
                metadata_rows_only=True,actual_images_or_features_authorized=False,limits=LIMITS)


def admission(path,expected,actual):
    value,binding=small_json(path)
    require(binding['sha256']==expected,'Admission hash differs')
    require(set(value)=={'version','approved','reviewer','scope','plan','output_name','metadata_rows_only','actual_images_or_features_authorized','limits'},'Admission schema differs')
    require(value['version']==VERSION and value['approved'] is True and isinstance(value['reviewer'],str) and value['reviewer'].strip(),
            'Explicit external source-bound metadata admission required')
    require(value['metadata_rows_only'] is True and value['actual_images_or_features_authorized'] is False and value['limits']==LIMITS,
            'Admission must preserve metadata-only scope and exact limits')
    old=value['plan'];scope='actual_r2_sizing' if actual else 'generated_only'
    require(value['scope']==old['scope']==scope,'Actual/generated entry scope mismatch')
    require(isinstance(value['output_name'],str) and Path(value['output_name']).name==value['output_name'] and value['output_name'] not in ('','.','..'),'Output must be one directory name')
    if actual:
        require(old['fixture_manifest'] is None,'Actual entry cannot substitute generated markers')
        now=preflight_actual(old['output_parent'])
    else:now=preflight_generated(old['fixture_manifest'],old['output_parent'])
    require(now==old,'Source/header/runtime/output preflight drift')
    return value,binding


class Output:
    """Finite immutable roles, pinned single-writer directory, one pending file.

    Uses the reviewed N.Output publish-by-link design, with R2-specific 16 MiB
    roles. Any interrupted pending artifact is preserved and closes resume.
    """
    def __init__(self,path,plan,resume=False):
        self.path=Path(path).absolute();self.parent=self.path.parent;self.plan=plan;self.fd=None
        self.lock=threading.RLock();self.seen={}
        require(directory(self.parent)==plan['output_parent_identity'],'Output parent mount changed')
        # Output cannot alias a source directory, receipt, or source ancestor.
        for v in plan['sources'].values():
            p=Path(v['stat']['path'])
            require(not p.is_relative_to(self.path) and not self.path.is_relative_to(p.parent),'Output/source overlap denied')
        parent_fd=os.open(self.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:
            st=os.fstat(parent_fd)
            require(dict(device=st.st_dev,inode=st.st_ino,mount_id=mount_id(parent_fd))==plan['output_parent_identity'],
                    'Pinned output parent differs')
            if not resume:
                os.mkdir(self.path.name,mode=0o700,dir_fd=parent_fd)
                os.fsync(parent_fd)
        finally:os.close(parent_fd)
        self.identity=directory(self.path)
        require(self.identity['device']==plan['output_parent_identity']['device'] and
                self.identity['mount_id']==plan['output_parent_identity']['mount_id'],'Unexpected output mount')
        self.fd=os.open(self.path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:
            fcntl.flock(self.fd,fcntl.LOCK_EX|fcntl.LOCK_NB);self.check()
            require(not any(n.endswith('.pending') for n in os.listdir(self.fd)),'Interrupted publication needs review')
            require(resume or not os.listdir(self.fd),'Fresh output not empty')
        except BaseException:self.close();raise

    def check(self):
        with self.lock:
            require(directory(self.parent)==self.plan['output_parent_identity'] and directory(self.path)==self.identity,'Output path/mount changed')
            st=os.fstat(self.fd)
            require(dict(device=st.st_dev,inode=st.st_ino,mount_id=mount_id(self.fd))==self.identity,'Output descriptor changed')
            total=pending=0
            for name in os.listdir(self.fd):
                role=name.removesuffix('.pending');require(role in ROLE_BYTES,'Unknown output artifact')
                pending+=name.endswith('.pending');s=os.stat(name,dir_fd=self.fd,follow_symlinks=False)
                require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'Aliased/nonregular output artifact')
                require(s.st_size<=ROLE_BYTES[role],'Persisted role exceeds its allowance');total+=s.st_size
                if name in self.seen:require(R._file_stamp(s)==self.seen[name],'Published output identity changed')
            require(pending<=1 and total<=16<<20,'Output/pending allowance exceeded')
            return total

    def write(self,name,value):
        with self.lock:
            require(name in ROLE_BYTES,'Unknown output role');self.check()
            require(name not in os.listdir(self.fd),'Immutable output role already exists')
            require(not any(n.endswith('.pending') for n in os.listdir(self.fd)),'Prior pending publication requires review')
            data=encoded(value);require(len(data)<=ROLE_BYTES[name],'Receipt exceeds role allowance')
            require(self.check()+len(data)<=16<<20,'Output total allowance exceeded')
            pending=name+'.pending';fd=os.open(pending,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
            with os.fdopen(fd,'wb') as f:
                f.write(data);f.flush();os.fsync(f.fileno());inode=os.fstat(f.fileno()).st_ino
            self.check()
            os.link(pending,name,src_dir_fd=self.fd,dst_dir_fd=self.fd,follow_symlinks=False)
            require(os.stat(name,dir_fd=self.fd,follow_symlinks=False).st_ino==inode,'Publication inode changed')
            os.unlink(pending,dir_fd=self.fd);os.fsync(self.fd)
            self.seen[name]=R._file_stamp(os.stat(name,dir_fd=self.fd,follow_symlinks=False));self.check()
            return dict(stat=file_stat(self.path/name),sha256=hashlib.sha256(data).hexdigest())

    def read(self,name):
        with self.lock:
            require(name in ROLE_BYTES,'Unknown read role');self.check();before=file_stat(self.path/name)
            fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=self.fd)
            try:
                require(R._file_stamp(os.fstat(fd))==R._file_stamp((self.path/name).stat()),'Receipt open drift')
                data=os.pread(fd,ROLE_BYTES[name]+1,0)
            finally:os.close(fd)
            require(len(data)<=ROLE_BYTES[name] and file_stat(self.path/name)==before,'Receipt changed or oversized')
            self.seen[name]=R._file_stamp((self.path/name).stat())
            return json.loads(data),dict(stat=before,sha256=hashlib.sha256(data).hexdigest())

    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None


class FailureSink:
    """Adapter for the reviewed bounded reporter; writer checks remain mandatory."""
    def __init__(self,owner,owns=False):self.owner=owner;self.owns=owns
    def clone(self):
        # Duplicate inside the reporter's bounded worker, exactly as in the
        # reviewed guard. Closing/reusing the caller FD cannot redirect writes.
        with self.owner.lock:
            require(self.owner.fd is not None,'Failure publisher is closed')
            clone=object.__new__(Output)
            for key in ('path','parent','plan','identity','lock','seen'):setattr(clone,key,getattr(self.owner,key))
            clone.fd=os.dup(self.owner.fd)
            return FailureSink(clone,True)
    def __enter__(self):return self
    def __exit__(self,*args):
        if self.owns:self.owner.close()
    def write_json(self,name,value):
        # No raw exceptions/metadata samples belong in the aggregate output.
        self.owner.write('failure.json',dict(status='failed_closed',reason='Resource, ownership, source, or computation failure; details remain in caller exception',**CLOSED))


def available_memory():
    return next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))


class Budget:
    def __init__(self,parent):
        self.parent=Path(parent);self.started=time.monotonic()-_IMPORT_SECONDS;self.cpu0=time.process_time()-_IMPORT_CPU_SECONDS
        self.owner=self.sources=None;self.hash_bytes=0;self.passes=Counter();self.projected_bytes=0
        self.io0=A.Audit.io_counters();self.allocations=[];self.peak_planned=0;self.failure=None
        self.stop=threading.Event();self.thread=None
    def resources(self):
        require(time.monotonic()-self.started<=2400,'Wall time allowance exceeded')
        require(time.process_time()-self.cpu0<=1800,'CPU time allowance exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4<<30,'Sampled RSS stop exceeded')
        require(available_memory()>=24<<30,'Host memory floor crossed')
        fs=os.statvfs(self.parent);require(fs.f_bavail*fs.f_frsize>=40<<30,'Output volume free-space floor crossed')
    def guard(self):
        self.resources()
        if self.owner:self.owner.check()
        if self.sources:self.sources.check()
    def start_watchdog(self,helper):
        sink=FailureSink(self.owner)
        def watch():
            while not self.stop.wait(.25):
                done=threading.Event();error=[]
                def probe():
                    try:self.guard()
                    except BaseException as e:error.append(e)
                    finally:done.set()
                threading.Thread(target=probe,daemon=True,name='r2-sizing-guard-probe').start()
                if not done.wait(2) or error:
                    helper.fatal_guard_failure(sink,RuntimeError('Sizing resource/ownership guard failed or timed out'),'watchdog')
        self.thread=threading.Thread(target=watch,daemon=True,name='r2-sizing-watchdog');self.thread.start()
    def close_watchdog(self):
        self.stop.set()
        if self.thread:self.thread.join(3)
    def allocate(self,label,bytes_needed,total_live,forecast=None):
        require(type(bytes_needed) is int and bytes_needed>=0 and type(total_live) is int and total_live>=0,'Invalid allocation accounting')
        self.guard()
        reserve=1<<30
        estimate=(130*(reserve+total_live+bytes_needed)+99)//100
        if forecast is not None:estimate=max(estimate,forecast['with_1_30_forecast_bytes'])
        require(estimate<=4<<30,'Packed allocation refused before allocation')
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        require(rss+bytes_needed+(128<<20)<=4<<30,'Observed RSS lacks next allocation headroom')
        self.allocations.append(dict(role=label,requested_bytes=bytes_needed,live_before_bytes=total_live,forecast_bytes=estimate))
        self.peak_planned=max(self.peak_planned,total_live+bytes_needed)
    def costs(self):
        io=A.Audit.io_counters()
        return dict(wall_seconds=time.monotonic()-self.started,cpu_seconds=time.process_time()-self.cpu0,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,hash_bytes=self.hash_bytes,
            projected_passes=dict(self.passes),projected_compressed_bytes=self.projected_bytes,
            peak_planned_packed_bytes=self.peak_planned,allocations=self.allocations,
            io_delta={k:io[k]-self.io0.get(k,0) for k in io},
            snapshot_boundary='before_end_receipt_and_final_close; tail remains inside guarded attempt')


class Sources:
    """Pinned inputs and held sealed DELETE-mode C0 snapshot before full hashing."""
    def __init__(self,plan,budget):
        self.plan=plan;self.budget=budget;self.fds={};self.dirfds={};self.db=None
        try:
            for name,value in plan['sources'].items():
                p=Path(value['stat']['path']);require(file_stat(p)==value['stat'] and directory(p.parent)==value['parent'],'Source pre-open drift')
                if p.parent not in self.dirfds:
                    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW);fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB);self.dirfds[p.parent]=fd
                fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK);self.fds[name]=fd
                fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
                require(R._file_stamp(os.fstat(fd))==R._file_stamp(p.stat()),'Source descriptor differs')
            require(len({(os.fstat(fd).st_dev,os.fstat(fd).st_ino) for fd in self.fds.values()})==4,'Input inode aliases denied')
            self.check()
            p=Path(plan['sources']['c0']['stat']['path'])
            self.db=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=1,check_same_thread=False)
            self.db.row_factory=sqlite3.Row
            for sql in ('PRAGMA query_only=ON','PRAGMA cache_size=-16384','PRAGMA temp_store=MEMORY','PRAGMA threads=0'):
                self.db.execute(sql)
            self.db.set_progress_handler(self.progress,20000)
            require(self.db.execute('PRAGMA journal_mode').fetchone()[0]=='delete','C0 must use sealed DELETE mode')
            self.db.execute('BEGIN');self.db.execute('SELECT count(*) FROM sqlite_master').fetchone()
            markers=self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='generated_sizing_marker'").fetchall()
            if plan['scope']=='generated_only':
                require(markers,'Generated C0 marker absent')
                marker=self.db.execute('SELECT marker FROM generated_sizing_marker LIMIT 2').fetchall()
                require(len(marker)==1 and marker[0][0]==plan['generation'],'Generated C0 identity marker differs')
            else:
                require(not markers and not self.db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'generated%marker'").fetchall(),
                        'Generated C0 cannot authorize actual source')
            self.check()
        except BaseException:self.close();raise
    def progress(self):self.budget.resources();return 0
    def check(self):
        for name,value in self.plan['sources'].items():
            p=Path(value['stat']['path']);require(file_stat(p)==value['stat'] and directory(p.parent)==value['parent'],'Source/mount changed')
            require(R._file_stamp(os.fstat(self.fds[name]))==R._file_stamp(p.stat()) and
                    mount_id(self.fds[name])==file_mount(p)==value['file_mount_id'],'Pinned source/file mount changed')
            dfd=self.dirfds[p.parent];s=os.fstat(dfd)
            require(dict(device=s.st_dev,inode=s.st_ino,mount_id=mount_id(dfd))==value['parent'],'Pinned input directory changed')
        p=self.plan['sources']['c0']['stat']['path']
        require(not any(os.path.lexists(p+s) for s in ('-wal','-shm','-journal')),'C0 must be sealed: no sidecars')
    def verify(self):
        for name,value in self.plan['sources'].items():
            self.budget.guard();fd=self.fds[name];h=hashlib.sha256();offset=0
            while True:
                data=os.pread(fd,1<<20,offset)
                if not data:break
                h.update(data);offset+=len(data);self.budget.hash_bytes+=len(data);self.budget.guard()
            require(offset==value['stat']['bytes'] and h.hexdigest()==value['sha256'],'Source full-file identity mismatch')
        self.check()
    def close(self):
        if self.db is not None:self.db.close();self.db=None
        for fd in (*self.fds.values(),*self.dirfds.values()):os.close(fd)
        self.fds.clear();self.dirfds.clear()
    def stream(self,name):
        """Strict explicit keys; full source consumed, selected fields decoded later."""
        self.budget.guard();value=self.plan['sources'][name];last=-1;count=0
        self.budget.passes[name]+=1;self.budget.projected_bytes+=sum(g['compressed'] for g in value['header']['row_groups'])
        with os.fdopen(os.dup(self.fds[name]),'rb') as f:
            f.seek(0)
            with pq.ParquetFile(f,pre_buffer=False,thrift_string_size_limit=1<<20,thrift_container_size_limit=1<<20) as pf:
                for batch in pf.iter_batches(batch_size=4096,columns=COLUMNS[name],use_threads=False):
                    self.budget.guard();keys=batch.column(KEYS[name])
                    for i in range(batch.num_rows):
                        key=keys[i].as_py();require(type(key) is int and 0<=key<(1<<63) and key>last,'Native explicit key is invalid, duplicate or unordered')
                        last=key;count+=1
                        if i%256==0:self.budget.guard()
                        yield key,batch,i
                    self.budget.guard()
        require(count==value['header']['rows'],'Native header/body row count differs');self.budget.guard()


def decode(batch,index,columns):return {c:batch.column(c)[index].as_py() for c in columns}


def query(db,sql,columns,budget):
    # Reject a new unpriced sort rather than permitting SQLite temp spill.
    require(not any('TEMP B-TREE' in str(r[3]) for r in db.execute('EXPLAIN QUERY PLAN '+sql)),'C0 ordered query requires unpriced temporary sorting')
    cursor=db.execute(sql);last=-1
    while True:
        budget.guard();rows=cursor.fetchmany(4096)
        if not rows:break
        for row in rows:
            value={c:row[c] for c in columns};key=value[columns[0]]
            require(type(key) is int and 0<=key<(1<<63) and key>last,'C0 explicit key invalid or unordered');last=key
            yield value


class Accumulator:
    def __init__(self,name):
        self.name=name;self.width=S.Widths(S.TABLES[name],S.PRIMARY[name]);self.hash=hashlib.sha256()
        self.index=S.Widths(['value','rowid'],kind='index') if name in S.INDEXES else None
    def add(self,row):
        S.semantic_row(self.name,row);pk=row[S.PRIMARY[self.name]];self.width.add(row,pk)
        if self.index:self.index.add(dict(value=row[S.INDEXES[self.name][1]],rowid=pk),pk)
        self.hash.update(encoded([row[c] for c in S.TABLES[self.name]]))
    def objects(self):
        result={self.name:self.width.result()}
        if self.index:result[S.INDEXES[self.name][0]]=self.index.result()
        return result
    def signature(self):return dict(objects=self.objects(),ordered_selected_sha256=self.hash.hexdigest())


class Packed:
    """Exact int64 columns, int64 offsets/lengths and one measured UTF-8 slab."""
    def __init__(self,name,n,bytes_total,budget,live=0,forecast=None):
        self.name=name;self.columns=S.TABLES[name];self.text=TEXT[name];self.n=n;self.used=0;self.count=0
        self.numeric=[c for c in self.columns if c not in self.text]
        self.dtype=np.dtype([(c,'<i8') for c in self.numeric]+[(c+s,'<i8') for c in self.text for s in ('_off','_len')])
        requested=n*self.dtype.itemsize+bytes_total
        budget.allocate(name,requested,live,forecast)
        self.data=np.empty(n,dtype=self.dtype);self.slab=bytearray(bytes_total)
        self.bytes=self.data.nbytes+len(self.slab)
        require(self.bytes==requested,'Packed allocation accounting mismatch')
    def add(self,row):
        require(self.count<self.n,'Packed row allocation exceeded');i=self.count
        for c in self.numeric:
            require(type(row[c]) is int and -(1<<63)<=row[c]<(1<<63),'Packed integer type/range differs');self.data[c][i]=row[c]
        for c in self.text:
            value=row[c]
            require(value is None or isinstance(value,str),'Packed text type differs')
            data=b'' if value is None else value.encode();require(self.used+len(data)<=len(self.slab),'Packed UTF-8 allocation exceeded')
            self.data[c+'_off'][i]=self.used;self.data[c+'_len'][i]=-1 if value is None else len(data)
            self.slab[self.used:self.used+len(data)]=data;self.used+=len(data)
        self.count+=1
    def finish(self):require(self.count==self.n and self.used==len(self.slab),'Packed census/width replay differs')
    def text_bytes(self,c,i):
        n=int(self.data[c+'_len'][i]);start=int(self.data[c+'_off'][i]);return None if n<0 else bytes(memoryview(self.slab)[start:start+n])
    def row(self,i):
        result={c:int(self.data[c][i]) for c in self.numeric}
        result.update({c:None if self.text_bytes(c,i) is None else self.text_bytes(c,i).decode() for c in self.text});return result
    def find(self,key):
        keys=self.data[S.PRIMARY[self.name]];i=int(np.searchsorted(keys,key));return i if i<self.n and int(keys[i])==key else -1


def text_bytes_total(acc):return sum(x['text_utf8_bytes'] for x in acc.width.result()['columns'].values())


def references(src,budget):
    db=src.db;counts=[db.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in ('observations','captures')]
    require(counts==[src.plan['known_city_rows'],src.plan['known_selected_captures']] and min(counts)>0,'C0 authoritative selection counts differ')
    census={};totaltext={}
    for name,sql,n in (('city_reference',CITY_SQL,counts[0]),('capture_reference',CAPTURE_SQL,counts[1])):
        acc=Accumulator(name)
        for row in query(db,sql,S.TABLES[name],budget):acc.add(row)
        require(acc.width.n==n,'Complete C0 reference join missing rows');census[name]=acc.signature();totaltext[name]=text_bytes_total(acc)
    memory=S.memory_forecast(counts[1],counts[0],0,0,totaltext['city_reference'],totaltext['capture_reference'],0)
    packed={};live=0
    for name,sql,n in (('city_reference',CITY_SQL,counts[0]),('capture_reference',CAPTURE_SQL,counts[1])):
        p=Packed(name,n,totaltext[name],budget,live,memory);acc=Accumulator(name)
        for row in query(db,sql,S.TABLES[name],budget):p.add(row);acc.add(row)
        p.finish();require(acc.signature()==census[name],'C0 reference replay mismatch');packed[name]=p;live+=p.bytes
    city=packed['city_reference'];caps=packed['capture_reference']
    for i in range(city.n):
        if i%256==0:budget.guard()
        require(caps.find(int(city.data['capture_id'][i]))>=0,'C0 city capture missing')
    return city,caps,census,totaltext


def selected_capture_census(src,caps,budget,live):
    budget.allocate('capture_counts_and_expected',caps.n*16,live)
    expected=np.zeros(caps.n,dtype='<i8');counts=np.zeros(caps.n,dtype='<i8');acc=Accumulator('capture_metadata');seen=0
    for key,batch,i in src.stream('captures'):
        j=caps.find(key)
        if j<0:continue
        row=decode(batch,i,COLUMNS['captures']);acc.add(row);reference=caps.row(j)
        require(all(row[k]==reference[k] and type(row[k]) is type(reference[k]) for k in R.CAPTURE_SHARED),'Native capture identity differs from C0')
        expected[j]=row['n_rows'];seen+=1
    require(seen==caps.n,'Selected capture metadata missing')
    return expected,counts,acc


def export_pass(src,caps,expected,counts,budget,packed=None):
    counts.fill(0);acc=Accumulator('capture_exports');view=0
    for key,batch,i in src.stream('rows'):
        cid=batch.column('capture_id')[i].as_py();require(type(cid) is int and 0<=cid<(1<<63),'Native capture key is not exact int64')
        j=caps.find(cid)
        if j<0:continue
        row=decode(batch,i,COLUMNS['rows']);acc.add(row);counts[j]+=1;view+=len(row['view_slot'].encode())
        if packed is not None:packed.add(row)
    require(np.array_equal(counts,expected),'Complete selected capture export denominator mismatch')
    if packed is not None:packed.finish()
    return acc,view


def native_closure(city,exports,budget):
    for i in range(exports.n):
        if i%256==0:budget.guard()
        gi=int(exports.data['global_index'][i]);target=int(exports.data['canonical_row'][i]);j=exports.find(target)
        require(j>=0 and int(exports.data['row_role'][j])==0 and int(exports.data['canonical_row'][j])==target and
                exports.data['capture_id'][i]==exports.data['capture_id'][j] and
                exports.text_bytes('view_slot',i)==exports.text_bytes('view_slot',j) and
                (int(exports.data['row_role'][i])!=0 or target==gi),'Canonical role/view/capture closure differs')
    for i in range(city.n):
        if i%256==0:budget.guard()
        j=exports.find(int(city.data['global_index'][i]))
        require(j>=0 and all(city.data[k][i]==exports.data[k][j] for k in ('capture_id','canonical_row')),'City/native export closure differs')


def uid_digest(data):return hashlib.sha256(data).digest()


class UIDs:
    def __init__(self,n,size,budget,live,forecast):
        requested=n*(16+32+8)+size
        budget.allocate('uid_slab_offsets_digest_order',requested,live,forecast)
        self.offset=np.empty((n,2),dtype='<i8');self.hashes=np.empty(n,dtype='V32');self.order=np.arange(n,dtype='<i8')
        self.slab=bytearray(size);self.used=self.count=0;self.n=n;self.bytes=self.offset.nbytes+self.hashes.nbytes+self.order.nbytes+size
        require(self.bytes==requested,'UID packed accounting mismatch')
    def add(self,value):
        data=value.encode();i=self.count;require(i<self.n and self.used+len(data)<=len(self.slab),'UID census allocation exceeded')
        self.offset[i]=(self.used,len(data));self.slab[self.used:self.used+len(data)]=data;self.hashes[i]=uid_digest(data)
        self.used+=len(data);self.count+=1
    def get(self,i):
        off,n=map(int,self.offset[i]);return bytes(memoryview(self.slab)[off:off+n])
    def unique(self,budget,live):
        require(self.count==self.n and self.used==len(self.slab),'UID census replay mismatch')
        # In-place heapsort of a packed structured array orders digest plus index
        # without an object array, Python key list, or unpriced argsort workspace.
        dtype=np.dtype([('hash','V32'),('index','<i8')]);requested=self.n*dtype.itemsize
        budget.allocate('uid_digest_sort_workspace',requested,live+self.bytes)
        order=np.empty(self.n,dtype=dtype);order['hash']=self.hashes;order['index']=self.order
        order.sort(order=['hash','index'],kind='heapsort');budget.guard()
        self.order[:]=order['index'];del order
        i=0;comparisons=0
        while i<self.n:
            if i%256==0:budget.guard()
            end=i+1
            while end<self.n and self.hashes[self.order[end]]==self.hashes[self.order[i]]:end+=1
            if end-i>1:
                # Exact full-byte comparison is decisive, even under forced digest
                # collisions. In-place heapsort needs only two transient byte keys.
                def greater(a,b):
                    nonlocal comparisons
                    comparisons+=1
                    if comparisons%256==0:budget.guard()
                    return self.get(int(self.order[i+a]))>self.get(int(self.order[i+b]))
                def sift(root,length):
                    while root*2+1<length:
                        child=root*2+1
                        if child+1<length and greater(child+1,child):child+=1
                        if not greater(child,root):break
                        self.order[i+root],self.order[i+child]=self.order[i+child],self.order[i+root];root=child
                length=end-i
                for root in range(length//2-1,-1,-1):sift(root,length)
                for last in range(length-1,0,-1):
                    self.order[i],self.order[i+last]=self.order[i+last],self.order[i];sift(0,last)
                for k in range(i+1,end):require(self.get(int(self.order[k-1]))!=self.get(int(self.order[k])),'Duplicate selected image UID')
            i=end
        return dict(exact_full_byte_equality=True,digest_collision_comparisons=comparisons,sort='packed heapsort digest routing; full-byte heapsort within equal-digest groups')


def manifest_pass(src,city,caps,exports,budget,uids=None):
    acc=Accumulator('manifest_dates');j=0;uid_bytes=0
    for key,batch,i in src.stream('manifest'):
        if j>=exports.n or key<int(exports.data['global_index'][j]):continue
        require(key==int(exports.data['global_index'][j]),'Selected export has no manifest row')
        row=decode(batch,i,COLUMNS['manifest']);acc.add(row)
        require(A.SOURCE_NAMES[int(exports.data['source_code'][j])]==row['source'],'Native/manifest source differs')
        ci=caps.find(int(exports.data['capture_id'][j]));require(ci>=0,'Manifest capture closure missing')
        require(J.capture_key(row).encode()==caps.text_bytes('capture_key',ci),'Normalized provider capture differs')
        c=city.find(key)
        if c>=0:
            expected=city.row(c);require(all(row[k]==expected[k] and type(row[k]) is type(expected[k]) for k in A.IDENTITY_FIELDS),'City/manifest exact identity differs')
        uid_bytes+=len(row['image_uid'].encode())
        if uids is not None:uids.add(row['image_uid'])
        j+=1
    require(j==exports.n,'Selected export has no manifest row');return acc,uid_bytes


def stage(owner,name,value,signature,previous):
    payload_name=name+'.json';commit_name=name+'.commit.json'
    present=set(os.listdir(owner.fd))
    require((payload_name in present)==(commit_name in present),'Incomplete committed stage needs review')
    if payload_name in present:
        prior,binding=owner.read(payload_name);commit,_=owner.read(commit_name)
        require(prior==value and commit==dict(signature=signature,previous=previous,payload=binding),'Census/completion replay or commit integrity differs')
    else:
        binding=owner.write(payload_name,value);commit=dict(signature=signature,previous=previous,payload=binding);owner.write(commit_name,commit)
    return digest(commit)


def compute(src,budget,owner,signature,stop_after=None):
    city,caps,refs,text=references(src,budget);live=city.bytes+caps.bytes
    expected,counts,capacc=selected_capture_census(src,caps,budget,live);live+=expected.nbytes+counts.nbytes
    first,viewbytes=export_pass(src,caps,expected,counts,budget)
    census=dict(selected_city_rows=city.n,selected_captures=caps.n,complete_selected_capture_exports=first.width.n,
        reference=refs,capture_metadata=capacc.signature(),exports=first.signature(),
        measured_string_bytes=dict(city_identity=text['city_reference'],capture_reference=text['capture_reference'],view_slot=viewbytes),
        full_input_counts={k:v['header']['rows'] for k,v in src.plan['sources'].items() if k!='c0'},**CLOSED)
    chain=stage(owner,'census',census,signature,signature)
    if stop_after=='census':return 'safe_checkpoint',census
    memory=S.memory_forecast(caps.n,city.n,first.width.n,viewbytes,text['city_reference'],text['capture_reference'])
    exports=Packed('capture_exports',first.width.n,viewbytes,budget,live,memory);live+=exports.bytes
    second,replayview=export_pass(src,caps,expected,counts,budget,exports)
    require(second.signature()==first.signature() and replayview==viewbytes,'Complete native row replay differs')
    native_closure(city,exports,budget)
    dates,uidbytes=manifest_pass(src,city,caps,exports,budget)
    memory=S.memory_forecast(caps.n,city.n,exports.n,viewbytes,text['city_reference'],text['capture_reference'],uidbytes)
    require(memory['complete_forecast_fits'],'UID allocation refused from complete measured widths')
    uids=UIDs(exports.n,uidbytes,budget,live,memory)
    dates2,uidbytes2=manifest_pass(src,city,caps,exports,budget,uids)
    require(dates.signature()==dates2.signature() and uidbytes2==uidbytes,'Complete manifest width/content replay differs')
    uniqueness=uids.unique(budget,live)
    objects={}
    for value in refs.values():objects.update(value['objects'])
    for a in (capacc,first,dates):objects.update(a.objects())
    wide={name:{k:v['max_text_utf8_bytes'] for k,v in o['columns'].items() if v['max_text_utf8_bytes']>4096}
          for name,o in objects.items() if o['kind']=='table'};wide={k:v for k,v in wide.items() if v}
    result=dict(version=VERSION,scope=src.plan['scope'],selected_city_rows=city.n,selected_captures=caps.n,
        complete_selected_capture_exports=exports.n,noncity_exports=exports.n-city.n,
        full_input_counts=census['full_input_counts'],missing_selected_capture_exports=0,missing_selected_manifest_rows=0,
        complete_identity_closure=True,actual_metadata_acquired=src.plan['scope']=='actual_r2_sizing',
        objects=objects,storage=S.storage_forecast(objects),memory_forecast=memory,
        exact_uid_uniqueness=uniqueness,raw_values_persisted_in_report=False,
        measured_packed_bytes=dict(city_reference=city.bytes,capture_reference=caps.bytes,capture_count_arrays=counts.nbytes+expected.nbytes,
            capture_exports=exports.bytes,uid_storage=uids.bytes,uid_sort_workspace=exports.n*40),
        frozen_engine_compatibility=dict(over_2m_exports=exports.n>R.MAX_EXPORT_ROWS,over_4k_text_fields=wide,
            action='Any exceeded engine stop requires separate reviewed successor; never clip or omit the selected export.'),**CLOSED)
    # Publication happens in run after closure checks; only aggregate value leaves.
    return 'complete',(result,chain)


def claim(signature,number):return dict(signature=signature,attempt=number,pre_hash=True,full_replay_charged=True)


def validate_costs(costs,status,plan):
    required={'wall_seconds','cpu_seconds','peak_rss_bytes','hash_bytes','projected_passes','projected_compressed_bytes',
              'peak_planned_packed_bytes','allocations','io_delta','snapshot_boundary'}
    require(isinstance(costs,dict) and set(costs)==required,'Attempt cost schema differs')
    for name in ('wall_seconds','cpu_seconds'):
        require(type(costs[name]) in (int,float) and math.isfinite(costs[name]) and costs[name]>=0,'Attempt time cost invalid')
    for name in ('peak_rss_bytes','hash_bytes','projected_compressed_bytes','peak_planned_packed_bytes'):
        require(type(costs[name]) is int and costs[name]>=0,'Attempt byte cost invalid')
    require(costs['snapshot_boundary']=='before_end_receipt_and_final_close; tail remains inside guarded attempt', 'Cost snapshot boundary differs')
    require(costs['wall_seconds']<=2400 and costs['cpu_seconds']<=1800 and costs['peak_rss_bytes']<=4<<30,'Successful end exceeds guarded limits')
    passes=dict(captures=1,rows=2,manifest=2) if status=='complete' else dict(captures=1,rows=1)
    require(costs['projected_passes']==passes,'Successful end pass count differs')
    require(costs['hash_bytes']==sum(v['stat']['bytes'] for v in plan['sources'].values()),'Successful end source hash accounting differs')
    require(isinstance(costs['allocations'],list) and len(costs['allocations'])<=8,'Allocation ledger exceeds finite roles')
    for allocation in costs['allocations']:
        require(isinstance(allocation,dict) and set(allocation)=={'role','requested_bytes','live_before_bytes','forecast_bytes'} and
                allocation['role'] in ('city_reference','capture_reference','capture_counts_and_expected','capture_exports',
                                      'uid_slab_offsets_digest_order','uid_digest_sort_workspace') and
                all(type(allocation[k]) is int and 0<=allocation[k]<=4<<30 for k in ('requested_bytes','live_before_bytes','forecast_bytes')),
                'Allocation ledger differs')
    io=costs['io_delta']
    require(isinstance(io,dict) and set(io)<={'rchar','wchar','syscr','syscw','read_bytes','write_bytes','cancelled_write_bytes'} and
            all(type(v) is int and v>=0 for v in io.values()),'Process I/O cost domain differs')


def previous_claims(owner,signature,resume):
    found=[];gap=False
    for i in (1,2):
        names=set(os.listdir(owner.fd));name=f'attempt_{i}.json';end=f'attempt_{i}_end.json'
        require(end not in names or name in names,'Orphan attempt end requires review')
        if name not in names:gap=True;continue
        require(not gap,'Attempt claim gap requires review');value,binding=owner.read(name)
        require(value==claim(signature,i),'Attempt claim differs');found.append(binding)
        if end in names:
            report,_=owner.read(end)
            require(set(report)=={'signature','attempt','claim','status','costs','scope',*CLOSED} and
                    report['signature']==signature and report['attempt']==i and report['claim']==binding and
                    report['status'] in ('complete','safe_checkpoint') and report['scope']==owner.plan['scope'] and
                    all(report[k]==v for k,v in CLOSED.items()),'Attempt end correspondence differs')
            validate_costs(report['costs'],report['status'],owner.plan)
            required_stage='result' if report['status']=='complete' else 'census'
            require(required_stage+'.json' in names and required_stage+'.commit.json' in names,'Successful end has no corresponding committed aggregate')
    require((not resume and not found) or (resume and found),'Fresh/resume claim state differs')
    return found


def verify_small(plan,admission_path,binding):
    for p,v in plan['bindings'].items():require(small(p)==v,'Source/helper/receipt drift')
    require(runtime()==plan['runtime'],'Runtime binding drift')
    require(small(admission_path)==binding,'Admission changed')


def _run(path,expected,actual,resume=False,stop_after=None):
    require(stop_after in (None,'census'),'Only complete census is a safe checkpoint')
    budget=Budget(Path(path).parent);budget.resources()
    a,ab=admission(path,expected,actual);plan=a['plan'];helper=guard_module()
    require(available_memory()>=28<<30,'Entry requires 28 GiB host headroom')
    require(all(os.environ.get(k)=='1' for k in THREAD_ENV),'Single-thread runtime environment required before imports')
    require(pa.cpu_count()==1 and pa.io_thread_count()==1,'Arrow CPU/I/O pools must be one before preflight')
    owner=Output(Path(plan['output_parent'])/a['output_name'],plan,resume);budget.owner=owner;budget.parent=owner.path
    src=None;number=None;signature=digest(dict(plan=plan,admission=ab));generation=None;failed=False
    try:
        budget.start_watchdog(helper)
        generation=dict(version=VERSION,signature=signature,admission=ab,plan=plan,output_identity=owner.identity,**CLOSED)
        if resume:require(owner.read('generation.json')[0]==generation,'Generation binding differs')
        else:owner.write('generation.json',generation)
        old=previous_claims(owner,signature,resume);require(len(old)<2,'Two-attempt allowance exhausted')
        number=len(old)+1;cb=owner.write(f'attempt_{number}.json',claim(signature,number))
        # Durable claim precedes source opens, C0 snapshot, and every full hash.
        src=Sources(plan,budget);budget.sources=src;verify_small(plan,path,ab);src.verify()
        status,value=compute(src,budget,owner,signature,stop_after)
        budget.guard();verify_small(plan,path,ab)
        require(owner.read('generation.json')[0]==generation and owner.read(f'attempt_{number}.json')==(claim(signature,number),cb),'Generation/claim changed during operation')
        if status=='complete':
            result,chain=value;stage(owner,'result',result,signature,chain)
        costs=budget.costs();report=dict(signature=signature,attempt=number,claim=cb,status=status,costs=costs,scope=plan['scope'],**CLOSED)
        validate_costs(costs,status,plan)
        owner.write(f'attempt_{number}_end.json',report);budget.guard()
        return report
    except BaseException:
        failed=True
        # The reviewed bounded reporter cannot suppress the original failure, even
        # if mount identity/report writing fails or the report blocks.
        try:helper.best_effort_failure_report(FailureSink(owner),RuntimeError('Sizing operation failed closed'),'outer')
        finally:raise
    finally:
        cleanup_error=None
        try:
            if src:
                budget.sources=None
                src.close()
        except BaseException as error:cleanup_error=error
        try:budget.close_watchdog()
        except BaseException as error:cleanup_error=cleanup_error or error
        try:owner.close()
        except BaseException as error:cleanup_error=cleanup_error or error
        if not failed:
            if cleanup_error is not None:raise cleanup_error
            # Tail remains in this attempt; the durable measurement labels its
            # earlier snapshot. A cleanup error must not replace prior failure.
            budget.resources()


def run_actual(admission_path,admission_sha256,*,resume=False,stop_after=None):
    return _run(admission_path,admission_sha256,True,resume,stop_after)


def run_generated(admission_path,admission_sha256,*,resume=False,stop_after=None):
    return _run(admission_path,admission_sha256,False,resume,stop_after)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--admission',type=Path,required=True)
    p.add_argument('--admission-sha256',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--stop-after',choices=['census'])
    args=p.parse_args()
    try:print(json.dumps(run_actual(args.admission,args.admission_sha256,resume=args.resume,stop_after=args.stop_after)))
    except BaseException as error:
        print(json.dumps(dict(status='failed_closed',error_type=type(error).__name__,**CLOSED)),file=sys.stderr);raise SystemExit(1)


_IMPORT_SECONDS=time.monotonic()-_IMPORT_WALL
_IMPORT_CPU_SECONDS=time.process_time()-_IMPORT_CPU
if __name__=='__main__':main()
