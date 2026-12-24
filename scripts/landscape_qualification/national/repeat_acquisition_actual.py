"""One attachment-only acquisition/date audit; exact external admission required.

Actual source access is closed by default. Generated fixtures have a distinct
receipt and embedded marker, never a replacement actual-source provenance chain.
Only aggregate semantics are written; no visits, pairs or outcomes are admitted.
"""
from __future__ import annotations
import time
_STARTED = time.monotonic()
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sqlite3
import stat
import subprocess
import sys
import threading

from scripts.landscape_qualification.national import repeat_acquisition as A, repeat_metadata as R
# Bound the original calendar parser's available Arrow pools as well as BLAS.
R.J.pa.set_cpu_count(1)
R.J.pa.set_io_thread_count(1)

VERSION = 'repeat_acquisition_actual_v1'
ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/R2_provenance')
ACTUAL_SOURCE = ROOT/'attachment_actual_operation_v2/attachment/identity.sqlite'
ACTUAL_HASH = '83af00cfe9ee76442a37217748cd9e4d2492764f122d43d858e14e0777c41bc6'
ACTUAL_BYTES = 161226752
RESULT_REVIEW = ROOT/'attachment_actual_result_review_v2/review_receipt.json'
RESULT_REVIEW_SHA = '3502f78098dc87f226b99c6311ed0e71e1a4390482a84ec585ad52e584d012e0'
SEMANTIC_REVIEW = ROOT/'acquisition_semantics_v1_independent/receipt.json'
GUARD = ROOT.parent/'C2/guard_repair_v1/guarded_failure.py'
LIMITS = dict(attempts=1,wall_seconds=600,cpu_seconds=450,sampled_process_tree_rss_bytes=2<<30,
              logical_rchar_bytes=8<<30,new_output_bytes=16<<20,host_entry_available_bytes=28<<30,
              host_running_available_bytes=24<<30,disk_available_bytes=40<<30,numeric_threads=1,
              sqlite_heap_bytes=256<<20,sqlite_cache_bytes=16<<20,max_capture_exports=32767,
              batch_captures=1024,batch_records=131072,max_text_bytes=154)
THREADS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')
CLOSED = dict(feature_access_authorized=False,raw_image_access_authorized=False,upstream_access_authorized=False,
              independent_visits_qualified=False,common_place_qualified=False,viewing_azimuth_qualified=False,
              acquisition_truth_certified=False,gate_B_complete=False)
TERMINAL_READ_RESERVE = 32<<20  # two bounded post-counter receipt/readback/close tails
ROLES = {'generation.json':2<<20,'attempt_1.json':64<<10,'summary.json':2<<20,
         'worker_end.json':128<<10,'attempt_1_end.json':128<<10,'failure.json':64<<10}
require = A.require
TEXT = {'capture_key','sequence_id','view_slot','image_uid','embedding_file','sample_key','image_type','source','pano_id','mapillary_image_id','capture_date'}
TABLES = {'capture_metadata':R.CAPTURE_COLUMNS,'capture_exports':R.ROW_COLUMNS,'manifest_dates':R.MANIFEST_COLUMNS}
PREFIXES = [('c','capture_metadata'),('e','capture_exports'),('m','manifest_dates')]
QUERY = 'SELECT '+','.join(f'{p}.{k} AS {p}_{k}' for p,t in PREFIXES for k in TABLES[t])+ ' FROM capture_exports e INDEXED BY capture_exports_capture JOIN manifest_dates m ON m.global_index=e.global_index JOIN capture_metadata c ON c.capture_id=e.capture_id ORDER BY e.capture_id,e.global_index'
QUERY_PLAN = ['SCAN e USING INDEX capture_exports_capture','SEARCH m USING INTEGER PRIMARY KEY (rowid=?)','SEARCH c USING INTEGER PRIMARY KEY (rowid=?)']
VARIANTS = {'no_nonempty_raw_variant','unresolved_evidence_present','incomparable_time_coordinates','equivalent_recorded_intervals','same_value_different_precision','common_interval_only','no_common_recorded_interval'}
STATUS = {'missing:null_or_whitespace','untrusted:outside_frozen_epoch_plausibility','parsed:recorded_value_only','untrusted:annotation_or_upload_not_interpreted','untrusted:outside_frozen_calendar_plausibility','invalid:invalid_calendar_date','unresolved:leap_second_requires_separate_semantics','invalid:invalid_clock','unresolved:negative_zero_offset_not_assigned','invalid:invalid_numeric_offset','unparsed:unrecognized_exact_syntax'}
RELATIONS = {'unresolved_evidence','incomparable_time_coordinates'} | {p+'_'+q for p in ('UTC','written_calendar') for q in ('equivalent_interval','same_value_different_precision','overlap_only','disjoint_recorded_intervals')}
PRECISIONS = {'unresolved','ms','s','min','day','month','year'} | {f'decimal_{i}' for i in range(1,155)}
FRAMES = {'unresolved','UTC','local_calendar_unspecified_zone'}


def encoded(x):return (json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(x):return hashlib.sha256(encoded(x)).hexdigest()
def stamp(s):return dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,nlink=s.st_nlink)
def exact(path):
    p=Path(path).absolute();require(p==p.resolve(strict=True),'Aliased/symlink path refused');return p

def mount(fd):
    for line in Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines():
        if line.startswith('mnt_id:'):return int(line.split()[1])
    raise ValueError('Mount identity unavailable')

def directory(path):
    p=exact(path);fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd);return dict(device=s.st_dev,inode=s.st_ino,mount_id=mount(fd))
    finally:os.close(fd)

def small(path,expected=None,cap=2<<20,allow_runtime_links=False):
    p=exact(path);fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        s=os.fstat(fd);require(stat.S_ISREG(s.st_mode) and (s.st_nlink==1 or allow_runtime_links) and s.st_size<=cap,'Small authority file exceeds ownership/bound')
        data=os.pread(fd,cap+1,0);b=dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),state=stamp(s))
        require(len(data)==s.st_size and stamp(os.fstat(fd))==stamp(p.lstat())==b['state'],'Authority read drift')
        require(expected is None or b['sha256']==expected,'Authority hash differs');return b,data
    finally:os.close(fd)

def runtime():
    import platform
    import _sqlite3
    records={}
    for name in ('numpy','pandas','pyarrow'):
        d=importlib.metadata.distribution(name)
        candidates=[p for p in d.files if str(p).endswith('.dist-info/RECORD')]
        require(len(candidates)==1,'Runtime RECORD unavailable')
        records[name]=dict(version=d.version,binding=small(d.locate_file(candidates[0]),cap=4<<20,allow_runtime_links=True)[0])
    return dict(python=sys.version,executable=small(Path(sys.executable).resolve(),cap=64<<20,allow_runtime_links=True)[0],sqlite=sqlite3.sqlite_version,
                sqlite_extension=small(_sqlite3.__file__,cap=4<<20,allow_runtime_links=True)[0],machine=platform.machine(),packages=records,arrow_cpu_threads=R.J.pa.cpu_count(),arrow_io_threads=R.J.pa.io_thread_count())

def authorities():
    """Only source and accepted small receipts; never open/stat the actual DB."""
    sbp=ROOT/'acquisition_semantics_v1/source_bindings.json';sb=json.loads(small(sbp)[1])
    entries={x['path']:x['sha256'] for x in sb['sources']+sb['receipts'] if 'admission_requirements_r2' not in x['path']}
    entries.update({str(Path(__file__).resolve()):None,str(GUARD):None,str(SEMANTIC_REVIEW):None,
                    str(ROOT/'acquisition_semantics_v1_independent/review.md'):None,
                    str(ROOT/'admission_requirements_r3.md'):None,str(ROOT/'admission_requirements_r3_bindings.json'):None,
                    str(ROOT/'attachment_actual_operation_v2/attachment/attachment_generation.json'):None,
                    str(sbp):None})
    return [small(p,h)[0] for p,h in sorted(entries.items())]

def base_plan(output_parent,source,counts,raw_histogram,bindings,scope,fixture=None):
    parent=exact(output_parent)
    require(str(parent)!=str(Path(source['path']).parent) and not parent.is_relative_to(Path(source['path']).parent),'Output/source parent overlap')
    return dict(version=VERSION,scope=scope,source=source,counts=counts,raw_histogram=raw_histogram,
                output_parent=str(parent),output_parent_identity=directory(parent),output_name='operation',
                bindings=bindings,runtime=runtime(),query_sha256=hashlib.sha256(QUERY.encode()).hexdigest(),
                query_plan=QUERY_PLAN,limits=LIMITS,fixture=fixture,**CLOSED)

def proposal_actual(output_parent):
    """Disabled proposal from accepted receipts, no actual source stat/header/hash."""
    b=authorities();review=json.loads(small(RESULT_REVIEW,RESULT_REVIEW_SHA)[1])
    require(review['disposition']=='accepted_completed_metadata_attachment_only','Attachment result not accepted')
    gen=json.loads(small(ROOT/'attachment_actual_operation_v2/attachment/attachment_generation.json')[1])
    source=dict(path=str(ACTUAL_SOURCE),bytes=ACTUAL_BYTES,sha256=ACTUAL_HASH,state=review['database']['state'],parent_identity=gen['output_identity'])
    require(review['database']['sha256']==ACTUAL_HASH and source['state']['bytes']==ACTUAL_BYTES,'Accepted source identity differs')
    return disabled(base_plan(output_parent,source,{k:review['counts'][k] for k in TABLES},
            {str(x['raw_date_variants']):x['captures'] for x in review['raw_date_variants']},b,'actual_attachment_only'))

def proposal_generated(fixture,output_parent):
    b,data=small(fixture);f=json.loads(data)
    require(set(f)=={'version','scope','fixture_id','source','counts','raw_histogram'} and f['version']==VERSION and f['scope']=='generated_only','Generated receipt required')
    root=exact(fixture).parent;p=exact(f['source']['path'])
    require(p.parent==root/'inputs' and exact(output_parent)==root,'Generated source/output layout differs')
    require(f['source']['state']==stamp(p.lstat()),'Generated source state differs')
    bindings=authorities()+[b]
    return disabled(base_plan(output_parent,f['source'],f['counts'],f['raw_histogram'],bindings,'generated_only',dict(path=str(exact(fixture)),fixture_id=f['fixture_id'])))

def disabled(plan):
    return dict(version=VERSION,approved=False,reviewer='',plan=plan,source_bound_external_decision_required=True,
                aggregate_only=True,existing_R2_allocation_bytes=None,existing_R2_allocation_receipt=None,**CLOSED)

def verify_bindings(plan):
    for b in plan['bindings']:
        got,_=small(b['path'],b['sha256']);require(got==b,'Pinned authority state changed')
    require(runtime()==plan['runtime'],'Runtime identity changed')

def admission(path,sha,actual):
    b,data=small(path);require(b['sha256']==sha,'Exact external admission hash required');a=json.loads(data)
    require(set(a)==set(disabled(a['plan'])) and a['version']==VERSION and a['approved'] is True and type(a['reviewer']) is str and bool(a['reviewer'].strip()),'Explicit external admission required')
    require(a['aggregate_only'] is True and a['source_bound_external_decision_required'] is True and all(a[k] is False for k in CLOSED),'Permission widening refused')
    p=a['plan'];require(p['version']==VERSION and p['limits']==LIMITS and all(p[k] is False for k in CLOSED),'Plan bounds/scope differ')
    require(p['query_sha256']==hashlib.sha256(QUERY.encode()).hexdigest() and p['query_plan']==QUERY_PLAN and p['output_name']=='operation','Exact query/output contract differs')
    require(p['scope']==('actual_attachment_only' if actual else 'generated_only'),'Actual/generated scope mismatch')
    if actual:
        require(p['source']['path']==str(ACTUAL_SOURCE) and p['source']['bytes']==ACTUAL_BYTES and p['source']['sha256']==ACTUAL_HASH and p['fixture'] is None,'Exact actual attachment identity required')
        require(p['counts']=={'capture_metadata':157959,'capture_exports':271576,'manifest_dates':271576} and p['raw_histogram']=={'1':157494,'2':461,'3':4},'Exact accepted denominator required')
        require(type(a['existing_R2_allocation_bytes']) is int and 0<=a['existing_R2_allocation_bytes'] and a['existing_R2_allocation_bytes']+(16<<20)<=3<<30 and a['existing_R2_allocation_receipt'] is not None,'Existing R2 allocation must be separately inventoried')
        inv=a['existing_R2_allocation_receipt'];ib,data=small(inv['path'],inv['sha256']);require(ib==inv,'Allocation receipt drift')
        inventory=json.loads(data);require(inventory['scope']=='R2_existing_allocation_before_acquisition_audit' and inventory['retained_allocation_bytes']==a['existing_R2_allocation_bytes'],'Exact R2 allocation attestation differs')
        expected=proposal_actual(p['output_parent'])['plan'];require(p==expected,'Actual source/authority chain differs')
    else:
        require(p['fixture'] is not None,'Generated fixture marker required')
        expected=proposal_generated(p['fixture']['path'],p['output_parent'])['plan'];require(expected==p,'Generated source/authority chain differs')
    verify_bindings(p);return a,b


class Output:
    """One fresh output directory, pinned immutable roles, no resume/retry."""
    def __init__(self,plan,create):
        self.plan=plan;self.path=Path(plan['output_parent'])/plan['output_name'];self.seen={};self.peak=0;self.lock=threading.RLock();self.fd=None
        require(directory(self.path.parent)==plan['output_parent_identity'],'Output parent identity drift')
        pfd=os.open(self.path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            if create:os.mkdir(self.path.name,0o700,dir_fd=pfd);os.fsync(pfd)
        finally:os.close(pfd)
        self.identity=directory(self.path);self.fd=os.open(self.path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        fcntl.flock(self.fd,fcntl.LOCK_EX|fcntl.LOCK_NB);self.check()
        require(not create or not os.listdir(self.fd),'Fresh operation must be empty')
    def check(self):
        with self.lock:
            require(directory(self.path.parent)==self.plan['output_parent_identity'] and directory(self.path)==self.identity,'Output mount/path changed')
            fs=os.fstat(self.fd);require(dict(device=fs.st_dev,inode=fs.st_ino,mount_id=mount(self.fd))==self.identity,'Output FD changed')
            names=set(os.listdir(self.fd));require(set(self.seen)<=names,'Pinned immutable receipt disappeared')
            total=0;pending=0
            for n in names:
                role=n.removesuffix('.tmp');require(role in ROLES,'Unknown output artifact')
                try:s=os.stat(n,dir_fd=self.fd,follow_symlinks=False)
                except FileNotFoundError:
                    # A child may atomically rename its sole temporary between
                    # parent enumeration and stat. No immutable disappearance is allowed.
                    if n.endswith('.tmp') and role in os.listdir(self.fd):continue
                    raise
                require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size<=ROLES[role],'Output role unsafe/oversized')
                pending+=n.endswith('.tmp');total+=s.st_size
                if n in self.seen:require(stamp(s)==self.seen[n],'Immutable output changed')
                elif not n.endswith('.tmp'):self.seen[n]=stamp(s)
            require(pending<=1 and total<=LIMITS['new_output_bytes'],'Aggregate output bound exceeded')
            self.peak=max(self.peak,total);return names
    def write(self,n,value):
        with self.lock:
            names=self.check();require(n in ROLES and n not in names and not any(x.endswith('.tmp') for x in names),'Immutable or interrupted output publication')
            data=encoded(value);require(len(data)<=ROLES[n] and self.peak+len(data)<=LIMITS['new_output_bytes'],'Receipt size bound')
            tmp=n+'.tmp';fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
            with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            self.check();require(n not in os.listdir(self.fd),'Immutable destination appeared');os.rename(tmp,n,src_dir_fd=self.fd,dst_dir_fd=self.fd);os.fsync(self.fd)
            self.seen[n]=stamp(os.stat(n,dir_fd=self.fd,follow_symlinks=False));self.check();return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    def read(self,n):
        with self.lock:
            self.check();require(n in ROLES,'Unregistered output read')
            fd=os.open(n,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=self.fd)
            try:
                s=stamp(os.fstat(fd));data=os.pread(fd,ROLES[n]+1,0)
                require(len(data)==s['bytes'] and s==stamp(os.fstat(fd))==self.seen[n],'Output read drift')
            finally:os.close(fd)
            self.check();return json.loads(data),dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    def final(self,required):
        require(set(required)<=self.check(),'Required final artifact absent');result={n:self.read(n) for n in sorted(self.seen)};self.check();return result
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None


class FailureSink:
    def __init__(self,out,owns=False,costs=None):self.out=out;self.owns=owns;self.costs=costs
    def clone(self):
        with self.out.lock:
            clone=object.__new__(Output);clone.__dict__=dict(self.out.__dict__);clone.fd=os.dup(self.out.fd)
            return FailureSink(clone,True,self.costs)
    def __enter__(self):return self
    def __exit__(self,*args):
        if self.owns:self.out.close()
    def write_json(self,name,value):self.out.write('failure.json',dict(status='failed_closed',attempt=1,raw_metadata_included=False,costs=self.costs,**CLOSED))

def guard_helper():
    spec=importlib.util.spec_from_file_location('r2_acquisition_failure_guard',GUARD);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m


class Source:
    def __init__(self,plan,generated):
        self.plan=plan;self.path=Path(plan['source']['path']);self.fd=None;self.db=None;self.parent_fd=None
        require(exact(self.path)==self.path and directory(self.path.parent)==plan['source']['parent_identity'],'Source directory differs')
        self.fd=os.open(self.path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        try:
            self.parent_fd=os.open(self.path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            fcntl.flock(self.parent_fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
            fcntl.flock(self.fd,fcntl.LOCK_SH|fcntl.LOCK_NB);self.check()
            self.db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=1)
            self.db.execute('PRAGMA query_only=ON');self.db.execute('PRAGMA mmap_size=0');self.db.execute('PRAGMA cache_size=-16384');self.db.execute('PRAGMA temp_store=MEMORY');self.db.execute('PRAGMA threads=0')
            self.db.execute('PRAGMA hard_heap_limit=268435456');self.db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,16<<10)
            require(self.db.execute('PRAGMA journal_mode').fetchone()[0]=='delete','Sealed DELETE-mode source required')
            self.db.execute('BEGIN');self.db.execute('SELECT count(*) FROM sqlite_schema').fetchone()
            if generated:
                v=self.db.execute('SELECT marker FROM generated_acquisition_fixture LIMIT 2').fetchall()
                require(len(v)==1 and json.loads(v[0][0])==dict(version=VERSION,scope='generated_only',fixture_id=plan['fixture']['fixture_id']),'Embedded generated marker differs')
            self.check()
        except BaseException:self.close();raise
    def check(self):
        require(directory(self.path.parent)==self.plan['source']['parent_identity'],'Source parent/mount changed')
        p=os.fstat(self.parent_fd);require(dict(device=p.st_dev,inode=p.st_ino,mount_id=mount(self.parent_fd))==self.plan['source']['parent_identity'],'Source parent descriptor changed')
        s=self.path.lstat();f=os.fstat(self.fd)
        require(stat.S_ISREG(s.st_mode) and stat.S_ISREG(f.st_mode) and s.st_nlink==f.st_nlink==1 and mount(self.fd)==self.plan['source']['parent_identity']['mount_id'] and stamp(s)==stamp(f)==self.plan['source']['state'],'Source complete state changed')
        require(all(not os.path.lexists(str(self.path)+x) for x in ('-wal','-shm','-journal')),'Source sidecar appeared')
    def full_hash(self,guard):
        self.check();h=hashlib.sha256();offset=0;t=time.monotonic()
        while b:=os.pread(self.fd,1<<20,offset):h.update(b);offset+=len(b);guard()
        self.check();require(offset==self.plan['source']['bytes'] and h.hexdigest()==self.plan['source']['sha256'],'Full attachment identity differs')
        return dict(bytes=offset,sha256=h.hexdigest(),seconds=time.monotonic()-t)
    def close(self):
        if self.db is not None:self.db.close();self.db=None
        if self.fd is not None:os.close(self.fd);self.fd=None
        if self.parent_fd is not None:os.close(self.parent_fd);self.parent_fd=None


def resources(pid=None):
    pid=os.getpid() if pid is None else pid
    # Process tree is one controlled worker. Any child of that worker refuses;
    # it is killed as part of the worker session before its parent can complete.
    text=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    try:io={k:int(v) for k,v in (x.split(':') for x in Path(f'/proc/{pid}/io').read_text().splitlines())}
    except PermissionError:
        # Linux may deny /proc/io for an exited unreaped worker. Only an
        # observed zombie is a normal wait4 handoff, never a live permission loss.
        if pid!=os.getpid() and Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]=='Z':
            raise ProcessLookupError('Exited worker awaiting wait4')
        raise
    return dict(cpu_seconds=(int(text[11])+int(text[12]))/os.sysconf('SC_CLK_TCK'),rss_bytes=int(text[21])*os.sysconf('SC_PAGE_SIZE'),io=io)

def available():
    return next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))

def disk(path):
    s=os.statvfs(path);return s.f_bavail*s.f_frsize

def local_guard(out,src=None):
    out.check()
    if src:src.check()
    require(available()>=LIMITS['host_running_available_bytes'] and disk(out.path)>=LIMITS['disk_available_bytes'],'Running host/disk floor')
    r=resources();require(r['rss_bytes']<=LIMITS['sampled_process_tree_rss_bytes'] and r['cpu_seconds']<=LIMITS['cpu_seconds'] and r['io']['rchar']<=LIMITS['logical_rchar_bytes'],'Worker resource cap')


def verify_schema(db,plan):
    for table,columns in TABLES.items():
        pk='capture_id' if table=='capture_metadata' else 'global_index'
        rows=db.execute('PRAGMA table_info('+table+')').fetchall()
        require(rows==[(i,k,'TEXT' if k in TEXT else 'INTEGER',0,None,int(k==pk)) for i,k in enumerate(columns)],'Exact producer-shaped SQL schema differs')
        require(db.execute('SELECT count(*) FROM '+table).fetchone()[0]==plan['counts'][table],'Table denominator differs')
    require(db.execute("SELECT count(*) FROM sqlite_schema WHERE type IN ('view','trigger')").fetchone()[0]==0,'Views/triggers are not admitted')
    require([r[2] for r in db.execute('PRAGMA index_info(capture_exports_capture)')]==['capture_id'],'Required ordered index differs')
    indexes={r[1]:r for r in db.execute('PRAGMA index_list(manifest_dates)')}
    require('manifest_date_uid' in indexes and indexes['manifest_date_uid'][2]==1 and indexes['manifest_date_uid'][4]==0 and [r[2] for r in db.execute('PRAGMA index_info(manifest_date_uid)')]==['image_uid'],'Exact full UID uniqueness index required')
    details=[r[3] for r in db.execute('EXPLAIN QUERY PLAN '+QUERY)]
    require(details==QUERY_PLAN,'Ordered projection query plan changed; no fallback/index creation')
    return details


def aggregate_new():
    return dict(captures=0,exports=0,multiple_raw_spellings=0,raw_histogram=Counter(),variant_classes=Counter(),multiple_variant_classes=Counter(),
                capture_first_provider=Counter(),capture_date_basis=Counter(),capture_date_resolution=Counter(),capture_census_status=Counter(),
                recorded_sequence_present=0,recorded_positive_creator=0,export_provider=Counter(),date_status=Counter(),recorded_precision=Counter(),time_coordinates=Counter(),provider_origins=Counter(),census_comparison=Counter(),
                provider_date_status=Counter(),provider_precision=Counter(),provider_time_coordinates=Counter(),provider_census_comparison=Counter())

def add_capture(total,cap,exports,manifests,result):
    total['captures']+=1;total['exports']+=result['exports'];total['multiple_raw_spellings']+=result['multiple_raw_spellings']
    n=result['raw_nonempty_variants'];require(type(n) is int and 0<=n<=32767,'Variant bound')
    require(result['variant_class'] in VARIANTS,'Semantic variant domain')
    total['raw_histogram'][str(n)]+=1;total['variant_classes'][result['variant_class']]+=1
    if n>1:total['multiple_variant_classes'][result['variant_class']]+=1
    total['capture_first_provider'][A.SOURCES[cap['source_code']]]+=1
    total['capture_date_basis'][str(cap['date_basis'])]+=1;total['capture_date_resolution'][str(cap['date_resolution'])]+=1
    total['capture_census_status'][result['census_status']]+=1
    for key in ('recorded_sequence_present','recorded_positive_creator'):total[key]+=result[key]
    for key,domain in (('date_status',STATUS),('recorded_precision',PRECISIONS),('time_coordinates',FRAMES),('provider_origins',set(A.ORIGINS.values())),('census_comparison',RELATIONS)):
        require(set(result[key])<=domain,'Finite semantic histogram domain differs');total[key].update(result[key])
    census=A.parse_recorded_date(str(cap['census_captured_at'])) if result['plausible_matched_census'] else None
    for row in manifests:
        provider=row['source'];d=A.parse_recorded_date(row['capture_date']);total['export_provider'][provider]+=1
        total['provider_date_status'][provider+'|'+d.status+':'+d.reason]+=1
        total['provider_precision'][provider+'|'+(d.precision or 'unresolved')]+=1
        total['provider_time_coordinates'][provider+'|'+(d.frame or 'unresolved')]+=1
        if census:total['provider_census_comparison'][provider+'|'+A.relation(d,census)]+=1


def compute(src,out,plan):
    start=time.monotonic();hashes=[src.full_hash(lambda:local_guard(out,src))]
    src.db.set_progress_handler(lambda:(local_guard(out,src) or 0),20000)
    details=verify_schema(src.db,plan);total=aggregate_new();groups=[];records=0;cap=None;exports=[];manifests=[];prior=None;peak_records=0;batch_count=0
    def flush():
        nonlocal groups,records,batch_count
        if not groups:return
        require(len(groups)<=1024 and records<=131072,'Preallocation batch bound exceeded')
        for group,res in zip(groups,A.audit_batch(groups)):add_capture(total,*group,res)
        batch_count+=1;groups=[];records=0;local_guard(out,src)
    def finish():
        nonlocal cap,exports,manifests,records,peak_records
        if cap is None:return
        require(len(exports)==cap['n_rows'],'Capture completeness differs')
        groups.append((cap,exports,manifests));records+=2*len(exports);peak_records=max(peak_records,records)
        cap=None;exports=[];manifests=[]
    cursor=src.db.execute(QUERY);require([d[0] for d in cursor.description]==[p+'_'+k for p,t in PREFIXES for k in TABLES[t]],'Projected aliases differ')
    for row in cursor:
        require(len(row)==sum(map(len,TABLES.values())) and all(not isinstance(v,str) or len(v.encode('utf-8'))<=154 for v in row),'Projected row width differs')
        vals={};offset=0
        for p,t in PREFIXES:vals[p]=dict(zip(TABLES[t],row[offset:offset+len(TABLES[t])])) ;offset+=len(TABLES[t])
        c=A.capture_from_sqlite(vals['c']);key=(c['capture_id'],vals['e']['global_index'])
        require(all(type(x) is int for x in key) and (prior is None or key>prior),'Strict explicit-key order differs');prior=key
        if cap is None or c['capture_id']!=cap['capture_id']:
            finish();n=c['n_rows'];require(type(n) is int and 1<=n<=32767,'Capture allocation count differs')
            if len(groups)>=1024 or records+2*n>131072:flush()
            require(records+2*n<=131072,'Refuse before capture allocation')
            # Conservative Python rows/dicts + pure-validator maps and runtime.
            require((records+2*n)*4096+(512<<20)<=LIMITS['sampled_process_tree_rss_bytes'],'Preallocation RSS estimate refuses')
            cap=c
        require(c==cap and len(exports)<cap['n_rows'],'Repeated capture fields/export count differs')
        exports.append(vals['e']);manifests.append(vals['m'])
        if (len(exports)&255)==0:local_guard(out,src)
    finish();flush()
    require(total['captures']==plan['counts']['capture_metadata'] and total['exports']==plan['counts']['capture_exports']==plan['counts']['manifest_dates'],'Complete projected denominator differs')
    require(dict(total['raw_histogram'])==plan['raw_histogram'] and total['multiple_raw_spellings']==sum(v for k,v in plan['raw_histogram'].items() if int(k)>1),'Raw variant census closure differs')
    require(sum(total['multiple_variant_classes'].values())==total['multiple_raw_spellings'],'All multiple-spelling cases must be classified')
    require(all(sum(total[k].values())==total['exports'] for k in ('date_status','recorded_precision','time_coordinates','provider_origins','export_provider','provider_date_status','provider_precision','provider_time_coordinates')),'Export histogram denominator differs')
    hashes.append(src.full_hash(lambda:local_guard(out,src)));verify_bindings(plan);local_guard(out,src)
    return dict(version=VERSION,scope=plan['scope'],aggregate={k:dict(sorted(v.items())) if isinstance(v,Counter) else v for k,v in total.items()},
                source_sha256=plan['source']['sha256'],full_hashes=hashes,ordered_projection_queries=1,query_plan=details,
                batch_captures_cap=1024,peak_batch_records=peak_records,batches=batch_count,
                worker_compute_seconds=time.monotonic()-start,precision='Exact retained text and integer/rational semantics; lexical bins are not instrument uncertainty.',**CLOSED)


def worker(admission_path,sha,actual):
    a,ab=admission(admission_path,sha,actual);p=a['plan']
    # The supervisor owns the flock. Inherit its exact open description, never
    # acquire another independent writer lock or create another output tree.
    fd=int(os.environ.pop('R2_ACQUISITION_OUTPUT_FD'));o=object.__new__(Output)
    o.plan=p;o.path=Path(p['output_parent'])/'operation';o.seen={};o.peak=0;o.lock=threading.RLock();o.fd=os.dup(fd);o.identity=directory(o.path)
    src=None
    try:
        g=o.read('generation.json')[0];claim=o.read('attempt_1.json')[0]
        require(g['admission']==ab and g['plan']==p and claim==dict(version=VERSION,attempt=1,pre_hash=True,admission_sha256=sha),'Durable pre-hash generation/claim differs')
        src=Source(p,not actual);result=compute(src,o,p);binding=o.write('summary.json',result)
        local_guard(o,src);o.write('worker_end.json',dict(status='complete',summary=binding,resources=resources(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,**CLOSED))
        final=o.final({'generation.json','attempt_1.json','summary.json','worker_end.json'})
        require(final['summary.json']==(result,binding),'Final worker summary readback differs');local_guard(o,src)
    finally:
        if src:src.close()
        o.close()


def deadline_watch(stop,context,seconds):
    """Independent of reporting/I/O progress; kill the worker session then self."""
    if stop.wait(max(0.0,seconds)):return
    try:
        proc=context.get('proc')
        if proc is not None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    finally:os._exit(70)


def run_actual(admission_path=None,expected_sha256=None):
    require(admission_path is not None and expected_sha256 is not None,'Exact external actual admission required')
    return supervise(admission_path,expected_sha256,actual=True)


def _supervise(admission_path,sha,actual,context):
    start=time.monotonic();a,ab=admission(admission_path,sha,actual);p=a['plan'];helper=guard_helper()
    require(all(os.environ.get(k)=='1' for k in THREADS) and R.J.pa.cpu_count()==R.J.pa.io_thread_count()==1,'Single-thread environment/Arrow pools required')
    require(available()>=LIMITS['host_entry_available_bytes'] and disk(p['output_parent'])>=LIMITS['disk_available_bytes'],'Entry host/disk floor')
    o=Output(p,True);src=None;proc=None;reaped=False;usage=None;child_peak=0;peak=0;child_io={};child_cpu=0;failure=None
    try:
        g=dict(version=VERSION,plan=p,admission=ab,output_identity=o.identity,**CLOSED);o.write('generation.json',g)
        claim=dict(version=VERSION,attempt=1,pre_hash=True,admission_sha256=sha);o.write('attempt_1.json',claim)
        src=Source(p,not actual) # held parent snapshot remains through final publication
        env=dict(os.environ,R2_ACQUISITION_OUTPUT_FD=str(o.fd))
        cmd=[sys.executable,'-m',__name__ if __name__!='__main__' else 'scripts.landscape_qualification.national.repeat_acquisition_actual','--worker','--admission',str(admission_path),'--sha256',sha]
        if actual:cmd.append('--actual')
        proc=subprocess.Popen(cmd,env=env,pass_fds=(o.fd,),start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);context['proc']=proc
        while True:
            pid,status,ru=os.wait4(proc.pid,os.WNOHANG)
            if pid:
                reaped=True;usage=ru;exitcode=os.waitstatus_to_exitcode(status);proc.returncode=exitcode;break
            done=threading.Event();errors=[];sample={}
            def probe():
                try:
                    local_guard(o,src)
                    try:
                        r=resources(proc.pid);sample.update(r)
                        children=Path(f'/proc/{proc.pid}/task/{proc.pid}/children').read_text().strip()
                        require(not children,'Unexpected worker descendants refused')
                    except (FileNotFoundError,ProcessLookupError):sample['finished_between_samples']=True
                except BaseException as exc:errors.append(exc)
                finally:done.set()
            threading.Thread(target=probe,daemon=True).start()
            require(done.wait(.5),'Guard probe timed out')
            if errors:raise errors[0]
            if sample.get('finished_between_samples'):continue
            me=resources();child_peak=max(child_peak,sample['rss_bytes']);peak=max(peak,me['rss_bytes']+sample['rss_bytes']);child_cpu=max(child_cpu,sample['cpu_seconds']);child_io=sample['io']
            require(time.monotonic()-_STARTED<=LIMITS['wall_seconds'] and me['cpu_seconds']+child_cpu<=LIMITS['cpu_seconds'] and peak<=LIMITS['sampled_process_tree_rss_bytes'] and me['io']['rchar']+child_io['rchar']<=LIMITS['logical_rchar_bytes'],'Whole process-tree resource cap')
            time.sleep(.05)
        require(exitcode==0,'Worker failed; no retry or partial result adoption')
        end=o.read('worker_end.json')[0];summary,sb=o.read('summary.json');require(end['status']=='complete' and end['summary']==sb,'Worker summary binding differs')
        verify_bindings(p);require(small(admission_path,sha)[0]==ab,'Admission changed');local_guard(o,src)
        me=resources();child_io=end['resources']['io'];cpu=me['cpu_seconds']+usage.ru_utime+usage.ru_stime
        require(cpu<=450 and me['io']['rchar']+child_io['rchar']+TERMINAL_READ_RESERVE<=8<<30 and time.monotonic()-_STARTED<=600 and (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss+usage.ru_maxrss)*1024<=2<<30,'Final total resource cap')
        report=dict(version=VERSION,status='complete',scope=p['scope'],attempt=1,admission=ab,summary=sb,
            parent_elapsed_seconds=time.monotonic()-start,process_elapsed_seconds=time.monotonic()-_STARTED,
            cpu_seconds=cpu,worker_external_cpu_seconds=usage.ru_utime+usage.ru_stime,worker_external_peak_rss_bytes=usage.ru_maxrss*1024,
            sampled_process_tree_peak_rss_bytes=max(peak,me['rss_bytes']+usage.ru_maxrss*1024),parent_resources=me,worker_terminal_resources=end['resources'],
            output_highwater_bytes=o.peak,terminal_read_reserve_bytes=TERMINAL_READ_RESERVE,logical_io_counter_scope='Parent current plus child terminal snapshot; missing readback/close tails conservatively reserved within the unchanged 8 GiB ceiling.',cost_boundary='Includes child import/execution/exit and parent validation; final end serialization/readback/parent cleanup remain in external process timing and guarded tail.',**CLOSED)
        eb=o.write('attempt_1_end.json',report);final=o.final(set(ROLES)-{'failure.json'})
        require(final['generation.json'][0]==g and final['attempt_1.json'][0]==claim and final['summary.json']==(summary,sb) and final['attempt_1_end.json']==(report,eb),'Final immutable artifact readback differs')
        local_guard(o,src);tail=resources()
        require(tail['cpu_seconds']+usage.ru_utime+usage.ru_stime<=450 and tail['io']['rchar']+child_io['rchar']+TERMINAL_READ_RESERVE<=8<<30,'Final publication resource cap')
        return report
    except BaseException as exc:
        failure=exc
        if proc and not reaped:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            _,status,usage=os.wait4(proc.pid,0);reaped=True;proc.returncode=os.waitstatus_to_exitcode(status)
        failure_costs=dict(process_elapsed_seconds=time.monotonic()-_STARTED,last_sampled_worker_io=child_io or None,last_sampled_worker_cpu_seconds=child_cpu,
            sampled_process_tree_peak_rss_bytes=peak,worker_reaped=reaped,worker_exit=None if proc is None else proc.returncode,
            reaped_worker_cpu_seconds=None if usage is None else usage.ru_utime+usage.ru_stime,
            reaped_worker_peak_rss_bytes=None if usage is None else usage.ru_maxrss*1024,
            complete_failure_io_known=False,external_complete_process_costs_required=True)
        helper.best_effort_failure_report(FailureSink(o,costs=failure_costs),RuntimeError('Acquisition audit failed closed'),'supervisor')
        raise
    finally:
        if src:src.close()
        o.close()


def supervise(admission_path,sha,actual=False):
    # Covers admission, imports already elapsed, source open, hash/query, final
    # publication and cleanup even if the main thread is blocked in filesystem I/O.
    stop=threading.Event();context={}
    threading.Thread(target=deadline_watch,args=(stop,context,LIMITS['wall_seconds']-(time.monotonic()-_STARTED)),daemon=True).start()
    try:return _supervise(admission_path,sha,actual,context)
    finally:stop.set()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--admission',required=True);parser.add_argument('--sha256',required=True);parser.add_argument('--actual',action='store_true');parser.add_argument('--worker',action='store_true');args=parser.parse_args()
    try:
        if args.worker:worker(args.admission,args.sha256,args.actual)
        else:supervise(args.admission,args.sha256,args.actual)
    except BaseException:
        print('Acquisition audit refused or failed closed; inspect aggregate receipts.',file=sys.stderr);return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
