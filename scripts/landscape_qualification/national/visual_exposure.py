"""Finite C0 projection for one frozen visual state; no feature-access authority.

Generated fixtures exercise the same sealed-snapshot and typed-output worker.
Actual execution requires a fresh externally admitted generation and exact plan.
No view extension, national input pass, imagery, feature or parameter reader.
"""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import stat
import time
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.landscape_qualification.national import national_metadata_actual as M

N, R, A = M.N, M.R, M.A
VERSION = 'visual_exposure_core_v2'
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
AUTH = BASE/'C0_join/visual_exposure'
DESIGN = AUTH/'projection_design_v1.json'
DESIGN_SHA = 'f77d06600604d24e2eb93bd57c35d349458e5effe1ab838f6ec86748a0eac011'
ROOT_REVIEW_SHA = '13dcf1e4cb2c7604d9c2961f46afdd536c97998531967018e9fbde577272354c'
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
C0 = BASE/'C0_join/full_city_v3_run_20261223/identity.sqlite'
C0_SHA = 'd631a5f15f0f5dea8d4a69ad250f3fea5b1c9d7afcc396f659b574b11d33315e'
COUNTS = dict(observations=243517,native_rows=243519,captures=157959,groups_native=16166,views_native=243018)
LIMITS = dict(rows=300000,batch_rows=4096,source_bytes=800<<20,fixture_rows=1000,fixture_source_bytes=8<<20,
              table_bytes=48<<20,output_bytes=128<<20,wall_seconds=600,cpu_seconds=450,
              own_rss_bytes=4<<30,entry_headroom_bytes=28<<30,host_headroom_bytes=24<<30,disk_floor_bytes=40<<30,attempts=1)
CLOSED = dict(feature_access_authorized=False,raw_image_access_authorized=False,independent_place_qualified=False,
              independent_occasion_qualified=False,upstream_exposure_qualified=False,gate_B_complete=False,national_population_qualified=False,
              purpose_access='separate_admission_required',historical_individual_access='unknown',
              selection_S_recorded_task='unknown_not_projected',selection_S_recorded_exposure='unknown_not_projected',
              dev_sample='unknown_not_projected',fit_half='unknown_not_projected',national_n_views_capture='unknown_not_projected')
REQUIRED_ENV = dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
PROTECTION_KINDS = dict(match_keys='table', geographic_reservations='view', policies='table',
                        identity_exposures='view', geographic_exposures='view', biel_links='table')
PROTECTIONS = tuple(PROTECTION_KINDS)
# Exact metadata domains. C0 stores SQL booleans as integer 0/1.
FIELDS = {
 'o':('global_index','image_uid','source'), 'p':('global_index','image_uid','city','source'),
 'r':('global_index','capture_id','canonical_row','row_role','source_code','view_slot','support_status','usable_bits','n_usable','retained_bits'),
 'k':('global_index','capture_id','canonical_row','row_role','source_code','view_slot','support_status','usable_bits','n_usable','retained_bits'),
 'c':('capture_id','group_id','capture_track','capture_supported','development_only','identity_stratum'),
 'g':('group_id','capture_track','development_only'),
 'vr':('global_index','capture_id','group_id','capture_track','usable_bits','n_usable','development_only'),
 'vk':('global_index','capture_id','group_id','capture_track','usable_bits','n_usable','development_only')}
TABLES = dict(o='observations',p='candidates',r='native_rows',k='native_rows',c='captures',g='groups_native',vr='views_native',vk='views_native')
JOIN = ''' FROM observations o LEFT JOIN candidates p ON p.global_index=o.global_index
 LEFT JOIN native_rows r ON r.global_index=o.global_index LEFT JOIN native_rows k ON k.global_index=r.canonical_row
 LEFT JOIN captures c ON c.capture_id=r.capture_id LEFT JOIN groups_native g ON g.group_id=c.group_id
 LEFT JOIN views_native vr ON vr.global_index=r.global_index LEFT JOIN views_native vk ON vk.global_index=k.global_index
 ORDER BY o.global_index'''
QUERY = 'SELECT '+','.join(a+'.'+f+' AS '+a+'__'+f for a,fs in FIELDS.items() for f in fs)+JOIN
ENUMS = {
 'fit_direct':('not_this_direct_fit_selector','exposed'),
 'fit_canonical_equivalent':('not_applicable','not_this_canonical_fit_selector','exposed'),
 'fit_same_capture':('excluded_from_fit_by_track','no_supported_view_in_this_bound_capture','exposed_national_support_flag'),
 'selection_S_rule_eligible_direct':('not_direct_selection_view','ineligible_fewer_than_two_cells','eligible'),
 'this_model_track_role':('fit','selection','calibration_excluded_from_fit_selection','test_excluded_from_fit_selection')}
BOOLS = ('selection_T_eligible_direct','selection_T_input_exposed_direct','selection_T_canonical_equivalent','selection_T_same_capture')
SCHEMA = pa.schema([pa.field(k,pa.int64(),nullable=False) for k in ('global_index','canonical_global_index','capture_id','group_id')]+
                   [pa.field(k,pa.uint8(),nullable=False) for k in ('source_code','city_code','row_role','capture_track','n_usable','development_only','capture_supported')]+
                   [pa.field(k,pa.uint8(),nullable=False) for k in ENUMS]+[pa.field(k,pa.bool_(),nullable=False) for k in BOOLS])


def require(ok,text):
    if not ok: raise ValueError(text+'; all feature access remains closed')


def integer(v,lo=0,hi=(1<<63)-1):
    return type(v) is int and lo<=v<=hi


def bits(v):
    require(type(v) is str and len(v)==16 and all(c in '0123456789abcdef' for c in v),'invalid exact uint64 mask')
    return int(v,16)


def project(row):
    """Refuse invalid joins; return closed-scope independent exposure labels."""
    x={a:{f:row[a+'__'+f] for f in fs} for a,fs in FIELDS.items()}
    o,p,r,k,c,g,vr,vk=(x[a] for a in FIELDS)
    for v in (o,p,r,k): require(integer(v['global_index']),'missing/invalid explicit global index')
    require(o['global_index']==p['global_index']==r['global_index'],'own explicit-key join differs')
    require(type(o['image_uid']) is str and 0<len(o['image_uid'].encode())<=512 and o['image_uid']==p['image_uid'],'UID namespace differs')
    require(p['city'] in ('biel','zurich') and p['source']==o['source'] and o['source'] in A.SOURCE_NAMES,'candidate namespace differs')
    for v in (r,k):
        require(integer(v['capture_id']) and integer(v['canonical_row']) and integer(v['row_role'],0,1) and integer(v['source_code'],0,len(A.SOURCE_NAMES)-1),'invalid native identity domain')
        require(type(v['view_slot']) is str and 0<len(v['view_slot'].encode())<=512,'unknown view slot')
        require(integer(v['support_status'],0,3) and integer(v['n_usable'],0,64),'unknown support domain')
        ub,rb=bits(v['usable_bits']),bits(v['retained_bits'])
        require(ub & ~rb==0 and ub.bit_count()==v['n_usable'],'support mask/popcount differs')
        require((v['support_status']!=0 or v['n_usable']>0) and (v['support_status']!=1 or rb==0)
                and (v['support_status']!=3 or v['n_usable']==0),'support status disagrees with mask')
    require(A.SOURCE_NAMES[r['source_code']]==o['source'],'row/manifest source differs')
    require(k['row_role']==0 and k['canonical_row']==k['global_index']==r['canonical_row'] and k['capture_id']==r['capture_id'] and k['view_slot']==r['view_slot'],'canonical capture/view join differs')
    require((r['row_role']==0)==(r['global_index']==k['global_index']),'canonical role differs')
    require(integer(c['capture_id']) and c['capture_id']==r['capture_id'] and integer(c['group_id']) and integer(g['group_id']) and c['group_id']==g['group_id'],'capture/group join missing')
    require(integer(c['capture_track'],0,3) and c['capture_track']==g['capture_track'] and integer(g['capture_track'],0,3),'track domain/join differs')
    require(integer(c['capture_supported'],0,1) and integer(c['development_only'],0,1) and integer(g['development_only'],0,1)
            and c['development_only']==g['development_only'] and integer(c['identity_stratum'],0,len(A.STRATA)-1),'boolean/stratum domain differs')
    def supported(v,w):
        expected=v['row_role']==0 and v['support_status']==0
        if not expected:
            require(all(value is None for value in w.values()),'unsupported/noncanonical view unexpectedly present')
            return False
        require(integer(w['global_index']) and w['global_index']==v['global_index'] and w['capture_id']==v['capture_id']
                and integer(w['capture_id']) and integer(w['group_id']) and w['group_id']==c['group_id']
                and integer(w['capture_track'],0,3) and w['capture_track']==c['capture_track']
                and integer(w['development_only'],0,1) and w['development_only']==c['development_only']
                and integer(w['n_usable'],1,64) and w['n_usable']==v['n_usable'] and bits(w['usable_bits'])==bits(v['usable_bits']),
                'supported canonical view missing or inconsistent')
        require(c['capture_supported']==1,'supported canonical view has unsupported capture')
        return True
    own,canonical=supported(r,vr),supported(k,vk);track=c['capture_track'];duplicate=r['row_role']==1;selected=own and track==1
    labels=dict(fit_direct='exposed' if own and track==0 else ENUMS['fit_direct'][0],
                fit_canonical_equivalent='not_applicable' if not duplicate else 'exposed' if canonical and track==0 else ENUMS['fit_canonical_equivalent'][1],
                fit_same_capture='excluded_from_fit_by_track' if track!=0 else 'exposed_national_support_flag' if c['capture_supported']==1 else 'no_supported_view_in_this_bound_capture',
                selection_T_eligible_direct=selected,selection_T_input_exposed_direct=selected,
                selection_T_canonical_equivalent=duplicate and canonical and track==1,selection_T_same_capture=track==1 and c['capture_supported']==1,
                selection_S_rule_eligible_direct='not_direct_selection_view' if not selected else 'eligible' if r['n_usable']>=2 else 'ineligible_fewer_than_two_cells',
                this_model_track_role=ENUMS['this_model_track_role'][track])
    return dict(global_index=o['global_index'],canonical_global_index=k['global_index'],capture_id=c['capture_id'],group_id=c['group_id'],
                source_code=r['source_code'],city_code=('biel','zurich').index(p['city']),row_role=r['row_role'],capture_track=track,
                n_usable=r['n_usable'],development_only=c['development_only'],capture_supported=c['capture_supported'],**labels)


def encode_row(row):
    return {k:ENUMS[k].index(v) if k in ENUMS else v for k,v in row.items()}


def small(path,limit=8<<20):
    p=Path(path);before=N.ident(p);require(before['bytes']<=limit,'small source exceeds bound')
    b=p.read_bytes();require(N.ident(p)==before,'small source drift')
    return dict(stat=before,sha256=hashlib.sha256(b).hexdigest())


def code_bindings():
    paths=[Path(__file__),Path(M.__file__),Path(N.__file__),Path(R.__file__),Path(A.__file__),Path(__file__).parents[1]/'__init__.py']
    return {str(p):small(p) for p in paths}


def cost(source_bytes):
    total=5*source_bytes+(144<<20)+(32<<20)
    return dict(io_allowance_bytes=total,full_source_hash_bytes=source_bytes,query_read_allowance_bytes=4*source_bytes,
                output_write_hash_readback_allowance_bytes=144<<20,small_source_io_allowance_bytes=32<<20,
                assumed_io_bytes_per_second=20<<20,stream_cpu_allowance_seconds=180,forecast_with_1_30_seconds=1.3*(total/(20<<20)+180),
                observed=False,one_attempt_per_generation=True)


def make_plan(source,output_parent,scope,counts,expected_sha,fixture_id=None):
    source=Path(source).absolute();parent=Path(output_parent).absolute()
    require(source==source.resolve(strict=True) and parent==parent.resolve(strict=True),'source/output path alias')
    bound=N.ident(source);limit=LIMITS['fixture_source_bytes'] if scope=='generated_fixture' else LIMITS['source_bytes']
    require(bound['bytes']<=limit and set(counts)==set(COUNTS) and all(integer(v,0,LIMITS['rows']+2) for v in counts.values()),'source/count finite bound')
    require(0<counts['observations']<=LIMITS['rows'] and counts['observations']<=counts['native_rows'],'invalid denominator')
    require(scope in ('generated_fixture','actual_c0_metadata'),'unknown scope')
    if scope=='generated_fixture':require(counts['observations']<=LIMITS['fixture_rows'] and type(fixture_id) is str and fixture_id.startswith('generated:'),'fixture scope missing')
    else:require(source==C0 and expected_sha==C0_SHA and counts==COUNTS and fixture_id is None,'actual source substitution')
    forecast=cost(bound['bytes']);require(forecast['forecast_with_1_30_seconds']<=LIMITS['wall_seconds'],'forecast exceeds attempt')
    return dict(version=VERSION,scope=scope,model_id=MODEL,source=dict(stat=bound,sha256=expected_sha,mount=M.mount_binding(source)),
                source_parent=dict(path=str(source.parent),identity=N.directory(source.parent),mount=M.mount_binding(source.parent,True)),
                output_parent=str(parent),output_parent_mount=M.mount_binding(parent,True),counts=counts,fixture_id=fixture_id,
                code=code_bindings(),runtime=dict(M.runtime(),sqlite=sqlite3.sqlite_version),limits=LIMITS,
                cost_forecast=forecast,required_environment=REQUIRED_ENV,protection_relations=list(PROTECTIONS),**CLOSED)


def actual_plan(output_parent):
    """Small authorities and file identities only; no SQLite connection or rows."""
    b=small(DESIGN);require(b['sha256']==DESIGN_SHA,'accepted design changed')
    d=json.loads(DESIGN.read_text());authorities={str(DESIGN):b}
    root_review=AUTH/'projection_design_v1_root_review.json';rb=small(root_review)
    require(rb['sha256']==ROOT_REVIEW_SHA,'accepted core design review changed');authorities[str(root_review)]=rb
    for path,expected in d['current_source_bindings'].items():
        observed=small(path);require(observed['sha256']==expected['sha256'] and observed['stat']['bytes']==expected['bytes'],'accepted authority drift')
        authorities[path]=observed
    plan=make_plan(C0,output_parent,'actual_c0_metadata',COUNTS,C0_SHA)
    plan['authorities']=authorities
    require(2*sum(x['stat']['bytes'] for x in [*authorities.values(),*plan['code'].values()])<=32<<20,'small-source I/O forecast exceeded')
    return plan


class Budget:
    def __init__(self,parent):
        self.start=time.monotonic();self.cpu=time.process_time();self.io=A.Audit.io_counters();self.parent=Path(parent);self.owner=None;self.source=None
        self.hash_bytes=0;self.rows=0;self.readback_rows=0;self.phase='admission';self.sql_ticks=0
    def guard(self):
        require(time.monotonic()-self.start<=LIMITS['wall_seconds'] and time.process_time()-self.cpu<=LIMITS['cpu_seconds'],'time budget exhausted')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=LIMITS['own_rss_bytes'],'own RSS budget exhausted')
        mem=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        require(mem>=LIMITS['host_headroom_bytes'],'host headroom below floor')
        require(os.statvfs(self.parent).f_bavail*os.statvfs(self.parent).f_frsize>=LIMITS['disk_floor_bytes'],'output free-space floor')
        if self.owner:self.owner.check()
        if self.source:self.source.check()
    def progress(self):
        self.sql_ticks+=1
        try:self.guard();return 0
        except Exception:return 1
    def costs(self):
        io=A.Audit.io_counters()
        return dict(wall_seconds=time.monotonic()-self.start,cpu_seconds=time.process_time()-self.cpu,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,hash_bytes=self.hash_bytes,
                    projected_rows=self.rows,readback_rows=self.readback_rows,sqlite_progress_callbacks=self.sql_ticks,
                    io_delta={k:io[k]-self.io.get(k,0) for k in io},phase=self.phase,
                    hash_counter_scope='snapshot, worker binding checks and output hash; preflight small hashes included in process I/O/time only')


class Output(N.Output):
    ROLES={'generation.json':4<<20,'attempt_1.json':64<<10,'summary.json':8<<20,'attempt_1_end.json':4<<20,'exposure.parquet':48<<20}
    def __init__(self,path,plan):
        self.table_identity=None
        self.plan=plan;require(M.mount_binding(Path(path).parent,True)==plan['output_parent_mount'],'output parent drift')
        super().__init__(path,False)
    def write(self,name,value,limit=1<<20):
        # N.Output's reviewed exclusive-link publication, using this worker's
        # role/total caps rather than N's unrelated 64 MiB acquisition cap.
        self.check();data=N.encoded(value)
        require(name in self.ROLES and len(data)<=min(limit,self.ROLES[name]),'receipt exceeds role allowance')
        require(self.check()+len(data)<=LIMITS['output_bytes'],'output byte allowance exceeded')
        require(not any(p.name.endswith('.pending') for p in self.path.iterdir()),'prior pending artifact requires review')
        pending=name+'.pending'
        fd=os.open(pending,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
        with os.fdopen(fd,'wb') as f:
            f.write(data);f.flush();os.fsync(f.fileno());inode=os.fstat(f.fileno()).st_ino
        self.check();os.link(pending,name,src_dir_fd=self.fd,dst_dir_fd=self.fd,follow_symlinks=False)
        require(os.stat(name,dir_fd=self.fd,follow_symlinks=False).st_ino==inode,'published receipt replacement')
        os.unlink(pending,dir_fd=self.fd);os.fsync(self.fd);self.check()
        return dict(stat=N.ident(self.path/name),sha256=hashlib.sha256(data).hexdigest())
    def failure(self,value):
        # A stranded table.pending stays intact. Write one fresh bounded failure
        # receipt directly, so failure reporting does not create a second temp.
        self.check();data=N.encoded(value);require(len(data)<=self.ROLES['attempt_1_end.json'],'failure receipt cap')
        fd=os.open('attempt_1_end.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.fsync(self.fd);self.check()
    def check(self):
        require(M.mount_binding(self.parent,True)==self.plan['output_parent_mount'] and N.directory(self.path)==self.identity,'output path/mount drift')
        st=os.fstat(self.fd);require((st.st_dev,st.st_ino)==(self.identity['device'],self.identity['inode']),'output anchor drift')
        if self.table_identity is not None:
            require(N.ident(self.path/'exposure.parquet')==self.table_identity,'published table identity drift')
        total=pending=0
        for p in self.path.iterdir():
            st=p.lstat();role=p.name.removesuffix('.pending');pending+=p.name.endswith('.pending')
            require(role in self.ROLES and stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size<=self.ROLES[role],'output artifact/role drift')
            total+=st.st_size
        require(total<=LIMITS['output_bytes'] and pending<=1,'output allowance/pending count exceeded')
        return total


class Snapshot:
    """Pinned DELETE-mode source with held SQLite read transaction before hashing.

    Advisory locks coordinate cooperating owners. Boundary checks detect drift;
    they are not an atomic guarantee against arbitrary hostile external races.
    """
    def __init__(self,plan,budget):
        self.plan,self.budget=plan,budget;self.path=Path(plan['source']['stat']['path']);self.fds=[];self.db=None
        try:
            for p,isdir in [(self.path.parent,True),(self.path,False)]:
                fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECTORY if isdir else os.O_NONBLOCK));self.fds.append(fd);fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
            self.check();self.db=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=1)
            self.db.row_factory=sqlite3.Row
            for q in ['PRAGMA query_only=ON','PRAGMA cache_size=-65536','PRAGMA temp_store=MEMORY','PRAGMA threads=0']:self.db.execute(q)
            self.db.set_progress_handler(budget.progress,20000)
            require(self.db.execute('PRAGMA journal_mode').fetchone()[0]=='delete','C0 not sealed DELETE mode')
            self.db.execute('BEGIN');self.db.execute('SELECT name FROM sqlite_master LIMIT 1').fetchone()
            if plan['scope']=='generated_fixture':
                found=self.db.execute('SELECT marker FROM generated_fixture_marker LIMIT 2').fetchall()
                require(len(found)==1 and found[0][0]==plan['fixture_id'],'generated marker missing/different')
            else:require(self.db.execute("SELECT 1 FROM sqlite_master WHERE name='generated_fixture_marker'").fetchone() is None,'fixture cannot substitute actual C0')
            self.check()
        except BaseException:self.close();raise
    def check(self):
        p=self.plan;require(N.ident(self.path)==p['source']['stat'] and M.mount_binding(self.path)==p['source']['mount'],'source file identity drift')
        st=os.fstat(self.fds[1]);require((st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)==tuple(p['source']['stat'][k] for k in ('device','inode','bytes','mtime_ns','ctime_ns')),'pinned source drift')
        require(N.directory(self.path.parent)==p['source_parent']['identity'] and M.mount_binding(self.path.parent,True)==p['source_parent']['mount'],'source parent drift')
        st=os.fstat(self.fds[0]);require((st.st_dev,st.st_ino)==tuple(p['source_parent']['identity'][k] for k in ('device','inode')),'source parent anchor drift')
        require(not any(os.path.lexists(str(self.path)+s) for s in ('-wal','-shm','-journal')),'unsealed SQLite sidecar')
    def verify(self):
        h=hashlib.sha256();offset=0
        while True:
            self.budget.guard();b=os.pread(self.fds[1],1<<20,offset)
            if not b:break
            offset+=len(b);self.budget.hash_bytes+=len(b);h.update(b)
        require(offset==self.plan['source']['stat']['bytes'] and h.hexdigest()==self.plan['source']['sha256'],'source full hash differs')
        self.check()
    def close(self):
        if self.db:self.db.close();self.db=None
        for fd in reversed(self.fds):os.close(fd)
        self.fds=[]


def verify_schema(snapshot,plan):
    db=snapshot.db
    for alias,fields in FIELDS.items():
        table=TABLES[alias];info={r[1]:r for r in db.execute('PRAGMA table_info('+table+')')}
        require(set(fields)<=set(info),'required C0 fields missing')
        key=fields[0];require(info[key][5]==1,'explicit primary key missing')
        for f in fields:
            expected='TEXT' if f in ('image_uid','source','city','view_slot','usable_bits','retained_bits') else 'INTEGER'
            require(info[f][2].upper()==expected,'C0 SQL field type differs')
    for name,count in plan['counts'].items():require(db.execute('SELECT count(*) FROM '+name).fetchone()[0]==count,'C0 count changed: '+name)
    require(db.execute('SELECT count(*) FROM candidates').fetchone()[0]==plan['counts']['observations'],'candidate denominator differs')
    for name,kind in PROTECTION_KINDS.items():
        found=db.execute('SELECT type FROM sqlite_master WHERE name=?',(name,)).fetchone()
        require(found is not None and found[0]==kind,'protection relation missing or producer kind differs: '+name)
    snapshot.check()


def _verify_small(plan,budget):
    for path,b in {**plan['code'],**plan.get('authorities',{})}.items():
        budget.guard();observed=small(path);budget.hash_bytes+=observed['stat']['bytes'];require(observed==b,'source/authority binding changed')


def _run(plan,out,admission_binding=None,budget=None):
    """Internal worker: callers must use generated or exact-admission entry points."""
    out=Path(out).absolute();source=Path(plan['source']['stat']['path']);parent=out.parent
    require(parent==Path(plan['output_parent']) and parent==parent.resolve(strict=True),'output parent differs')
    require(not out.exists() and out!=source and not source.is_relative_to(out),'fresh disjoint output required')
    require(plan['version']==VERSION and plan['model_id']==MODEL and plan['limits']==LIMITS and plan['runtime']==dict(M.runtime(),sqlite=sqlite3.sqlite_version),'generation/runtime changed')
    require(plan['code']==code_bindings() and all(plan.get(k)==v and type(plan.get(k)) is type(v) for k,v in CLOSED.items()),'source or closed scope changed')
    require(plan['protection_relations']==list(PROTECTIONS) and plan['required_environment']==REQUIRED_ENV,'protection/runtime references changed')
    require(plan['scope']=='generated_fixture' or admission_binding is not None,'actual metadata admission required')
    if plan['scope']=='actual_c0_metadata':
        require(small(admission_binding['stat']['path'])==admission_binding,'admission binding changed before body access')
        admitted=json.loads(Path(admission_binding['stat']['path']).read_text())
        require(admitted.get('plan')==plan and admitted.get('approved') is True and admitted.get('version')==VERSION
                and admitted.get('scope')=='actual_c0_metadata' and admitted.get('one_attempt') is True
                and admitted.get('feature_access_authorized') is False and admitted.get('output_name')==out.name,'actual worker plan/admission correspondence differs')
    if budget is None:budget=Budget(parent)
    budget.parent=parent;budget.guard()
    available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    require(available>=LIMITS['entry_headroom_bytes'],'entry headroom below shared gate')
    owner=Output(out,plan);budget.owner=owner;snapshot=None;published=None
    try:
        generation=dict(plan=plan,admission=admission_binding,output_identity=owner.identity,parent_identity=owner.parent_identity,**CLOSED)
        gb=owner.write('generation.json',generation,4<<20)
        claim=owner.write('attempt_1.json',dict(version=VERSION,generation_sha256=gb['sha256'],attempt=1,source_verification_pending=True,**CLOSED),64<<10)
        budget.phase='source_snapshot_and_hash';_verify_small(plan,budget);snapshot=Snapshot(plan,budget);budget.source=snapshot;snapshot.verify()
        budget.phase='schema_and_counts';verify_schema(snapshot,plan)
        metadata=dict(version=VERSION,model_id=MODEL,c0_sha256=plan['source']['sha256'],identity_key=['c0_sha256','global_index'],
                      enum_dictionary=ENUMS,city_dictionary=['biel','zurich'],source_dictionary=A.SOURCE_NAMES,
                      protection_reference=dict(c0_path=str(source),c0_sha256=plan['source']['sha256'],relations=list(PROTECTIONS),row_key='global_index'),**CLOSED)
        schema=SCHEMA.with_metadata({b'landscape_exposure':N.encoded(metadata)})
        fd=os.open('exposure.parquet.pending',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=owner.fd)
        initial=os.fstat(fd);counts={k:Counter() for k in ENUMS};previous=-1;digest=hashlib.sha256()
        budget.phase='project_and_write'
        with os.fdopen(fd,'wb') as stream:
            with pq.ParquetWriter(stream,schema,compression='zstd',use_dictionary=True) as writer:
                cursor=snapshot.db.execute(QUERY)
                while True:
                    budget.guard();batch=cursor.fetchmany(LIMITS['batch_rows'])
                    if not batch:break
                    output=[]
                    for raw in batch:
                        row=project(raw);require(row['global_index']>previous,'duplicate/nonmonotonic projected key');previous=row['global_index']
                        budget.rows+=1;require(budget.rows<=plan['counts']['observations'],'projection exceeds denominator')
                        for k in counts:counts[k][row[k]]+=1
                        encoded=encode_row(row);digest.update(N.encoded(encoded));output.append(encoded)
                    writer.write_table(pa.Table.from_pylist(output,schema=schema));stream.flush();budget.guard()
            stream.flush();os.fsync(stream.fileno());require(os.fstat(stream.fileno()).st_ino==initial.st_ino,'output stream identity drift')
        require(budget.rows==plan['counts']['observations'],'incomplete projected denominator')
        budget.phase='typed_readback';pending=out/'exposure.parquet.pending';binding=small(pending,LIMITS['table_bytes']);budget.hash_bytes+=binding['stat']['bytes']
        require((binding['stat']['device'],binding['stat']['inode'])==(initial.st_dev,initial.st_ino),'pending output replaced')
        checkhash=hashlib.sha256();last=-1
        with pq.ParquetFile(pending) as pf:
            require(pf.schema_arrow.equals(schema,check_metadata=True) and pf.metadata.num_rows==budget.rows,'typed output schema/count differs')
            for batch in pf.iter_batches(batch_size=LIMITS['batch_rows'],use_threads=False):
                budget.guard()
                for row in batch.to_pylist():
                    require(row['global_index']>last,'readback key differs');last=row['global_index'];checkhash.update(N.encoded(row));budget.readback_rows+=1
        require(budget.readback_rows==budget.rows and checkhash.digest()==digest.digest() and N.ident(pending)==binding['stat'],'typed readback content changed')
        owner.check();os.link('exposure.parquet.pending','exposure.parquet',src_dir_fd=owner.fd,dst_dir_fd=owner.fd,follow_symlinks=False)
        require(os.stat('exposure.parquet',dir_fd=owner.fd,follow_symlinks=False).st_ino==initial.st_ino,'table publication drift')
        os.unlink('exposure.parquet.pending',dir_fd=owner.fd);os.fsync(owner.fd);owner.check()
        published=dict(stat=N.ident(out/'exposure.parquet'),sha256=binding['sha256'],logical_rows_sha256=digest.hexdigest())
        owner.table_identity=published['stat'];owner.check()
        budget.phase='closure';_verify_small(plan,budget);snapshot.check()
        if admission_binding:require(small(admission_binding['stat']['path'])==admission_binding,'admission changed at closure')
        require(owner.read('generation.json',4<<20)==(generation,gb),'generation changed at closure')
        require(owner.read('attempt_1.json',64<<10)[1]==claim,'claim changed at closure')
        summary=dict(rows=budget.rows,counts={k:dict(v) for k,v in counts.items()},table=published,metadata=metadata,**CLOSED)
        owner.write('summary.json',summary,8<<20);budget.guard()
        end=dict(status='complete',scope=plan['scope'],actual_metadata_acquired=plan['scope']=='actual_c0_metadata',claim=claim,table=published,costs=budget.costs(),**CLOSED)
        owner.write('attempt_1_end.json',end,4<<20);return end
    except BaseException as error:
        try:
            owner.failure(dict(status='failed_closed',scope=plan['scope'],error_type=type(error).__name__,error=str(error)[:2048],
                        complete=False,table=published,costs=budget.costs(),**CLOSED))
        except BaseException:pass
        raise
    finally:
        budget.source=None
        if snapshot:snapshot.close()
        owner.close()


def run_generated(source,out,counts,fixture_id):
    """Generated-only source assertion; embedded marker checked under snapshot."""
    budget=Budget(Path(out).parent);budget.guard()
    b=small(source,LIMITS['fixture_source_bytes'])
    plan=make_plan(source,Path(out).parent,'generated_fixture',counts,b['sha256'],fixture_id)
    return _run(plan,out,budget=budget)


def run_admitted(path,expected_sha):
    budget=Budget(Path(path).absolute().parent);budget.guard()
    bound=small(path);require(bound['sha256']==expected_sha,'exact admission digest required')
    a=json.loads(Path(path).read_text());require(set(a)=={'version','approved','approved_by','scope','plan','output_name','one_attempt','feature_access_authorized'},'admission schema differs')
    require(a['version']==VERSION and a['approved'] is True and type(a['approved_by']) is str and bool(a['approved_by'].strip())
            and a['scope']=='actual_c0_metadata' and a['one_attempt'] is True and a['feature_access_authorized'] is False,'actual projection closed without separate admission')
    name=a['output_name'];require(type(name) is str and name not in ('','.','..') and Path(name).name==name,'fresh generation name required')
    require(all(os.environ.get(k)==v for k,v in REQUIRED_ENV.items()),'actual worker requires one-thread/no-GPU environment')
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    require(a['plan']==actual_plan(a['plan']['output_parent']),'admitted preflight/source changed')
    return _run(a['plan'],Path(a['plan']['output_parent'])/name,bound,budget)


def main():
    p=argparse.ArgumentParser();p.add_argument('--admission',type=Path,required=True);p.add_argument('--admission-sha256',required=True)
    args=p.parse_args();print(json.dumps(run_admitted(args.admission,args.admission_sha256),indent=2))

if __name__=='__main__':main()
