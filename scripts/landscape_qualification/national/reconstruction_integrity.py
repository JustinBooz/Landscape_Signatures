"""C1 P0 opaque-byte integrity baseline. Actual access is disabled in v1.

No ZIP parsing, pickle loading, tensor/array interpretation or numerical purpose
is implemented. All member intervals come from separately bound header evidence.
Generated qualification is deliberately small; it is not a production cost run.
"""
from __future__ import annotations

import time
IMPORT_START = time.monotonic()
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import resource
import signal
import stat
import sys
import zlib

from . import national_metadata_actual as M

N = M.N
VERSION = 'c1_opaque_integrity_v1'
ACTUAL_ENABLED = False
LIMITS = dict(source_bytes=1199926111, files=7, members_per_file=64,
              fixture_source_bytes=8<<20, chunk_bytes=1<<20,
              wall_seconds=600, cpu_seconds=450, own_rss_bytes=4<<30,
              rchar_bytes=6<<30, worker_output_bytes=8<<20,
              external_output_bytes=8<<20, host_headroom_bytes=24<<30,
              disk_floor_bytes=40<<30, attempts=1)
REQUIRED_ENV = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                    NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
CLOSED = dict(numerical_access_authorized=False, tensor_mapping_verified=False,
              historical_scorer_memory_authenticated=False,
              national_population_qualified=False, downstream_admission=False)
STAT = {'path','resolved','device','inode','bytes','mtime_ns','ctime_ns'}
MOUNT = {'device','inode','mount_id'}


def require(ok, message):
    if not ok: raise ValueError(message)


def integer(x, lo=0, hi=(1<<63)-1):
    return type(x) is int and lo <= x <= hi


def digest(x):
    return hashlib.sha256(N.encoded(x)).hexdigest()


def hex_digest(x, n=64):
    return type(x) is str and len(x)==n and all(c in '0123456789abcdef' for c in x)


def path_text(x):
    require(type(x) is str and x.startswith('/') and str(PurePosixPath(x))==x
            and '..' not in PurePosixPath(x).parts, 'noncanonical absolute path')
    return x


def validate(plan):
    """Pure validation: no stat, header or source reads."""
    require(set(plan)=={'version','scope','fixture_id','files','evidence','sparse_reuse',
                       'output_parent','output_parent_mount','limits','closed'}, 'plan fields')
    require(plan['version']==VERSION and plan['limits']==LIMITS and plan['closed']==CLOSED, 'version/limits/scope drift')
    require(plan['scope'] in ('generated_fixture','actual_opaque_integrity'), 'scope')
    require((plan['scope']=='generated_fixture' and type(plan['fixture_id']) is str and
             plan['fixture_id'].startswith('generated:')) or
            (plan['scope']=='actual_opaque_integrity' and plan['fixture_id'] is None), 'fixture marker')
    path_text(plan['output_parent'])
    require(set(plan['output_parent_mount'])==MOUNT and all(integer(x) for x in plan['output_parent_mount'].values()), 'output mount shape')
    require(type(plan['evidence']) is dict and type(plan['sparse_reuse']) is dict, 'evidence records')
    require(type(plan['files']) is list and len(plan['files'])==7, 'exact seven-file roster')
    ids=set();paths=set();objects=set();total=0;members=0
    for f in plan['files']:
        require(set(f)=={'id','kind','stat','parent_mount','members','comparisons'}, 'file fields')
        require(type(f['id']) is str and 0<len(f['id'].encode())<=512 and f['id'] not in ids, 'file id duplicate/domain')
        ids.add(f['id']);s=f['stat'];require(set(s)==STAT, 'stat shape')
        require(path_text(s['path'])==s['resolved'] and s['path'] not in paths, 'path alias/duplicate')
        require(all(integer(s[k]) for k in STAT-{'path','resolved'}) and s['bytes']>0, 'stat integer domain')
        paths.add(s['path']);key=(s['device'],s['inode']);require(key not in objects, 'file identity alias');objects.add(key)
        require(set(f['parent_mount'])==MOUNT and all(integer(x) for x in f['parent_mount'].values())
                and f['parent_mount']['device']==s['device'], 'source mount shape')
        require(f['kind'] in ('dense','params','primary','invalid'), 'file kind')
        require(type(f['members']) is list and len(f['members'])<=LIMITS['members_per_file'], 'member bound')
        require(bool(f['members'])==(f['kind'] in ('dense','params')), 'opaque mask/ZIP role differs')
        names=set();end=0
        for m in f['members']:
            require(set(m)=={'name','bytes','data_offset','crc32'}, 'member fields')
            require(type(m['name']) is str and 0<len(m['name'].encode())<=2048 and m['name'] not in names, 'member name duplicate/domain')
            names.add(m['name'])
            require(integer(m['bytes']) and integer(m['data_offset']) and integer(m['crc32'],0,(1<<32)-1), 'member integer domain')
            require(m['data_offset']>=end and m['data_offset']+m['bytes']<=s['bytes'], 'member overlap/order/bounds')
            end=m['data_offset']+m['bytes'];members+=1
        c=f['comparisons'];require(set(c)=={'whole_sha256','whole_sha1_prefix','member_byte_references'}, 'comparison fields')
        require(c['whole_sha256'] is None or hex_digest(c['whole_sha256']), 'whole SHA domain')
        require(c['whole_sha1_prefix'] is None or (f['kind']=='params' and hex_digest(c['whole_sha1_prefix'],12)), 'prefix domain')
        require(type(c['member_byte_references']) is dict and len(c['member_byte_references'])<=8, 'byte references bound')
        for label,h in c['member_byte_references'].items():
            require(type(label) is str and 0<len(label.encode())<=256 and hex_digest(h), 'byte reference domain')
        total+=s['bytes']
    require([sum(f['kind']==k for f in plan['files']) for k in ('dense','params','primary','invalid')]==[4,1,1,1], 'role cardinality')
    cap=LIMITS['fixture_source_bytes'] if plan['scope']=='generated_fixture' else LIMITS['source_bytes']
    require(total<=cap, 'source extent cap')
    if plan['scope']=='actual_opaque_integrity':require(total==LIMITS['source_bytes'], 'actual exact extent')
    return dict(source_bytes=total, member_bytes=sum(m['bytes'] for f in plan['files'] for m in f['members']), members=members)


def small(path, cap=2<<20):
    p=Path(path);before=N.ident(p);require(before['bytes']<=cap,'small receipt cap')
    data=p.read_bytes();require(N.ident(p)==before,'small receipt drift')
    return json.loads(data),dict(stat=before,sha256=hashlib.sha256(data).hexdigest())


def code():
    paths=[Path(__file__),Path(M.__file__),Path(N.__file__),Path(N.R.__file__),Path(N.A.__file__),Path(__file__).parents[1]/'__init__.py']
    result={}
    for p in paths:
        before=N.ident(p);require(before['bytes']<=2<<20,'source code cap');b=p.read_bytes()
        require(N.ident(p)==before,'source code changed');result[str(p)]=dict(stat=before,sha256=hashlib.sha256(b).hexdigest())
    return result


def forecast(plan):
    """Complete conditional envelope, not an empirical current-drive rate."""
    n=validate(plan);params=next(f['stat']['bytes'] for f in plan['files'] if f['kind']=='params')
    updates=n['source_bytes']+2*n['member_bytes']+params
    chunks=sum((f['stat']['bytes']+LIMITS['chunk_bytes']-1)//LIMITS['chunk_bytes'] for f in plan['files'])
    # Sequential source I/O and hashing are deliberately added, not overlapped.
    # The remaining allowances include repeated path/fd/mount checks, receipts,
    # library startup, durable publication/readback and the external wrapper.
    terms=dict(source_io=n['source_bytes']/(5<<20), hash_and_crc=updates/(64<<20),
               guard_metadata=75.0, imports_admission=30.0,
               output_fsync_readback=30.0, external_start_stop=5.0)
    return dict(observed=False, source_bytes=n['source_bytes'], algorithm_update_bytes=updates,
                source_chunks=chunks, source_passes=1, sparse_payload_bytes=0,
                assumed_source_bytes_per_second=5<<20,
                assumed_aggregate_hash_crc_bytes_per_second=64<<20,
                allowances_seconds=terms, forecast_1_30_seconds=1.3*sum(terms.values()),
                cpu_allowance_seconds=240, read_character_allowance_bytes=LIMITS['rchar_bytes'],
                retained_and_transient_output_cap_bytes=LIMITS['worker_output_bytes']+LIMITS['external_output_bytes'],
                initial_static_preparation_and_generated_qualification_excluded=True,
                caveat='conditional envelope; exact P0 cold/current operation and G0 actual-size cost are unmeasured; prior bounded drive audit is separate evidence')


class Output(N.Output):
    ROLES={'generation.json':2<<20,'attempt_1.json':64<<10,
           'result.json':1<<20,'attempt_1_end.json':256<<10}
    def __init__(self,path,plan):
        self.plan=plan;self.published={}
        require(M.mount_binding(Path(path).parent,True)==plan['output_parent_mount'],'output mount drift')
        super().__init__(path,False)
    def check(self):
        require(M.mount_binding(self.parent,True)==self.plan['output_parent_mount'] and
                N.directory(self.path)==self.identity,'output path/mount drift')
        s=os.fstat(self.fd);require((s.st_dev,s.st_ino)==(self.identity['device'],self.identity['inode']),'output anchor drift')
        total=pending=0
        for p in self.path.iterdir():
            s=p.lstat();role=p.name.removesuffix('.pending');pending+=p.name.endswith('.pending')
            require(role in self.ROLES and stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size<=self.ROLES[role], 'output role/type/size')
            total+=s.st_size
        require(total<=LIMITS['worker_output_bytes'] and pending<=1,'output cap/pending count')
        for name,b in self.published.items():require(N.ident(self.path/name)==b['stat'],'published receipt changed/missing')
        return total
    def write(self,name,value,limit=None):
        require(name in self.ROLES,'output role');data=N.encoded(value)
        require(len(data)<=self.ROLES[name] and self.check()+len(data)<=LIMITS['worker_output_bytes'],'output byte cap')
        b=super().write(name,value,self.ROLES[name]);self.published[name]=b;return b
    def readback(self):
        self.check()
        for name,b in self.published.items():
            data=(self.path/name).read_bytes()
            require(N.ident(self.path/name)==b['stat'] and hashlib.sha256(data).hexdigest()==b['sha256'],'published receipt readback drift')
        self.check()


def io_counters():
    return {k:int(v) for k,v in (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}


class Budget:
    def __init__(self,parent):
        self.parent=parent;self.initial_io=io_counters();self.start=IMPORT_START
        self.source_bytes=self.member_sha_bytes=self.member_crc_bytes=self.params_sha1_bytes=0
        self.guard_calls=0
        self.owner=None;self.sources=None
    def guard(self,read_reserve=0):
        self.guard_calls+=1
        u=resource.getrusage(resource.RUSAGE_SELF)
        require(time.monotonic()-self.start<LIMITS['wall_seconds'],'wall deadline')
        require(u.ru_utime+u.ru_stime<LIMITS['cpu_seconds'],'CPU cap')
        require(u.ru_maxrss*1024<LIMITS['own_rss_bytes'],'RSS cap')
        require(io_counters()['rchar']+read_reserve+(64<<10)<LIMITS['rchar_bytes'],'rchar cap/reserve')
        mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        require(int(mem['MemAvailable'].split()[0])*1024>=LIMITS['host_headroom_bytes'],'host headroom')
        if self.owner is not None:self.owner.check()
        v=os.statvfs(self.parent);require(v.f_bavail*v.f_frsize>=LIMITS['disk_floor_bytes'],'disk floor')
        if self.sources is not None:self.sources.check()
    def costs(self):
        u=resource.getrusage(resource.RUSAGE_SELF);i=io_counters()
        return dict(wall_from_module_entry_seconds=time.monotonic()-self.start,
                    cpu_process_seconds=u.ru_utime+u.ru_stime,max_rss_bytes=u.ru_maxrss*1024,
                    process_io=i,source_read_bytes=self.source_bytes,
                    guard_calls=self.guard_calls,
                    whole_sha256_bytes=self.source_bytes,member_sha256_bytes=self.member_sha_bytes,
                    member_crc32_bytes=self.member_crc_bytes,params_sha1_bytes=self.params_sha1_bytes,
                    external_whole_process_time_required=True,
                    cost_cutoff='before final end-receipt encoding/publication; external process time closes that work')


class Sources:
    """Held descriptors and cooperative shared locks; detect boundary drift.

    No claim of atomic protection against adversarial writers that ignore locks.
    """
    def __init__(self,plan):
        self.plan=plan;self.opened=[]
        try:
            for f in plan['files']:
                p=Path(f['stat']['path']);ds=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
                self.opened.append((f,ds,None));fcntl.flock(ds,fcntl.LOCK_SH|fcntl.LOCK_NB)
                fd=os.open(p,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
                self.opened[-1]=(f,ds,fd);fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
            self.check()
        except BaseException:self.close();raise
    def check(self):
        for f,ds,fd in self.opened:
            require(fd is not None,'incomplete source open')
            p=Path(f['stat']['path']);s=os.fstat(fd);d=os.fstat(ds)
            require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and N.ident(p)==f['stat'],'source path identity drift')
            require((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==tuple(f['stat'][k] for k in ('device','inode','bytes','mtime_ns','ctime_ns')),'source descriptor identity drift')
            require(M.mount_binding(p.parent,True)==f['parent_mount'] and
                    (d.st_dev,d.st_ino,M.mount_id(ds))==tuple(f['parent_mount'][k] for k in ('device','inode','mount_id')),'source parent/mount drift')
    def close(self):
        for _,ds,fd in self.opened:
            if fd is not None:os.close(fd)
            os.close(ds)
        self.opened=[]


def stream_file(f,fd,budget):
    """One opaque sequential pass; all digests share the same buffer."""
    whole=hashlib.sha256();sha1=hashlib.sha1() if f['kind']=='params' else None
    state=[dict(sha=hashlib.sha256(),crc=0,count=0) for _ in f['members']]
    pos=0;size=f['stat']['bytes']
    while pos<size:
        amount=min(LIMITS['chunk_bytes'],size-pos);budget.guard(amount)
        b=os.pread(fd,amount,pos);require(len(b)==amount,'short source read')
        budget.source_bytes+=len(b);whole.update(b)
        if sha1 is not None:sha1.update(b);budget.params_sha1_bytes+=len(b)
        for m,s in zip(f['members'],state):
            lo=max(pos,m['data_offset']);hi=min(pos+len(b),m['data_offset']+m['bytes'])
            if lo<hi:
                v=memoryview(b)[lo-pos:hi-pos];s['sha'].update(v);s['crc']=zlib.crc32(v,s['crc']);s['count']+=len(v)
                budget.member_sha_bytes+=len(v);budget.member_crc_bytes+=len(v)
        pos+=len(b)
    budget.guard();members=[]
    for m,s in zip(f['members'],state):
        require(s['count']==m['bytes'],'member traversal not complete')
        members.append(dict(m,sha256=s['sha'].hexdigest(),observed_crc32=s['crc'],crc_matches=s['crc']==m['crc32']))
    h=whole.hexdigest();h1=sha1.hexdigest() if sha1 is not None else None;c=f['comparisons']
    comparisons=dict(whole_sha256_matches=None if c['whole_sha256'] is None else h==c['whole_sha256'],
        whole_sha1_prefix_matches=None if c['whole_sha1_prefix'] is None else h1.startswith(c['whole_sha1_prefix']),
        member_byte_reference_matches={label:[m['name'] for m in members if m['sha256']==ref]
                                       for label,ref in c['member_byte_references'].items()})
    mismatch=(any(not m['crc_matches'] for m in members) or comparisons['whole_sha256_matches'] is False
              or comparisons['whole_sha1_prefix_matches'] is False
              or any(not names for names in comparisons['member_byte_reference_matches'].values()))
    return dict(id=f['id'],kind=f['kind'],stat=f['stat'],parent_mount=f['parent_mount'],sha256=h,
                sha1=h1,members=members,comparisons=comparisons,comparison_mismatch=mismatch,
                member_semantics='opaque stored byte intervals; names and sizes do not certify tensor mapping')


def run(plan,admission_path,out,fixture_receipt=None):
    # Detach caller data before any source I/O. No callback or scope override.
    plan=json.loads(N.encoded(plan));counts=validate(plan)
    require(plan['scope']=='generated_fixture','actual opaque input entry disabled in this source version')
    require(fixture_receipt is not None,'external generated fixture receipt required')
    admission,ab=small(admission_path);marker,mb=small(fixture_receipt)
    require(set(admission)=={'approved','scope','plan_sha256','code','runtime','environment','fixture_receipt','output','limits'},'admission shape')
    require(admission['approved'] is True and admission['scope']=='generated_fixture' and admission['plan_sha256']==digest(plan)
            and admission['code']==code() and admission['fixture_receipt']==mb and admission['limits']==LIMITS
            and admission['runtime']==M.runtime() and admission['environment']==REQUIRED_ENV,'external admission binding')
    require(all(os.environ.get(k)==v for k,v in REQUIRED_ENV.items()),'one-thread/no-GPU environment required')
    require(set(marker)=={'kind','fixture_id','files'} and marker['kind']=='generated_opaque_integrity_fixture'
            and marker['fixture_id']==plan['fixture_id'] and marker['files']==[f['stat'] for f in plan['files']], 'fixture provenance binding')
    out=Path(out).absolute();parent=Path(plan['output_parent'])
    require(str(out)==admission['output'] and out.parent==parent and out==out.resolve(strict=False)
            and parent==parent.resolve(strict=True),'output binding/alias')
    protected=[Path(f['stat']['path']) for f in plan['files']]+[Path(admission_path).absolute(),Path(fixture_receipt).absolute()]
    require(all(out!=p and out not in p.parents and p not in out.parents for p in protected),'source/output overlap')
    require(all(p==p.resolve(strict=True) for p in protected),'source ancestor alias')
    budget=Budget(parent);budget.guard();owner=None;sources=None
    previous=signal.getsignal(signal.SIGALRM);old_timer=signal.getitimer(signal.ITIMER_REAL)
    require(old_timer==(0.0,0.0),'existing process timer prevents bounded ownership')
    def alarm(*_):raise TimeoutError('whole worker deadline, including final publication')
    signal.signal(signal.SIGALRM,alarm)
    signal.setitimer(signal.ITIMER_REAL,max(0.001,LIMITS['wall_seconds']-(time.monotonic()-IMPORT_START)))
    try:
        owner=Output(out,plan);budget.owner=owner
        owner.write('generation.json',dict(version=VERSION,plan=plan,admission=ab,fixture_receipt=mb,**CLOSED))
        owner.write('attempt_1.json',dict(attempt=1,scope=plan['scope'],pid=os.getpid(),
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                    start_ticks=int(Path('/proc/self/stat').read_text().split(')')[-1].split()[19]),
                    no_retry=True,source_bytes_before_claim=budget.source_bytes))
        sources=Sources(plan);budget.sources=sources;results=[]
        for f,_,fd in sources.opened:results.append(stream_file(f,fd,budget))
        require(budget.source_bytes==counts['source_bytes'],'one-pass source extent reconciliation')
        sources.check();owner.readback()
        def authorization_closure():
            require(small(admission_path)[1]==ab and small(fixture_receipt)[1]==mb and admission['code']==code()
                    and admission['runtime']==M.runtime(), 'authorization/code closure drift')
        authorization_closure()
        status='complete_mismatch' if any(r['comparison_mismatch'] for r in results) else 'complete_match'
        result=dict(version=VERSION,scope='generated_opaque_integrity',status=status,files=results,
                    counts=counts,sparse_reuse=plan['sparse_reuse'],cost=budget.costs(),**CLOSED)
        rb=owner.write('result.json',result);budget.guard();owner.readback()
        end=dict(status=status,attempt=1,result=rb,cost=budget.costs(),**CLOSED)
        owner.write('attempt_1_end.json',end);budget.guard();owner.readback();sources.check();authorization_closure();budget.guard()
        return end
    except BaseException as exc:
        # Never overwrite a partial or complete receipt. A missing end receipt
        # or nonzero external exit is failure even if result.json exists.
        if owner is not None:
            try:
                if not (owner.path/'attempt_1_end.json').exists() and not any(owner.path.glob('*.pending')):
                    owner.write('attempt_1_end.json',dict(status='failed',attempt=1,error=type(exc).__name__+': '+str(exc)[:2048],cost=budget.costs(),**CLOSED))
            except BaseException:pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        if sources is not None:sources.close()
        if owner is not None:owner.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--admission',required=True)
    p.add_argument('--fixture-receipt',required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    # Hard per-process CPU bound supplements sampled guards. The mandatory
    # external timeout starts before interpreter/import work and bounds cleanup.
    resource.setrlimit(resource.RLIMIT_CPU,(LIMITS['cpu_seconds'],LIMITS['cpu_seconds']))
    plan,pb=small(a.plan);end=run(plan,a.admission,a.output,a.fixture_receipt)
    require(small(a.plan)[1]==pb,'plan file closure drift')
    print(json.dumps(dict(status=end['status'],attempt=1,external_exit_required=True)))


if __name__=='__main__':main()
