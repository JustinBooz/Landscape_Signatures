"""Finite, externally admitted regional reconstruction engineering operation.

No roster selection or national estimand. At most eight complete original images;
token and panel-conditional capture accounts have identical declared support.
Generated fixtures and actual existing sources retain different scope labels.
The exact externally supplied admission digest is mandatory in both cases.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import stat
import sys
import time

import numpy as np

from . import reconstruction as K
from . import reconstruction_runner as R
from . import reconstruction_source as S
from . import reconstruction_weights as W

VERSION = 'c1_regional_engineering_operation_v1'
SCOPES = ('generated_fixture_only', 'approved_existing_region_engineering')
CLOSED = dict(national_population_qualified=False, national_retention_qualified=False,
              scientific_adoption=False, gate_B_complete=False, additional_feature_access_authorized=False)
require = K.require


@dataclass(frozen=True)
class Limits:
    max_admission_bytes: int
    max_metadata_bytes: int
    max_output_bytes: int
    max_rss_bytes: int
    min_available_bytes: int
    min_free_bytes: int
    max_seconds: float
    max_process_rchar: int
    max_attempts: int

    def __post_init__(self):
        for k, v in asdict(self).items():
            require(type(v) in (int, float) and not isinstance(v, bool) and math.isfinite(v) and v > 0,
                    'Invalid operation budget: ' + k)
            if k != 'max_seconds': require(type(v) is int, 'Integer operation budget required')
        require(self.max_attempts == 2, 'Exactly two finite attempt slots required')


def code_binding():
    result={}
    for name in (__file__, K.__file__, R.__file__, S.__file__, W.__file__):
        p=Path(name).resolve();before=_pin(p)
        require(before['bytes']<=512<<10,'Source code exceeds bounded binding allowance')
        with p.open('rb') as f:data=f.read((512<<10)+1)
        require(len(data)==before['bytes'] and _pin(p)==before,'Source code changed during binding')
        result[str(p)]=R.sha(data)
    return result


def runtime_binding():
    return dict(source=S.runtime_binding(), executable=sys.executable, sqlite=R.sqlite3.sqlite_version,
                environment={k: os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES')})


def _pin(path):
    p=Path(path);s=p.lstat()
    require(p.is_absolute() and p.resolve()==p and stat.S_ISREG(s.st_mode) and s.st_nlink==1,
            'Metadata must be an unaliased regular file')
    return dict(path=str(p),device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)


def _load(path, maximum, expected=None):
    before=_pin(path);require(before['bytes']<=maximum,'Small metadata exceeds budget')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        opened=os.fstat(fd);require((opened.st_dev,opened.st_ino)==(before['device'],before['inode']),'Metadata replaced before read')
        data=os.read(fd,maximum+1)
        require(len(data)==before['bytes'] and _pin(path)==before,'Metadata changed during read')
    finally:os.close(fd)
    binding=dict(identity=before,sha256=R.sha(data))
    require(expected is None or binding==expected,'Bound metadata changed')
    return json.loads(data),binding


def metadata_binding(path):
    """Small review receipts only. Never call on observations or model payloads."""
    return _load(Path(path).absolute(),16<<20)[1]


@dataclass(frozen=True)
class _RunnerContract:
    scope: str
    accounts: tuple
    key_names: tuple
    source_sha256: str
    manifest_sha256: str
    manifest_images: int


class _Source(S.RegionalSource):
    def __init__(self, operation):
        self._operation=operation
        super().__init__(operation.plan['source_contract'],operation.plan['source_admission'],operation.source_limits)

    def guard(self):
        self._operation.guard()
        super().guard()


class _WeightedSource:
    def __init__(self, operation): self.operation=operation
    def binding(self):
        o=self.operation
        return dict(scope=o.scope,source=o.source.binding(),census_sha256=o.plan['census_sha256'],
                    operation_admission_sha256=o.admission_sha,version=VERSION)
    def manifest(self): return self.operation.source.manifest()
    def read(self, ordinal):
        o=self.operation;record=o.source.read(ordinal)
        present=sum(1<<i for i,v in enumerate(record.present) if v)
        retained=sum(1<<i for i,v in enumerate(record.retained) if v)
        W.verify_observed_support(o.plan['census'],ordinal,present_bits=present,retained_bits=retained)
        for name in ('token','capture'):
            require(record.weights[name].dtype==np.float64 and
                    np.array_equal(record.weights[name],np.asarray(o.plan['census']['images'][ordinal]['weights'][name],np.float64)),
                    'Observed account weights differ; stop without renormalizing')
        o.counters['support_verifications']+=1
        return record


def authorize_runner(operation, out, contract, limits, source, decoders):
    """The only runner seam: concrete, live, owned, already admitted operation.

    This is not a capability against deliberate mutation of private Python state.
    No caller-supplied validator, free-form scope or generic admission bypass.
    """
    require(type(operation) is _Operation and operation.phase=='runner', 'Live regional operation required')
    operation.guard()
    require(type(contract) is _RunnerContract and contract is operation.runner_contract
            and type(source) is _WeightedSource and source is operation.weighted_source
            and Path(out)==operation.out/'accounts' and limits==operation.runner_limits
            and set(decoders)==set(operation.decoders)
            and all(decoders[n] is operation.decoders[n] for n in decoders), 'Regional runner boundary differs')
    require(contract.scope==operation.scope and contract.source_sha256==K.fingerprint(source.binding())
            and contract.manifest_images==len(operation.plan['source_contract']['images']), 'Regional runner source differs')
    return ('regional_engineering',operation.scope+'_engineering_measurement_not_national_forecast',operation.scope)


class _Operation:
    def __init__(self, admission_path, admission_sha256, *, resume):
        self.started=time.monotonic();self.cpu_started=time.process_time();self.io_started=R._io()
        self.stages={};self.counters=dict(small_metadata_bytes=0,support_verifications=0,receipts_written_bytes=0)
        self.dir_fd=None;self.lock_fd=None;self.account_fds={};self.files={};self.source=None;self.runner=None
        self.source_costs=None;self.runner_costs=None;self.phase='validation';self.attempt=None;self.claim=None
        self.owner_pid=os.getpid();self.peak_output_bytes=0;self.admission_path=Path(admission_path).absolute()
        require(S.hex_digest(admission_sha256),'External exact admission digest required')
        # Fixed bootstrap bound is not an actual input read permission.
        a,b=_load(self.admission_path,4<<20)
        require(b['sha256']==admission_sha256,'External admission digest differs')
        self.admission_sha=admission_sha256;self.admission_binding=b
        require(a.get('schema')==VERSION+'/admission' and a.get('approved') is True
                and isinstance(a.get('reviewer'),str) and a['reviewer'].strip(),'Explicit reviewed operation admission required')
        self.plan=a['plan'];self.scope=self.plan.get('scope')
        require(self.scope in SCOPES,'Unknown regional operation scope')
        self.limits=Limits(**self.plan['operation_limits']);self.source_limits=S.Limits(**self.plan['source_limits'])
        self.runner_limits=R.Limits(**self.plan['runner_limits'])
        require(b['identity']['bytes']<=self.limits.max_admission_bytes<=4<<20,'Admission exceeds explicit budget')
        require(self.plan.get('code_binding')==code_binding() and self.plan.get('runtime_binding')==runtime_binding(),
                'Operation source/runtime changed')
        self.code_identities={p:_pin(Path(p)) for p in self.plan['code_binding']}
        self.out=Path(self.plan['output_path'])
        require(self.out.is_absolute() and self.out.parent.resolve()==self.out.parent
                and self.out.name not in ('','.','..'),'Output must use an exact nonsymlink parent')
        require(R._surface(self.out.parent)==self.plan['output_parent'],'Output parent/mount changed')
        self._validate_plan()
        self.review_bindings={}
        used=b['identity']['bytes']
        for role,record in self.plan['reviewed_metadata'].items():
            used+=record['identity']['bytes'];require(used<=self.limits.max_metadata_bytes,'Metadata verification budget exceeded')
            _,observed=_load(Path(record['identity']['path']),self.limits.max_metadata_bytes,record)
            self.review_bindings[role]=observed
        self.counters['small_metadata_bytes']=used
        require(self.plan['census']['contract']['metadata_sha256']==self.review_bindings['support_and_missingness']['sha256'],
                'Census metadata identity differs')
        # Every possible source/receipt path is checked before the first output write.
        paths=[self.admission_path]+[Path(x['identity']['path']) for x in self.review_bindings.values()]
        source_paths=[Path(v['identity']['path']).resolve() for v in self.plan['source_contract']['files'].values()]
        require(all(not p.is_relative_to(self.out) for p in paths+source_paths)
                and all(not self.out.is_relative_to(p.parent) for p in source_paths),
                'Source/output tree overlap is forbidden')
        self._guard_budget()
        if resume:require(self.out.is_dir() and not self.out.is_symlink(),'Resume needs original output directory')
        else:self.out.mkdir(exist_ok=False)
        self.surface=R._surface(self.out)
        try:
            self.dir_fd=os.open(self.out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
            fcntl.flock(self.dir_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.lock_fd=os.open(self.out/'writer.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
            fcntl.flock(self.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.lock_identity=R._file_identity(self.lock_fd)
            self.guard()
            account_path=self.out/'accounts'
            if resume:require(account_path.is_dir() and not account_path.is_symlink(),'Original account directory is missing')
            else:account_path.mkdir()
            self.account_surface=R._surface(account_path)
            self.account_files={}
            for name in ('writer.lock','account.sqlite'):
                flags=os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC
                if not resume:flags|=os.O_CREAT|os.O_EXCL
                fd=os.open(account_path/name,flags,0o600);self.account_fds[name]=fd
                self.account_files[name]=R._file_identity(fd)
            expected=dict(version=VERSION,scope=self.scope,admission=b,plan_sha256=K.fingerprint(self.plan),
                          output=self.surface,output_parent=self.plan['output_parent'],lock=self.lock_identity,
                          account_surface=self.account_surface,account_files=self.account_files,**CLOSED)
            if resume:
                generation,self.generation_binding=self.read('generation.json')
                require(generation==expected,'Changed operation generation/admission/output')
            else:self.generation_binding=self.write('generation.json',expected)
            prior=[];last_end=None;self.history=[]
            for number in (1,2):
                cp=self.out/f'attempt_{number}.json';ep=self.out/f'attempt_{number}_end.json'
                if not cp.exists():
                    require(not ep.exists() and not any((self.out/f'attempt_{j}.json').exists() for j in range(number+1,3)),
                            'Attempt ledger gap or unclaimed end')
                    break
                claim,cb=self.read(cp.name)
                require(claim==self._claim(number),'Attempt claim changed')
                if ep.exists():
                    end,eb=self.read(ep.name);self._validate_end(end,number,cb);last_end=end
                    self.history.append(dict(attempt=number,claim=cb,end_binding=eb,status=end['status'],cost_evidence='persisted end before its publication; external process record completes the boundary'))
                else:self.history.append(dict(attempt=number,claim=cb,end_binding=None,status='interrupted_without_end',cost_evidence='unknown after interruption, never zero; external process record and finite reservation required'))
                prior.append(cb)
            require(bool(prior)==bool(resume),'Resume requires a durable consumed attempt')
            require(len(prior)<2,'Finite operation attempt allowance exhausted')
            if last_end is not None:
                require(last_end['closed_database_identity']==_pin(self.out/'accounts/account.sqlite'),'Closed database identity changed')
            self.attempt=len(prior)+1
            self.claim=self.write(f'attempt_{self.attempt}.json',self._claim(self.attempt))
            self.phase='claimed'
            self.stages['admission_metadata_ownership_initialization']=dict(calls=1,wall_seconds=time.monotonic()-self.started,cpu_seconds=time.process_time()-self.cpu_started)
        except BaseException:
            self.close();raise

    def _validate_plan(self):
        p=self.plan;c=p['source_contract'];a=p['source_admission'];census=p['census']
        require(a.get('scope')==self.scope,'Source and operation scopes differ')
        require(p['census_sha256']==K.fingerprint(census),'Complete census result binding differs')
        cc=census['contract'];records=[W.ImageSupport(**r) for r in cc['records']]
        masses={k:(v['numerator'],v['denominator']) for k,v in cc['capture_masses'].items()}
        rebuilt=W.build_census(records,masses,population_id=cc['population_id'],metadata_sha256=cc['metadata_sha256'],support_policy=cc['support_policy'])
        require(rebuilt==census,'Census result differs from exact support/mass arithmetic')
        require(c['cell_population']=='complete_original_image' and 0<len(c['images'])<=8
                and len(c['images'])==len(records),'At most eight complete original images required')
        require(c['support_policy']==cc['support_policy'] and c['population_contract']==cc['population_id'],
                'Source/census population or support differs')
        require(set(c['accounts'])=={'token','capture'} and 'capture' in c['key_names'],'Fixed token/capture accounts required')
        capture_ids={};capture_keys={}
        for r,w in zip(c['images'],census['images']):
            require(r['cells']==list(range(64)) and r['ordinal']==w['ordinal'] and r['image_uid']==w['image_uid']
                    and r['keys']['capture']==w['capture_key'] and r['retained_bits']==w['support_bits']
                    and r['weights']==w['weights'],'Exact image/cell/weight roster differs')
            require(w['present_bits'] in (0,W.ALL_CELLS),'Regional dense availability is complete-image; finer missingness is unqualified')
            if cc['support_policy']=='frozen_primary_mask':require(r['retained_bits']==r['expected_primary_bits'],'Frozen primary support differs')
            require(capture_ids.setdefault(r['capture_id'],w['capture_key'])==w['capture_key']
                    and capture_keys.setdefault(w['capture_key'],r['capture_id'])==r['capture_id'],'Capture namespace mapping differs')
        for name in ('token','capture'):
            b=K.AccountBinding(**c['accounts'][name])
            require(b.zero_target_policy=='include_present_zero' and b.weight_policy==cc[name+'_mass_policy'],
                    'Explicit included-zero and panel mass policy required')
        require(sum(v['identity']['bytes'] for v in c['files'].values() if v['verification']=='fresh_full_sha256')<=self.source_limits.max_hash_bytes,
                'Complete source-integrity pass exceeds admitted hash budget')
        require(set(p['reviewed_metadata'])=={'identity_and_purposes','support_and_missingness','decoder_lineage'},
                'Exact reviewed identity/purpose, support/missingness and decoder-lineage receipts required')
        require(self.source_limits.max_images<=8 and self.runner_limits.max_images<=8 and self.runner_limits.max_slots==64,
                'Operation image/slot budgets exceed finite panel')
        require(self.runner_limits.partition_images<=2,'At most two images per transaction')
        for limits in (self.source_limits,self.runner_limits):
            require(limits.max_rss_bytes<=self.limits.max_rss_bytes and limits.max_seconds<=self.limits.max_seconds,
                    'Nested time/RSS budget exceeds whole operation')
        require(self.runner_limits.max_output_bytes+2*self.source_limits.max_output_bytes+(8<<20)<=self.limits.max_output_bytes,
                'Operation must reserve runner plus two source/end audits and receipt overhead')
        if self.scope=='approved_existing_region_engineering':
            require(c['dimension']==1024 and c['dictionary_size']==32768,'Actual regional geometry differs')
            require(self.limits.max_seconds<=600 and self.limits.max_output_bytes<=256<<20 and self.limits.max_rss_bytes<=2<<30,
                    'Actual pilot exceeds reviewed finite envelope')
            require(self.limits.min_available_bytes>=24<<30 and self.limits.min_free_bytes>=40<<30,
                    'Actual coexistence reserve below pilot floor')
            runtime=p['runtime_binding'];require(runtime['source']['torch_cpu_threads']==1 and runtime['source']['torch_interop_threads']==1
                    and all(runtime['environment'][k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
                    and runtime['environment']['CUDA_VISIBLE_DEVICES'] in ('','-1'),'Actual worker must be one-thread CPU with GPUs hidden')

    def _claim(self,number):
        return dict(version=VERSION,attempt=number,generation=self.generation_binding,admission_sha256=self.admission_sha,
                    scope=self.scope,finite_slots=2,**CLOSED)

    def _validate_end(self,e,number,claim):
        expected={'version','scope','status','attempt','claim','census_sha256','result','costs','closed_database_identity','prior_attempts',*CLOSED}
        if e.get('status')=='failed_closed':expected|={'error_type','error'}
        require(set(e)==expected and e.get('census_sha256')==self.plan['census_sha256'],'Prior operation end schema/census differs')
        require(e.get('version')==VERSION and e.get('scope')==self.scope and e.get('attempt')==number and e.get('claim')==claim
                and e.get('status') in ('complete','checkpoint','failed_closed') and all(e.get(k) is v for k,v in CLOSED.items()),
                'Prior operation end binding/scope changed')
        costs=e['costs']
        expected_cost={'attempt_wall_seconds','attempt_cpu_seconds','process_lifetime_wall_seconds','process_lifetime_cpu_seconds',
            'process_peak_rss_bytes','process_io_delta','process_io_lifetime','counters','stages','peak_output_bytes','source','runner',
            'scope','counters_are_nested_not_additive','guards','lifetime_includes_imports_and_may_include_caller_setup','two_attempt_reservation'}
        require(isinstance(costs,dict) and set(costs)==expected_cost,'Prior operation cost schema differs')
        require(costs['scope']==self.scope+'_complete_operation_engineering_not_national_forecast'
                and costs['counters_are_nested_not_additive'] is True and costs['lifetime_includes_imports_and_may_include_caller_setup'] is True,
                'Prior operation cost scope differs')
        for k in ('attempt_wall_seconds','attempt_cpu_seconds','process_lifetime_wall_seconds','process_lifetime_cpu_seconds'):
            require(type(costs[k]) in (int,float) and math.isfinite(costs[k]) and costs[k]>=0,'Prior operation time invalid')
        for k in ('process_peak_rss_bytes','peak_output_bytes'):
            require(type(costs[k]) is int and costs[k]>=0,'Prior operation byte count invalid')
        def check(value):
            if type(value) in (int,float):require(math.isfinite(value) and value>=0,'Prior operation cost domain differs')
            elif isinstance(value,dict):
                for v in value.values():check(v)
            elif isinstance(value,list):
                for v in value:check(v)
        check(costs)
        if e['status']!='failed_closed':
            r=e['result'];require(isinstance(r,dict) and r.get('status')=='regional_engineering_'+e['status'],'Prior result/status differs')
            n=r.get('cursor',{}).get('next_ordinal')
            require(type(n) is int and 0<n<=len(self.plan['source_contract']['images'])
                    and (n==len(self.plan['source_contract']['images']))==(e['status']=='complete'),'Prior result completion differs')
        else:
            require(isinstance(e['error_type'],str) and 0<len(e['error_type'])<=128 and isinstance(e['error'],str) and len(e['error'])<=2048,
                    'Prior failure fields differ')

    def _guard_budget(self):
        require(time.monotonic()-self.started<=self.limits.max_seconds,'Whole-operation soft duration reached')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=self.limits.max_rss_bytes,'Whole-operation peak RSS exceeded')
        available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        require(available>=self.limits.min_available_bytes,'Host available-memory floor reached')
        st=os.statvfs(self.out.parent);require(st.f_bavail*st.f_frsize>=self.limits.min_free_bytes,'Output-volume free-space floor reached')
        require(R._io()['rchar']-self.io_started['rchar']<=self.limits.max_process_rchar,'Process read-character budget reached')

    def guard(self):
        require(os.getpid()==self.owner_pid,'Operation process ownership changed')
        self._guard_budget()
        require(R._surface(self.out.parent)==self.plan['output_parent'],'Operation parent/mount replaced')
        require(_pin(self.admission_path)==self.admission_binding['identity'],'Admission identity changed')
        if self.dir_fd is None:return
        require(R._surface(self.out)==self.surface,'Operation output directory/mount replaced')
        st=os.fstat(self.dir_fd);require((st.st_dev,st.st_ino)==(self.surface['st_dev'],self.surface['inode']),'Opened output directory changed')
        if self.lock_fd is not None:
            st=os.lstat(self.out/'writer.lock')
            require(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and dict(device=st.st_dev,inode=st.st_ino)==self.lock_identity
                    and R._file_identity(self.lock_fd)==self.lock_identity,'Operation writer lock replaced')
        for name,fd in self.account_fds.items():
            require(R._surface(self.out/'accounts')==self.account_surface,'Account directory/mount replaced')
            st=os.lstat(self.out/'accounts'/name)
            require(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and dict(device=st.st_dev,inode=st.st_ino)==self.account_files[name]
                    and R._file_identity(fd)==self.account_files[name],'Operation account file identity changed')
        for path,identity in self.code_identities.items():require(_pin(Path(path))==identity,'Bound operation source changed')
        total=0
        allowed={'writer.lock','generation.json','fingerprint.json','accounts'}|{f'attempt_{n}{suffix}.json' for n in (1,2) for suffix in ('','_end')}
        for p in self.out.iterdir():
            require(p.name in allowed or p.name.removesuffix('.pending') in allowed,'Unexpected operation output entry')
            require(not p.is_symlink(),'Symlink in owned output')
            if p.name=='accounts':
                require(p.is_dir(),'Runner output is not directory')
                for child in p.iterdir():
                    require(child.name in ('writer.lock','account.sqlite','account.sqlite-journal') and child.is_file() and not child.is_symlink(),'Unexpected runner entry')
                    total+=child.stat().st_size
            else:require(p.is_file() and p.stat().st_nlink==1,'Nonregular owned output');total+=p.stat().st_size
        self.peak_output_bytes=max(self.peak_output_bytes,total)
        require(total<=self.limits.max_output_bytes,'Whole-operation output budget exceeded')
        for name,b in self.files.items():require(_pin(self.out/name)==b['identity'],'Owned receipt identity changed')

    def read(self,name):
        self.guard();value,b=_load(self.out/name,self.limits.max_output_bytes)
        require(set(value)=={'body','sha256'} and value['sha256']==K.fingerprint(value['body']),'Owned receipt checksum differs')
        self.files[name]=b;self.counters['small_metadata_bytes']+=b['identity']['bytes']
        return value['body'],b

    def write(self,name,value):
        self.guard();path=self.out/name;require(not path.exists(),'Owned receipt already exists')
        data=K.canonical(dict(body=value,sha256=K.fingerprint(value))).encode()
        require(self.peak_output_bytes+len(data)<=self.limits.max_output_bytes,'Receipt publication exceeds output budget')
        pending=self.out/(name+'.pending');fd=os.open(pending,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        try:
            offset=0
            while offset<len(data):offset+=os.write(fd,data[offset:])
            os.fsync(fd)
        finally:os.close(fd)
        self.guard();os.rename(pending,path);os.fsync(self.dir_fd)
        b=dict(identity=_pin(path),sha256=R.sha(data));self.files[name]=b
        self.counters['receipts_written_bytes']+=len(data);self.guard();return b

    @contextmanager
    def stage(self,name):
        wall,cpu=time.monotonic(),time.process_time()
        try:yield
        finally:
            r=self.stages.setdefault(name,dict(calls=0,wall_seconds=0.,cpu_seconds=0.))
            r['calls']+=1;r['wall_seconds']+=time.monotonic()-wall;r['cpu_seconds']+=time.process_time()-cpu

    def costs(self):
        io=R._io()
        # Lifetime totals include imports/runtime initialization, and may also
        # include caller setup. They are an upper envelope, not isolated stages.
        ticks=os.sysconf('SC_CLK_TCK');start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        lifetime=time.clock_gettime(time.CLOCK_BOOTTIME)-start_ticks/ticks
        return dict(attempt_wall_seconds=time.monotonic()-self.started,attempt_cpu_seconds=time.process_time()-self.cpu_started,
                    process_lifetime_wall_seconds=lifetime,process_lifetime_cpu_seconds=time.process_time(),
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    process_io_delta={k:v-self.io_started[k] for k,v in io.items()},process_io_lifetime=io,
                    counters=dict(self.counters),stages=json.loads(K.canonical(self.stages)),peak_output_bytes=self.peak_output_bytes,
                    source=self.source_costs,runner=self.runner_costs,
                    scope=self.scope+'_complete_operation_engineering_not_national_forecast',
                    counters_are_nested_not_additive=True,guards='soft bounded-operation checks, no OS hard quotas',
                    lifetime_includes_imports_and_may_include_caller_setup=True,
                    two_attempt_reservation=dict(max_attempts=2,soft_deadline_seconds=2*self.limits.max_seconds,
                        source_hash_bytes=2*self.source_limits.max_hash_bytes,source_logical_bytes=2*self.source_limits.max_logical_bytes,
                        process_rchar=2*self.limits.max_process_rchar,shared_output_bytes=self.limits.max_output_bytes))

    def close(self):
        if self.runner is not None:
            try:self.runner.close()
            finally:self.runner=None
        if self.source is not None:self.source.close()
        for fd in self.account_fds.values():os.close(fd)
        self.account_fds={}
        for field in ('lock_fd','dir_fd'):
            fd=getattr(self,field,None)
            if fd is not None:os.close(fd);setattr(self,field,None)

    def execute(self,stop_after_partitions=None,fault_hook=None):
        require(fault_hook is None or self.scope=='generated_fixture_only','Fault injection is generated-only')
        error=None;report=None
        try:
            if fault_hook:fault_hook('after_claim',0)
            with self.stage('source_initialization_integrity_headers'):
                self.source=_Source.__new__(_Source);self.source.__init__(self)
            with self.stage('decoder_load_copy_hash'):
                self.decoders={n:self.source.load_decoder(n) for n in ('token','capture')}
            with self.stage('fingerprint_or_bound_restore'):
                if (self.out/'fingerprint.json').exists():
                    fp,_=self.read('fingerprint.json');self.source.restore_fingerprints(fp)
                else:
                    fp=self.source.fingerprint();self.write('fingerprint.json',fp)
            self.weighted_source=_WeightedSource(self)
            self.runner_contract=_RunnerContract(self.scope,tuple(self.source.accounts.items()),tuple(self.plan['source_contract']['key_names']),
                K.fingerprint(self.weighted_source.binding()),fp['manifest_sha256'],len(fp['entries']))
            self.phase='runner'
            with self.stage('runner_initialization_replay'):
                self.runner=R.ReconstructionRunner(self.out/'accounts',self.runner_contract,self.runner_limits,
                    self.weighted_source,self.decoders,regional_operation=self)
            with self.stage('compute_transactions_final_replay'):
                report=self.runner.run(stop_after_partitions=stop_after_partitions,fault_hook=fault_hook)
            with self.stage('closure_source_metadata_code_and_result'):
                self.guard()
                for f in self.source._files.values():f.check()
                require(code_binding()==self.plan['code_binding'] and runtime_binding()==self.plan['runtime_binding'],'Code/runtime changed during operation')
                _load(self.admission_path,self.limits.max_admission_bytes,self.admission_binding)
                for b in self.review_bindings.values():_load(Path(b['identity']['path']),self.limits.max_metadata_bytes,b)
                self.source_costs=self.source.costs();self.runner_costs=self.runner.costs()
                self.counters['small_metadata_bytes']+=self.admission_binding['identity']['bytes']+sum(b['identity']['bytes'] for b in self.review_bindings.values())
            status='complete' if report['status']=='regional_engineering_complete' else 'checkpoint'
        except BaseException as exc:
            error=exc;status='failed_closed'
            if self.source is not None:
                try:self.source_costs=self.source.costs()
                except BaseException:self.source_costs={'unavailable':'source failed before report construction; outer process counters remain measured'}
            if self.runner is not None:
                try:self.runner_costs=self.runner.costs()
                except BaseException:self.runner_costs={'unavailable':'runner failed before report construction; outer process counters remain measured'}
        finally:
            with self.stage('source_and_database_close'):
                if self.runner is not None:self.runner.close();self.runner=None
                if self.source is not None:
                    self.source.close()
                    try:self.source_costs=self.source.costs()
                    except BaseException:pass
        try:closed_identity=_pin(self.out/'accounts/account.sqlite')
        except BaseException:
            if error is not None:raise error
            raise
        end=dict(version=VERSION,scope=self.scope,status=status,attempt=self.attempt,claim=self.claim,
                 census_sha256=self.plan['census_sha256'],result=report,costs=self.costs(),
                 closed_database_identity=closed_identity,prior_attempts=self.history,**CLOSED)
        if error is not None:end.update(error_type=type(error).__name__,error=str(error)[:2048])
        try:
            with self.stage('end_publication_fsync'):
                self.write(f'attempt_{self.attempt}_end.json',end)
        except BaseException:
            if error is None:raise
        finally:self.close()
        if error is not None:raise error
        return dict(end=end,final_costs=self.costs(),
                    measurement_endpoint='after owned database/source close, end publication and ownership release; CLI serialization/exit belongs to external process measurement',
                    persisted_end_cost_endpoint='before its own publication; final_costs includes that publication and release',**CLOSED)


def run_admitted(admission_path,admission_sha256,*,resume=False,stop_after_partitions=None,fault_hook=None):
    """Only public execution entry; no source path/row selection arguments."""
    require(stop_after_partitions is None or (type(stop_after_partitions) is int and stop_after_partitions>0),'Invalid partition boundary')
    operation=_Operation(admission_path,admission_sha256,resume=resume)
    try:return operation.execute(stop_after_partitions,fault_hook)
    finally:operation.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--admission',required=True,type=Path);p.add_argument('--admission-sha256',required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--stop-after-partitions',type=int)
    a=p.parse_args()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(K.canonical(run_admitted(a.admission,a.admission_sha256,resume=a.resume,stop_after_partitions=a.stop_after_partitions)))


if __name__=='__main__':
    # The runner deliberately checks the exact canonical operation class. A
    # -m launch must not create a second __main__ class identity at that seam.
    from .reconstruction_operation import main as canonical_main
    canonical_main()
