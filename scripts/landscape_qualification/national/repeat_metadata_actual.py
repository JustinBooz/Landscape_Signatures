"""Source-bound R2 attachment adapter; external admission is mandatory.

Generated qualification only is supplied with this package. The actual entry
requires a separately approved exact plan. Frozen R2 semantic stages, J SQLite
transactions/digests and the sealed sizing source reader remain unchanged.
No image/features, date parsing, visit independence or purpose access is added.
"""
from __future__ import annotations
import time
_START = time.monotonic()
_CPU = time.process_time()
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import stat
import sys
import threading

from scripts.landscape_qualification.national import repeat_sizing_actual as SA
R, J, A, S, pa = SA.R, SA.J, SA.A, SA.S, SA.pa
require, encoded, digest = SA.require, SA.encoded, SA.digest
VERSION = 'repeat_metadata_actual_v2'
SCOPE = 'actual_r2_metadata_attachment'
ROOT = S.ROOT
FROZEN_SA = '5e2ec16e8a4a73765cb0a0ac71316fac8edaf19ef56420091082fe10ecdab8e6'
RESULT = ROOT/'sizing_actual_operation_v1/run/result.json'
RESULT_SHA = '0ec4c4ff3ecdecb45696c511f74d7e5ce5c966e7113a16475cd1c33258433ae3'
REVIEW = ROOT/'sizing_actual_result_review_v1/review_receipt.json'
REVIEW_SHA = 'a452c4cec235bc4894216e734ccf148154a9ff0d49a2459d1a2d3a7b38eb5b1f'
SIZING_ADMISSION = ROOT/'sizing_actual_operation_v1/admission.json'
SIZING_ADMISSION_SHA = 'd521b66aca2c2de8d9c109788bf12dfdd895563afac5042bc15f5f7bf8f1d638'
LIMITS = dict(wall_seconds=2400, cpu_seconds=1800, attempts=2, total_wall_seconds=4800,
              total_cpu_seconds=3600, sampled_rss_bytes=4<<30, host_floor_bytes=24<<30,
              entry_available_bytes=28<<30, disk_floor_bytes=40<<30, output_cap_bytes=3<<30,
              receipt_reserve_bytes=32<<20, journal_overhead_bytes=32<<20, batch_rows=4096,
              numeric_threads=1, projected_row_group_bytes=256<<20)
CLOSED = dict(SA.CLOSED)
STAGES = ('01_city_capture_reference', '02_capture_metadata', '03_complete_capture_exports', '04_manifest_dates')
ROLES = {'generation.json':4096, 'attachment_generation.json':1<<20,
         'summary.json':4<<20, 'summary.commit.json':16<<10}
for _i in (1, 2):
    ROLES.update({f'attempt_{_i}.json':16<<10, f'attempt_{_i}_end.json':128<<10,
                  f'attempt_{_i}_failure.json':128<<10})
# One interrupted largest temporary plus every durable receipt fits the engine's
# existing reserve. SQLite main/journal are accounted separately, never hidden.
require(sum(ROLES.values())+max(ROLES.values()) <= J.RECEIPT_RESERVE, 'Receipt reserve calculation')
# Fresh/replay publication plus final readback use at most four traversals of
# each immutable role. This fits the existing 32 MiB small-receipt I/O allowance;
# the final database seal adds stat/fstat checks, never a second full DB pass.
RECEIPT_IO_UPPER = 4*sum(ROLES.values())
require(RECEIPT_IO_UPPER <= 32<<20, 'Receipt readback I/O allowance')


def code_bindings():
    bindings=SA.code_bindings()
    require(bindings[str(Path(SA.__file__))]['sha256']==FROZEN_SA, 'Frozen source-reader identity differs')
    bindings[str(Path(__file__))]=SA.small(__file__)
    return bindings


def sizing_contract(result):
    require(result['complete_identity_closure'] and not result['frozen_engine_compatibility']['over_2m_exports'] and
            not result['frozen_engine_compatibility']['over_4k_text_fields'], 'Frozen attachment engine cannot represent complete selection')
    objects=result['objects']
    require(S.storage_forecast(objects)==result['storage'] and result['storage']['forecast_fits'], 'Sizing storage forecast differs/does not fit')
    return {k:result[k] for k in ('selected_city_rows','selected_captures','complete_selected_capture_exports',
            'noncity_exports','full_input_counts','objects','storage')}


def cost_forecast(plan):
    """Explicit finite envelope, not a measured national runtime guarantee.

    Logical allowances overlap process rchar/physical bytes and must not be
    added to those measured counters. All source and SQLite scans are priced.
    """
    sources=plan['sources']; sizes=plan['sizing']; main=sizes['storage']['main_forecast_bytes']
    journal=sizes['storage']['rollback_journal_forecast_bytes']
    source_hash=sum(v['stat']['bytes'] for v in sources.values())
    projected=sum(sum(g['compressed'] for g in sources[k]['header']['row_groups']) for k in SA.COLUMNS)
    runtime=plan['runtime']
    runtime_bytes=runtime['executable']['stat']['bytes']+runtime['sqlite_module']['stat']['bytes']+sum(v['record']['stat']['bytes'] for v in runtime['packages'].values())
    small_bytes=sum(v['stat']['bytes'] for v in plan['bindings'].values())
    small_io=64<<20
    footer=sum(5*(v['header']['footer_bytes']+(128<<10)) for v in sources.values() if 'header' in v)
    require(6*small_bytes+footer+(32<<20)<=small_io, 'Small/header/receipt binding allowance exceeded')
    # Two C0 reads; four stage writes and journal growth per transaction;
    # two complete table-digest reads; two report/index/closure read allowances;
    # final DB hash. SQLite cache misses or sync latency can exceed this forecast
    # and then the attempt stops at its unchanged limits.
    # Each phase creates disjoint new tables/indexes without modifying earlier
    # scientific rows. Price each stage's cumulative population (including all
    # indexes), not four copies of the finished DB. The journal stores the
    # pre-transaction state; its separate 32 MiB monitored overhead is charged
    # at every phase. These remain conditional I/O allowances, not an arbitrary
    # cache-spill/repeated-write bound. Charge a maximum-size interrupted main
    # rollback plus journal read on EVERY attempt, including a fresh attempt.
    cumulative={};stage_allocations=[]
    groups=(('city_reference','sqlite_autoindex_city_reference_1','capture_reference'),
            ('capture_metadata',),('capture_exports','capture_exports_capture'),('manifest_dates','manifest_date_uid'))
    for stage,names in zip(STAGES,groups):
        before=S.storage_forecast(cumulative)['main_forecast_bytes']
        cumulative.update({k:sizes['objects'][k] for k in names})
        after=S.storage_forecast(cumulative)['main_forecast_bytes']
        stage_allocations.append(dict(stage=stage,new_objects=list(names),main_start_forecast=before,
            main_end_forecast=after,journal_write_allowance=before+J.JOURNAL_OVERHEAD))
    main_cap=sizes['storage']['allowed_main_bytes']
    components=dict(full_source_hash=source_hash, projected_once_each=projected,
        c0_query_read=2*sources['c0']['stat']['bytes'],
        sqlite_main_write=sum(v['main_end_forecast'] for v in stage_allocations),
        sqlite_journal_write=sum(v['journal_write_allowance'] for v in stage_allocations),
        interrupted_recovery_main_write=main_cap,interrupted_recovery_journal_read=main_cap+J.JOURNAL_OVERHEAD,
        checkpoint_digest_read=2*main,
        index_join_report_read=2*main, final_database_hash=main, small_receipt_io=small_io,
        runtime_identity_read=6*runtime_bytes)
    rows=sum(sizes['objects'][k]['rows'] for k in S.TABLES)
    canonical=0
    for table in S.TABLES:
        obj=sizes['objects'][table]; n=obj['rows']; canonical+=n*(len(obj['columns'])+2)
        for v in obj['columns'].values():
            canonical+=6*v['text_utf8_bytes']+2*v['text_rows']+4*v['nulls']+20*(n-v['text_rows']-v['nulls'])
    # Explicit CPU allowances, including Python validation, SQL inserts/joins,
    # sorting, canonical serialization and hashes. Generated measurements below
    # are a separate calibration, not an empirical national throughput claim.
    cpu=dict(source_decode_validate_hash_seconds=400, sql_insert_index_join_seconds=350,
             checkpoint_report_serialize_seconds=250)
    total=sum(components.values()); raw=total/(20<<20)+sum(cpu.values()); with_margin=1.30*raw
    return dict(io_components_bytes=components,total_charged_io_bytes=total,
        assumed_io_bytes_per_second=20<<20,cpu_allowances_seconds=cpu,
        raw_seconds=raw,forecast_with_1_30_seconds=with_margin,
        residual_seconds_after_1_30=LIMITS['wall_seconds']-with_margin,
        within_wall_design=with_margin<=LIMITS['wall_seconds'],
        projected_passes=dict(captures=1,rows=1,manifest=1),checkpoint_digest_row_visits=2*rows,
        checkpoint_digest_canonical_json_upper_bytes=2*canonical,
        table_rows_inserted=rows,index_entries=sum(v['rows'] for v in sizes['objects'].values() if v['kind']=='index'),
        maximum_attempts=2,two_attempt_charged_io_bytes=2*total,
        two_attempt_wall_cap_seconds=4800,two_attempt_cpu_cap_seconds=3600,
        completed_replay='Each retry rehashes all sources, holds C0, validates every saved table at open and closure, recomputes aggregate report and DB hash. Only unfinished stage source scans/inserts rerun. Full fresh-attempt envelope is charged to each claim.',
        stage_allocations=stage_allocations,small_footer_read_allowance_bytes=footer,
        small_receipt_write_readback_allowance_bytes=32<<20,
        receipt_publication_readback_upper_bytes=RECEIPT_IO_UPPER,
        final_database_seal='One full hash with device/inode/size/mtime_ns/ctime_ns/nlink retained through final readback; subsequent checks are stat/fstat only',
        maximum_main_final_hash_sensitivity_seconds=1.30*(main_cap-main)/(20<<20),
        resume_policy='Before consuming a retry/hash, charge any existing main size above the population forecast to final DB hashing. Refuse if that conditional forecast exceeds 2400 seconds; preserve the generation for review. Fragmentation/cache write amplification can still exceed the conditional forecast during a run.',
        main_journal_forecast_conditional=True,complete_actual_runtime_measured=False,
        cache_and_sync_caveat='20 MiB/s and CPU allowances are planning assumptions. Cache-warm sizing does not certify drive throughput or SQLite sync latency.',
        source_c0_preserved_bytes=sources['c0']['stat']['bytes'])


def _plan(base, sizing, additions):
    p=dict(base);p.update(version=VERSION,scope=SCOPE if base['scope']!='generated_only' else 'generated_only',
        generation='r2-attachment-20261223-v2' if base['scope']!='generated_only' else base['generation'],
        sizing=sizing,limits=LIMITS,purpose='R2 acquisition/date metadata attachment only; all feature/purpose access remains closed')
    p['bindings']=dict(base['bindings'],**code_bindings());p['bindings'].update(additions)
    p['cost']=cost_forecast(p)
    return p


def preflight_actual(output_parent):
    """Small receipts, exact source stat/mounts and Parquet headers only."""
    base=SA.preflight_actual(output_parent)
    additions={str(p):SA.small(p,h) for p,h in ((RESULT,RESULT_SHA),(REVIEW,REVIEW_SHA),(SIZING_ADMISSION,SIZING_ADMISSION_SHA))}
    result,_=SA.small_json(RESULT);review,_=SA.small_json(REVIEW);admission,_=SA.small_json(SIZING_ADMISSION)
    require(review['disposition']=='accepted_actual_metadata_sizing_for_exact_selected_C0_population','Sizing result is not accepted')
    require(base['sources']==admission['plan']['sources'],'Exact sizing/source chain changed')
    p=_plan(base,sizing_contract(result),additions)
    require(p['sizing']['selected_city_rows']==base['known_city_rows'] and
            p['sizing']['selected_captures']==base['known_selected_captures'],'C0 selection count binding differs')
    return p


def preflight_generated(fixture_manifest, sizing_receipt, output_parent):
    base=SA.preflight_generated(fixture_manifest,output_parent)
    sizing,binding=SA.small_json(sizing_receipt)
    require(sizing.get('scope')=='generated_only' and sizing.get('version')==S.VERSION,'Generated sizing receipt required')
    p=_plan(base,sizing_contract(sizing),{str(Path(sizing_receipt).absolute()):binding})
    p['generated_sizing_receipt']=str(SA.exact_path(sizing_receipt))
    require(p['sizing']['selected_city_rows']==base['known_city_rows'] and
            p['sizing']['selected_captures']==base['known_selected_captures'],'Generated selection differs')
    return p


def disabled_admission(plan,output_name='attachment'):
    return dict(version=VERSION,approved=False,reviewer='',scope=plan['scope'],plan=plan,output_name=output_name,
        metadata_rows_only=True,actual_images_or_features_authorized=False,limits=LIMITS,
        purpose=plan['purpose'],allow_forecast_over_wall_cap=False)


def admission(path,expected,actual):
    value,binding=SA.small_json(path)
    require(binding['sha256']==expected,'Admission identity differs')
    require(set(value)==set(disabled_admission(value['plan'])),'Admission schema differs')
    require(value['version']==VERSION and value['approved'] is True and type(value['reviewer']) is str and value['reviewer'].strip(),
            'Explicit external attachment admission required')
    require(value['metadata_rows_only'] is True and value['actual_images_or_features_authorized'] is False and
            value['limits']==LIMITS and value['allow_forecast_over_wall_cap'] is False,'Metadata scope/limits cannot be widened')
    old=value['plan'];scope=SCOPE if actual else 'generated_only'
    require(value['scope']==old['scope']==scope and value['purpose']==old['purpose'],'Actual/generated scope or purpose differs')
    name=value['output_name'];require(type(name) is str and Path(name).name==name and name not in ('','.','..'),'Output name invalid')
    now=preflight_actual(old['output_parent']) if actual else preflight_generated(old['fixture_manifest'],old['generated_sizing_receipt'],old['output_parent'])
    require(now==old,'Source/sizing/runtime/output preflight drift')
    require(old['cost']['within_wall_design'],'Complete forecast exceeds unchanged attempt wall cap')
    return value,binding


class Output:
    """Pinned flat output: immutable receipts, mutable bound J database/journal."""
    def __init__(self,path,plan,resume):
        self.path=Path(path).absolute();self.parent=self.path.parent;self.plan=plan;self.fd=None
        self.lock=threading.RLock();self.seen={};self.highwater=dict(database=0,journal=0,total=0)
        self.database_seal=None
        require(SA.directory(self.parent)==plan['output_parent_identity'],'Output parent changed')
        for v in plan['sources'].values():
            p=Path(v['stat']['path']);require(not p.is_relative_to(self.path) and not self.path.is_relative_to(p.parent),'Output/source overlap denied')
        fd=os.open(self.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            require(SA.directory(self.parent)==plan['output_parent_identity'] and os.fstat(fd).st_ino==plan['output_parent_identity']['inode'],'Output parent descriptor changed')
            if not resume:os.mkdir(self.path.name,0o700,dir_fd=fd);os.fsync(fd)
        finally:os.close(fd)
        self.identity=SA.directory(self.path)
        require(self.identity['device']==plan['output_parent_identity']['device'] and self.identity['mount_id']==plan['output_parent_identity']['mount_id'],'Output mount differs')
        self.fd=os.open(self.path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            fcntl.flock(self.fd,fcntl.LOCK_EX|fcntl.LOCK_NB);self.check()
            require(not any(n.endswith('.tmp') for n in os.listdir(self.fd)),'Interrupted receipt requires review')
            require(resume or not os.listdir(self.fd),'Fresh output not empty')
        except BaseException:self.close();raise
    def check(self):
        with self.lock:
            require(SA.directory(self.parent)==self.plan['output_parent_identity'] and SA.directory(self.path)==self.identity,'Output path/mount changed')
            st=os.fstat(self.fd);require(dict(device=st.st_dev,inode=st.st_ino,mount_id=SA.mount_id(self.fd))==self.identity,'Output descriptor changed')
            total=receipts=pending=0;sizes={};names=set(os.listdir(self.fd))
            require(set(self.seen)<=names,'Pinned immutable receipt disappeared')
            for name in names:
                try:s=os.stat(name,dir_fd=self.fd,follow_symlinks=False)
                except FileNotFoundError:
                    # SQLite DELETE-mode commit can unlink its journal between
                    # directory enumeration and stat in the watchdog thread.
                    # No other disappearance is an allowed mutation.
                    if name=='identity.sqlite-journal':continue
                    raise
                sizes[name]=s.st_size
                require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'Output must be singly linked regular files')
                role=name.removesuffix('.tmp');pending+=name.endswith('.tmp');total+=s.st_size
                if role in ROLES:
                    require(s.st_size<=ROLES[role],'Receipt role exceeds bound');receipts+=s.st_size
                    if name in self.seen:require(R._file_stamp(s)==self.seen[name],'Immutable receipt changed')
                    elif not name.endswith('.tmp'):self.seen[name]=R._file_stamp(s)
                else:
                    require(name in ('identity.sqlite','identity.sqlite-journal'),'Unknown output artifact')
                    cap=self.plan['sizing']['storage']['allowed_main_bytes']+(J.JOURNAL_OVERHEAD if name.endswith('-journal') else 0)
                    require(s.st_size<=cap,'Database/journal exceeds existing role cap')
            if self.database_seal is not None:
                fd,bound=self.database_seal
                require('identity.sqlite' in names and 'identity.sqlite-journal' not in names,'Final database seal missing or journal appeared')
                require(R._file_stamp(os.fstat(fd))==bound and
                        R._file_stamp(os.stat('identity.sqlite',dir_fd=self.fd,follow_symlinks=False))==bound,
                        'Final database state changed after full hash')
            require(pending<=1 and receipts<=J.RECEIPT_RESERVE and total<=J.OUTPUT_CAP,'Output/receipt peak exceeds allowance')
            for key,value in (('database',sizes.get('identity.sqlite',0)),('journal',sizes.get('identity.sqlite-journal',0)),('total',total)):
                self.highwater[key]=max(self.highwater[key],value)
            return total
    def write(self,name,value):
        with self.lock:
            require(name in ROLES,'Unknown receipt role');self.check()
            require(name not in os.listdir(self.fd),'Immutable receipt already exists')
            require(not any(n.endswith('.tmp') for n in os.listdir(self.fd)),'Interrupted publication requires review')
            data=encoded(value);require(len(data)<=ROLES[name] and self.check()+len(data)<=J.OUTPUT_CAP,'Receipt allocation exceeds allowance')
            tmp=name+'.tmp';fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
            with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            self.check();os.link(tmp,name,src_dir_fd=self.fd,dst_dir_fd=self.fd,follow_symlinks=False)
            os.unlink(tmp,dir_fd=self.fd);os.fsync(self.fd)
            self.seen[name]=R._file_stamp(os.stat(name,dir_fd=self.fd,follow_symlinks=False));self.check()
            return dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    def read(self,name):
        with self.lock:
            self.check();require(name in ROLES,'Unknown receipt read')
            fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=self.fd)
            try:
                before=R._file_stamp(os.fstat(fd));data=os.pread(fd,ROLES[name]+1,0)
                require(R._file_stamp(os.stat(name,dir_fd=self.fd,follow_symlinks=False))==before and len(data)<=ROLES[name],'Receipt read drift')
            finally:os.close(fd)
            self.seen[name]=before
            return json.loads(data),dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    def seal_database(self,fd,bound):
        """Retain the hashed state through publication without rereading payload."""
        with self.lock:
            require(self.database_seal is None,'Database already sealed')
            self.check();require(R._file_stamp(os.fstat(fd))==bound,'Database changed before final seal')
            self.database_seal=(os.dup(fd),bound)
            self.check()
    def final_readback(self,required):
        """Read every pinned immutable receipt, including the just-published end."""
        with self.lock:
            self.check();require(set(required)<=set(self.seen),'Required final receipt missing')
            values={name:self.read(name) for name in sorted(self.seen)}
            self.check();return values
    def close(self):
        with self.lock:
            if self.database_seal is not None:
                os.close(self.database_seal[0]);self.database_seal=None
            if self.fd is not None:os.close(self.fd);self.fd=None


class FailureSink:
    def __init__(self,owner,attempt,owns=False):self.owner=owner;self.attempt=attempt;self.owns=owns
    def clone(self):
        with self.owner.lock:
            require(self.owner.fd is not None,'Failure owner closed')
            clone=object.__new__(Output)
            for key in ('path','parent','plan','identity','lock','seen','highwater'):setattr(clone,key,getattr(self.owner,key))
            clone.fd=os.dup(self.owner.fd)
            clone.database_seal=None
            try:
                if self.owner.database_seal is not None:
                    fd,bound=self.owner.database_seal;clone.database_seal=(os.dup(fd),bound)
            except BaseException:clone.close();raise
            return FailureSink(clone,self.attempt,True)
    def __enter__(self):return self
    def __exit__(self,*args):
        if self.owns:self.owner.close()
    def write_json(self,name,value):
        self.owner.write(f'attempt_{self.attempt}_failure.json',dict(status='failed_closed',attempt=self.attempt,
            reason='Operation, source, resource or ownership failed; no raw metadata in receipt',**CLOSED))


class Budget(SA.Budget):
    def __init__(self,parent):
        super().__init__(parent);self.audit=None;self.db_hash_bytes=0;self.stage_seconds={};self.attempt=None
        self.writer_thread=threading.get_ident();self.state_lock=threading.RLock()
        self.started=time.monotonic()-_IMPORT_SECONDS;self.cpu0=time.process_time()-_IMPORT_CPU_SECONDS
    def guard(self):
        with self.state_lock:
            super().guard()
            if self.audit:
                # Original J guard is used synchronously in the writer. Its
                # journal list/stat is not concurrency-safe; the watchdog uses
                # Output.check's equivalent role/total bounds with the narrow
                # normal-journal-disappearance exception above.
                if threading.get_ident()==self.writer_thread:J.JoinAudit.guard(self.audit)
                else:self.audit.check_mount();self.audit.check_database()
    def start_watchdog(self,helper):
        sink=FailureSink(self.owner,self.attempt)
        def watch():
            while not self.stop.wait(.25):
                done=threading.Event();error=[]
                def probe():
                    try:self.guard()
                    except BaseException as e:error.append(e)
                    finally:done.set()
                threading.Thread(target=probe,daemon=True).start()
                if not done.wait(2) or error:helper.fatal_guard_failure(sink,RuntimeError('Attachment guard failed/timed out'),'watchdog')
        self.thread=threading.Thread(target=watch,daemon=True);self.thread.start()
    def costs(self):
        value=super().costs();value.update(database_full_hash_bytes=self.db_hash_bytes,stage_seconds=dict(self.stage_seconds),
            output_highwater_sampled_bytes=dict(self.owner.highwater),
            engine=self.audit.cost_snapshot() if self.audit else None)
        return value


class Audit(J.JoinAudit):
    def __init__(self,owner,budget,plan):
        self.owner=owner;self.budget=budget;self.plan=plan;self.sources=None
        super().__init__(owner.path,batch_rows=4096,max_seconds=LIMITS['wall_seconds'],output_cap=J.OUTPUT_CAP)
        self.key_allocations=[];self.inserted=Counter()
    def check_mount(self):
        super().check_mount();self.owner.check()
    def ownership(self):
        # Output already holds the single exclusive lock for the whole attempt.
        # J must lock the SAME open file description to avoid a self-conflict.
        return super().ownership()
    def write_json(self,name,value):return self.owner.write(name,value)
    def guard(self):self.budget.guard()
    def batches(self,path,columns,key=None,values=None):
        names=[k for k,v in self.plan['sources'].items() if v['stat']['path']==str(Path(path).absolute())]
        require(len(names)==1 and names[0] in SA.COLUMNS,'Unbound projected source')
        name=names[0];require(columns==SA.COLUMNS[name] and key in columns and type(values) is set,'Exact projected contract differs')
        start=time.monotonic();kept=0;batch=[]
        for _,arrow,i in self.sources.stream(name):
            value=arrow.column(key)[i].as_py()
            if value in values:
                row=SA.decode(arrow,i,columns);batch.append(row);kept+=1
                if len(batch)==self.batch_rows:yield batch;batch=[]
        if batch:yield batch
        self.costs.append(dict(role=name,full_input_rows=self.plan['sources'][name]['header']['rows'],selected_rows=kept,
            projected_compressed_bytes=sum(g['compressed'] for g in self.plan['sources'][name]['header']['row_groups']),seconds=time.monotonic()-start))


class Ledger(J.Ledger):
    """Narrow validation/measurement seams; original SQL transactions unchanged."""
    def put(self,table,rows,columns):
        require(table in S.TABLES and columns==S.TABLES[table],'Unregistered attachment table')
        bound=self.a.plan['sizing']['objects'][table]
        for row in rows:
            S.semantic_row(table,row)
            for column,value in row.items():
                if isinstance(value,str):require(len(value.encode('utf-8'))<=bound['columns'][column]['max_text_utf8_bytes'],'Measured selected text width exceeded; no truncation')
        count=self.a.inserted[table]+len(rows)
        require(count<=bound['rows'],'Measured selected table count exceeded')
        super().put(table,rows,columns);self.a.inserted[table]=count
    def keys(self,query):
        n=self.sql('SELECT count(*) FROM ('+query+')').fetchone()[0]
        maxn=max(self.a.plan['sizing']['selected_captures'],self.a.plan['sizing']['complete_selected_capture_exports'])
        require(n<=maxn,'Selection key count exceeds accepted sizing')
        # CPython set/int envelope is explicitly checked before allocation and
        # measured afterwards; no full-row Python materialization is needed.
        need=128*n+1024;self.a.budget.allocate('selection_keys',need,0)
        result=super().keys(query)
        measured=sys.getsizeof(result)+sum(sys.getsizeof(v) for v in result)
        require(len(result)==n and measured<=need,'Exact key set allocation differs')
        self.a.key_allocations.append(dict(rows=n,forecast_bytes=need,measured_bytes=measured))
        return result


def claim(signature,number):return dict(version=VERSION,signature=signature,attempt=number,pre_hash=True,full_attempt_envelope_charged=True)


def replay_forecast(owner):
    """Stat-only accounting before a new attempt, including retained free pages."""
    owner.check();p=owner.path/'identity.sqlite'
    existing=p.stat().st_size if p.exists() else 0
    extra=max(0,existing-owner.plan['sizing']['storage']['main_forecast_bytes'])
    value=owner.plan['cost']['forecast_with_1_30_seconds']+1.30*extra/owner.plan['cost']['assumed_io_bytes_per_second']
    require(value<=LIMITS['wall_seconds'],'Existing-layout replay forecast exceeds unchanged wall cap; preserve for review')
    return dict(existing_main_bytes=existing,extra_final_hash_bytes=extra,forecast_with_1_30_seconds=value)


def previous_claims(owner,signature,resume):
    found=[];gap=False;names=set(os.listdir(owner.fd))
    for i in (1,2):
        name=f'attempt_{i}.json';end=f'attempt_{i}_end.json';failure=f'attempt_{i}_failure.json'
        require((end not in names and failure not in names) or name in names,'Orphan attempt evidence')
        if name not in names:gap=True;continue
        require(not gap,'Attempt claim gap');value,binding=owner.read(name)
        require(value==claim(signature,i),'Attempt identity changed');found.append(binding)
        if end in names:
            value,_=owner.read(end)
            require(value['signature']==signature and value['attempt']==i and value['claim']==binding and value['status'] in ('complete','safe_checkpoint'),'Attempt end mismatch')
            require(value['scope']==owner.plan['scope'] and all(value[k]==v for k,v in CLOSED.items()),'Attempt scope changed')
            require(value['costs']['wall_seconds']<=2400 and value['costs']['cpu_seconds']<=1800,'Saved attempt exceeded limits')
            if value['status']=='complete':require('summary.json' in names and 'summary.commit.json' in names,'Completed attempt lacks committed summary')
    require((resume and found) or (not resume and not found),'Fresh/resume state differs')
    return found


def database_hash(audit,budget):
    audit.guard();require(audit.db is not None and not audit.db.in_transaction,'Database hash needs committed state')
    require(not os.path.lexists(audit.out/'identity.sqlite-journal'),'Database journal remains after commit')
    before=R._file_stamp(os.fstat(audit.database_fd));h=hashlib.sha256();offset=0
    while data:=os.pread(audit.database_fd,1<<20,offset):
        h.update(data);offset+=len(data);budget.db_hash_bytes+=len(data);audit.guard()
    require(offset==before[2] and R._file_stamp(os.fstat(audit.database_fd))==before,'Database changed/short read during hash')
    audit.owner.seal_database(audit.database_fd,before)
    return dict(bytes=offset,sha256=h.hexdigest(),device=before[0],inode=before[1],
                state_binding=dict(zip(('device','inode','bytes','mtime_ns','ctime_ns','nlink'),before)))


def verify_small(plan,path,binding):
    SA.verify_small(plan,path,binding)


def compute(audit,src,signature,stop_after=None):
    l=Ledger(audit)
    try:
        base=dict(version=VERSION,scope=audit.plan['scope'],plan_sha256=digest(audit.plan),signature=signature)
        functions=(lambda:R.copy_c0(l,src.db),lambda:R.capture_stage(l,Path(audit.plan['sources']['captures']['stat']['path'])),
                   lambda:R.export_stage(l,Path(audit.plan['sources']['rows']['stat']['path'])),
                   lambda:R.date_stage(l,Path(audit.plan['sources']['manifest']['stat']['path'])))
        initial=set(audit.completed_stages)
        require(initial<=set(STAGES),'Unknown saved stage')
        for stage,fn in zip(STAGES,functions):
            start=time.monotonic();l.phase(stage,base,fn);audit.budget.stage_seconds[stage]=time.monotonic()-start
            if stage==stop_after:return 'safe_checkpoint',dict(completed_stages=list(audit.completed_stages))
        l.verify_integrity();audit.guard()
        counts={k:l.sql('SELECT count(*) FROM '+k).fetchone()[0] for k in S.TABLES}
        require(counts=={k:audit.plan['sizing']['objects'][k]['rows'] for k in S.TABLES},'Actual complete table counts differ from sizing')
        expected={role:1 for role,stage in zip(('captures','rows','manifest'),STAGES[1:]) if stage not in initial}
        require(dict(audit.budget.passes)==expected,'Full-source scan closure differs')
        value=R.report(l)
        value.update(version=VERSION,scope=audit.plan['scope'],signature=signature,complete_table_counts=counts,
            full_source_identity_sha256={k:v['sha256'] for k,v in audit.plan['sources'].items()},
            source_population_rows=audit.plan['sizing']['full_input_counts'],complete_selected_exports=counts['capture_exports'],
            noncity_exports=counts['capture_exports']-counts['city_reference'],
            database=database_hash(audit,audit.budget),
            stages=[dict(row) for row in l.sql('SELECT name,binding,artifacts FROM stages ORDER BY name')],
            sizing_receipt_contract_sha256=digest(audit.plan['sizing']),
            c0_snapshot='sealed DELETE mode with held read transaction through final output publication',
            precision='Native text, signed integers and bools retained; no timestamp parsing, normalization, clipping or downcast.',**CLOSED)
        return 'complete',value
    finally:l.close()


def _run(path,expected,actual,resume=False,stop_after=None):
    require(stop_after in (None,*STAGES[:-1]),'Checkpoint must be an entire registered stage')
    budget=Budget(Path(path).parent);budget.resources()
    a,ab=admission(path,expected,actual);plan=a['plan'];helper=SA.guard_module()
    require(SA.available_memory()>=28<<30,'Entry requires 28 GiB host headroom')
    require(all(os.environ.get(k)=='1' for k in SA.THREAD_ENV) and pa.cpu_count()==1 and pa.io_thread_count()==1,'Single-thread environment/Arrow pools required')
    owner=Output(Path(plan['output_parent'])/a['output_name'],plan,resume);budget.owner=owner;budget.parent=owner.path
    src=audit=None;number=None;failed=False;signature=digest(dict(plan=plan,admission=ab))
    try:
        generation=dict(version=VERSION,signature=signature,admission=ab,plan=plan,output_identity=owner.identity,**CLOSED)
        if resume:require(owner.read('attachment_generation.json')[0]==generation,'Attachment generation changed')
        else:owner.write('attachment_generation.json',generation)
        prior=previous_claims(owner,signature,resume);require(len(prior)<2,'Two-attempt allowance exhausted')
        retry_cost=replay_forecast(owner)
        number=len(prior)+1;cb=owner.write(f'attempt_{number}.json',claim(signature,number));budget.attempt=number
        budget.start_watchdog(helper)
        # The immutable claim exists before source opens, snapshot and full hash.
        src=SA.Sources(plan,budget);budget.sources=src;verify_small(plan,path,ab);src.verify()
        audit=Audit(owner,budget,plan)
        # Use a dup of the same owned open file description: J nested flock must
        # not conflict with the outer lock or unlock it on phase closure.
        os.close(audit.output_fd);audit.output_fd=os.dup(owner.fd);audit.owner_depth=1
        audit.sources=src;budget.audit=audit
        status,value=compute(audit,src,signature,stop_after)
        budget.guard();verify_small(plan,path,ab)
        require(owner.read('attachment_generation.json')[0]==generation and owner.read(f'attempt_{number}.json')==(claim(signature,number),cb),'Generation/claim drift')
        if status=='complete':
            if 'summary.json' in os.listdir(owner.fd):require(owner.read('summary.json')[0]==value,'Replay aggregate/database differs')
            else:owner.write('summary.json',value)
            summary,binding=owner.read('summary.json')
            commit=dict(version=VERSION,signature=signature,summary=binding,database=summary['database'])
            if 'summary.commit.json' in os.listdir(owner.fd):require(owner.read('summary.commit.json')[0]==commit,'Summary commit differs')
            else:owner.write('summary.commit.json',commit)
        report=dict(signature=signature,attempt=number,claim=cb,status=status,scope=plan['scope'],
            costs=budget.costs(),replay_forecast=retry_cost,key_allocations=audit.key_allocations,inserted_rows=dict(audit.inserted),**CLOSED)
        end_name=f'attempt_{number}_end.json';end_binding=owner.write(end_name,report);budget.guard()
        required={'generation.json','attachment_generation.json',f'attempt_{number}.json',end_name}
        if status=='complete':required.update(('summary.json','summary.commit.json'))
        final=owner.final_readback(required)
        require(final['attachment_generation.json'][0]==generation and
                final[f'attempt_{number}.json']==(claim(signature,number),cb) and
                final[end_name]==(report,end_binding),'Final generation/claim/end readback differs')
        if status=='complete':
            require(final['summary.json']==(value,binding) and final['summary.commit.json'][0]==commit,
                    'Final summary/commit readback differs')
        budget.guard()
        return report
    except BaseException:
        failed=True
        if number is not None:
            try:helper.best_effort_failure_report(FailureSink(owner,number),RuntimeError('Attachment failed closed'),'outer')
            finally:pass
        raise
    finally:
        cleanup=None
        try:
            if src:
                with budget.state_lock:budget.sources=None;src.close()
        except BaseException as exc:cleanup=exc
        try:budget.close_watchdog()
        except BaseException as exc:cleanup=cleanup or exc
        budget.audit=None
        if audit:
            try:audit.__del__()
            except BaseException as exc:cleanup=cleanup or exc
        try:owner.close()
        except BaseException as exc:cleanup=cleanup or exc
        if not failed:
            if cleanup:raise cleanup
            budget.resources()


def run_actual(path,sha256,*,resume=False,stop_after=None):return _run(path,sha256,True,resume,stop_after)
def run_generated(path,sha256,*,resume=False,stop_after=None):return _run(path,sha256,False,resume,stop_after)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admission',type=Path,required=True)
    parser.add_argument('--admission-sha256',required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',choices=STAGES[:-1]);args=parser.parse_args()
    try:print(json.dumps(run_actual(args.admission,args.admission_sha256,resume=args.resume,stop_after=args.stop_after)))
    except BaseException as exc:
        print(json.dumps(dict(status='failed_closed',error_type=type(exc).__name__,**CLOSED)),file=sys.stderr);raise SystemExit(1)


_IMPORT_SECONDS=time.monotonic()-_START
_IMPORT_CPU_SECONDS=time.process_time()-_CPU
if __name__=='__main__':main()
