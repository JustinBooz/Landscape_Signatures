"""Digest-admitted C1 opaque-byte integrity entry; no tensor interpretation.

The original generated-only worker stays frozen. This module reuses only its
validated byte traversal, ownership and budget primitives. Actual access needs
an exact, externally approved admission; preparation only reads small receipts.
"""
import time
START=time.monotonic()
import argparse,copy,hashlib,importlib.metadata,json,os,resource,signal,stat,sys
from pathlib import Path
from . import reconstruction_integrity as I

ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/C1')
BASE=ROOT/'integrity_baseline_v1'
BASE_PLAN_SHA='8ae31f022dafe060914d109eff678ed059eaac2e27ccf208d9a2708f0867c543'
BASE_RECEIPT_SHA='d1ea140bb2c9fb8abedf18617b444bc5d2305c60f4ba11914b7704cbc2590822'
REVIEW_SHA='4110a328cacbbce76641cb49188962f2cef042d36d6bb80d4b18cea6ecfe790c'
KERNEL_SHA='b3ecbe786be6cabaa050e349699c5ad6708a92ef03e4927a348d779ca33c2206'
FROZEN_HELPERS={'__init__.py':'6aec72d7aaf1c6d82532d7645b123c3db5e6ce64e559f82386a3a8efa5c47ab9','identity_audit.py':'54a56ce80077bfccb472c9e75138efe5c30d5c82ed0bc6979f885749867cc47b','national_metadata.py':'ca9f50007816d48e65ec7a5b8180257461b3c3097348f431da6ee7f03ecbb1ad','national_metadata_actual.py':'9fbdef3e76a9da9c684c15b36584b7df0afd3c8dd5eb757ad86b8506309e26e2','national_roster.py':'47ac44d1731a316832afaa3f70e096d354c4ea9667aebed86ec1502d6882720d','reconstruction_integrity.py':KERNEL_SHA}
VERSION='c1_opaque_actual_entry_v1'
ENV={**I.REQUIRED_ENV,'BLIS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
LIMITS={**I.LIMITS,'host_entry_bytes':28<<30,'whole_operation_output_bytes':16<<20,
        'failure_grace_seconds':5,'external_extra_read_allowance_bytes':128<<20}
require=I.require


def small(path,expected=None,cap=2<<20):
    p=Path(path);require(p==p.resolve(strict=True),'aliased small authority')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        s=os.fstat(fd);require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size<=cap,'small authority domain')
        b=os.pread(fd,cap+1,0);pin=I.N.ident(p)
        require(len(b)==s.st_size and (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==tuple(pin[k] for k in ('device','inode','bytes','mtime_ns','ctime_ns')),'small authority drift')
        t=os.fstat(fd);require((t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns)==(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns),'small descriptor drift')
        h=hashlib.sha256(b).hexdigest();require(expected is None or h==expected,'small authority digest')
        return json.loads(b),dict(stat=pin,sha256=h)
    finally:os.close(fd)


def code():
    c=I.code();require({Path(p).name:b['sha256'] for p,b in c.items()}==FROZEN_HELPERS,'frozen kernel/helper changed')
    p=Path(__file__).resolve();s=I.N.ident(p);b=p.read_bytes();require(len(b)<=2<<20 and I.N.ident(p)==s,'actual entry source drift')
    c[str(p)]=dict(stat=s,sha256=hashlib.sha256(b).hexdigest());return c


def runtime():
    # Runtime files may be conda hardlinks. These are code identities, not data.
    paths=[Path(sys.executable).resolve()]
    for name in ('numpy','pyarrow'):
        d=importlib.metadata.distribution(name);r=[p for p in d.files if str(p).endswith('.dist-info/RECORD')]
        require(len(r)==1,'runtime RECORD');paths.append(Path(d.locate_file(r[0])).resolve())
    bindings={}
    for p in paths:
        require(stat.S_ISREG(p.lstat().st_mode),'runtime regular file');s=I.N.A.stamp(p);require(s['bytes']<=(64<<20 if p==Path(sys.executable).resolve() else 4<<20),'runtime binding cap');b=p.read_bytes();require(I.N.A.stamp(p)==s,'runtime drift')
        bindings[str(p)]=dict(stat=s,sha256=hashlib.sha256(b).hexdigest())
    require(sum(b['stat']['bytes'] for b in bindings.values())<=48<<20,'aggregate runtime byte envelope')
    return dict(versions=I.M.runtime(),bindings=bindings)

def runtime_seals(expected):
    require(expected['versions']==I.M.runtime(),'runtime version closure')
    for p,b in expected['bindings'].items():
        q=Path(p);require(q==q.resolve(strict=True) and stat.S_ISREG(q.lstat().st_mode) and I.N.A.stamp(q)==b['stat'],'runtime file closure')


def actual_plan(output_parent):
    """Exact retained producer chain, with no original source stat or header."""
    plan,pin=small(BASE/'disabled_actual_plan.json',BASE_PLAN_SHA)
    _,receipt=small(BASE/'receipt.json',BASE_RECEIPT_SHA)
    _,review=small(ROOT/'integrity_baseline_v1_independent/review_receipt.json',REVIEW_SHA)
    bindings={str(BASE/'disabled_actual_plan.json'):pin,str(BASE/'receipt.json'):receipt,
              str(ROOT/'integrity_baseline_v1_independent/review_receipt.json'):review}
    evidence={}
    for label,b in plan['evidence'].items():
        v,got=small(b['path'],b['sha256']);require(got['stat']['bytes']==b['bytes'],'producer evidence extent changed');evidence[label]=v;bindings[b['path']]=got
    proposal=evidence['accepted_header_proposal'];bank=evidence['sparse_map']
    expected=[]
    for key in sorted(proposal['headers'])+['primary','invalid']:
        value=proposal['source_touched'][key];h=proposal['headers'].get(key)
        original=next(f for f in plan['files'] if f['id']==key)
        expected.append(dict(id=key,kind='dense' if key.startswith('dense:') else 'params' if key=='parameters' else key,
                             stat=value['stat'],parent_mount=value['parent_mount'],members=sorted(h['members'],key=lambda m:m['data_offset']) if h else [],comparisons=original['comparisons']))
    require(plan['files']==expected,'producer file/member closure')
    require(plan['sparse_reuse']['products']==bank['containers']['bank']['complete_json']['products'] and plan['sparse_reuse']['new_payload_read_bytes']==0,'retained sparse certificate closure')
    counts=I.validate(plan);require(counts['source_bytes']==1199926111 and counts['members']==42,'exact actual extent/interval count')
    parent=Path(output_parent);require(parent==parent.resolve(strict=True),'output alias')
    plan.update(output_parent=str(parent),output_parent_mount=I.M.mount_binding(parent,True))
    return plan,bindings


def proposal(output_parent, *, fixture_plan=None,fixture_receipt=None):
    if fixture_plan is None:
        plan,authorities=actual_plan(output_parent);mode='actual';marker=None
    else:
        plan=copy.deepcopy(fixture_plan);require(plan['scope']=='generated_fixture','generated scope')
        I.validate(plan);require(str(output_parent)==plan['output_parent'],'generated output parent')
        value,marker=small(fixture_receipt)
        require(value==dict(kind='generated_opaque_integrity_fixture',fixture_id=plan['fixture_id'],files=[f['stat'] for f in plan['files']]),'generated marker')
        authorities={str(Path(fixture_receipt).resolve()):marker};mode='generated'
    return dict(version=VERSION,approved=False,reviewer='',mode=mode,plan=plan,authorities=authorities,
                code=code(),runtime=runtime(),environment=ENV,limits=LIMITS,
                output=str(Path(output_parent)/'worker'),opaque_extent_authorized=False,
                fixture_receipt=None if marker is None else dict(path=str(Path(fixture_receipt).resolve()),binding=marker),closed=I.CLOSED)


def admitted(path,sha,actual):
    a,ab=small(path,sha);require(I.hex_digest(sha),'external admission digest')
    require(set(a)=={'version','approved','reviewer','mode','plan','authorities','code','runtime','environment','limits','output','opaque_extent_authorized','fixture_receipt','closed'},'admission shape')
    require(a['version']==VERSION and a['approved'] is True and type(a['reviewer']) is str and bool(a['reviewer'].strip()) and a['opaque_extent_authorized'] is True,'explicit opaque admission required')
    require(a['mode']==('actual' if actual else 'generated') and a['limits']==LIMITS and a['closed']==I.CLOSED and a['environment']==ENV,'scope or limits changed')
    plan=a['plan'];I.validate(plan)
    if actual:
        require(a['fixture_receipt'] is None,'actual cannot use fixture provenance')
        expected,authorities=actual_plan(plan['output_parent']);require(expected==plan and authorities==a['authorities'],'actual producer-bound plan changed')
    else:
        require(plan['scope']=='generated_fixture' and a['fixture_receipt'] is not None,'generated provenance missing')
        f=a['fixture_receipt'];value,b=small(f['path']);require(b==f['binding'] and a['authorities']=={f['path']:b},'fixture binding drift')
        require(value==dict(kind='generated_opaque_integrity_fixture',fixture_id=plan['fixture_id'],files=[f['stat'] for f in plan['files']]),'fixture marker changed')
    require(a['code']==code() and a['runtime']==runtime(),'code/runtime changed')
    require(all(os.environ.get(k)==v for k,v in ENV.items()),'fixed one-thread environment')
    parent=Path(plan['output_parent']);out=Path(a['output']);require(out==parent/'worker' and out==out.resolve(strict=False),'fixed output binding')
    protected=[Path(f['stat']['path']) for f in plan['files']]+[Path(path).resolve()]+[Path(p) for p in a['authorities']]
    require(all(out!=p and out not in p.parents and p not in out.parents for p in protected),'source/authority output overlap')
    return a,ab


def run(path,sha,actual=False):
    a,ab=admitted(path,sha,actual);plan=a['plan'];counts=I.validate(plan)
    parent=Path(plan['output_parent']);budget=I.Budget(parent);budget.start=START;budget.guard()
    mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines());require(int(mem['MemAvailable'].split()[0])*1024>=LIMITS['host_entry_bytes'],'entry memory floor')
    owner=sources=None;old=signal.getsignal(signal.SIGALRM);oldterm=signal.getsignal(signal.SIGTERM)
    require(signal.getitimer(signal.ITIMER_REAL)==(0.,0.),'existing timer')
    def deadline(*_):raise TimeoutError('opaque worker deadline')
    signal.signal(signal.SIGALRM,deadline);signal.signal(signal.SIGTERM,deadline);signal.setitimer(signal.ITIMER_REAL,max(.001,600-(time.monotonic()-START)))
    def closure():
        require(small(path)[1]==ab,'admission closure drift')
        for p,b in a['authorities'].items():require(small(p)[1]==b,'authority closure drift')
        require(code()==a['code'],'code closure drift');runtime_seals(a['runtime'])
    try:
        owner=I.Output(a['output'],plan);budget.owner=owner
        owner.write('generation.json',dict(version=VERSION,scope=a['mode']+'_opaque_integrity',admission=ab,plan=plan,**I.CLOSED))
        owner.write('attempt_1.json',dict(attempt=1,scope=a['mode']+'_opaque_integrity',no_retry=True,pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),start_ticks=int(Path('/proc/self/stat').read_text().split(')')[-1].split()[19]),source_bytes_before_claim=0))
        sources=I.Sources(plan);budget.sources=sources;results=[I.stream_file(f,fd,budget) for f,_,fd in sources.opened]
        require(budget.source_bytes==counts['source_bytes'],'one-pass extent closure');sources.check();owner.readback();closure()
        status='complete_mismatch' if any(r['comparison_mismatch'] for r in results) else 'complete_match'
        result=dict(version=VERSION,scope=a['mode']+'_opaque_integrity',status=status,files=results,counts=counts,sparse_reuse=plan['sparse_reuse'],cost=budget.costs(),**I.CLOSED)
        rb=owner.write('result.json',result);budget.guard();owner.readback()
        end=dict(status=status,attempt=1,result=rb,cost=budget.costs(),**I.CLOSED);owner.write('attempt_1_end.json',end)
        budget.guard();owner.readback();sources.check();closure();budget.guard();return end
    except BaseException as exc:
        if owner is not None:
            try:
                if not (owner.path/'attempt_1_end.json').exists() and not any(owner.path.glob('*.pending')):owner.write('attempt_1_end.json',dict(status='failed',attempt=1,error=type(exc).__name__+': '+str(exc)[:2048],cost=budget.costs(),**I.CLOSED))
            except BaseException:pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old);signal.signal(signal.SIGTERM,oldterm)
        if sources is not None:sources.close()
        if owner is not None:owner.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--admission',required=True);p.add_argument('--sha256',required=True);p.add_argument('--actual',action='store_true');a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_CPU,(450,450));end=run(a.admission,a.sha256,a.actual)
    print(json.dumps(dict(status=end['status'],attempt=1,external_exit_required=True)))
if __name__=='__main__':main()
