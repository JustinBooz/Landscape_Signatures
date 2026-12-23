"""Journaled retirement of only fully certified duplicate regional NPZ payloads.

The flat measurements and all original sidecars remain in place. A separately
reviewed reader gate is mandatory. This command never guesses eligible paths.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import stat
import time
from .sparse import DEFAULT_CERT, FlatBank, dump, file_identity, require, sha_file


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def load_certificate(cert):
    cert=Path(cert);complete=json.loads((cert/'COMPLETE.json').read_text())
    require(complete.get('complete') is True,'Full restoration certificate is required')
    require(complete['contract_sha256']==sha_file(cert/'contract.json') and complete['manifest_sha256']==sha_file(cert/'manifest.json'),'Complete certificate changed')
    contract=json.loads((cert/'contract.json').read_text());manifest=json.loads((cert/'manifest.json').read_text())
    bank=FlatBank(contract['flat'])
    require(bank.identities==contract['flat_identities'],'Canonical file identities changed since full verification')
    require(sha_file(bank.root/'layout.json')==contract['layout_sha256'] and sha_file(bank.root/'complete.json')==contract['complete_sha256'],'Canonical metadata changed')
    require(set(manifest)==set(bank.parts) and len(manifest)==complete['shards'],'Certificate shard membership differs')
    require(sum(m['bytes'] for m in manifest.values())==complete['source_bytes'],'Certificate byte total differs')
    require(Path(contract['source']).is_dir(),'Source directory is absent')
    return contract,manifest,bank


def shard_receipt(cert,stem,manifest,bank):
    m=manifest[stem];rp=cert/'parts'/f'{stem}.json';tp=cert/'templates'/f'{stem}.json'
    require(sha_file(rp)==m['receipt_sha256'] and sha_file(tp)==m['template_sha256'],'Shard proof/template changed: '+stem)
    r=json.loads(rp.read_text());fr=bank.receipt(stem)
    require(r.get('complete') is True and r.get('exact_original_file_restored') is True,'Incomplete shard restoration proof')
    require(r['source_sha256']==m['source_sha256']==fr['source_sha256'],'Source hash binding changed')
    require(r['flat_output_sha256']==fr['output_sha256'] and r['flat_receipt_sha256']==sha_file(bank.root/'parts'/f'{stem}.json'),'Canonical receipt changed')
    return r


def source_stamp(path):
    require(not path.is_symlink(),'Refuse symlink source: '+str(path))
    s=path.stat();require(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'Require one regular source file: '+str(path))
    return file_identity(path)


def inventory(source,eligible):
    """Freeze everything this executor is prohibited from touching."""
    out={}
    for p in sorted(source.iterdir()):
        if p.name in eligible:continue
        s=p.lstat()
        out[p.name]=dict(mode=s.st_mode,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
    return out


def process_snapshot(source, *, allowed_pids=()):
    """Reject same-user open source handles; inaccessible same-user maps are a blocker."""
    hits=[];denied=[];processes=[];uid=os.getuid();allowed=set(allowed_pids)|{os.getpid()}
    root=str(source.resolve())+'/'
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) in allowed:continue
        try:
            if proc.stat().st_uid!=uid:continue
            cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if not cmd:continue
            processes.append(dict(pid=int(proc.name),command=cmd))
            local=[]
            for fd in (proc/'fd').iterdir():
                try:
                    target=os.readlink(fd)
                    if target.startswith(root):local.append(dict(kind='fd',target=target))
                except FileNotFoundError:pass
            for line in (proc/'maps').read_text().splitlines():
                if root in line:local.append(dict(kind='map',target=line.split()[-1]))
            if local:hits.append(dict(pid=int(proc.name),command=cmd,hits=local))
        except PermissionError:
            try:
                denied.append(dict(pid=int(proc.name),command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'),
                                   start_ticks=(proc/'stat').read_text().split(') ',1)[1].split()[19]))
            except (FileNotFoundError,ProcessLookupError):pass
        except (FileNotFoundError,ProcessLookupError):pass
    return dict(time=time.time(),processes=processes,source_accesses=hits,inaccessible_same_user_pids=denied)


def reader_process_gate(snapshot,gate):
    reviewed=gate.get('reviewed_uninspectable_nonreaders',[])
    require(not snapshot['source_accesses'],'Live source handles must finish before retirement')
    require(all(p in reviewed for p in snapshot['inaccessible_same_user_pids']),
            'Uninspectable same-user process needs an explicit nonreader review')


def retirement(cert=DEFAULT_CERT,reader_gate=None,limit=None,crash_after_unlink=False):
    cert=Path(cert);reader_gate=Path(reader_gate or cert/'reader_gate.json')
    with open(cert/'retirement.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract,manifest,bank=load_certificate(cert);source=Path(contract['source'])
        gate=json.loads(reader_gate.read_text())
        require(gate.get('ready_for_retirement') is True and gate.get('all_active_readers_supported') is True,'Reader handoff has not passed')
        require(gate['complete_sha256']==sha_file(cert/'COMPLETE.json'),'Reader gate bound to a different verification')
        require(gate.get('historical_exact_restore_preflight_required') is True,'Historical operational requirement is absent')
        for name,h in gate['implementation_sha256'].items():require(sha_file(Path(__file__).parent/name)==h,'Reviewed transport implementation changed: '+name)
        expected={s+'.codes.npz' for s in manifest}
        existing={p.name for p in source.glob('*.codes.npz')}
        require(existing<=expected,'Unknown source NPZs present; no retirement allowed')
        journal=cert/'retirement_parts';journal.mkdir(exist_ok=True)
        for name in expected-existing:
            stem=name.removesuffix('.codes.npz');jp=journal/f'{stem}.json'
            require(jp.exists(),'Source absent without durable retirement intent: '+name)
        initial=cert/'RETIREMENT_PLAN.json'
        metadata=(json.loads(initial.read_text())['source_metadata'] if initial.exists() else
                  {name:dict(mode=(source/name).stat().st_mode,uid=(source/name).stat().st_uid,gid=(source/name).stat().st_gid)
                   for name in sorted(expected)})
        plan=dict(complete_sha256=sha_file(cert/'COMPLETE.json'),reader_gate_sha256=sha_file(reader_gate),source=str(source),
                  flat=str(bank.root),flat_identities=bank.identities,protected=inventory(source,expected),
                  source_metadata=metadata,
                  source_names=sorted(expected),logical_bytes=sum(m['bytes'] for m in manifest.values()),
                  executor_sha256=sha_file(__file__))
        if initial.exists():require(json.loads(initial.read_text())==plan,'Retirement plan/protected files changed')
        else:dump(initial,plan)
        snap=process_snapshot(source);dump(cert/'retirement_processes_start.json',snap)
        reader_process_gate(snap,gate)
        # Validate every retained sidecar, proof, and remaining original before activation.
        for stem in manifest:
            r=shard_receipt(cert,stem,manifest,bank);p=source/f'{stem}.codes.npz'
            if p.exists():
                require(source_stamp(p)==r['source_identity'],'Original source changed: '+stem)
                s=p.stat();require(dict(mode=s.st_mode,uid=s.st_uid,gid=s.st_gid)==metadata[p.name],'Source ownership/mode changed')
            for ident in r['sidecar_identities']:require(file_identity(ident['path'])==ident,'Protected raw norm/identity changed: '+stem)
        active=dict(active=True,complete_sha256=sha_file(cert/'COMPLETE.json'),reader_gate_sha256=sha_file(reader_gate),
                    retirement_plan_sha256=sha_file(initial),transport='exact_flat_csr_restore',historical_preflight_required=True)
        if (cert/'ACTIVE.json').exists():require(json.loads((cert/'ACTIVE.json').read_text())==active,'Different transport already activated')
        else:dump(cert/'ACTIVE.json',active)
        started=time.monotonic();done=0;allocated=0;logical=0
        for stem,m in manifest.items():
            r=shard_receipt(cert,stem,manifest,bank);p=source/f'{stem}.codes.npz';jp=journal/f'{stem}.json'
            prior=json.loads(jp.read_text()) if jp.exists() else None
            if prior:
                require(prior['complete_sha256']==active['complete_sha256'] and prior['source_sha256']==m['source_sha256'],'Retirement journal binding changed')
                require(prior['source_identity']==r['source_identity'],'Retirement journal source identity changed')
                require(prior['status'] in ('intent','retired') and prior['logical_bytes']==m['bytes']
                        and prior['flat_output_sha256']==r['flat_output_sha256'],'Retirement journal payload binding changed')
            bank.unchanged()
            if p.exists():
                require(not prior or prior['status']=='intent','Retired source unexpectedly recreated; use restoration receipt')
                before=source_stamp(p);require(before==r['source_identity'],'Original source changed before retirement')
                # Full hashes/restoration were just certified. Close that interval
                # with exact inode/size/mtime/ctime checks; never refresh a stale
                # stamp without a new full verification.
                for ident in r['sidecar_identities']:
                    require(file_identity(ident['path'])==ident,'Protected sidecar changed')
                require(source_stamp(p)==before,'Source changed before retirement');bank.unchanged()
                rec=dict(status='intent',stem=stem,complete_sha256=active['complete_sha256'],source_identity=before,
                         source_sha256=r['source_sha256'],flat_output_sha256=r['flat_output_sha256'],flat_identities=bank.identities,
                         logical_bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512,time=time.time())
                dump(jp,rec)
                require(source_stamp(p)==before,'Source changed before unlink');bank.unchanged()
                p.unlink();sync_dir(source)
                if crash_after_unlink:os._exit(73) # test-only injection, deliberately no CLI switch
            else:
                require(prior is not None,'Unrecorded source disappearance')
                rec=prior
                # Covers success-before-DONE interruption without trusting the absence.
                require(rec['flat_identities']==bank.identities,'Canonical changed during interrupted retirement')
            rec['status']='retired';dump(jp,rec)
            done+=1;logical+=rec['logical_bytes'];allocated+=rec['allocated_bytes']
            if done%25==0 or done==len(manifest) or limit and done>=limit:
                snap=process_snapshot(source);dump(cert/'retirement_processes_latest.json',snap)
                reader_process_gate(snap,gate)
                require(inventory(source,expected)==plan['protected'],'Protected source files changed during retirement')
                progress=dict(status='retiring',retired_shards=done,total_shards=len(manifest),logical_bytes=logical,
                              allocated_bytes=allocated,elapsed_seconds=time.monotonic()-started)
                dump(cert/'retirement_progress.json',progress);print(json.dumps(progress),flush=True)
            if limit and done>=limit:return progress
        require(not list(source.glob('*.codes.npz')),'Unexpected remaining source NPZ')
        bank.unchanged();require(inventory(source,expected)==plan['protected'],'Protected inventory changed')
        result=dict(status='retired_verified_duplicate_payloads',retired_shards=done,logical_bytes=logical,allocated_bytes=allocated,
                    complete_sha256=active['complete_sha256'],plan_sha256=sha_file(initial),reader_gate_sha256=sha_file(reader_gate),
                    active_sha256=sha_file(cert/'ACTIVE.json'),elapsed_seconds=time.monotonic()-started,
                    retained='Flat bank; exact container templates; original raw norms, global IDs, panel/progress and all other source files. No precision change.')
        dump(cert/'RETIRED.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--certificate',type=Path,default=DEFAULT_CERT);p.add_argument('--reader-gate',type=Path)
    a=p.parse_args();print(json.dumps(retirement(a.certificate,a.reader_gate)))
if __name__=='__main__':main()
