"""Explicit exact-file preflight for unmodified historical regional NPZ programs.

Declare every input stem (all stems for directory-enumerating programs). The
launcher temporarily restores missing files at the historical paths, preserving
the original bytes and mtime, then cleans only its own unchanged restored files.
No existing scientific program or source-bound receipt is rewritten.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid
from .sparse import DEFAULT_CERT, dump, file_identity, require, restore, sha_file
from .retire_sparse import load_certificate, shard_receipt, sync_dir


def _consumer_exited(record):
    c=record.get('consumer')
    if not c:return
    active=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            fields=(proc/'stat').read_text().split(') ',1)[1].split()
            if (int(fields[2])==c['process_group'] or int(fields[3])==c['session_id']) and fields[0]!='Z':active.append(int(proc.name))
        except (FileNotFoundError,ProcessLookupError):pass
        except PermissionError:require(False,'Cannot establish consumer group exit; retain restored files')
    require(not active,'Legacy consumer group still alive; retain restored files: '+str(active))


def _resolve_pending(cert,session,bank,manifest):
    rec=json.loads(session.read_text());pending=rec.get('pending')
    if not pending:return
    source=Path(rec['source']);stem=pending['stem'];r=shard_receipt(cert,stem,manifest,bank)
    stage=Path(rec['staging'])/f'{stem}.codes.npz';p=source/f'{stem}.codes.npz'
    st=Path(rec['staging']).stat();require([st.st_dev,st.st_ino]==rec['staging_owner'],'Private staging directory changed')
    owner=pending.get('owner');published=False
    if owner and p.exists():
        s=p.lstat();require(not p.is_symlink() and [s.st_dev,s.st_ino]==owner,'Pending historical path is not owned by this session')
        require(sha_file(p)==r['source_sha256'],'Pending restored file changed')
        published=True
    if stage.exists():
        s=stage.lstat();require(not stage.is_symlink() and (not owner or [s.st_dev,s.st_ino]==owner),'Staging inode changed')
        require(sha_file(stage)==r['source_sha256'],'Private staging file changed')
        stage.unlink();sync_dir(stage.parent)
    if published:rec['created'][stem]=dict(identity=file_identity(p),source_sha256=r['source_sha256'],released=False)
    rec.pop('pending');dump(session,rec)


def _cleanup(cert,session,bank,manifest):
    _consumer_exited(json.loads(session.read_text()))
    _resolve_pending(cert,session,bank,manifest)
    record=json.loads(session.read_text());source=Path(record['source'])
    require(record['complete_sha256']==sha_file(cert/'COMPLETE.json'),'Restoration session certificate changed')
    for stem,entry in record['created'].items():
        p=source/f'{stem}.codes.npz';r=shard_receipt(cert,stem,manifest,bank)
        if p.exists():
            require(not p.is_symlink() and file_identity(p)==entry['identity'],'Restored temporary file changed; retained for inspection')
            require(sha_file(p)==r['source_sha256'] and bank.digest(stem)==r['flat_output_sha256'],'Restored/canonical bytes changed; retained for inspection')
            require(file_identity(p)==entry['identity'],'Restored file changed while checking');bank.unchanged()
            p.unlink();sync_dir(source)
        entry['released']=True;dump(session,record)
    staging=Path(record['staging'])
    if staging.exists():
        st=staging.stat();require([st.st_dev,st.st_ino]==record['staging_owner'],'Private staging directory changed')
        staging.rmdir();sync_dir(source) # Unknown leftover files fail closed.
    record['status']='released';dump(session,record)


@contextmanager
def materialize(stems,certificate=DEFAULT_CERT,*,_crash=None):
    cert=Path(certificate);stems=list(stems)
    require(stems and len(stems)==len(set(stems)),'Declare a nonempty unique shard list')
    with open(cert/'retirement.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract,manifest,bank=load_certificate(cert);source=Path(contract['source'])
        require(set(stems)<=set(manifest),'Unknown shard requested')
        active=json.loads((cert/'ACTIVE.json').read_text())
        require(active.get('active') is True and active['complete_sha256']==sha_file(cert/'COMPLETE.json'),'Transport is not active')
        plan=json.loads((cert/'RETIREMENT_PLAN.json').read_text())
        require(active['retirement_plan_sha256']==sha_file(cert/'RETIREMENT_PLAN.json'),'Retirement plan changed')
        missing=[]
        for stem in stems:
            p=source/f'{stem}.codes.npz';r=shard_receipt(cert,stem,manifest,bank)
            if p.exists():
                require(not p.is_symlink() and sha_file(p)==r['source_sha256'],'Existing historical file differs')
            else:missing.append(stem)
        need=sum(manifest[s]['bytes'] for s in missing)
        require(shutil.disk_usage(source).free>=need+(40<<30),'Insufficient space for declared exact historical inputs and 40 GiB working floor')
        folder=cert/'legacy_sessions';folder.mkdir(exist_ok=True);session=folder/f'{uuid.uuid4().hex}.json'
        staging=source/f'.regional-exact-restore-{session.stem}';staging.mkdir(mode=0o700);sync_dir(source)
        ss=staging.stat()
        rec=dict(status='materializing',source=str(source),complete_sha256=sha_file(cert/'COMPLETE.json'),requested=stems,
                 staging=str(staging),staging_owner=[ss.st_dev,ss.st_ino],
                 new_bytes=need,created={},started=time.time(),filesystem_identity_note='Original mtime restored; inode and ctime necessarily differ.')
        dump(session,rec)
        result=dict(source=source,session=session,stems=stems,restored_bytes=need,retain_on_error=False)
        try:
            for stem in missing:
                r=shard_receipt(cert,stem,manifest,bank)
                require(bank.digest(stem)==r['flat_output_sha256'],'Canonical range changed')
                p=source/f'{stem}.codes.npz'
                # Record the owned inode before publishing a historical path.
                rec['pending']=dict(stem=stem);dump(session,rec)
                staged=staging/p.name
                restore(bank,json.loads((cert/'templates'/f'{stem}.json').read_text()),staged,r['source_sha256'])
                os.chmod(staged,stat.S_IMODE(plan['source_metadata'][p.name]['mode']))
                os.utime(staged,ns=(r['source_identity']['mtime_ns'],r['source_identity']['mtime_ns']))
                with staged.open('rb') as f:os.fsync(f.fileno())
                sync_dir(staging);s=staged.stat();rec['pending']['owner']=[s.st_dev,s.st_ino];dump(session,rec)
                if _crash=='before_publication':os._exit(75)
                os.link(staged,p);sync_dir(source)
                if _crash=='after_publication':os._exit(76)
                staged.unlink();sync_dir(staging)
                sync_dir(source)
                rec['created'][stem]=dict(identity=file_identity(p),source_sha256=r['source_sha256'],released=False)
                rec.pop('pending',None);dump(session,rec)
            rec['status']='ready';dump(session,rec)
            yield result
        finally:
            if result['retain_on_error']:
                rec=json.loads(session.read_text());rec['status']='retained_live_or_unknown_consumer';dump(session,rec)
            else:_cleanup(cert,session,bank,manifest)


def recover(session,certificate=DEFAULT_CERT):
    """Release unchanged copies left after a killed legacy launcher, never originals."""
    cert=Path(certificate);session=Path(session).resolve()
    require(session.parent==(cert/'legacy_sessions').resolve(),'Session is outside certified restoration journal')
    with open(cert/'retirement.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract,manifest,bank=load_certificate(cert);rec=json.loads(session.read_text())
        require(rec['source']==contract['source'],'Session source changed')
        _cleanup(cert,session,bank,manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--certificate',type=Path,default=DEFAULT_CERT)
    sub=p.add_subparsers(dest='operation',required=True)
    run=sub.add_parser('run');run.add_argument('--stems-file',type=Path,required=True);run.add_argument('command',nargs=argparse.REMAINDER)
    cleanup=sub.add_parser('recover');cleanup.add_argument('session',type=Path)
    a=p.parse_args()
    if a.operation=='recover':recover(a.session,a.certificate)
    else:
        stems=json.loads(a.stems_file.read_text());command=a.command
        if command and command[0]=='--':command=command[1:]
        require(command,'An explicit historical command is required')
        with materialize(stems,a.certificate) as result:
            print(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in result.items()}),flush=True)
            # The child waits on stdin until its process ownership is durable.
            child=subprocess.Popen([sys.executable,'-m','scripts.storage_reclamation.legacy_worker',*command],
                                   stdin=subprocess.PIPE,start_new_session=True)
            record=json.loads(result['session'].read_text())
            fields=Path(f'/proc/{child.pid}/stat').read_text().split(') ',1)[1].split()
            record['consumer']=dict(pid=child.pid,start_ticks=fields[19],process_group=os.getpgid(child.pid),
                                    session_id=os.getsid(child.pid),command=command,state='waiting_for_durable_release')
            dump(result['session'],record)
            interrupted=False
            try:
                child.stdin.write(b'G');child.stdin.flush();child.stdin.close()
                record['consumer']['state']='running';dump(result['session'],record)
                while True:
                    try:code=child.wait();break
                    except KeyboardInterrupt:
                        interrupted=True
                        # Do not release lazy inputs until the child really exits.
                        if child.poll() is None:os.killpg(child.pid,signal.SIGINT)
                record=json.loads(result['session'].read_text());record['consumer'].update(state='leader_exited',returncode=code);dump(result['session'],record)
                if interrupted:raise KeyboardInterrupt
                if code:raise subprocess.CalledProcessError(code,command)
            except BaseException:
                if child.poll() is None:result['retain_on_error']=True
                raise
if __name__=='__main__':main()
