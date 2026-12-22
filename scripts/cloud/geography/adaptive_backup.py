#!/usr/bin/env python3
"""Copy atomic adaptive checkpoints/results without duplicating input caches."""
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import time

R=Path('/home/jubooz/landscape_signatures')
A=R/'v2_data/mlaxes_h200_20261005/adaptive'
DEST=Path('/media/jubooz/Data_1/cloud_axis_structure_20261006/adaptive')


def copy_pod(pod,config):
    dest=DEST/pod['id'];dest.mkdir(parents=True,exist_ok=True)
    ssh=pod['ssh'];base=config['remote_queue']
    probe=subprocess.run(ssh+['test -d '+shlex.quote(base)],capture_output=True,timeout=20)
    if probe.returncode==1:return dict(pod=pod['id'],state='no_adaptive_jobs_yet',ok=True)
    if probe.returncode:raise RuntimeError(probe.stderr.decode()[-1000:])
    command=['rsync','-rt','--partial','--timeout=60','--exclude=/objects/',
             '--exclude=/jobs/large_statistics/','--exclude=/statistics/',
             '--exclude=*.tmp','--exclude=*.upload','-e',shlex.join(ssh[:-1]),
             ssh[-1]+':'+base+'/',str(dest)]
    p=subprocess.run(command,capture_output=True,text=True,timeout=300)
    checks=[dict(source='jobs',rc=p.returncode,error=p.stderr[-2000:])]
    for relative in ('statistics','jobs/large_statistics'):
        exists=subprocess.run(ssh+['test -d '+shlex.quote(base+'/'+relative)],capture_output=True,timeout=20)
        if exists.returncode==1:continue
        target=dest/relative;target.mkdir(parents=True,exist_ok=True)
        cmd=['rsync','-rt','--partial','--timeout=60','--include=*/','--include=*/init/***','--exclude=*',
             '-e',shlex.join(ssh[:-1]),ssh[-1]+':'+base+'/'+relative+'/',str(target)]
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=300)
        checks.append(dict(source=relative+'/initialization',rc=result.returncode,error=result.stderr[-1000:]))
    return dict(pod=pod['id'],ok=all(x['rc']==0 for x in checks),copies=checks,
                note='Checkpoint copy; completed result full hashes independently verified by the dispatcher. Large statistics require final archive.')


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def main():
    while True:
        c=json.loads((A/'cloud_config.json').read_text());rows=[]
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs={pool.submit(copy_pod,p,c):p for p in c['pods'] if p.get('enabled',True)}
            for f,p in jobs.items():
                try:rows.append(f.result())
                except Exception as error:rows.append(dict(pod=p['id'],ok=False,error=str(error)))
        receipt=dict(unix_time=time.time(),pods=rows)
        atomic(A/'backup_last_attempt.json',receipt)
        if all(r['ok'] for r in rows):atomic(A/'backup_last_success.json',receipt)
        else:print(json.dumps(receipt),flush=True)
        time.sleep(120)


if __name__=='__main__':main()
