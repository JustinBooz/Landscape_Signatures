"""Resumable upload to an explicitly supplied CPU staging pod; no provisioning.

An external cost guard must already be running. No credential is packaged or
uploaded by this program. Source data stay in place; rsync writes atomically.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess

from common import save_json
from run_budget_fit import package_check


def ssh_command(host, port, key):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', host) or not 1 <= port <= 65535:
        raise ValueError('explicit SSH hostname and port required')
    return ['ssh', '-i', str(key.expanduser()), '-p', str(port), '-o', 'BatchMode=yes',
            '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=20']


def upload(a):
    prep = a.preparation.resolve()
    rec = json.loads((prep / 'preparation.json').read_text())
    payload = prep / 'payload'
    package_check(payload)
    root = a.remote_root
    if not root.startswith('/workspace/') or not re.fullmatch(r'/[A-Za-z0-9_./-]+', root) or '..' in Path(root).parts:
        raise ValueError('destination must be a new explicit /workspace subdirectory')
    ssh = ssh_command(a.host, a.port, a.key)
    endpoint = 'root@' + a.host
    def remote(argv):
        subprocess.run(ssh + [endpoint, shlex.join(argv)], check=True)
    def send(src, dst, extra=()):
        subprocess.run(['rsync', '-a', '--protect-args', '--partial', '--partial-dir=.rsync-partial',
                        '--info=progress2', '-e', shlex.join(ssh), *extra, str(src), endpoint + ':' + dst], check=True)
    claim = ('import sys; from pathlib import Path; p=Path(sys.argv[1]); '
             'owner=p/".biel_upload_owner"; '
             'assert not p.exists() or not any(p.iterdir()) or '
             '(owner.is_file() and owner.read_text()==sys.argv[2]), "preserve foreign destination"; '
             'p.mkdir(parents=True,exist_ok=True); owner.write_text(sys.argv[2])')
    remote(['python3', '-c', claim, root, rec['launch_plan']['bundle_manifest_sha256']])
    remote(['mkdir', '-p', root + '/bundle', root + '/package'])
    send(str(payload) + '/', root + '/package/')
    send(rec['source_bundle'] + '/', root + '/bundle/', ['--files-from=' + str(payload / 'data_files.txt')])
    for item in json.loads((payload / 'additional_files.json').read_text()):
        destination = root + '/bundle/' + item['destination']
        remote(['mkdir', '-p', str(Path(destination).parent)])
        send(item['source'], destination)
    send(str(payload / 'bundle') + '/', root + '/bundle/')
    send(str(a.runtime), root + '/environment.tar.gz')
    # Hash everything on the inexpensive CPU pod. Bootstrap is stdlib only.
    remote(['python3', root + '/package/tools/verify.py', root + '/bundle'])
    bootstrap = ('import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
                 'from runpod_runtime import restore; restore(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))')
    remote(['python3', '-c', bootstrap, root + '/package/tools', root + '/environment.tar.gz',
            rec['launch_plan']['runtime_sha256'], root])
    remote(['/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python', root + '/package/tools/train_v3_cloud.py',
            '--bundle', root + '/bundle', '--out', root + '/fit', '--config', 'place_v3.json',
            '--prepare-vocab', '--device', 'cpu', '--workers', '6', '--depth', '8'])
    save_json(prep / 'upload.json', dict(status='uploaded_and_destination_hashed', host=a.host,
              remote_root=root, manifest_sha256=rec['launch_plan']['bundle_manifest_sha256'],
              training='not_run'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preparation', required=True, type=Path)
    p.add_argument('--host', required=True)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--key', default=Path('~/.ssh/id_ed25519'), type=Path)
    p.add_argument('--remote-root', default='/workspace/biel-v3-100')
    p.add_argument('--runtime', default=Path('v2_data/cloud_biel_20261005/runtime/environment.tar.gz'), type=Path)
    upload(p.parse_args())
