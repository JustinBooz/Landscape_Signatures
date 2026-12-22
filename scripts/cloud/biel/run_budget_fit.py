"""One budget-bound v3 fit on an already authorized pod. Never provisions.

Use only after CPU staging and with an independently supervised local watchdog.
The on-pod watchdog starts before copying inputs. Exit/timeout alone is NOT a
cloud stop: the watchdog calls the API and the external watchdog verifies it.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from common import save_json, sha
from budget_guard import read_json, validate_run, plan_budget, utc_now, utc_time

PYTHON = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
HERE = Path(__file__).resolve().parent
WORKSPACE = Path('/workspace')


def package_check(package):
    manifest = json.loads((package / 'package_manifest.json').read_text())
    for name, item in manifest['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('unsafe package member')
        p = package / name
        if p.stat().st_size != item['bytes'] or sha(p) != item['sha256']:
            raise ValueError('changed package member: ' + name)
    return json.loads((package / 'launch_plan.json').read_text())


def run(a):
    package = a.package.resolve()
    run_binding = validate_run(read_json(a.run))
    pod = os.environ.get('RUNPOD_POD_ID')
    if not pod or run_binding['pod_id'] != pod:
        raise ValueError('explicit run binding must match this Runpod pod')
    root = Path(run_binding['workspace_root']).resolve()
    if not WORKSPACE.is_mount() or not root.is_relative_to(WORKSPACE):
        raise ValueError('outputs must be on mounted persistent storage')
    if run_binding['max_total_usd'] > 100 or run_binding['stop_at_usd'] > 90:
        raise ValueError('budget exceeds the registered allocation')
    if (utc_time(run_binding['controller_deadline_at']) - utc_time(run_binding['createdAt'])).total_seconds() > 20 * 3600:
        raise ValueError('deadline exceeds 20 hours including setup')
    local = a.local.resolve()
    if local.is_relative_to(WORKSPACE) or local == Path('/'):
        raise ValueError('input copy must be on pod-local disk')
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / run_binding.get('training_complete_file', 'training_complete.json')).exists():
            raise ValueError('finished run; do not launch a duplicate')
        guard_args = [sys.executable, str(HERE / 'budget_guard.py'), '--run', str(a.run),
                      '--api-key-file', str(a.api_key_file), '--receipt', str(root / 'pod_guard.json')]
        guard_log = (root / 'pod_guard.log').open('a')
        guard_started = time.time()
        guard = subprocess.Popen(guard_args + ['--watch'], stdout=guard_log, stderr=subprocess.STDOUT)
        status = dict(status='initializing', recipe='place_v3', pod_id=pod, training='not_run')
        save_json(root / 'pipeline_status.json', status)
        deadline = utc_time(plan_budget(run_binding, utc_now())['deadline_at']).timestamp()

        def command(argv, phase, grace=300):
            # Never start even a short-lived stage after the safe cutoff. The
            # polling loop alone missed children that exited immediately.
            if guard.poll() is not None or time.time() >= deadline - grace:
                raise TimeoutError('no new stage: budget/guard cutoff reached')
            status.update(phase=phase, updated_unix=time.time())
            save_json(root / 'pipeline_status.json', status)
            with (root / (phase + '.log')).open('a') as log:
                child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                signaled = None
                while child.poll() is None:
                    if guard.poll() is not None or time.time() >= deadline - grace:
                        if signaled is None:
                            os.killpg(child.pid, signal.SIGTERM)
                            signaled = time.monotonic()
                        elif time.monotonic() - signaled > 90:
                            os.killpg(child.pid, signal.SIGKILL)
                    time.sleep(1)
                if child.returncode not in (0, 75):
                    raise RuntimeError(f'{phase} exited {child.returncode}; inspect preserved log')
                if signaled is not None or guard.poll() is not None:
                    raise TimeoutError('stopped at checkpoint for budget/guard; not convergence')
                return child.returncode

        try:
            # --watch owns stop-on-error as well as healthy monitoring. A failed
            # read-only preflight must never bypass the emergency stop path.
            ready = False
            for _ in range(60):
                if guard.poll() is not None:
                    break
                receipt = root / 'pod_guard.json'
                if receipt.exists():
                    observed = json.loads(receipt.read_text())
                    if (observed.get('status') == 'monitoring'
                            and utc_time(observed['last_accounted_at']).timestamp() >= guard_started
                            and not observed.get('stop_requested')):
                        ready = True
                        break
                time.sleep(1)
            if not ready:
                raise RuntimeError('watchdog not healthy; workload not started; external guard must verify stop')
            # Package/setup failures occur under the guard and reach the final
            # stop marker. They must not leave an allocated pod idle.
            plan = package_check(package)
            status['manifest_sha256'] = plan['bundle_manifest_sha256']
            bundle = root / 'bundle'
            if sha(bundle / 'manifest.json') != plan['bundle_manifest_sha256']:
                raise ValueError('different staged training generation')
            command([sys.executable, str(HERE / 'runpod_runtime.py'), '--archive', str(root / 'environment.tar.gz'),
                     '--workspace', str(root), '--sha256', plan['runtime_sha256']], 'runtime')
            local.mkdir(parents=True, exist_ok=True)
            owner = local / '.biel_owner'
            if any(local.iterdir()) and (not owner.exists() or owner.read_text() != plan['bundle_manifest_sha256']):
                raise ValueError('preserve unrelated local-disk data')
            owner.write_text(plan['bundle_manifest_sha256'])
            needed = sum(x['bytes'] for x in json.loads((bundle / 'manifest.json').read_text())['files'].values())
            # On resume, rsync needs only missing data plus safe headroom.
            occupied = sum(p.stat().st_size for p in (local / 'bundle').rglob('*') if p.is_file())
            if shutil.disk_usage(local).free < max(0, needed - occupied) + 5 * 10**9:
                raise ValueError('insufficient local disk for archive bundle')
            command(['rsync', '-a', '--partial', '--partial-dir=.rsync-partial',
                     str(bundle) + '/', str(local / 'bundle') + '/'], 'local_copy')
            command([PYTHON, str(HERE / 'verify.py'), str(local / 'bundle')], 'verify')
            fit_rc = command([PYTHON, str(HERE / 'train_v3_cloud.py'), '--bundle', str(local / 'bundle'),
                     '--out', str(root / 'fit'), '--config', 'place_v3.json', '--device', 'cuda',
                     '--workers', '6', '--depth', '8', '--checkpoint-seconds', '120'], 'fit')
            fit_status = json.loads((root / 'fit/status.json').read_text())
            if fit_rc == 0 and fit_status.get('status') == 'fit_complete':
                status.update(status='fit_finished', training='finished')
            else:
                status.update(status='checkpointed', training='interrupted_not_converged')
        except Exception as e:
            status.update(status='stopped_or_failed', reason=str(e), training='inspect_fit_status')
        finally:
            checkpoint = root / 'fit/latest.pt'
            if checkpoint.exists() and time.time() < deadline - 60:
                try:
                    command([PYTHON, str(HERE / 'export_budget_checkpoint.py'), '--checkpoint', str(checkpoint),
                             '--out', str(root / 'fit')], 'export', grace=30)
                except Exception as e:
                    status['export_error'] = str(e)
            status['updated_unix'] = time.time()
            save_json(root / 'pipeline_status.json', status)
            # This marker tells BOTH guards to STOP. It never claims success.
            save_json(root / run_binding.get('training_complete_file', 'training_complete.json'), status)
            guard_log.close()
            # Do not terminate guard: it must issue and verify the cloud stop.
        return 0 if status.get('training') == 'finished' else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', required=True, type=Path)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--api-key-file', required=True, type=Path)
    p.add_argument('--local', default=Path('/biel-local'), type=Path)
    sys.exit(run(p.parse_args()))
