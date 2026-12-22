"""Launch-path rehearsal with temporary files and simulated child processes.

No SSH, network, subprocess execution or GPU use. Tests the real runner's stage
ordering, failure markers and completion interpretation, not provider service.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from common import save_json, sha
import run_budget_fit as R


@pytest.fixture
def launch(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'; root = workspace / 'run'; root.mkdir(parents=True)
    local = tmp_path / 'local'
    package = root / 'package'; package.mkdir()
    bundle = root / 'bundle'; bundle.mkdir()
    save_json(bundle / 'manifest.json', {'files': {}})
    plan = {'mode': 'place_v3', 'bundle_manifest_sha256': sha(bundle / 'manifest.json'), 'runtime_sha256': 'runtime'}
    save_json(package / 'launch_plan.json', plan)
    save_json(package / 'package_manifest.json', {'files': {'launch_plan.json': {
        'bytes': (package / 'launch_plan.json').stat().st_size, 'sha256': sha(package / 'launch_plan.json')}}})
    now = datetime.now(timezone.utc)
    binding = dict(pod_id='owned', createdAt=(now-timedelta(hours=1)).isoformat(), name='test',
                   max_total_usd=100, stop_at_usd=90, prior_spend_usd=2,
                   pod_hourly_rate_ceiling_usd=3.99, storage_hourly_rate_usd=.17,
                   storage_started_at=(now-timedelta(hours=2)).isoformat(),
                   controller_started_at=(now-timedelta(hours=1)).isoformat(),
                   controller_deadline_at=(now+timedelta(hours=2)).isoformat(),
                   expected_volume_id='volume', workspace_root=str(root))
    save_json(root / 'guard.json', binding)
    monkeypatch.setenv('RUNPOD_POD_ID', 'owned')
    monkeypatch.setattr(R, 'WORKSPACE', workspace)
    monkeypatch.setattr(Path, 'is_mount', lambda self: self == workspace)
    monkeypatch.setattr(R.shutil, 'disk_usage', lambda _: SimpleNamespace(free=10**12))
    monkeypatch.setattr(R.time, 'sleep', lambda _: None)
    state = dict(fit_rc=0, fit_status='fit_complete', fail_stage=None,
                 guard_status='monitoring', guard_exited=False, calls=[])

    def popen(argv, **kwargs):
        name = Path(argv[1]).name if len(argv) > 1 else argv[0]
        if 'budget_guard.py' in name:
            state['calls'].append('guard')
            save_json(root / 'pod_guard.json', dict(status=state['guard_status'],
                last_accounted_at=(datetime.now(timezone.utc)+timedelta(seconds=1)).isoformat(), stop_requested=False))
            return SimpleNamespace(poll=lambda: 1 if state['guard_exited'] else None)
        if argv[0] == 'rsync': name = 'copy'
        state['calls'].append(name)
        if state['fail_stage'] == name:
            return SimpleNamespace(returncode=1, poll=lambda: 1)
        if name == 'train_v3_cloud.py':
            save_json(root / 'fit/status.json', {'status': state['fit_status']})
            (root / 'fit/latest.pt').write_bytes(b'simulated checkpoint')
            rc = state['fit_rc']
        else:
            rc = 0
        return SimpleNamespace(returncode=rc, poll=lambda: rc)

    monkeypatch.setattr(R.subprocess, 'Popen', popen)
    args = SimpleNamespace(package=package, run=root / 'guard.json',
                           api_key_file=tmp_path / 'unused', local=local)
    return args, root, binding, state


def test_success_and_export_only_after_actual_completion(launch):
    args, root, _, state = launch
    assert R.run(args) == 0
    assert state['calls'] == ['guard', 'runpod_runtime.py', 'copy', 'verify.py', 'train_v3_cloud.py', 'export_budget_checkpoint.py']
    assert json.loads((root / 'training_complete.json').read_text())['training'] == 'finished'


def test_bad_package_is_guarded_and_produces_stop_marker(launch):
    args, root, _, state = launch
    (args.package / 'launch_plan.json').write_text('corrupted')
    assert R.run(args) == 1
    assert state['calls'] == ['guard']
    assert (root / 'training_complete.json').is_file()


@pytest.mark.parametrize('stage', ['runpod_runtime.py', 'copy', 'verify.py', 'train_v3_cloud.py'])
def test_failed_stage_never_reaches_later_training_and_requests_stop(launch, stage):
    args, root, _, state = launch
    state['fail_stage'] = stage
    assert R.run(args) == 1
    assert state['calls'][-1] == stage
    assert json.loads((root / 'training_complete.json').read_text())['training'] != 'finished'


@pytest.mark.parametrize('rc,status', [(75, 'checkpointed'), (0, 'checkpointed')])
def test_checkpoint_stop_is_not_completed_fit(launch, rc, status):
    args, root, _, state = launch
    state.update(fit_rc=rc, fit_status=status)
    assert R.run(args) == 1
    assert json.loads((root / 'training_complete.json').read_text())['training'] == 'interrupted_not_converged'
    assert state['calls'][-1] == 'export_budget_checkpoint.py'


def test_no_new_work_near_deadline_even_if_stage_would_exit_immediately(launch):
    args, root, binding, state = launch
    binding['controller_deadline_at'] = (datetime.now(timezone.utc)+timedelta(minutes=2)).isoformat()
    save_json(args.run, binding)
    assert R.run(args) == 1
    assert state['calls'] == ['guard']
    assert (root / 'training_complete.json').exists()


def test_unhealthy_guard_prevents_work(launch):
    args, root, _, state = launch
    state['guard_exited'] = True
    assert R.run(args) == 1
    assert state['calls'] == ['guard']


def test_other_pod_is_never_touched(launch, monkeypatch):
    args, _, _, state = launch
    monkeypatch.setenv('RUNPOD_POD_ID', 'unrelated')
    with pytest.raises(ValueError, match='match this Runpod'):
        R.run(args)
    assert state['calls'] == []


def test_completed_run_cannot_be_launched_again(launch):
    args, root, _, state = launch
    save_json(root / 'training_complete.json', {'status': 'finished'})
    with pytest.raises(ValueError, match='duplicate'):
        R.run(args)
    assert state['calls'] == []
