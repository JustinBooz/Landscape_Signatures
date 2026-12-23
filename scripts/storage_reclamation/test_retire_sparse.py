"""Retirement and exact legacy preflight tests mutate temporary fixtures only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from .test_sparse import fixture
from .sparse import TransportError, dump, sha_file, verify
from .retire_sparse import process_snapshot, retirement
from .legacy_sparse import materialize, recover


def ready(tmp_path):
    source,flat,cert=fixture(tmp_path);verify(source,flat,cert)
    gate=dict(ready_for_retirement=True,all_active_readers_supported=True,
              complete_sha256=sha_file(cert/'COMPLETE.json'),historical_exact_restore_preflight_required=True,
              implementation_sha256={},reviewed_uninspectable_nonreaders=process_snapshot(source)['inaccessible_same_user_pids'])
    dump(cert/'reader_gate.json',gate)
    return source,flat,cert


def test_retirement_resume_preserves_unique_files_and_legacy_bytes(tmp_path):
    source,flat,cert=ready(tmp_path);originals={p.stem:p.read_bytes() for p in source.glob('*.codes.npz')}
    oldmtime={p.name:p.stat().st_mtime_ns for p in source.glob('*.codes.npz')}
    sidecars={p.name:p.read_bytes() for p in source.glob('*.npy')}
    result=retirement(cert,limit=1);assert result['retired_shards']==1
    assert len(list(source.glob('*.codes.npz')))==1 and not (cert/'RETIRED.json').exists()
    result=retirement(cert);assert result['retired_shards']==2 and not list(source.glob('*.codes.npz'))
    assert sidecars=={p.name:p.read_bytes() for p in source.glob('*.npy')}
    with materialize(['cohort-000000','cohort-000001'],cert) as receipt:
        assert receipt['restored_bytes']==result['logical_bytes']
        for p in source.glob('*.codes.npz'):
            assert p.read_bytes()==originals[p.stem]
            assert p.stat().st_mtime_ns==oldmtime[p.name]
            with np.load(p,allow_pickle=False) as z:assert z['shape'].tolist()==[64,32768]
    assert not list(source.glob('*.codes.npz'))
    assert sidecars=={p.name:p.read_bytes() for p in source.glob('*.npy')}
    assert retirement(cert)['retired_shards']==2


def test_crash_after_unlink_recovers_from_durable_intent(tmp_path):
    source,flat,cert=ready(tmp_path)
    code='from scripts.storage_reclamation.retire_sparse import retirement; retirement('+repr(str(cert))+',crash_after_unlink=True)'
    r=subprocess.run([sys.executable,'-c',code],env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    assert r.returncode==73 and len(list(source.glob('*.codes.npz')))==1
    assert any(json.loads(p.read_text())['status']=='intent' for p in (cert/'retirement_parts').glob('*.json'))
    assert retirement(cert)['retired_shards']==2


@pytest.mark.parametrize('mutation',['unknown','source','sidecar','flat','template','missing'])
def test_retirement_refuses_drift_before_any_unlink(tmp_path,mutation):
    source,flat,cert=ready(tmp_path)
    targets={'source':source/'cohort-000000.codes.npz','sidecar':source/'cohort-000000.norms.npy',
             'flat':flat/'values_uint16.mmap','template':cert/'templates/cohort-000000.json'}
    if mutation=='unknown':(source/'unknown.codes.npz').write_bytes(b'unknown')
    elif mutation=='missing':(source/'cohort-000000.codes.npz').unlink()
    else:
        with targets[mutation].open('ab') as f:f.write(b'x')
    before={p.name for p in source.glob('*.codes.npz')}
    with pytest.raises((TransportError,ValueError)):retirement(cert)
    assert {p.name for p in source.glob('*.codes.npz')}==before
    assert not (cert/'ACTIVE.json').exists()


def test_legacy_exception_cleans_and_existing_original_is_not_removed(tmp_path):
    source,flat,cert=ready(tmp_path);retirement(cert,limit=1)
    remaining=source/'cohort-000001.codes.npz';before=remaining.read_bytes()
    with pytest.raises(RuntimeError):
        with materialize(['cohort-000000','cohort-000001'],cert):raise RuntimeError('consumer failed')
    assert remaining.read_bytes()==before and not (source/'cohort-000000.codes.npz').exists()


def test_legacy_changed_restored_file_is_preserved_for_inspection(tmp_path):
    source,flat,cert=ready(tmp_path);retirement(cert)
    with pytest.raises(TransportError):
        with materialize(['cohort-000000'],cert):
            with (source/'cohort-000000.codes.npz').open('ab') as f:f.write(b'changed')
    assert (source/'cohort-000000.codes.npz').exists()


def test_killed_legacy_materialization_can_be_released(tmp_path):
    source,flat,cert=ready(tmp_path);retirement(cert)
    code='import os; from scripts.storage_reclamation.legacy_sparse import materialize\nwith materialize(["cohort-000000"],'+repr(str(cert))+'): os._exit(74)'
    p=subprocess.run([sys.executable,'-c',code],env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
    assert p.returncode==74 and (source/'cohort-000000.codes.npz').exists()
    session=next((cert/'legacy_sessions').glob('*.json'));recover(session,cert)
    assert not list(source.glob('*.codes.npz'))


@pytest.mark.parametrize('window,code',[('before_publication',75),('after_publication',76)])
def test_legacy_publication_crash_has_durable_inode_ownership(tmp_path,window,code):
    source,flat,cert=ready(tmp_path);retirement(cert)
    program='from scripts.storage_reclamation.legacy_sparse import materialize\nwith materialize(["cohort-000000"],'+repr(str(cert))+',_crash='+repr(window)+'): pass'
    r=subprocess.run([sys.executable,'-c',program],env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
    assert r.returncode==code
    session=next((cert/'legacy_sessions').glob('*.json'));recover(session,cert)
    assert not list(source.glob('*.codes.npz')) and not list(source.glob('.regional-exact-restore-*'))


def test_pending_recovery_does_not_adopt_someone_elses_exact_file(tmp_path):
    from .restore_sparse import export
    source,flat,cert=ready(tmp_path);retirement(cert)
    program='from scripts.storage_reclamation.legacy_sparse import materialize\nwith materialize(["cohort-000000"],'+repr(str(cert))+',_crash="before_publication"): pass'
    assert subprocess.run([sys.executable,'-c',program],env={**os.environ,'OPENBLAS_NUM_THREADS':'1'}).returncode==75
    other=source/'cohort-000000.codes.npz';export('cohort-000000',other,cert)
    session=next((cert/'legacy_sessions').glob('*.json'))
    with pytest.raises(TransportError):recover(session,cert)
    assert other.exists()


def test_actual_legacy_worker_waits_for_durable_release_and_cleans(tmp_path):
    source,flat,cert=ready(tmp_path);retirement(cert)
    requested=tmp_path/'stems.json';requested.write_text(json.dumps(['cohort-000000']))
    output=tmp_path/'child.json'
    command=[sys.executable,'-m','scripts.storage_reclamation.legacy_sparse','--certificate',str(cert),
             'run','--stems-file',str(requested),'--',sys.executable,'-c',
             'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); j=next(p.glob("*.json")); r=json.loads(j.read_text()); assert r["consumer"]["pid"]>0; Path(sys.argv[2]).write_text(json.dumps(r["consumer"]))',
             str(cert/'legacy_sessions'),str(output)]
    result=subprocess.run(command,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert output.exists() and not list(source.glob('*.codes.npz'))


def test_legacy_admission_preserves_40_gib_working_floor(tmp_path,monkeypatch):
    from collections import namedtuple
    from . import legacy_sparse
    source,flat,cert=ready(tmp_path);retirement(cert)
    Usage=namedtuple('Usage','total used free')
    monkeypatch.setattr(legacy_sparse.shutil,'disk_usage',lambda p:Usage(100<<30,90<<30,10<<30))
    with pytest.raises(TransportError,match='40 GiB'):
        with materialize(['cohort-000000'],cert):pass
    assert not list(source.glob('*.codes.npz'))
