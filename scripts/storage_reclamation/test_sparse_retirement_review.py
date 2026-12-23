"""Independent interruption/reader-gate review; disposable fixtures only."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest
import numpy as np

from . import retire_sparse as retirement_module
from .sparse import FlatBank, TransportError, dump, sha_file, verify
from .legacy_sparse import materialize, recover
from .test_sparse import fixture
from .test_retire_sparse import ready


def test_directory_sync_failure_after_unlink_resumes_from_intent(tmp_path):
    source, flat, cert = ready(tmp_path)
    protected = {p.name: sha_file(p) for p in source.glob('*.npy')}
    canonical = {p.name: sha_file(p) for p in flat.iterdir() if p.is_file()}
    original_sync = retirement_module.sync_dir
    failed = False

    def fail_once_after_source_unlink(path):
        nonlocal failed
        if Path(path) == source and not failed:
            failed = True
            raise OSError('injected source-directory fsync failure')
        return original_sync(path)

    with mock.patch.object(retirement_module, 'sync_dir', fail_once_after_source_unlink):
        with pytest.raises(OSError, match='injected'):
            retirement_module.retirement(cert)
    assert failed
    assert len(list(source.glob('*.codes.npz'))) == 1
    receipts = list((cert / 'retirement_parts').glob('*.json'))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())['status'] == 'intent'
    assert not (cert / 'RETIRED.json').exists()

    result = retirement_module.retirement(cert)
    assert result['retired_shards'] == 2
    assert not list(source.glob('*.codes.npz'))
    assert protected == {p.name: sha_file(p) for p in source.glob('*.npy')}
    assert canonical == {p.name: sha_file(p) for p in flat.iterdir() if p.is_file()}


def test_real_same_user_open_source_reader_blocks_before_activation(tmp_path):
    source, flat, cert = ready(tmp_path)
    path = source / 'cohort-000000.codes.npz'
    program = (
        'import sys\n'
        'with open(sys.argv[1], "rb") as stream:\n'
        ' print("opened", flush=True)\n'
        ' sys.stdin.readline()\n'
    )
    process = subprocess.Popen(
        [sys.executable, '-u', '-c', program, str(path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'},
    )
    try:
        assert process.stdout.readline().strip() == 'opened'
        snapshot = retirement_module.process_snapshot(source)
        assert any(hit['pid'] == process.pid for hit in snapshot['source_accesses'])
        with pytest.raises(TransportError, match='Live source handles'):
            retirement_module.retirement(cert)
        assert len(list(source.glob('*.codes.npz'))) == 2
        assert not (cert / 'ACTIVE.json').exists()
        assert not list((cert / 'retirement_parts').glob('*.json'))
    finally:
        process.communicate('\n', timeout=5)
    assert process.returncode == 0
    assert retirement_module.retirement(cert)['retired_shards'] == 2


def test_uninspectable_same_user_requires_exact_reviewed_identity():
    process = dict(pid=42, command='fixture-worker --idle', start_ticks='123')
    snapshot = dict(source_accesses=[], inaccessible_same_user_pids=[process])
    with pytest.raises(TransportError, match='Uninspectable'):
        retirement_module.reader_process_gate(snapshot, {})
    retirement_module.reader_process_gate(snapshot, {'reviewed_uninspectable_nonreaders': [process]})
    changed = {**process, 'start_ticks': '124'}
    with pytest.raises(TransportError, match='Uninspectable'):
        retirement_module.reader_process_gate(
            {**snapshot, 'inaccessible_same_user_pids': [changed]},
            {'reviewed_uninspectable_nonreaders': [process]},
        )


def test_real_historical_identity_audit_accepts_exact_materialization(tmp_path):
    """Exercise the unchanged multilevel reader, including its hash/mtime checks."""
    from graph_pipeline.explanatory_axes.multilevel import archive
    source, flat, cert = fixture(tmp_path)
    layout = json.loads((flat / 'layout.json').read_text())
    layout.update(index_dtype='uint16', value_dtype='float16_bits_uint16', pointer_dtype='int64')
    dump(flat / 'layout.json', layout)
    dump(flat / 'complete.json', dict(complete=True, layout_sha256=sha_file(flat / 'layout.json'),
                                     **{k: layout[k] for k in ('rows', 'tokens', 'nnz')}))
    # Supply the real historical sparse-token L2 definition for this reader test.
    norms = np.zeros(layout['tokens'], dtype='<f4')
    for part in layout['parts']:
        with np.load(source / f"{part['stem']}.codes.npz", allow_pickle=False) as arrays:
            ptr = arrays['indptr']
            squares = arrays['data'].astype(np.float32) ** 2
            norms[part['token_start']:part['token_end']] = [
                np.sqrt(np.cumsum(squares[lo:hi].astype(np.float64))[-1]) if hi > lo else 0.
                for lo, hi in zip(ptr[:-1], ptr[1:])
            ]
    np.save(flat / 'token_l2.npy', norms)
    bank = FlatBank(flat)
    for stem in bank.parts:
        receipt = json.loads((flat / 'parts' / f'{stem}.json').read_text())
        receipt['output_sha256'] = bank.digest(stem)
        dump(flat / 'parts' / f'{stem}.json', receipt)
    masks = tmp_path / 'masks'
    masks.mkdir()
    np.save(masks / 'primary_bits.npy', np.array([2**64 - 1, 2**64 - 1], dtype=np.uint64))
    np.save(masks / 'invalid_bits.npy', np.zeros(2, dtype=np.uint64))
    historical = archive.open_flat(flat, masks)
    kwargs = dict(parts=[0, 1], codes_dir=source, prior=tmp_path / 'absent-inventory.json')
    before = archive.spot_check_identity(historical, **kwargs)
    verify(source, flat, cert)
    dump(cert / 'reader_gate.json', dict(
        ready_for_retirement=True, all_active_readers_supported=True,
        complete_sha256=sha_file(cert / 'COMPLETE.json'), historical_exact_restore_preflight_required=True,
        implementation_sha256={},
        reviewed_uninspectable_nonreaders=retirement_module.process_snapshot(source)['inaccessible_same_user_pids'],
    ))
    retirement_module.retirement(cert)
    with pytest.raises(archive.StageRefused, match='absent'):
        archive.spot_check_identity(historical, **kwargs)
    with materialize(list(bank.parts), cert):
        after = archive.spot_check_identity(historical, **kwargs)
        assert before['per_part'] == after['per_part']
        assert all(row['source_layout'] == {'bytes': True, 'mtime': True} for row in after['per_part'])
        assert all(row['content'] == 'match' for row in after['per_part'])
    assert not list(source.glob('*.codes.npz'))


def test_recovery_refuses_live_lazy_consumer_with_no_source_handles(tmp_path):
    source, flat, cert = ready(tmp_path)
    retirement_module.retirement(cert)
    program = 'import sys; print("ready", flush=True); sys.stdin.readline()'
    process = None
    try:
        with materialize(['cohort-000000'], cert) as result:
            process = subprocess.Popen(
                [sys.executable, '-u', '-c', program],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,
            )
            assert process.stdout.readline().strip() == 'ready'
            session = result['session']
            record = json.loads(session.read_text())
            fields = Path(f'/proc/{process.pid}/stat').read_text().split(') ', 1)[1].split()
            record['consumer'] = dict(pid=process.pid, start_ticks=fields[19],
                                      process_group=os.getpgid(process.pid), session_id=os.getsid(process.pid),
                                      command=[sys.executable, '-u', '-c', program], state='running')
            dump(session, record)
            result['retain_on_error'] = True
        assert not any(hit['pid'] == process.pid for hit in retirement_module.process_snapshot(source)['source_accesses'])
        with pytest.raises(TransportError, match='consumer group still alive'):
            recover(session, cert)
        assert (source / 'cohort-000000.codes.npz').exists()
    finally:
        if process is not None:
            process.communicate('\n', timeout=5)
    recover(session, cert)
    assert not list(source.glob('*.codes.npz'))
    assert json.loads(session.read_text())['status'] == 'released'
