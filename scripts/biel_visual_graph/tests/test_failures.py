"""Failure injection (in process): structured API errors (not ready, unavailable photograph, storage full), worker refusal / crash / timeout
handling, tampered / partial / missing index and tampered export identity. No card, no network."""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = ['/home/jubooz/landscape_signatures/graph_pipeline/attention_lane', '/home/jubooz/landscape_signatures/scripts/biel_visual_graph']
import api as AP, engine as EN, jobs as JB
from fastapi.testclient import TestClient

SHARD = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/index_shard_test')


class StubEngine:
    load_seconds = 0.0; searches = {}
    def original_bytes(self, ref_id): raise EN.Refused(503, 'photo_unavailable', 'the image drive is not mounted', 'retry later')
    def manifest(self, uploads_state=None): return dict(ok=True)


def client(tmp_path, engine=None):
    AP.STATE.update(engine=engine, error=None, store=JB.JobStore(tmp_path), manager=None); return TestClient(AP.app)


def test_not_ready_and_unavailable_photo_and_storage_full(tmp_path, monkeypatch):
    c = client(tmp_path, None); r = c.get('/api/biel/v1/manifest'); assert r.status_code == 503 and r.json()['error']['code'] == 'not_ready'
    assert c.get('/api/biel/v1/health').json()['status'] == 'loading'
    c = client(tmp_path, StubEngine()); r = c.get('/api/biel/v1/images/abc/original.jpg'); assert r.status_code == 503 and r.json()['error'] == dict(code='photo_unavailable', message='the image drive is not mounted', recovery='retry later')
    def full(*a, **k): raise OSError(28, 'No space left on device')
    monkeypatch.setattr(AP.STATE['store'], 'create', full)
    import io
    from PIL import Image
    b = io.BytesIO(); Image.new('RGB', (300, 200), (1, 2, 3)).save(b, 'JPEG'); r = c.post('/api/biel/v1/uploads', content=b.getvalue(), headers={'content-type': 'image/jpeg'})
    assert r.status_code == 507 and r.json()['error']['code'] == 'storage_unavailable'


def fake_worker(tmp_path, body):
    p = tmp_path / 'fake_worker.py'; p.write_text('import sys, json, select\n' + body); return p


def run_manager(tmp_path, worker_body, analyse=lambda j, w: dict(ok=True), queue_timeout=600, job_timeout=5, wait=8):
    st = JB.JobStore(tmp_path / 'store'); jid, key = st.create(b'x', {}); m = JB.WorkerManager(st, analyse, '1', 1.0, job_timeout, queue_timeout, refusal_backoff=0.5, python=sys.executable, worker=fake_worker(tmp_path, worker_body))
    m.start(); t0 = time.time()
    while time.time() - t0 < wait:
        s = st.get(jid, key)
        if s['status'] in ('complete', 'failed', 'unsupported'): break
        time.sleep(0.2)
    m.stop_flag = True; return st.get(jid, key), m


def test_worker_refusal_keeps_jobs_queued_then_fails_after_queue_timeout(tmp_path):
    s, m = run_manager(tmp_path, "print(json.dumps(dict(event='refused', reasons=['card 1 lock is held by another owner'])), flush=True); sys.exit(3)\n", queue_timeout=2, wait=6)
    assert s['status'] == 'failed' and s['error']['code'] == 'no_card_admitted' and m.state['last_refusal']['reasons'] == ['card 1 lock is held by another owner']


def test_worker_crash_mid_job_fails_the_job_with_recovery(tmp_path):
    body = "print(json.dumps(dict(event='ready', card=dict(name='fake'), load_seconds=0.1)), flush=True)\nline=sys.stdin.readline()\nsys.exit(1)\n"
    s, m = run_manager(tmp_path, body, job_timeout=5, wait=10)
    assert s['status'] == 'failed' and s['error']['code'] == 'worker_exited' and s['attempts'] == 2 and [e['status'] for e in s['events']].count('queued') == 2   # retried once from the stored upload, then failed


def test_worker_unsupported_and_complete_answers(tmp_path):
    body = ("print(json.dumps(dict(event='ready', card=dict(name='fake'), load_seconds=0.1)), flush=True)\nline=json.loads(sys.stdin.readline())\n"
            "print(json.dumps(dict(job=line['job'], status='unsupported', code='mask_excluded', message='m')), flush=True)\nsys.stdin.readline()\n")
    s, _ = run_manager(tmp_path, body); assert s['status'] == 'unsupported' and s['error']['code'] == 'mask_excluded'
    body = ("print(json.dumps(dict(event='ready', card=dict(name='fake'), load_seconds=0.1)), flush=True)\nline=json.loads(sys.stdin.readline())\n"
            "print(json.dumps(dict(job=line['job'], status='complete', seconds=0.1, teacher_seconds=0.05)), flush=True)\nsys.stdin.readline()\n")
    s, _ = run_manager(tmp_path / 'b', body); assert s['status'] == 'complete' and s['result'] == dict(ok=True)


@pytest.mark.skipif(not (SHARD / 'manifest.json').exists(), reason='bounded shard index not present')
def test_tampered_partial_and_bounded_index_are_refused(tmp_path):
    from biel_visual_graph import index as IX
    d = tmp_path / 'idx'; d.mkdir(); man = json.loads((SHARD / 'manifest.json').read_text())
    for k in man['files']: n = f'{k}.npz' if k == 'pca' else (f'{k}.parquet' if k == 'refs' else f'{k}.npy'); shutil.copyfile(SHARD / n, d / n)
    shutil.copyfile(SHARD / 'manifest.json', d / 'manifest.json')
    with pytest.raises(ValueError, match='not the full eligible population'): IX.Index(d, verify=True, require_full=True)
    IX.Index(d, verify=True, require_full=False)
    a = np.load(d / 'node_mass.npy'); a[0] += 1; np.save(d / 'node_mass.npy', a)
    with pytest.raises(ValueError, match='altered'): IX.Index(d, verify=True, require_full=False)
    m = json.loads((d / 'manifest.json').read_text()); m['status'] = 'building'; (d / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='incomplete'): IX.Index(d, verify=False, require_full=False)
    (d / 'node_q.npy').unlink(); m['status'] = 'complete'; (d / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='missing'): IX.Index(d, verify=False, require_full=False)


def test_tampered_export_identity_is_refused(monkeypatch):
    monkeypatch.setitem(EN.EXPECTED, 'jf_manifest', '0' * 64)
    with pytest.raises(EN.Refused) as e: EN.Engine()
    assert e.value.code == 'asset_altered'


def test_partial_index_build_state_refuses_other_rows(tmp_path):
    from biel_visual_graph import index as IX
    import pandas as pd
    st = dict(identity=dict(rows_sha256='x', chunk=IX.CHUNK, budget=IX.BUDGET, min_cells=IX.MIN_CELLS, bundle_manifest_sha256='y', code={}), chunks={})
    (tmp_path / 'chunks').mkdir(); (tmp_path / 'build_state.json').write_text(json.dumps(st))
    refs = pd.DataFrame(dict(row=np.arange(10)))
    with pytest.raises(ValueError, match='other rows or another recipe'): IX.build(refs, None, tmp_path, limit=10)
