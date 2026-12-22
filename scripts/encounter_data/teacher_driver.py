"""Isolated frozen-teacher driver for the later Apple captures (handoff section 3). Runs in the PINNED attention_pass runtime
(/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python), never in the live service and never through the cloud CLI.

Route: scripts/biel_visual_graph/teacher_local.admit (no national unit addressing the card, no compute process, host-memory reserve, the shared
UUID lock v2_data/.biel_field_gpu_<UUID>.lock NON-BLOCKING for the whole CUDA lifetime of this process) -> teacher_local.load_assets (the frozen
scripts/cloud/biel/teacher_engine.load_assets minus the cloud GPU guard; asset checksums / stat receipt) -> scripts/cloud/biel/teacher_batches.
checkpoint_batch (frozen read_image: payload bytes at the recorded offset, jpeg + canonical pixel digests, stored dimensions; TeacherEngine.batch with
hook evidence; atomic npz + receipt per batch keyed by the digest of its observation ids and bound to `binding`). A receipt whose dependencies differ
is STALE and refuses the whole run (new output root); a checkpoint whose bytes differ from its receipt is CORRUPT and is moved to quarantine/ under a
logged recovery contract, then recomputed. The driver processes at most --max-images of the batches listed in --batches that lack a receipt and
exits (the card and its lock are released); the orchestrator (encounter_data/teacher.py) re-invokes it through the memory gate until every batch
has a receipt. Every admission / release is appended to the usage ledger.

  teacher_driver.py --rows ROWS.parquet --batches BATCHES.json --images-root ROOT --out STORE --binding BINDING.json [--cards 1] [--batch 8]
                    [--moge-batch 1] [--workers 4] [--max-images 256] [--mode extract|measure] [--ledger usage_ledger.jsonl]
Exit codes: 0 done or chunk complete (see chunk receipt `remaining`), 3 card refused, 4 load failure, 5 stale checkpoint, 6 processing error."""
import argparse, hashlib, json, os, resource, sys, time, traceback
from pathlib import Path

REPO = Path('/home/jubooz/landscape_signatures'); CLOUD = REPO / 'scripts/cloud/biel'; BVG = REPO / 'scripts/biel_visual_graph'
sys.path[:0] = [str(BVG), str(CLOUD)]
import teacher_local as TL

MIRROR = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022'); ASSETS_JSON_SHA256 = 'c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''): h.update(b)
    return h.hexdigest()


def say(**kw): sys.stdout.write(json.dumps(kw, default=str) + '\n'); sys.stdout.flush()
def ledger(path, **kw):
    if path:
        with open(path, 'a') as f: f.write(json.dumps(dict(at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), pid=os.getpid(), **kw), default=str) + '\n')


def inputs_bound(rows_path, batches_path, binding):
    """Recipe d2 / d3 (Codex d1 final review F4, d2 review R2): ONLY an executable binding-v2 runs, and it must name the exact row / batch identities the
    driver is handed: the extraction's (rows_parquet_sha256, batches_sha256) or one entry of an explicit input_envelope (the parity / resume fixtures).
    A missing, legacy (v1) or unknown binding version, a binding naming no identities, or files whose bytes match no named pair is refused BEFORE any
    checkpoint is reused, quarantined or a card admitted. The completed d1a store (binding-v1) is consumed read-only elsewhere and never executes here.
    Returns '' when bound, else the reason."""
    v = binding.get('binding_version')
    if v != 2: return f'binding version {v!r} is not executable (binding-v2 with exact row / batch identities required)'
    pairs = [(binding.get('rows_parquet_sha256'), binding.get('batches_sha256'))] + [(e.get('rows_sha256'), e.get('batches_sha256')) for e in binding.get('input_envelope') or []]
    pairs = [p for p in pairs if p[0] and p[1]]
    if not pairs: return 'binding-v2 names no row / batch identities'
    got = (sha(rows_path), sha(batches_path))
    if got in pairs: return ''
    why = [n for n, i in (('rows', 0), ('batches', 1)) if all(got[i] != p[i] for p in pairs)] or ['rows / batches combination']
    return f'{" and ".join(why)} differ from the bound digests'


def assets_root():
    """The verified SSD mirror when its assets.json is the frozen identity and its stat receipt exists; else the original folder (teacher_worker.assets_root logic)."""
    m, r = MIRROR / 'teacher_assets_mirror', MIRROR / 'teacher_assets_mirror_verified.json'
    if r.exists() and (m / 'assets.json').exists() and sha(m / 'assets.json') == ASSETS_JSON_SHA256: return m, r, MIRROR / 'teacher_cache_mirror'
    return TL.ASSETS, MIRROR / 'teacher_assets_verified.json', MIRROR / 'teacher_cache'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--batches', required=True); ap.add_argument('--images-root', required=True); ap.add_argument('--out', required=True); ap.add_argument('--binding', required=True)
    ap.add_argument('--cards', default='1'); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--moge-batch', type=int, default=1); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--max-images', type=int, default=256); ap.add_argument('--mode', default='extract', choices=['extract', 'measure'])
    ap.add_argument('--ledger', default=''); ap.add_argument('--chunk-receipt', default=''); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); binding = json.loads(Path(a.binding).read_text()); batches = json.loads(Path(a.batches).read_text())
    why = inputs_bound(a.rows, a.batches, binding)
    if why: say(event='inputs_differ_from_binding', why=why); ledger(a.ledger, event='inputs_differ_from_binding', why=why); sys.exit(5)
    import pandas as pd, numpy as np
    rows = pd.read_parquet(a.rows); rows = rows.where(pd.notna(rows), None); by = {r['observation_id']: r for r in rows.to_dict('records')}
    # pending batches: no receipt, or a receipt whose npz bytes differ (corrupt -> quarantine); a receipt with different dependencies is stale -> refuse
    sys.path.insert(0, str(CLOUD)); from common import digest
    pending, done, quarantined = [], 0, []
    for ids in batches:
        key = digest(ids); rp, npz = out / f'{key}.json', out / f'{key}.npz'
        if rp.exists():
            rec = json.loads(rp.read_text())
            if rec['dependencies'] != dict(binding=binding, observations=ids): say(event='stale_checkpoint', key=key); ledger(a.ledger, event='stale_checkpoint', key=key); sys.exit(5)
            if npz.exists() and sha(npz) == rec['sha256']: done += 1; continue
            q = out / 'quarantine'; q.mkdir(exist_ok=True); stamp = time.strftime('%Y%m%dT%H%M%S')
            for p in (rp, npz):
                if p.exists(): os.replace(p, q / f'{p.name}.{stamp}')
            quarantined.append(key); say(event='corrupt_checkpoint_quarantined', key=key); ledger(a.ledger, event='corrupt_checkpoint_quarantined', key=key)
        pending.append(ids)
    say(event='plan', batches=len(batches), done=done, pending=len(pending), quarantined=quarantined)
    if not pending: say(event='complete', done=done); return
    # admission (nothing taken on refusal)
    lockf = adm = None; why = []
    for c in [int(x) for x in a.cards.split(',') if x.strip()]:
        try: lockf, adm = TL.admit(c); break
        except TL.CardRefused as e: why.append(str(e))
    if adm is None: say(event='refused', reasons=why); ledger(a.ledger, event='refused', reasons=why); sys.exit(3)
    os.environ['CUDA_VISIBLE_DEVICES'] = adm['uuid']; t0 = time.time(); ledger(a.ledger, event='admitted', card=adm, mode=a.mode, max_images=a.max_images)
    try:
        import torch
        import teacher_batches as TB
        root, rcpt, cache = assets_root(); torch.cuda.reset_peak_memory_stats(); eng = TL.load_assets(root, device='cuda:0', moge_batch=a.moge_batch, cpu_workers=a.workers, cache_root=cache, assets_receipt=rcpt, admission=adm); torch.cuda.synchronize(); load_s = time.time() - t0
    except Exception as e:
        say(event='load_failed', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-2000:]); ledger(a.ledger, event='load_failed', error=str(e)); sys.exit(4)
    say(event='ready', card=adm, load_seconds=round(load_s, 2), assets=str(root), runtime=dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)))
    rt = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), assets=str(root), assets_json_sha256=sha(root / 'assets.json'))
    if rt['assets_json_sha256'] != binding.get('assets_json_sha256'): say(event='binding_mismatch', what='assets'); sys.exit(4)
    completed, images, measured, excluded, failures, times = [], 0, 0, 0, [], []; t1 = time.time()
    try:
        for ids in pending:
            if images >= a.max_images: break
            rb = [by[i] for i in ids]; tb = time.time()
            try:
                rec = TB.checkpoint_batch(eng, Path(a.images_root), rb, out, binding); torch.cuda.synchronize(); times.append(time.time() - tb); completed.append(digest(ids)); images += len(ids)
                measured += sum(r['status'] == 'measured' for r in rec['rows']); excluded += sum(r['status'] == 'mask_excluded' for r in rec['rows']); say(event='batch', key=digest(ids), images=len(ids), seconds=round(times[-1], 2), measured=sum(r['status'] == 'measured' for r in rec['rows']))
            except Exception as e:
                failures.append(dict(key=digest(ids), error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:])); say(event='batch_failed', key=digest(ids), error=f'{type(e).__name__}: {e}')
                if len(failures) >= 3: break
    finally:
        eng.close(); torch.cuda.synchronize(); peak = int(torch.cuda.max_memory_allocated()); rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rec = dict(event='chunk', mode=a.mode, card=adm, runtime=rt, load_seconds=round(load_s, 2), batches_completed=len(completed), images=images, measured=measured, mask_excluded=excluded, failures=failures, quarantined=quarantined, seconds=round(time.time() - t1, 2),
                   images_per_second=round(images / max(sum(times), 1e-9), 3) if times else None, batch_seconds=[round(t, 2) for t in times], peak_cuda_bytes=peak, max_rss_kib=rss, remaining=len(pending) - len(completed), written=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        if a.chunk_receipt: Path(a.chunk_receipt).write_text(json.dumps(rec, indent=1, default=str))
        say(**rec); ledger(a.ledger, event='released', card=adm['index'], images=images, seconds=rec['seconds'], peak_cuda_bytes=peak, failures=len(failures))
        import fcntl; fcntl.flock(lockf.fileno(), fcntl.LOCK_UN); lockf.close()
    sys.exit(6 if failures else 0)


if __name__ == '__main__': main()
