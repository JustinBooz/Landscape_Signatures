#!/usr/bin/env python3
"""Second-card view scoring for the corpus_score stage (user 2026-10-08 15:2x: "can we use the 4090 for view scoring as well?").

The stage's writer (score.stream_scores) scores batch i -> shard i and skips any shard whose meta identity matches. This
sidecar runs the IDENTICAL per-batch computation (score.score_batch; the same atomic_npz fields; the same identity and
meta records) on the 4090 for batch indices >= START (the upper half), and stops as soon as the 5090's frontier comes
within MARGIN batches of its own start, so no index is ever written by both. The stage then skips the sidecar's shards
and finishes the rest alone. Provenance: the indices scored here and the device are written to sidecar_4090.json beside
the shards (the 4090's float32 GEMMs round differently in the last bits; the stored scores are float16)."""
import os, sys, json, time, glob, shutil
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
BATCH = 512; MARGIN = 300; CHECK_EVERY = 20


def log(m): print(f'[{time.strftime("%H:%M:%S")}] score_sidecar: {m}', flush=True)


def main():
    import torch; torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '6')))
    from explanatory_axes.multilevel import config as C, fit as F, score as S, evaluate as E
    from explanatory_axes.multilevel.store import Store, atomic_json, atomic_npz, sha, fast_identity
    from explanatory_axes.multilevel.release_utils import instrument
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=int(os.environ.get('MLAXES_ROOT_CAP_GB', '600')) << 30)
    store = Store(gen); device = 'cuda'; name = torch.cuda.get_device_name(0); assert '4090' in name, f'must run on the 4090; got {name}'
    final = json.loads((OUT / 'release' / 'freeze.json').read_text()); key = final['primary']
    state, V, mean, scale, item = instrument(store, key, device)
    state = replace(state, heads=None); torch.cuda.empty_cache()           # scoring is visual-only; the head is not used
    src = E.stream_source(store, 'all', BATCH, stage='corpus_score', block='capture_track_test')
    directory = F.trials_root(store) / '_release_scores' / key / 'all'
    identity = dict(model=key, state=sha(item['axes']['state']), axes=sha(item['axes']['axes']), views=src.views_sha(), batch_views=BATCH, score_code=sha(Path(S.__file__)))
    N = (len(src.views) + BATCH - 1) // BATCH; START = N // 2
    prov = directory / 'sidecar_4090.json'; done = []
    previous = json.loads(prov.read_text()).get('indices', []) if prov.exists() else []   # shards this sidecar wrote in an earlier run
    log(f'{N} batches; sidecar takes indices >= {START} on {name}; stop margin {MARGIN}')
    STAGE_LOG = ROOT / 'v2_data/logs/mlaxes_local2048_release_t24_20261007.log'
    import re
    def main_frontier():
        """The stage's batch index from its own progress line ('<key> all: N/M views', every 100 batches; skipped batches count)."""
        try:
            tail = STAGE_LOG.read_bytes()[-200000:].decode('utf-8', 'ignore')
            m = re.findall(r'corpus_score[^\n]*? all: (\d+)/\d+ views', tail)
            return int(m[-1]) // BATCH if m else -1
        except OSError:
            return -1
    t0 = time.time(); scored = 0
    for i, batch in enumerate(src.batches()):
        if i < START: continue
        if (i - START) % CHECK_EVERY == 0:
            fr = main_frontier()
            if fr >= i - MARGIN:
                log(f'stage frontier at {fr} (>= {i - MARGIN}); stopping before any overlap at index {i}'); break
        path = directory / f'{i:07d}.npz'; meta = directory / f'{i:07d}.json'
        if meta.exists(): continue
        if shutil.disk_usage(directory).free < 20 * 2 ** 30: log('storage boundary; stopping'); break
        z, d = S.score_batch(batch, state, V, mean)
        atomic_npz(path, global_index=np.asarray(batch.rows), capture_id=np.asarray(batch.capture),
                   scores=z.cpu().numpy().astype(np.float16), support_bits=np.asarray(batch.bits),
                   observed_cells=np.asarray(batch.n_cells), rank=d['rank'].cpu().numpy(),
                   condition=d['cond'].cpu().numpy(), leverage=d['leverage'].cpu().numpy(),
                   unidentified_axes=(d['unidentified'] > 1e-9).sum(1).cpu().numpy(),
                   zero_energy_axes=d['zero_energy'].sum(1).cpu().numpy(), omega=np.asarray(batch.omega))
        file = fast_identity(path, full=False); atomic_json(meta, dict(identity=identity, file=file))
        done.append(i); scored += 1
        if scored % 100 == 0:
            atomic_json(prov, dict(device=name, start=START, indices=sorted(set(previous) | set(done)), seconds=time.time() - t0))
            log(f'{scored} shards scored on the 4090 (index {i}); {scored / max(1, (time.time() - t0) / 60):.0f}/min')
    atomic_json(prov, dict(device=name, start=START, indices=sorted(set(previous) | set(done)), seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S')))
    log(f'done: {scored} shards in {(time.time() - t0) / 3600:.2f} h')


if __name__ == '__main__': main()
