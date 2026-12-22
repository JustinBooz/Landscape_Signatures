"""Unaligned part-vector targets for recipe v3 (registration Addendum 12, decision 3): the per-part mean of the unaligned backbone
vector over the layer-12 partition (layer index 1 of (6, 12, 18, 24)), int8 + per-part scale, in the row order of the tensors they
serve. Development rows: the scene store (`raw_q` / `raw_s`); full bundle: the teacher archives (`part_raw_q` / `part_raw_s`).
A part is usable when it has cells in the partition and a non-zero scale. CPU; one pass; refuses to overwrite."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

LAYER_INDEX = 1
DEV_STORE = Path('/media/jubooz/DISK_3/biel_native33/tokens_native_biel33')
SCENE_STORE = Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929/store')
BUNDLE = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle')
def log(m): print(f'[targets3 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def _save(out, gi, q, s, ok, source):
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / 'global_index.npy', gi); np.save(out / 'part_raw_q.npy', q); np.save(out / 'part_raw_s.npy', s); np.save(out / 'part_raw_ok.npy', ok)
    rec = dict(recipe='place_v3_20261012', layer=12, rows=int(len(gi)), parts_usable=int(ok.sum()), source=source, global_index_sha256=hashlib.sha256(np.ascontiguousarray(gi).tobytes()).hexdigest(),
               files={f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ('global_index.npy', 'part_raw_q.npy', 'part_raw_s.npy', 'part_raw_ok.npy')}, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (out / 'targets.json').write_text(json.dumps(rec, indent=1)); log(json.dumps({k: rec[k] for k in ('rows', 'parts_usable')}))


def build_dev(out):
    gi = np.load(DEV_STORE / 'global_index.npy'); pos = {int(g): i for i, g in enumerate(gi)}; n = len(gi)
    q = np.zeros((n, 8, 1024), np.int8); s = np.zeros((n, 8), np.float16); ok = np.zeros((n, 8), bool); seen = np.zeros(n, bool)
    for sc in sorted(SCENE_STORE.glob('*.sidecar.parquet')):
        t = pd.read_parquet(sc, columns=['global_index', 'array_row', 'status']); t = t[t.global_index.isin(pos.keys()) & (t.status == 'ok')]
        if not len(t): continue
        z = np.load(str(sc).replace('.sidecar.parquet', '.npz')); ar = t.array_row.astype(int).to_numpy(); k = np.array([pos[int(g)] for g in t.global_index])
        q[k] = z['raw_q'][ar, LAYER_INDEX]; s[k] = z['raw_s'][ar, LAYER_INDEX]; ok[k] = (z['cnt'][ar, LAYER_INDEX] > 0) & (z['raw_s'][ar, LAYER_INDEX] > 0); seen[k] = True
    assert seen.all(), f'{int((~seen).sum())} development rows without a scene-store row'
    _save(out, gi, q, s, ok, dict(kind='dev', store=str(DEV_STORE), scene_store=str(SCENE_STORE)))


def _archive_rows(args):
    name, rows = args; z = np.load(BUNDLE / name, allow_pickle=False); res = []
    for i, ar in rows: res.append((i, z[f'{ar}/part_raw_q'][LAYER_INDEX], z[f'{ar}/part_raw_s'][LAYER_INDEX]))
    return res


def build_full(out, workers):
    import multiprocessing as mp
    idx = json.loads((BUNDLE / 'teacher_index.json').read_text()); gi = np.load(BUNDLE / 'derived/global_index.npy'); n = len(gi); assert len(idx) == n
    pl = np.load(BUNDLE / 'derived/part_labels.npy', mmap_mode='r')
    q = np.zeros((n, 8, 1024), np.int8); s = np.zeros((n, 8), np.float16); has = np.zeros((n, 8), bool); seen = np.zeros(n, bool)
    for c0 in range(0, n, 20000):
        blk = np.asarray(pl[c0:c0 + 20000]); has[c0:c0 + len(blk)] = np.stack([(blk == p).any(1) for p in range(8)], 1)
    groups = {}
    for i, r in enumerate(idx): groups.setdefault(r['file'], []).append((i, int(r['array_row'])))
    t0 = time.time(); done = 0
    with mp.get_context('fork').Pool(workers) as pool:
        for res in pool.imap_unordered(_archive_rows, list(groups.items()), chunksize=8):
            for i, qq, ss in res: q[i] = qq; s[i] = ss; seen[i] = True
            done += 1
            if done % 2000 == 0: log(f'full: {done}/{len(groups)} archives, {time.time() - t0:.0f} s')
    assert seen.all(), f'{int((~seen).sum())} bundle rows unread'
    _save(out, gi, q, s, has & (s > 0), dict(kind='full', bundle=str(BUNDLE), teacher_index_sha256=hashlib.sha256((BUNDLE / 'teacher_index.json').read_bytes()).hexdigest()))


def load_targets(path, global_index):
    """Targets aligned to a tensor dictionary's row order; refuses on identity mismatch."""
    path = Path(path); rec = json.loads((path / 'targets.json').read_text()); gi = np.load(path / 'global_index.npy')
    if not np.array_equal(gi, np.asarray(global_index)):
        pos = {int(g): i for i, g in enumerate(gi)}; order = np.array([pos[int(g)] for g in global_index])
    else: order = None
    q = np.load(path / 'part_raw_q.npy', mmap_mode='r'); s = np.load(path / 'part_raw_s.npy'); ok = np.load(path / 'part_raw_ok.npy')
    if order is not None: q, s, ok = q[order], s[order], ok[order]
    return dict(part_raw_q=q, part_raw_s=s, part_raw_ok=ok), rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('kind', choices=['dev', 'full']); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    (build_dev if a.kind == 'dev' else (lambda o: build_full(o, a.workers)))(Path(a.out))
