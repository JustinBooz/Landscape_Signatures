"""Tensors, batches and a bounded prefetching loader for recipe v3 (registration Addendum 12).

`load_dev` builds the 30,000 development rows exactly as experiment 2's arm D (native 33 x 33 store, layer-12 relations) with S1b D's
partition; `load_full` opens the restored full bundle in place (lazy teacher views) with its recorded partition. Both add the
unaligned part-vector targets. `batch_numpy` collates rows like `train.batch_tensors` but leaves the aligned and part vectors
quantised (int8 + scale), so worker processes pass a quarter of the bytes; `to_device` dequantises with the same float32 product.
`Prefetcher` keeps at most `depth` batches in flight in forked worker processes (the trainer as written read 68 rows/s from the
bundle with one reader; six readers 329 rows/s, RESULTS 2026-10-12)."""
import hashlib, json, sys
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import model as M
import train as TR
from targets3 import load_targets

REPO = Path('/home/jubooz/landscape_signatures')
ROOTDIR = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
DEV_STORE = Path('/media/jubooz/DISK_3/biel_native33/tokens_native_biel33'); DEV_TARGETS = Path('/media/jubooz/DISK_3/biel_native33/v3_part_targets_dev')
DEV_PARTITION = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/place_model/s1b_biel_D_20261002/main/partition.parquet'
BUNDLE = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle')
FULL_TARGETS = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/v3_part_targets_full')
SMALL = ('e_cell', 'atom_act', 'cell_index', 'pos', 'logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon', 'part_labels', 'camera', 'band_shares',
         'pair_a', 'pair_b', 'rel_depth', 'rel_occl', 'rel_touch', 'pair_attention', 'part_raw_s', 'part_raw_ok')
def sha_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha_array(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_dev(log=print):
    import dataset as D
    c = D.load_memmap_cache(DEV_STORE); M.set_grid(int(np.asarray(c['grid']).ravel()[0]))
    rel = TR.relation_tables(ROOTDIR); T = TR.build_tensors(c, rel); tg, trec = load_targets(DEV_TARGETS, T['global_index']); T.update(tg)
    part = pd.read_parquet(DEV_PARTITION).set_index('global_index').loc[np.asarray(T['global_index'])]
    split = part.split.to_numpy(); tr, va = np.flatnonzero(split == 'train'), np.flatnonzero(split == 'val')
    ident = dict(kind='dev', tokens_manifest_sha256=sha_file(DEV_STORE / 'memmap_manifest.json'), partition=str(DEV_PARTITION), partition_sha256=sha_file(DEV_PARTITION),
                 relations_root=str(ROOTDIR), verify_sha256=sha_file(ROOTDIR / 'verify_complete.json'), targets=trec['files'], rows=int(len(T['global_index'])), grid=M.GRID)
    log(f'dev tensors: {ident["rows"]} rows, grid {M.GRID}, train {len(tr)}, validation {len(va)} (outer test untouched)')
    return T, tr, va, ident, part


def load_full(log=print):
    sys.path.insert(0, str(REPO / 'scripts/cloud/biel')); from tensor_store import load_tensors
    T = load_tensors(BUNDLE); part = pd.read_parquet(BUNDLE / 'metadata/partition.parquet')
    if not np.array_equal(part.global_index.to_numpy(), T['global_index']): raise ValueError('partition / tensor row order mismatch')
    M.set_grid(int(round(T['e_cell'].shape[1] ** .5))); tg, trec = load_targets(FULL_TARGETS, T['global_index']); T.update(tg)
    split = part.split.to_numpy(); tr, va = np.flatnonzero(split == 'train'), np.flatnonzero(split == 'val')
    ident = dict(kind='full', bundle=str(BUNDLE), manifest_sha256=sha_file(BUNDLE / 'manifest.json'), teacher_index_sha256=sha_file(BUNDLE / 'teacher_index.json'),
                 partition_sha256=sha_file(BUNDLE / 'metadata/partition.parquet'), targets=trec['files'], rows=int(len(T['global_index'])), grid=M.GRID)
    log(f'full tensors: {ident["rows"]} rows, grid {M.GRID}, train {len(tr)}, validation {len(va)} (outer test untouched)')
    return T, tr, va, ident, part


def fit_vocab(T, rows, chunk=64, pool=None):
    """The sorted training vocabulary of `train.VocabMap`, read in chunks (never a whole-population copy); optional worker pool."""
    chunks = [rows[s:s + chunk] for s in range(0, len(rows), chunk)]
    present = np.zeros(32769, bool)
    for p in (pool.imap_unordered(_vocab_chunk, chunks, chunksize=4) if pool is not None else map(_vocab_chunk, chunks)): present |= p
    ids = np.flatnonzero(present[:32768])
    if not len(ids): raise ValueError('empty training vocabulary')
    return TR.VocabMap(ids[None, :], np.ones(1, bool))


def _vocab_chunk(ii):
    ii = np.sort(ii); ids = np.asarray(_G['T']['atom_ids_raw'][ii])[np.asarray(_G['T']['e_cell'][ii])]
    if (ids < -1).any() or (ids >= 32768).any(): raise ValueError('raw atom identity out of range')
    p = np.zeros(32769, bool); p[ids[ids >= 0]] = True; return p


_RANGES = {'cell_index': (0, None), 'tier': (0, 3), 'normal': (0, 4), 'horizon': (0, 3), 'part_labels': (-1, 7), 'pair_a': (0, 7), 'pair_b': (0, 7), 'rel_depth': (-1, 2), 'rel_occl': (-1, 3), 'rel_touch': (-1, 1)}


def batch_numpy(T, idx, vocab):
    idx = np.asarray(idx); b = {k: np.ascontiguousarray(np.asarray(T[k][idx])) for k in SMALL}
    b['atom_ids'] = vocab(np.asarray(T['atom_ids_raw'][idx]).astype(np.int64)); b['al_q'] = np.ascontiguousarray(np.asarray(T['al_q'][idx])); b['al_s'] = np.ascontiguousarray(np.asarray(T['al_s'][idx]))
    b['part_raw_q'] = np.ascontiguousarray(np.asarray(T['part_raw_q'][idx])); b['rows'] = idx.astype(np.int64)
    bad = []
    for k, (lo, hi) in _RANGES.items():
        hi = M.N_CELLS - 1 if hi is None else hi; v = b[k]
        if v.size and (int(v.min()) < lo or int(v.max()) > hi): bad.append(f'{k} in [{int(v.min())}, {int(v.max())}] not [{lo}, {hi}]')
    if b['atom_ids'].size and (int(b['atom_ids'].min()) < 0 or int(b['atom_ids'].max()) >= vocab.size): bad.append('atom_ids out of vocabulary')
    if bad: raise RuntimeError(f'host index array out of range in batch starting at row {int(idx[0])}: {bad}')   # guard before the card sees it
    return b


def to_device(bn, device):
    b = {k: torch.from_numpy(v).to(device) for k, v in bn.items() if k not in ('al_q', 'al_s', 'part_raw_q', 'part_raw_s', 'rows')}
    b['aligned'] = torch.from_numpy(bn['al_q']).to(device).float() * torch.from_numpy(bn['al_s']).to(device).float()[..., None]
    b['part_raw'] = torch.from_numpy(bn['part_raw_q']).to(device).float() * torch.from_numpy(bn['part_raw_s']).to(device).float()[..., None]
    b['atom_act'] = b['atom_act'].float(); b['part_raw_ok'] = b['part_raw_ok'].bool(); return b


_G = {}
def _work(idx): return batch_numpy(_G['T'], idx, _G['vocab'])


class Prefetcher:
    """Forked workers inherit T (memmaps, lazy views); at most `depth` batches are in flight; results arrive in request order."""
    def __init__(self, T, vocab, workers=6, depth=8):
        import multiprocessing as mp
        _G['T'], _G['vocab'] = T, vocab; self.depth = depth; self.pool = mp.get_context('fork').Pool(workers) if workers > 0 else None

    def batches(self, idx_list):
        if self.pool is None:
            for ii in idx_list: yield _work(ii)
            return
        q, it = deque(), iter(idx_list)
        for ii in it:
            q.append(self.pool.apply_async(_work, (ii,)))
            if len(q) >= self.depth: break
        while q:
            r = q.popleft().get()
            nxt = next(it, None)
            if nxt is not None: q.append(self.pool.apply_async(_work, (nxt,)))
            yield r

    def close(self):
        if self.pool is not None: self.pool.terminate(); self.pool.join()
