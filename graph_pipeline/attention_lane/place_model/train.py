"""Training of the place encoder on a token cache (experiment 1 registration §"Registered tests" and contract §9).

Folds: 500 m lattice blocks (configurable), group-balanced, seeded; a capture (Mapillary sequence where derivable, else the
month badge) never straddles folds. Everything fitted here (atom vocabulary, normalisers) uses training rows only.
Withholding schemes per image: A content, B position, C geometry (rate r of the E cells), D always (relations and attention
labels are never inputs). Variants: `use_ranges` on/off, `range_centres`, `composition_only` (position and geometry withheld
on every token, always), `use_attention` head on/off. Receipts record config, folds, seeds, curves, timing and memory.
"""
import json, math, os, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
import model as M
from model import PlaceEncoder, losses, range_weights
from dataset import _RowView as D_RowView
N_CELLS = M.N_CELLS   # import-time value (8 x 8) for the frozen experiment-1 modules (evaluate.py, patterns.py); grid-aware code reads M.N_CELLS at call time
from dataset import load_cache, PROVIDERS
ROOT = Path('/home/jubooz/landscape_signatures'); E0_KM, N0_KM = 2483, 1072
PAIRS = [(a, b) for a in range(8) for b in range(a + 1, 8)]; ORDERED = [(a, b) for a in range(8) for b in range(8) if a != b]
DEPTH_LAB = {'a_nearer': 0, 'b_nearer': 1, 'indeterminate': 2}; OCC_LAB = {'a_occludes_b': 0, 'b_occludes_a': 1, 'none': 2, 'undetermined': 3}
VERSION = 'place_train_v1_20260930'


def blocks(x, y, size_m):
    return (np.floor((np.asarray(y, float) - N0_KM * 1000) / size_m) * 100000 + np.floor((np.asarray(x, float) - E0_KM * 1000) / size_m)).astype(np.int64)


def make_folds(groups, n_folds, seed):
    rng = np.random.default_rng(seed); groups = np.asarray(groups); ug, counts = np.unique(groups, return_counts=True); order = rng.permutation(len(ug)); ug, counts = ug[order], counts[order]
    order = np.argsort(-counts, kind='stable'); ug, counts = ug[order], counts[order]; load = np.zeros(n_folds); assign = {}
    for g, c in zip(ug, counts): k = int(np.argmin(load)); load[k] += c; assign[g] = k
    return np.array([assign[g] for g in groups])


def capture_ids(cache, census_sequences=None):
    """Capture identity: Mapillary sequence id where a census map {mapillary image id: sequence} is supplied, else the month badge."""
    badge = np.array([f'{s}|{d}' for s, d in zip(cache['source'], cache['capture_date'])], dtype=object)
    return pd.factorize(badge)[0]


def relation_tables(root, layer=12):
    """Pair labels and directed attention per image at one layer from the generation's edge tables (columns only)."""
    import pyarrow.dataset as ds
    d = ds.dataset(str(Path(root) / 'graphs'), format='parquet', exclude_invalid_files=True)
    cols = ['global_index', 'layer', 'node_a', 'node_b', 'both_exist', 'relative_depth', 'occludes', 'touches', 'attention_a_to_b', 'attention_b_to_a']
    files = sorted(str(p) for p in Path(root, 'graphs').glob('*.edges.parquet'))
    t = ds.dataset(files, format='parquet').to_table(columns=cols, filter=ds.field('layer') == layer).to_pandas()
    return t


def build_tensors(cache, rel, layer_index=1, range_centres=(2.0, 30.0)):
    """Per-image tensors (numpy) from the cache and the relation table. Atom ids are raw here; the vocabulary map is applied per fold."""
    n = len(cache['global_index']); gi = cache['global_index']
    pos = np.stack([np.arange(M.N_CELLS) // M.GRID, np.arange(M.N_CELLS) % M.GRID], 1).astype(np.float32) / (M.GRID - 1)
    rows = cache.get('_memmap_rows'); view = (lambda a: D_RowView(a, rows)) if rows is not None else (lambda a: a)
    big = lambda k, dt: view(cache[k]) if isinstance(cache[k], np.memmap) else cache[k].astype(dt)   # memmapped keys are cast per batch, never whole
    T = dict(global_index=gi, e_cell=cache['e_cell'], atom_ids_raw=big('atoms_id', np.int64), atom_act=big('atoms_act', np.float32), al_q=view(cache['al_q']) if isinstance(cache['al_q'], np.memmap) else cache['al_q'], al_s=big('al_s', np.float32),
             cell_index=np.tile(np.arange(M.N_CELLS), (n, 1)), pos=np.tile(pos, (n, 1, 1)), logd=cache['logd'].astype(np.float32), disp=cache['disp'].astype(np.float32), valid_share=cache['valid_share'].astype(np.float32),
             tier=cache['tier'].astype(np.int64), normal=cache['normal_class'].astype(np.int64), horizon=cache['horizon'].astype(np.int64), part_labels=cache['parts'][:, layer_index, :].astype(np.int64), camera=cache['camera'].astype(np.float32))
    T['camera'][:, 3] = T['camera'][:, 3] / 8.0; T['camera'][:, 4] = T['camera'][:, 4] / 3.0
    rw = range_weights(torch.from_numpy(T['logd']), range_centres).numpy(); e = T['e_cell'][..., None]
    T['band_shares'] = ((rw * e).sum(1) / np.maximum(e.sum(1), 1)).astype(np.float32)
    # relations at the chosen layer
    idx = {g: i for i, g in enumerate(gi)}; L = [6, 12, 18, 24][layer_index]
    rd = np.full((n, len(ORDERED)), -1, np.int64); oc = np.full((n, len(ORDERED)), -1, np.int64); tc = np.full((n, len(ORDERED)), -1, np.int64); att = np.full((n, len(ORDERED)), np.nan, np.float32)
    pa = np.array([a for a, b in ORDERED]); pb = np.array([b for a, b in ORDERED]); opos = {p: k for k, p in enumerate(ORDERED)}
    r = rel[(rel.layer == L) & rel.both_exist.fillna(False).astype(bool)]
    i = pd.Index(gi).get_indexer(r.global_index.to_numpy(np.int64)); ok = i >= 0; r = r[ok]; i = i[ok]
    a = r.node_a.to_numpy(np.int64) - 7; b = r.node_b.to_numpy(np.int64) - 7; kpos = np.full((8, 8), -1); kpos[tuple(np.array(ORDERED).T)] = np.arange(len(ORDERED)); k = kpos[a, b]; k2 = kpos[b, a]
    att[i, k] = r.attention_a_to_b.to_numpy(np.float32); att[i, k2] = r.attention_b_to_a.to_numpy(np.float32)
    rd[i, k] = r.relative_depth.map(DEPTH_LAB).fillna(-1).to_numpy(np.int64); oc[i, k] = r.occludes.map(OCC_LAB).fillna(-1).to_numpy(np.int64); tc[i, k] = r.touches.fillna(False).astype(bool).to_numpy().astype(np.int64)
    T.update(pair_a=np.tile(pa, (n, 1)), pair_b=np.tile(pb, (n, 1)), rel_depth=rd, rel_occl=oc, rel_touch=tc, pair_attention=att)
    return T


class VocabMap:
    """Atom vocabulary fitted on training rows: raw atom id -> 1..V (0 = padding / unseen)."""
    def __init__(self, atom_ids_raw, e_cell):
        ids = atom_ids_raw[e_cell]; ids = ids[ids >= 0]; self.atoms = np.unique(ids); self.lut = np.zeros(32768 + 1, np.int64); self.lut[self.atoms] = np.arange(1, len(self.atoms) + 1)
    @property
    def size(self): return len(self.atoms) + 1
    def __call__(self, raw): return self.lut[np.where(raw >= 0, raw, 32768)]


def batch_tensors(T, idx, vocab, device, scramble=None):
    """Collate images idx into tensors. scramble='within_image' permutes each image's positions+geometry among its own E cells
    (the content-geometry reassignment control at token level); 'content' permutes content among the E cells instead."""
    b = {}
    for k in ('e_cell', 'atom_act', 'cell_index', 'pos', 'logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon', 'part_labels', 'camera', 'band_shares', 'pair_a', 'pair_b', 'rel_depth', 'rel_occl', 'rel_touch', 'pair_attention'):
        b[k] = torch.from_numpy(np.ascontiguousarray(T[k][idx]))
    b['atom_ids'] = torch.from_numpy(vocab(np.asarray(T['atom_ids_raw'][idx]).astype(np.int64))); b['aligned'] = torch.from_numpy(np.asarray(T['al_q'][idx]).astype(np.float32) * np.asarray(T['al_s'][idx]).astype(np.float32)[..., None])
    if scramble:
        rng = np.random.default_rng(int(idx[0]) + 7); e = b['e_cell'].numpy()
        for i in range(len(idx)):
            cells = np.flatnonzero(e[i]); perm = cells[rng.permutation(len(cells))]
            keys = ('cell_index', 'pos', 'logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon', 'part_labels') if scramble == 'within_image' else ('atom_ids', 'atom_act', 'aligned')
            for k in keys: b[k][i, cells] = b[k][i, perm].clone()
    bad = _host_index_check(b, vocab.size)
    if bad:                                                             # host-side index validation before the card sees the batch (2026-09-30: a device-side gather assert at Biel)
        raise RuntimeError(f'host index array out of range in batch starting at row {int(idx[0])}: {bad}')
    return {k: v.to(device) for k, v in b.items()}


_INDEX_RANGES = {'cell_index': (0, 63), 'tier': (0, 3), 'normal': (0, 4), 'horizon': (0, 3), 'part_labels': (-1, 7), 'pair_a': (0, 7), 'pair_b': (0, 7), 'rel_depth': (-1, 2), 'rel_occl': (-1, 3), 'rel_touch': (-1, 1)}
def _host_index_check(b, vocab_size):
    out = []
    for k, (lo, hi) in _INDEX_RANGES.items():
        if k == 'cell_index': hi = M.N_CELLS - 1          # the cell grid is a dataset property (8 x 8 or 11 x 11), read at call time
        v = b[k]
        if v.numel() and (int(v.min()) < lo or int(v.max()) > hi): out.append(f'{k} in [{int(v.min())}, {int(v.max())}] not [{lo}, {hi}]')
    a = b['atom_ids']
    if a.numel() and (int(a.min()) < 0 or int(a.max()) >= vocab_size): out.append(f'atom_ids in [{int(a.min())}, {int(a.max())}] not [0, {vocab_size - 1}]')
    return out


def sample_masks(b, rate, scheme_probs, rng):
    B = b['e_cell'].shape[0]; e = b['e_cell']; dev = e.device; z = torch.zeros_like(e)
    mc, mp, mg = z.clone(), z.clone(), z.clone(); schemes = rng.choice(4, size=B, p=scheme_probs)
    u = torch.from_numpy(rng.random((B, M.N_CELLS))).to(dev) < rate; u &= e
    for i, s in enumerate(schemes):
        if s == 0: mc[i] = u[i]
        elif s == 1: mp[i] = u[i]
        elif s == 2: mg[i] = u[i]
    return mc, mp, mg, schemes


def train_fold(T, train_idx, val_idx, cfg, device, log=print, prefix=''):
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed'])
    vocab = VocabMap(T['atom_ids_raw'][train_idx], T['e_cell'][train_idx])
    model = PlaceEncoder(vocab.size - 1, d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), composition_only=cfg['composition_only']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay']); probs = np.array(cfg['scheme_probs']) / sum(cfg['scheme_probs'])
    best = (float('inf'), None, -1); curves = []; t0 = time.time(); bad = 0
    def run_epoch(idx, train):
        model.train(train); tot = {}; n = 0; order = rng.permutation(idx) if train else idx
        for s in range(0, len(order), cfg['batch']):
            ii = np.sort(order[s:s + cfg['batch']]); b = batch_tensors(T, ii, vocab, device); b['use_attention'] = cfg['use_attention']
            if cfg['composition_only']: mc, mp, mg = sample_masks(b, cfg['mask_rate'], [1, 0, 0, 0], rng)[0], torch.ones_like(b['e_cell']), torch.ones_like(b['e_cell'])
            else: mc, mp, mg, _ = sample_masks(b, cfg['mask_rate'], probs, rng)
            with torch.set_grad_enabled(train):
                out = model(b, mc, mp, mg); L = losses(model, out, b, mc, mp, mg, vocab.size - 1); total = sum(cfg['loss_weights'].get(k, 1.0) * v for k, v in L.items())
                if train: opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            for k, v in L.items(): tot[k] = tot.get(k, 0.0) + float(v) * len(ii)
            tot['total'] = tot.get('total', 0.0) + float(total) * len(ii); n += len(ii)
        return {k: v / max(n, 1) for k, v in tot.items()}
    for epoch in range(cfg['epochs']):
        tr = run_epoch(train_idx, True); va = run_epoch(val_idx, False); curves.append(dict(epoch=epoch, train=tr, val=va, seconds=time.time() - t0))
        log(f"{prefix}epoch {epoch} train {tr['total']:.4f} val {va['total']:.4f} " + ' '.join(f"{k}={v:.3f}" for k, v in va.items() if k != 'total'))
        if va['total'] < best[0] - 1e-4: best = (va['total'], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch); bad = 0
        else: bad += 1
        if bad >= cfg['patience']: break
    model.load_state_dict(best[1]); model.eval()
    mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    return model, vocab, dict(best_val=best[0], best_epoch=best[2], epochs_run=len(curves), curves=curves, seconds=time.time() - t0, peak_memory_gb=mem, vocab_size=vocab.size - 1, params=int(sum(p.numel() for p in model.parameters())))


@torch.no_grad()
def encode(model, T, idx, vocab, device, batch=64, scramble=None, prior=False, mc=None):
    """Image, part and cell latents (and pooled attention) for images idx; optional token-level scramble / prior mode."""
    model.eval(); outs = dict(image=[], parts=[], cells=[], exists=[])
    for s in range(0, len(idx), batch):
        ii = idx[s:s + batch]; b = batch_tensors(T, ii, vocab, device, scramble=scramble); out = model(b, prior=prior)
        p, ex = model.parts(out['cells'], b['part_labels']); outs['image'].append(out['image'].cpu().numpy()); outs['parts'].append(p.cpu().numpy()); outs['cells'].append(out['cells'].cpu().numpy().astype(np.float16)); outs['exists'].append(ex.cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


DEFAULT_CFG = dict(d=64, layers=2, heads=4, lr=1e-3, weight_decay=0.01, batch=32, epochs=40, patience=4, mask_rate=0.3, scheme_probs=[0.3, 0.3, 0.3, 0.1], use_ranges=True, range_centres=[2.0, 30.0],
                   composition_only=False, use_attention=True, loss_weights={}, seed=20260930, block_m=500, n_folds=5, layer_index=1)

CENSUS = ROOT / 'graph_pipeline/outputs/mapillary_offroad_census/census_enriched.parquet'


def sequence_ids(cache):
    """Capture identity per image: the Mapillary sequence id from the 2026-07 census for Mapillary rows (100 % of the city rows
    match), else the source x month badge. Returns integer codes and a kind array ('sequence' | 'badge')."""
    import pyarrow.parquet as pq, re
    src = np.asarray(cache['source'], dtype=object); keys = np.asarray(cache['sample_key'], dtype=object) if 'sample_key' in cache else None
    codes = np.array([f'badge|{s}|{d}' for s, d in zip(src, cache['capture_date'])], dtype=object); kind = np.array(['badge'] * len(src), dtype=object)
    if keys is not None and CENSUS.exists():
        t = pq.read_table(str(CENSUS), columns=['id', 'sequence_id']).to_pandas().set_index('id').sequence_id
        for i in np.flatnonzero(np.char.startswith(src.astype(str), 'mapillary')):
            parts = [int(p) for p in re.sub(r'^(mlypanoch_|unified_)', '', str(keys[i])).split('_') if p.isdigit() and len(p) > 8]
            if parts and parts[0] in t.index: codes[i] = 'seq|' + str(t.loc[parts[0]]); kind[i] = 'sequence'
    return pd.factorize(codes)[0], kind


def buffer_validation(va, tr, easting, northing, caps, kind, radius=15.0):
    """Registration Amendment 1 (2026-09-30): drop validation frames that have a same-sequence frame within `radius` m in the
    training folds, so that sequence-adjacent frames are never scored against a model that trained on their neighbours."""
    from scipy.spatial import cKDTree
    va = np.asarray(va); tr = np.asarray(tr); keep = np.ones(len(va), bool)
    tr_seq = tr[kind[tr] == 'sequence']; va_seq = np.flatnonzero(kind[va] == 'sequence')
    if len(tr_seq) == 0 or len(va_seq) == 0: return va, 0
    tree = cKDTree(np.c_[easting[tr_seq], northing[tr_seq]]); vi = va[va_seq]
    neigh = tree.query_ball_point(np.c_[easting[vi], northing[vi]], r=radius)
    leak = np.array([any(caps[tr_seq[j]] == caps[i] for j in nb) for i, nb in zip(vi, neigh)], bool)
    keep[va_seq[leak]] = False
    return va[keep], int((~keep).sum())


def capture_safe_groups(block_ids, capture_codes):
    """Merge lattice blocks that share a capture (sequence / badge) so that no capture straddles folds (union-find)."""
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    first = {}
    for b, c in zip(block_ids, capture_codes):
        if c in first: ra, rb = find(first[c]), find(b); parent[ra] = rb
        else: first[c] = b; find(b)
    return np.array([find(b) for b in block_ids])
