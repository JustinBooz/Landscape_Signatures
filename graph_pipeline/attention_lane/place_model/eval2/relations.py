"""Content-bearing, directed relational evidence (registration §3 Q3). Per image and ordered part pair (a, b), a, b in 0..7,
a != b: part content (mean dequantised aligned vector of the part's cells and the sum of atom activations over a pinned
vocabulary), part geometry (centroid row / col, cell count, median log-depth, valid share), directed labels with explicit
ineligible / unsupported codes, directed teacher attention a -> b, and per-image eligible / unknown counts. The table is a
measured object; the experiment-1 relational summary (undirected, content-free) is kept only as a descriptor-compression
baseline elsewhere."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1]))
from train import ORDERED
import model as M
N_PARTS = 8
DEPTH = {0: 'a_nearer', 1: 'b_nearer', 2: 'indeterminate', -1: 'ineligible'}; OCCL = {0: 'a_occludes_b', 1: 'b_occludes_a', 2: 'none', 3: 'undetermined', -1: 'ineligible'}; TOUCH = {0: 'no', 1: 'yes', -1: 'unsupported'}
FLIP_DEPTH = {0: 1, 1: 0, 2: 2, -1: -1}; FLIP_OCCL = {0: 1, 1: 0, 2: 2, 3: 3, -1: -1}
K_ORDERED = {p: k for k, p in enumerate(ORDERED)}


def part_features(T, idx, atom_cols=None):
    """Per image and part: mean aligned vector (1024), atom activation sums over `atom_cols` (raw id -> column, -1 = drop),
    centroid (row, col) / 7, cell count, median log-depth (NaN if none valid), valid share. Returns dict of arrays (n, 8, .)."""
    n = len(idx); lab = T['part_labels'][idx]; e = T['e_cell'][idx]
    def al_rows(sl): return np.asarray(T['al_q'][idx[sl]]).astype(np.float32) * np.asarray(T['al_s'][idx[sl]]).astype(np.float32)[..., None]   # chunked: at 1,089 tokens the whole array is 33 GB
    vec = np.zeros((n, N_PARTS, T['al_q'].shape[-1]), np.float32); cnt = np.zeros((n, N_PARTS), np.int32); cen = np.zeros((n, N_PARTS, 2), np.float32)
    dmed = np.full((n, N_PARTS), np.nan, np.float32); vsh = np.zeros((n, N_PARTS), np.float32)
    ci_ = T['cell_index'][idx]; rows_all = (ci_ // M.GRID) / (M.GRID - 1); cols_all = (ci_ % M.GRID) / (M.GRID - 1); logd = T['logd'][idx]   # the cell's own index travels with the token: invariant to slot order
    atoms = None
    if atom_cols is not None:
        V = int(atom_cols.max()) + 1; atoms = np.zeros((n, N_PARTS, V), np.float32); ids = T['atom_ids_raw'][idx]; act = T['atom_act'][idx]
    CH = 512
    for i in range(n):
        if i % CH == 0: al_chunk = al_rows(slice(i, min(i + CH, n)))
        ali = al_chunk[i % CH]
        for p in range(N_PARTS):
            m = (lab[i] == p) & e[i]
            if not m.any(): continue
            cnt[i, p] = m.sum(); vec[i, p] = ali[m].mean(0); cen[i, p] = [rows_all[i, m].mean(), cols_all[i, m].mean()]
            d = logd[i, m]; ok = np.isfinite(d); vsh[i, p] = ok.mean(); dmed[i, p] = np.median(d[ok]) if ok.any() else np.nan
            if atoms is not None:
                ci = ids[i, m].ravel(); ca = act[i, m].ravel(); good = ci >= 0; c = atom_cols[ci[good]]; keep = c >= 0; np.add.at(atoms[i, p], c[keep], ca[good][keep])
    out = dict(vec=vec, count=cnt, centroid=cen, depth_median=dmed, valid_share=vsh)
    if atoms is not None: out['atoms'] = atoms
    return out


def directed_table(T, idx):
    """Directed labels and attention for every ordered pair of every image in idx: arrays (n, 56) of depth, occlusion, touch
    codes and attention; the stored labels sit on the (a < b) orientation and are flipped for (b, a)."""
    n = len(idx); rd = T['rel_depth'][idx]; oc = T['rel_occl'][idx]; tc = T['rel_touch'][idx]; att = T['pair_attention'][idx]
    depth = np.full((n, len(ORDERED)), -1, np.int64); occl = np.full((n, len(ORDERED)), -1, np.int64); touch = np.full((n, len(ORDERED)), -1, np.int64)
    fd = np.vectorize(FLIP_DEPTH.get); fo = np.vectorize(FLIP_OCCL.get)
    for k, (a, b) in enumerate(ORDERED):
        if a < b: depth[:, k] = rd[:, k]; occl[:, k] = oc[:, k]; touch[:, k] = tc[:, k]
        else:
            k0 = K_ORDERED[(b, a)]; depth[:, k] = fd(rd[:, k0]); occl[:, k] = fo(oc[:, k0]); touch[:, k] = tc[:, k0]
    pa = np.array([a for a, b in ORDERED]); pb = np.array([b for a, b in ORDERED])
    counts = dict(depth_eligible=(depth >= 0).sum(1), depth_indeterminate=(depth == 2).sum(1), occlusion_eligible=(occl >= 0).sum(1), occlusion_undetermined=(occl == 3).sum(1),
                  touch_supported=(touch >= 0).sum(1), attention_measured=np.isfinite(att).sum(1), pairs=np.full(n, len(ORDERED)))
    return dict(a=pa, b=pb, depth=depth, occlusion=occl, touch=touch, attention=att.astype(np.float32), counts=counts)


def canonical_key(feats, table, i):
    """A renumbering-invariant canonical form of image i's evidence: rows sorted by a content key (rounded part vector) so
    that a consistent relabelling of the parts leaves the sorted tuple unchanged."""
    key = {p: tuple(np.round(feats['vec'][i, p, :8], 3).tolist()) + (int(feats['count'][i, p]),) + tuple(np.round(feats['centroid'][i, p], 4).tolist()) + (None if not np.isfinite(feats['depth_median'][i, p]) else round(float(feats['depth_median'][i, p]), 4), round(float(feats['valid_share'][i, p]), 4)) for p in range(N_PARTS)}   # content, size, centroid, depth median, valid share: the whole evidence row
    rows = []
    for k, (a, b) in enumerate(ORDERED):
        if feats['count'][i, a] == 0 or feats['count'][i, b] == 0: continue
        rows.append((key[a], key[b], int(table['depth'][i, k]), int(table['occlusion'][i, k]), int(table['touch'][i, k]), None if not np.isfinite(table['attention'][i, k]) else round(float(table['attention'][i, k]), 4)))
    return tuple(sorted(rows, key=lambda r: (r[0], r[1])))


def renumber(feats, table, perm):
    """A consistent relabelling of the eight parts (perm[p] = new label) applied to the derived evidence: part axes are
    permuted and every ordered pair (a, b) moves to (perm[a], perm[b]) with its directed labels and attention unchanged.
    The canonical key of every image must be identical before and after (registration §3 Q3 invariance test)."""
    perm = np.asarray(perm); inv = np.argsort(perm)
    f2 = {k: v[:, inv] for k, v in feats.items()}                        # new label q holds old part inv[q]
    t2 = {k: (v.copy() if isinstance(v, np.ndarray) else dict(v)) for k, v in table.items()}
    for k, (a, b) in enumerate(ORDERED):
        k2 = K_ORDERED[(int(perm[a]), int(perm[b]))]
        for key in ('depth', 'occlusion', 'touch', 'attention'): t2[key][:, k2] = table[key][:, k]
    return f2, t2


PER_CELL_KEYS = ('e_cell', 'atom_ids_raw', 'atom_act', 'al_q', 'al_s', 'cell_index', 'pos', 'logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon', 'part_labels')


def reorder_tokens(T, idx, perm):
    """Token row reordering: the cell slots of the images idx are permuted consistently in every per-cell array (the cell
    index and position travel with their cell, so nothing measured changes). Copies only the per-cell arrays that are plain
    ndarrays; memory-mapped or row-view arrays are materialised for the rows idx alone (F48: `.copy()` on a memmap pulled the
    whole 33 GB aligned array into RAM). For large populations use `reorder_tokens_subset`."""
    T2 = dict(T)
    for key in PER_CELL_KEYS:
        v = T[key]
        if isinstance(v, np.ndarray) and not isinstance(v, np.memmap): T2[key] = v.copy(); T2[key][idx] = v[idx][:, perm]
        else: T2[key] = _RowPatch(v, idx, np.asarray(v[idx])[:, perm])
    return T2


class _RowPatch:
    """A read-only overlay: rows `idx` come from `patch`, every other row from the underlying array (no full copy)."""
    def __init__(self, base, idx, patch): self.base = base; self.map = {int(i): k for k, i in enumerate(np.asarray(idx))}; self.patch = patch; self.shape = base.shape; self.dtype = base.dtype; self.ndim = base.ndim
    def __getitem__(self, key):
        first, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        rows = np.atleast_1d(np.asarray(first)); out = np.asarray(self.base[(rows,) + rest]); hit = np.array([r in self.map for r in rows.tolist()])
        if hit.any(): out[hit] = np.asarray(self.patch[[self.map[int(r)] for r in rows[hit].tolist()]])[(slice(None),) + rest]
        return out if (np.ndim(first) > 0) else out[0]
    def __len__(self): return self.shape[0]
    def astype(self, dt): return self


def reorder_tokens_subset(T, idx, perm):
    """The same reordering restricted to the rows idx: returns (T_sub, arange(len(idx))) with every per-cell array materialised
    for those rows only (the production invariance check runs on 32 images; the full population is never copied)."""
    T_sub = {}
    for k, v in T.items():
        if k in PER_CELL_KEYS: T_sub[k] = np.asarray(v[idx])[:, perm]
        elif hasattr(v, 'shape') and len(getattr(v, 'shape', ())) >= 1 and v.shape[0] == T['e_cell'].shape[0]: T_sub[k] = np.asarray(v[idx])
        else: T_sub[k] = v
    return T_sub, np.arange(len(idx))


def pair_feature_sets(feats, table, latents=None):
    """Feature matrices per ordered pair for the probes: content-only (both parts' reduced content), geometry-only (both
    parts' centroid, count, depth median, valid share and their differences), full (pooled part latents from an encoder:
    [p_a, p_b, p_a*p_b, p_a-p_b]). Rows: image-major over the 56 ordered pairs; a mask marks pairs where both parts exist."""
    n = feats['count'].shape[0]; a = table['a']; b = table['b']; both = (feats['count'][:, a] > 0) & (feats['count'][:, b] > 0)
    geo = np.concatenate([feats['centroid'][:, a], feats['centroid'][:, b], feats['count'][:, a, None] / float(M.N_CELLS), feats['count'][:, b, None] / float(M.N_CELLS),
                          np.nan_to_num(feats['depth_median'][:, a, None]), np.nan_to_num(feats['depth_median'][:, b, None]), np.isfinite(feats['depth_median'][:, a, None]).astype(np.float32), np.isfinite(feats['depth_median'][:, b, None]).astype(np.float32),
                          feats['valid_share'][:, a, None], feats['valid_share'][:, b, None], feats['centroid'][:, a] - feats['centroid'][:, b], np.nan_to_num(feats['depth_median'][:, a, None] - feats['depth_median'][:, b, None])], -1)
    out = dict(both=both, geometry=geo.astype(np.float32))
    if 'reduced' in feats: out['content'] = np.concatenate([feats['reduced'][:, a], feats['reduced'][:, b]], -1).astype(np.float32)
    if latents is not None: pa = latents[:, a]; pb = latents[:, b]; out['full'] = np.concatenate([pa, pb, pa * pb, pa - pb], -1).astype(np.float32)
    return out
