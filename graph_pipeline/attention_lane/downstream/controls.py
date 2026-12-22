"""Negative controls as transformations of the graph TABLES (registration section 8). Each function returns new
tables; the originals are never modified. Seeds are explicit and recorded by the caller.

renumber            : random relabelling of the eight parts per image x layer, applied consistently to every table
                      (invariance check: every feature must be identical)
reorder             : row shuffles of every table (invariance check)
content_geometry    : per layer, a derangement across images; image i keeps its atom rows and content columns, and
                      takes part geometry / depth / attention, pair geometry / relations and triples from image j,
                      parts matched by area rank (preserves composition exactly and the marginals of geometry,
                      relations and attention; destroys their association with content)
relation_reassign   : per image x layer, permute qualified relation labels among pairs of the same eligibility class
                      (denominators and unknown counts preserved; correspondence destroyed)
attention_reassign  : per image x layer, permute each sender's directed weights among its receivers and permute the
                      CLS masses among parts (sender marginals, self-attention and weight multisets preserved)
rotate_outcome      : grouped rotation of an outcome vector across groups (within-group dependence preserved)
"""
import numpy as np
import pandas as pd
from contract import LAYERS

HEAPS = np.arange(7, 15)
DIRECTED_SWAPS = [('attention_a_to_b', 'attention_b_to_a'), ('attention_a_to_b_head_sd', 'attention_b_to_a_head_sd'),
                  ('dist_a_m', 'dist_b_m'), ('tier_a', 'tier_b')]
LABEL_SWAPS = {'relative_depth': {'a_nearer': 'b_nearer', 'b_nearer': 'a_nearer'},
               'occludes': {'a_occludes_b': 'b_occludes_a', 'b_occludes_a': 'a_occludes_b'},
               'front_behind': {'a_in_front_of_b': 'b_in_front_of_a', 'b_in_front_of_a': 'a_in_front_of_b'}}
GEOMETRY_NODE_COLS = ['exists', 'reason_missing', 'patches', 'area_share', 'row_min', 'row_max', 'col_min', 'col_max', 'centroid_row', 'centroid_col',
                      'pieces', 'largest_piece_share', 'pieces_8c', 'largest_piece_share_8c', 'cls_attention_heads',
                      'head_dispersion_mean', 'nonE_attention_share', 'boundary_share', 'dist_m', 'dist_tier', 'logdepth_mad',
                      'logdepth_iqr', 'left_right', 'above_below_horizon', 'reason_horizon', 'surface_orientation',
                      'reason_orientation', 'orientation_shares', 'orientation_frame', 'valid_depth_share',
                      'normal_valid_share', 'depth_reason', 'cls_removed_heads', 'patch_removed_heads', 'distance_zone',
                      'distance_band_m', 'depth_reliability_json', 'ground_geometry_m', 'ground_moge_m', 'ground_reason']
CONTENT_EDGE_COLS = ['semantic_cos', 'shared_top_atoms', 'shared_atoms', 'shared_terms_json']


def _copy(tables):
    return {k: v.copy() for k, v in tables.items()}


def _apply_edge_orientation(e, swap_mask):
    """Swap the a/b roles of the edge rows where swap_mask is True (after node relabelling)."""
    e = e.copy(); m = swap_mask.to_numpy() if hasattr(swap_mask, 'to_numpy') else np.asarray(swap_mask)
    a = e.node_a.to_numpy().copy(); b = e.node_b.to_numpy().copy()
    e.loc[m, 'node_a'] = b[m]; e.loc[m, 'node_b'] = a[m]
    for x, y in DIRECTED_SWAPS:
        vx = e[x].to_numpy(copy=True); vy = e[y].to_numpy(copy=True)
        e.loc[m, x] = vy[m]; e.loc[m, y] = vx[m]
    for col, mapping in LABEL_SWAPS.items():
        v = e[col].astype(object).to_numpy(copy=True)
        e.loc[m, col] = [mapping.get(x, x) for x in v[m]]
    for col in ('a_left_of_b', 'a_above_b_in_image'):          # pairs with a missing part carry None: never flipped
        v = e[col].astype(object).to_numpy(copy=True); e[col] = [(not x) if (mm and x is not None and x == x) else x for x, mm in zip(v, m)]
    if 'above_below_horizon' in e:
        v = e.above_below_horizon.to_numpy(copy=True)
        e['above_below_horizon'] = [list(reversed(list(x))) if (mm and x is not None and not (isinstance(x, float))) else x for x, mm in zip(v, m)]
    return e


def relabel(tables, mapping):
    """Apply per (global_index, layer) heap-id permutations {(gi, L): {old: new}} to every table."""
    T = _copy(tables)
    def mp(df, col):
        keys = list(zip(df.global_index.to_numpy(), df.layer.to_numpy(), df[col].to_numpy()))
        return np.array([mapping.get((g, l), {}).get(h, h) for g, l, h in keys])
    T['nodes']['heap_id'] = mp(T['nodes'], 'heap_id')
    T['atoms']['heap_id'] = mp(T['atoms'], 'heap_id')
    e = T['edges']; e['node_a'] = mp(e, 'node_a'); e['node_b'] = mp(e, 'node_b')
    T['edges'] = _apply_edge_orientation(e, e.node_a > e.node_b)
    r = T['relations']; r['node_middle'] = mp(r, 'node_middle'); r['node_a'] = mp(r, 'node_a'); r['node_b'] = mp(r, 'node_b')
    m = (r.node_a > r.node_b).to_numpy(); a = r.node_a.to_numpy().copy(); b = r.node_b.to_numpy().copy()
    r.loc[m, 'node_a'] = b[m]; r.loc[m, 'node_b'] = a[m]
    t = r.image_segment_t.to_numpy(float).copy(); r.loc[m, 'image_segment_t'] = 1 - t[m]
    T['relations'] = r
    return T


def renumber(tables, seed):
    rng = np.random.default_rng(seed); mapping = {}
    keys = tables['nodes'][['global_index', 'layer']].drop_duplicates()
    for gi, L in keys.itertuples(index=False):
        perm = rng.permutation(HEAPS); mapping[(int(gi), int(L))] = {int(h): int(p) for h, p in zip(HEAPS, perm)}
    return relabel(tables, mapping)


def reorder(tables, seed):
    rng = np.random.default_rng(seed); T = {}
    for k, v in tables.items():
        T[k] = v.iloc[rng.permutation(len(v))].reset_index(drop=True)
    return T


def canonical_by_area(tables):
    """Relabel every image x layer so that heap 7..14 is the descending area rank (a renumbering; feature-invariant)."""
    n = tables['nodes']; mapping = {}
    for (gi, L), q in n.groupby(['global_index', 'layer']):
        order = q.sort_values(['area_share', 'heap_id'], ascending=[False, True]).heap_id.to_numpy()
        mapping[(int(gi), int(L))] = {int(h): int(7 + r) for r, h in enumerate(order)}
    return relabel(tables, mapping)


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any(): return p


def content_geometry(tables, seed):
    T = canonical_by_area(tables); rng = np.random.default_rng(seed)
    images = np.array(sorted(T['scenes'].loc[T['scenes'].status == 'ok', 'global_index'].astype(int)))
    n = T['nodes'].set_index(['global_index', 'layer', 'heap_id']).sort_index()
    e = T['edges'].set_index(['global_index', 'layer', 'node_a', 'node_b']).sort_index()
    r = T['relations'].set_index(['global_index', 'layer']).sort_index()
    new_nodes = []; new_edges = []; new_rel = []; plan = {}
    for L in sorted(T['nodes'].layer.unique()):
        perm = derangement(len(images), rng); plan[int(L)] = {int(i): int(j) for i, j in zip(images, images[perm])}
        for i, j in zip(images, images[perm]):
            ni = n.loc[(i, L)].copy(); nj = n.loc[(j, L)]
            for c in [c for c in GEOMETRY_NODE_COLS if c in nj.columns]: ni[c] = nj[c].reindex(ni.index).to_numpy()
            ni = ni.reset_index(); ni['global_index'] = i; ni['layer'] = L; new_nodes.append(ni)
            ei = e.loc[(i, L)]; ej = e.loc[(j, L)].copy()
            for c in CONTENT_EDGE_COLS: ej[c] = ei[c].reindex(ej.index).to_numpy()
            ej['both_exist'] = ej.both_exist.to_numpy(bool) & ei.both_exist.reindex(ej.index).fillna(False).to_numpy(bool)   # a pair exists only where both images have both parts
            ej = ej.reset_index(); ej['global_index'] = i; ej['layer'] = L; new_edges.append(ej)
            rj = r.loc[[(j, L)]].reset_index(); rj['global_index'] = i; rj['layer'] = L; new_rel.append(rj)
    T['nodes'] = pd.concat(new_nodes, ignore_index=True)[tables['nodes'].columns]
    T['edges'] = pd.concat(new_edges, ignore_index=True)[tables['edges'].columns]
    T['relations'] = pd.concat(new_rel, ignore_index=True)[tables['relations'].columns]
    T['plan'] = plan
    return T


def relation_reassign(tables, seed):
    rng = np.random.default_rng(seed); T = _copy(tables); e = T['edges']
    groups = {'depth': ['relative_depth', 'front_behind', 'depth_reason'],
              'boundary': ['boundary_relation', 'boundary_reason', 'boundary_pairs', 'boundary_valid_pairs', 'boundary_jump_pairs', 'boundary_jump_share'],
              'occlusion': ['occludes', 'occlusion_reason'],
              'adjacency': ['touches', 'shared_boundary_4c', 'contact_8c_only']}
    idx_by = e.groupby(['global_index', 'layer']).indices
    for key, ii in idx_by.items():
        ii = np.asarray(ii)
        for name, cols in groups.items():
            if name == 'adjacency': cls = e.both_exist.iloc[ii].to_numpy(bool)   # pairs with a missing part never exchange labels
            elif name == 'depth': cls = e.relative_depth.iloc[ii].notna().to_numpy()
            elif name == 'boundary': cls = e.boundary_relation.iloc[ii].notna().to_numpy()
            else: cls = e.occludes.iloc[ii].notna().to_numpy()
            sel = ii[cls]
            if len(sel) < 2: continue
            perm = sel[rng.permutation(len(sel))]
            for c in cols:
                if c in e: e.iloc[sel, e.columns.get_loc(c)] = e[c].to_numpy(copy=True)[perm]
    T['edges'] = e
    return T


def attention_reassign(tables, seed):
    rng = np.random.default_rng(seed); T = _copy(tables); e = T['edges']; n = T['nodes']
    val = e.attention_a_to_b.to_numpy(copy=True); sd = e.attention_a_to_b_head_sd.to_numpy(copy=True)
    valb = e.attention_b_to_a.to_numpy(copy=True); sdb = e.attention_b_to_a_head_sd.to_numpy(copy=True)
    for (gi, L), ii in e.groupby(['global_index', 'layer']).indices.items():
        ii = np.asarray(ii); ii = ii[e.both_exist.to_numpy(bool)[ii]]; A = e.node_a.to_numpy()[ii]; B = e.node_b.to_numpy()[ii]   # only existing pairs exchange weights
        for s in HEAPS:                                 # sender s: its receivers are the b of rows with a == s and the a of rows with b == s
            slots = [(k, 'ab') for k in range(len(ii)) if A[k] == s] + [(k, 'ba') for k in range(len(ii)) if B[k] == s]
            if len(slots) < 2: continue
            vals = [(val[ii[k]], sd[ii[k]]) if d == 'ab' else (valb[ii[k]], sdb[ii[k]]) for k, d in slots]
            perm = rng.permutation(len(vals))
            for (k, d), p in zip(slots, perm):
                v, w = vals[p]
                if d == 'ab': val[ii[k]] = v; sd[ii[k]] = w
                else: valb[ii[k]] = v; sdb[ii[k]] = w
    e['attention_a_to_b'] = val; e['attention_a_to_b_head_sd'] = sd; e['attention_b_to_a'] = valb; e['attention_b_to_a_head_sd'] = sdb
    cls = n.cls_attention_heads.to_numpy(copy=True)
    ex = n.exists.to_numpy(bool)
    for (gi, L), ii in n.groupby(['global_index', 'layer']).indices.items():
        ii = np.asarray(ii); ii = ii[ex[ii]]; cls[ii] = cls[ii[rng.permutation(len(ii))]]   # only existing parts exchange CLS masses
    n['cls_attention_heads'] = list(cls)
    T['edges'] = e; T['nodes'] = n
    return T


def rotate_outcome(y, groups, seed):
    """Concatenate outcomes in group order and rotate by an offset of at least one whole group."""
    rng = np.random.default_rng(seed); y = np.asarray(y); groups = np.asarray(groups)
    order = np.argsort(groups, kind='stable'); yo = y[order]; g = groups[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    if len(starts) < 2: return y.copy()
    off = int(starts[rng.integers(1, len(starts))])
    out = np.empty_like(y); out[order] = np.roll(yo, off)
    return out
