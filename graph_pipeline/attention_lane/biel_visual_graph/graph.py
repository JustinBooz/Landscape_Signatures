"""The visual-relationship graph of one photograph (graph contract bvg-graph-v1): measured cells of the native 33 x 33 grid, the teacher's
coarse-to-fine part hierarchy, connected component nodes, measured spatial / visual edges, the teacher's part relations and inherited words.

Input: a teacher row (stored bundle row or a fresh worker result, see archive.teacher_row) with al_q (1089, 1024) int8, support33 (1089,),
the 8 x 8 mask E / U / C / invalid (64,) and its scores, the layer-12 part slot of every cell (-1 off support), optionally the Biel
dictionary codes, MoGe cell depth / validity, per-cell tiers, the layer-12 part relations (56 ordered pairs) and the part measurements.

Nodes are measured cells or reproducible connected groups of cells (never asserted objects): component nodes are 4-connected pieces of a
level-3 part restricted to retained cells (single cells kept); part nodes (levels 1-3, slot >> (3 - level)) are exact unions of components and
may be disconnected; the root is the whole retained support. Component ids are c<slot>.<k>, k ordered by the smallest member cell; part ids
p<level>.<group>. Edges between components carry only measured image-plane quantities; overlap is never emitted between disjoint
components; teacher depth / occlusion / touch / attention are attached to level-3 part pairs with their provenance, missing stays None."""
import numpy as np
from scipy import ndimage

GRID, NCELL, CROP, LEVEL_EPS, K_DISPLAY = 33, 1089, 518, 0.1, 6
EDGES = np.round(np.arange(GRID + 1) * CROP / GRID).astype(np.int64)
RC = np.stack([np.arange(NCELL) // GRID, np.arange(NCELL) % GRID], 1)
POS = RC.astype(np.float64) / (GRID - 1)
ORDERED = [(a, b) for a in range(8) for b in range(8) if a != b]
KPOS = {p: k for k, p in enumerate(ORDERED)}
DEPTH_NAMES = ('a_nearer', 'b_nearer', 'indeterminate'); OCC_NAMES = ('a_occludes_b', 'b_occludes_a', 'none', 'undetermined')
TIER_NAMES = ('metric', 'rough', 'order_only', 'no_depth')
EXCLUDED = ('retained', 'confound', 'uncertain', 'invalid', 'partial_exterior_support')
WORDS_NOTE = ('inherited DINO.txt association: cosine of a measured term vector with the node\'s mean teacher-aligned cell vector; not a name, '
              'not a confirmed landscape concept; raw scores, no display filter applied')


def _overlap8():
    """(1089, 64) exact area shares of each 33-grid cell in the 8 x 8 mask cells (teacher_core.support33's matrix)."""
    edges = np.round(np.arange(34) * 518 / 33); ce = np.arange(9) * 518 / 8
    ov = np.maximum(0, np.minimum(edges[1:, None], ce[None, 1:]) - np.maximum(edges[:-1, None], ce[None, :-1]))
    area = np.outer(np.diff(edges), np.diff(edges)).reshape(-1)
    return np.einsum('yi,xj->yxij', ov, ov).reshape(1089, 64) / area[:, None]


W8 = _overlap8(); DOM8 = W8.argmax(1)


def unit(al_q):
    v = np.asarray(al_q, np.float32); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def bits_hex(mask):
    m = np.asarray(mask, bool).reshape(-1); v = 0
    for i in np.flatnonzero(m): v |= 1 << int(i)
    return format(v, 'x')


def components(slot, retained):
    """(1089,) component index per cell (-1 off support) and the component table [(slot, k, cells sorted)], ordered by (slot, first cell)."""
    lab = np.full(NCELL, -1, np.int64); table = []
    for s in range(8):
        m = (np.asarray(slot) == s) & retained
        if not m.any(): continue
        cc, n = ndimage.label(m.reshape(GRID, GRID)); cc = cc.reshape(-1)
        parts = sorted((np.flatnonzero(cc == j) for j in range(1, n + 1)), key=lambda c: int(c[0]))
        for k, cells in enumerate(parts): lab[cells] = len(table); table.append((s, k, cells))
    return lab, table


def contacts(lab, n):
    """(n, n) number of shared 4-neighbour cell edges between components."""
    L = lab.reshape(GRID, GRID); C = np.zeros((n, n), np.int64)
    for a, b in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
        a, b = a.reshape(-1), b.reshape(-1); m = (a >= 0) & (b >= 0) & (a != b)
        np.add.at(C, (a[m], b[m]), 1)
    return C + C.T


def gaps(table):
    """(n, n) smallest Chebyshev distance between member cells minus 1 (0 = touching, diagonals included)."""
    n = len(table); G = np.zeros((n, n), np.int64)
    rc = [RC[c] for _, _, c in table]
    for i in range(n):
        for j in range(i + 1, n):
            d = np.abs(rc[i][:, None, :] - rc[j][None, :, :]).max(-1).min() - 1; G[i, j] = G[j, i] = d
    return G


def node_features(u, cells_list):
    """Mean of unit cell vectors per node, L2-normalised: (n, 1024) float32."""
    F = np.stack([u[c].mean(0) for c in cells_list]) if cells_list else np.zeros((0, u.shape[1]), np.float32)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


def _bbox(cells):
    r, c = RC[cells, 0], RC[cells, 1]; return [int(EDGES[c.min()]), int(EDGES[r.min()]), int(EDGES[c.max() + 1]), int(EDGES[r.max() + 1])]


def _centre_px(cells):
    r, c = RC[cells, 0], RC[cells, 1]; cx = (EDGES[c] + EDGES[c + 1]) / 2; cy = (EDGES[r] + EDGES[r + 1]) / 2
    return [round(float(cx.mean()), 2), round(float(cy.mean()), 2)]


def _atoms(t, cells, k=8):
    if t.get('biel_ids') is None: return None
    ids = np.asarray(t['biel_ids'])[cells].reshape(-1); vals = np.asarray(t['biel_vals'], np.float32)[cells].reshape(-1); m = (ids >= 0) & (vals > 0)
    if not m.any(): return []
    acc = np.bincount(ids[m], weights=vals[m], minlength=32768); o = np.argsort(-acc)[:k]
    return [dict(element=int(i), summed_activation=round(float(acc[i]), 4)) for i in o if acc[i] > 0]


def _depth(t, cells):
    if t.get('cell_depth') is None: return None
    d = np.asarray(t['cell_depth'], np.float64).reshape(-1)[cells]; v = np.asarray(t['cell_valid'], np.float64).reshape(-1)[cells]
    ok = np.isfinite(d) & (d > 0) & (v >= .5); out = dict(valid_cells=int(ok.sum()), median_depth_m=round(float(np.median(d[ok])), 3) if ok.any() else None)
    if t.get('tier') is not None:
        tr = np.asarray(t['tier'])[cells]; out['tiers'] = {TIER_NAMES[i]: int((tr == i).sum()) for i in range(4) if (tr == i).any()}
    out['provenance'] = 'MoGe-3 (t1369_r1) through the frozen teacher: a monocular estimate, not geometric ground truth'; return out


def _words(Tm, terms, F, k=8):
    if Tm is None or not len(F): return [None] * len(F)
    S = F @ Tm.T; out = []
    for s in S:
        o = np.argpartition(-s, k)[:k]; o = o[np.argsort(-s[o])]; out.append([dict(term=terms[i], score=round(float(s[i]), 4)) for i in o])
    return out


def exclusion_codes(t, retained):
    """Per cell: 0 retained; else the class of its dominant 8 x 8 mask cell (1 confound, 2 uncertain, 3 invalid) or 4 partial support."""
    code = np.zeros(NCELL, np.int64); E, U, C, inv = (np.asarray(t[k], bool) for k in ('E', 'U', 'C', 'invalid')); d = DOM8
    off = ~retained; code[off & C[d]] = 1; code[off & U[d]] = 2; code[off & inv[d]] = 3; code[off & E[d]] = 4
    code[off & (code == 0)] = 4; return code


def build(t, Tm=None, terms=None, edges='display', max_all_pairs=300):
    """The graph of one teacher row. edges: 'display' (contacts + K_DISPLAY nearest per node, with counts) or 'all' (every component pair)."""
    s33 = np.asarray(t['support33'], np.float64); retained = s33 >= 0.5; slot = np.asarray(t['slot'], np.int64)
    u = unit(t['al_q']); lab, table = components(slot, retained); n = len(table); nret = int(retained.sum())
    stray = int((retained & (slot < 0)).sum())
    cells_list = [c for _, _, c in table]; F = node_features(u, cells_list); words = _words(Tm, terms, F)
    cen = np.stack([POS[c].mean(0) for c in cells_list]) if n else np.zeros((0, 2))
    nodes = []
    for i, (s, k, c) in enumerate(table):
        nodes.append(dict(id=f'c{s}.{k}', kind='component', level=3, slot=int(s), parent=f'p3.{s}', n_cells=int(len(c)), share=round(len(c) / max(nret, 1), 6), cells=c.tolist(), mask_hex=bits_hex(np.isin(np.arange(NCELL), c)),
                          bbox_crop_px=_bbox(c), centroid=dict(row=round(float(cen[i, 0]), 6), col=round(float(cen[i, 1]), 6)), centre_crop_px=_centre_px(c),
                          dictionary_elements=_atoms(t, c), words=words[i], depth=_depth(t, c)))
    parts = []
    for lev in (1, 2, 3):
        for g in range(2 ** lev):
            members = [i for i, (s, _, _) in enumerate(table) if (s >> (3 - lev)) == g]
            if not members: continue
            c = np.sort(np.concatenate([cells_list[i] for i in members])); pid = f'p{lev}.{g}'
            pf = node_features(u, [c]); pw = _words(Tm, terms, pf)[0]
            rec = dict(id=pid, kind='part', level=lev, group=int(g), parent='root' if lev == 1 else f'p{lev - 1}.{g >> 1}', children=[nodes[i]['id'] for i in members] if lev == 3 else [f'p{lev + 1}.{2 * g}', f'p{lev + 1}.{2 * g + 1}'],
                       n_cells=int(len(c)), share=round(len(c) / max(nret, 1), 6), n_components=len(members), connected=len(members) == 1, cells=c.tolist(), mask_hex=bits_hex(np.isin(np.arange(NCELL), c)), bbox_crop_px=_bbox(c),
                       centroid=dict(row=round(float(POS[c, 0].mean()), 6), col=round(float(POS[c, 1].mean()), 6)), dictionary_elements=_atoms(t, c), words=pw, depth=_depth(t, c),
                       note='union of components; may be disconnected (teacher layer-12 nested normalised cut)')
            if lev == 3 and t.get('node_tier') is not None:
                nt, nd = np.asarray(t['node_tier']), np.asarray(t['node_dist'], np.float64)
                rec['teacher_part_measurement'] = dict(tier=TIER_NAMES[int(nt[g])] if int(nt[g]) < 4 else None, distance_m=round(float(nd[g]), 3) if np.isfinite(nd[g]) else None,
                                                       provenance='teacher scene-graph part summary (MoGe-3); a monocular estimate')
            parts.append(rec)
    for p in parts:
        if p['level'] == 3: continue
        p['children'] = [cid for cid in p['children'] if any(q['id'] == cid for q in parts)]
    root = dict(id='root', kind='root', level=0, n_cells=nret, children=[p['id'] for p in parts if p['level'] == 1])
    E = _edges(table, lab, cen, F, edges, max_all_pairs) if n else dict(items=[], total_pairs=0, emitted=0, omitted=0)
    rel = _part_relations(t, {s for s, _, _ in table})
    excl = exclusion_codes(t, retained)
    grid = dict(n=GRID, support33=[round(float(x), 4) for x in s33], retained_hex=bits_hex(retained), retained_cells=nret, component_of_cell=lab.tolist(),
                exclusion_of_cell=excl.tolist(), exclusion_codes=list(EXCLUDED), mask8={k: bits_hex(np.asarray(t[k], bool)) for k in ('E', 'U', 'C', 'invalid')},
                mask8_scores=None if t.get('mask_scores') is None else [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in np.asarray(t['mask_scores'], np.float32)],
                edges_px=EDGES.tolist(), position='(r / 32, c / 32)', stray_retained_without_part=stray,
                note='retained = support33 >= 0.5 (exact area share of exterior 8 x 8 mask cells); excluded cells carry their dominant mask cell class')
    return dict(contract='bvg-graph-v1', grid=grid, root=root, parts=parts, nodes=nodes, edges=E, part_relations=rel,
                counts=dict(components=n, single_cell_components=int(sum(1 for _, _, c in table if len(c) == 1)), parts=len(parts), retained_cells=nret),
                words_note=WORDS_NOTE if Tm is not None else 'words not attached', _features=F, _component_of_cell=lab, _table=table)


def _edges(table, lab, cen, F, mode, max_all_pairs):
    n = len(table); C = contacts(lab, n); G = gaps(table); S = F @ F.T; D = cen[None, :, :] - cen[:, None, :]; dist = np.linalg.norm(D, axis=-1)
    slots = np.array([s for s, _, _ in table])
    if mode == 'all' and n > max_all_pairs: raise ValueError(f'all pairs refused: {n} components exceed {max_all_pairs}')
    keep = np.zeros((n, n), bool)
    if mode == 'all': keep[np.triu_indices(n, 1)] = True
    else:
        keep |= C > 0
        for i in range(n):
            o = [j for j in np.argsort(dist[i]) if j != i][:K_DISPLAY]; keep[i, o] = True
        keep = np.triu(keep | keep.T, 1)
    items = []
    for i, j in zip(*np.nonzero(keep)):
        dr, dc = float(D[i, j, 0]), float(D[i, j, 1])
        lvl = 3 if slots[i] == slots[j] else (2 if slots[i] >> 1 == slots[j] >> 1 else (1 if slots[i] >> 2 == slots[j] >> 2 else 0))
        items.append(dict(a=f'c{table[i][0]}.{table[i][1]}', b=f'c{table[j][0]}.{table[j][1]}', displacement=dict(d_row=round(dr, 6), d_col=round(dc, 6)), distance=round(float(dist[i, j]), 6),
                          vertical='above' if dr > LEVEL_EPS else ('below' if dr < -LEVEL_EPS else 'level'), horizontal='left_of' if dc > LEVEL_EPS else ('right_of' if dc < -LEVEL_EPS else 'aligned'),
                          contact_edges=int(C[i, j]), adjacent=bool(C[i, j] > 0), gap_cells=int(G[i, j]), visual_similarity=round(float(S[i, j]), 6), lowest_common_level=lvl))
    total = n * (n - 1) // 2
    return dict(items=items, total_pairs=total, emitted=len(items), omitted=total - len(items), mode=mode,
                semantics='a -> b: displacement = centroid(b) - centroid(a) in grid fractions (rows down, columns right); "a above b" when b lies more than 0.1 lower; contact = shared 4-neighbour cell edges; gap = cells between (Chebyshev); overlap is never emitted between disjoint components',
                display_rule=None if mode == 'all' else f'all contacts plus the {K_DISPLAY} nearest components of each node; request edges=all for every pair')


def _part_relations(t, present):
    if t.get('rel_depth') is None: return dict(items=[], status='unavailable: no teacher relation arrays for this row')
    rd, oc, tc, at = (np.asarray(t[k]) for k in ('rel_depth', 'rel_occl', 'rel_touch', 'pair_attention')); items = []
    for a in range(8):
        for b in range(a + 1, 8):
            k, k2 = KPOS[(a, b)], KPOS[(b, a)]; both = a in present and b in present
            def lab(v, names): return names[int(v)] if 0 <= int(v) < len(names) else None
            items.append(dict(a=f'p3.{a}', b=f'p3.{b}', both_present=both, relative_depth=lab(rd[k], DEPTH_NAMES), occlusion=lab(oc[k], OCC_NAMES), touch=None if int(tc[k]) < 0 else bool(tc[k]),
                              attention_a_to_b=None if not np.isfinite(at[k]) else round(float(at[k]), 6), attention_b_to_a=None if not np.isfinite(at[k2]) else round(float(at[k2]), 6),
                              missing=None if int(rd[k]) >= 0 else 'unsupported: a part absent, depth tiers beyond rough or a non-finite part distance (the teacher rule); never a zero measurement'))
    return dict(items=items, provenance='frozen teacher rules (teacher_adapter.one_tensors): relative depth from MoGe-3 part distances (x 1.25 ratio, both parts in tiers <= rough); occlusion from depth boundary evidence; touch from part contact; attention = ViT-L layer-12 mean conditional patch attention (a model-internal association, not an explanation of the field model)')


def public(g):
    """The graph without the private arrays (features, label map, table) used by retrieval."""
    return {k: v for k, v in g.items() if not k.startswith('_')}


def retrieval_nodes(table, F, retained_cells, budget=24, min_cells=2):
    """Indexed nodes of the retrieval recipe: components with >= min_cells cells, the largest `budget` (ties: lower node index).
    Returns (index list, masses a_i (fractions of retained cells), centroids (k, 2), indexed mass A)."""
    sizes = np.array([len(c) for _, _, c in table]); cand = [i for i in np.argsort(-sizes, kind='stable') if sizes[i] >= min_cells][:budget]
    cand = sorted(cand, key=lambda i: (-sizes[i], i)); a = sizes[cand] / max(retained_cells, 1)
    cen = np.stack([POS[table[i][2]].mean(0) for i in cand]) if cand else np.zeros((0, 2))
    return cand, a.astype(np.float64), cen, float(a.sum())
