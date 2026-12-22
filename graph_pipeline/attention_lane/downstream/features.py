"""Node-number-invariant per-image / per-layer representations of the scene graphs (registration section 2).

Every family is a function of the multiset of parts, pairs and triples: heap ids are join keys only and never enter a
feature. Continuous values stay continuous; qualified bands are extra columns; unavailable evidence is an explicit unknown
share / count. Nothing here reads model weights; the detailed graph tables are left unchanged.
"""
import json
import numpy as np
import pandas as pd
from scipy import sparse
from contract import LAYERS, ROLES, BANDS, TIERS, HORIZON, ORIENT, G

N_ATOMS = 32768
CROP_PX2 = 518 * 518
EPS = 1e-12
DEFINITIONS = {}


def define(name, text):
    DEFINITIONS[name] = text
    return name


# ------------------------------------------------------------------------------------------------ parts
def part_table(nodes):
    """Derived per-part table (one row per image x layer x part). Keyed by heap_id for joins only."""
    n = nodes[nodes.exists].copy()
    p = pd.DataFrame({'global_index': n.global_index.to_numpy(), 'layer': n.layer.to_numpy(), 'heap_id': n.heap_id.to_numpy()})
    p['area'] = n.area_share.to_numpy(float)
    p['patches'] = n.patches.to_numpy(float)
    p['row'] = n.centroid_row.to_numpy(float) / (G - 1)
    p['col'] = n.centroid_col.to_numpy(float) / (G - 1)
    p['extent'] = ((n.row_max - n.row_min + 1) * (n.col_max - n.col_min + 1)).to_numpy(float) / (G * G)
    p['pieces'] = n.pieces.to_numpy(float)
    p['largest_piece'] = n.largest_piece_share.to_numpy(float)
    p['pieces_8c'] = n.pieces_8c.to_numpy(float)
    p['boundary_share'] = n.boundary_share.to_numpy(float)
    p['nonE_share'] = n.nonE_attention_share.to_numpy(float)
    d = n.dist_m.to_numpy(float)
    p['dist_m'] = d
    p['logd'] = np.where(np.isfinite(d) & (d > 0), np.log(np.where(np.isfinite(d) & (d > 0), d, 1.0)), np.nan)
    p['depth_valid'] = np.isfinite(d)
    p['logmad'] = n.logdepth_mad.to_numpy(float)
    p['logiqr'] = n.logdepth_iqr.to_numpy(float)
    p['valid_depth_share'] = n.valid_depth_share.to_numpy(float)
    p['normal_valid_share'] = n.normal_valid_share.to_numpy(float)
    p['tier'] = n.dist_tier.fillna('no_depth').astype(str).to_numpy()
    zone = n.distance_zone.astype(object).where(n.distance_zone.notna(), 'unknown').astype(str).to_numpy()
    p['band'] = zone
    hz = n.above_below_horizon.astype(object).where(n.above_below_horizon.notna(), 'unknown').astype(str).to_numpy()
    p['horizon'] = hz
    ori = n.surface_orientation.astype(object).where(n.surface_orientation.notna(), 'unknown').astype(str).to_numpy()
    p['orient'] = ori
    p['frame_camera_axes'] = (n.orientation_frame.astype(str) == 'camera axes (no reliable gravity)').to_numpy()
    gg = n.ground_geometry_m.to_numpy(float); gm = n.ground_moge_m.to_numpy(float)
    ok = np.isfinite(gg) & np.isfinite(gm) & (gg > 0) & (gm > 0)
    p['ground_abs_logdiff'] = np.where(ok, np.abs(np.log(np.where(ok, gg, 1)) - np.log(np.where(ok, gm, 1))), np.nan)
    for r in ROLES: p['mass_' + r] = n['mass_' + r].to_numpy(float)
    p['mass_total'] = p[['mass_' + r for r in ROLES]].sum(1)
    cls = np.stack([np.asarray(v, float) for v in n.cls_attention_heads])
    p['cls_mass'] = cls.mean(1)
    p['cls_head_sd'] = cls.std(1)
    p['head_dispersion_mean'] = n.head_dispersion_mean.to_numpy(float)
    rem = np.stack([np.stack([np.asarray(h, float) for h in v]) for v in n.cls_removed_heads])      # (n,16,2)
    p['cls_removed_cls'] = rem[:, :, 0].mean(1); p['cls_removed_registers'] = rem[:, :, 1].mean(1)
    prem = np.stack([np.stack([np.asarray(h, float) for h in v]) for v in n.patch_removed_heads])   # (n,16,2)
    p['patch_removed_cls'] = prem[:, :, 0].mean(1); p['patch_removed_registers'] = prem[:, :, 1].mean(1)
    p['all_atom_count'] = n.all_atom_count.to_numpy(float)
    return p


# ------------------------------------------------------------------------------------------------ composition
def composition_from_part_atoms(part_atoms, images, weighting='activation', layer=12):
    """Sparse (n_images x 32768) composition from the sparse part-atom store: the sum of the eight part rows of `layer`
    (activation, or overlap area / crop area), or presence; identical to `composition` on the exploded table."""
    idx, act, ov, cnt = part_atoms; pos = {int(g): i for i, g in enumerate(images)}
    rows = np.flatnonzero(idx[:, 1] == layer); img = np.array([pos.get(int(g), -1) for g in idx[rows, 0]]); ok = img >= 0
    S = sparse.csr_matrix((np.ones(int(ok.sum())), (img[ok], np.arange(len(rows))[ok])), shape=(len(images), len(rows)))
    M = act[rows] if weighting == 'activation' else (ov[rows] / CROP_PX2 if weighting == 'area' else act[rows])
    C = (S @ M).tocsr(); C.sum_duplicates()
    if weighting == 'presence': C.data[:] = 1.0
    return C


def part_composition_from_part_atoms(part_atoms, images=None, layer=None, max_rows=None, seed=0):
    """(matrix, keys) of activation per part from the sparse store; optionally restricted to a layer, to a set of images
    and to a random sample of parts (the city scale cannot hold every part x atom row in memory)."""
    idx, act, ov, cnt = part_atoms; m = idx[:, 1] >= 0
    if layer is not None: m &= idx[:, 1] == layer
    if images is not None: keep = set(int(g) for g in images); m &= np.array([int(g) in keep for g in idx[:, 0]])
    rows = np.flatnonzero(m)
    if max_rows and len(rows) > max_rows: rows = np.sort(np.random.default_rng(seed).choice(rows, max_rows, replace=False))
    keys = pd.DataFrame(idx[rows], columns=['global_index', 'layer', 'heap_id'])
    return act[rows].tocsr(), keys


def composition(atoms, images, weighting='activation', layer=12):
    """Sparse (n_images x 32768) composition. activation: sum of the parts' area-weighted activations (= the atom's mean
    activation over its firing cells under E support; layer-invariant, verified by `composition_layer_invariance`);
    presence: fired anywhere; area: firing extent covered by the support as a share of the crop area."""
    a = atoms[atoms.layer == layer]
    if weighting == 'activation': v = a.activation.to_numpy(float)
    elif weighting == 'area': v = a.overlap_area_px.to_numpy(float) / CROP_PX2
    elif weighting == 'presence': v = np.ones(len(a))
    else: raise ValueError(weighting)
    pos = {g: i for i, g in enumerate(images)}
    rows = a.global_index.map(pos).to_numpy()
    if np.isnan(rows.astype(float)).any(): raise ValueError('atom rows for unknown images')
    M = sparse.coo_matrix((v, (rows.astype(int), a.atom.to_numpy(int))), shape=(len(images), N_ATOMS)).tocsr()
    M.sum_duplicates()
    if weighting == 'presence': M.data[:] = 1.0
    return M


def composition_layer_invariance(atoms, images):
    """Max abs difference of the per-atom summed activation between layers (must be ~0)."""
    mats = [composition(atoms, images, 'activation', L) for L in LAYERS]
    return float(max(abs(mats[0] - m).max() if (mats[0] - m).nnz else 0.0 for m in mats[1:]))


def part_composition(atoms):
    """Sparse (n_parts x 32768) activation per part; returns (matrix, keys DataFrame global_index/layer/heap_id)."""
    keys = atoms[['global_index', 'layer', 'heap_id']].drop_duplicates().sort_values(['global_index', 'layer', 'heap_id']).reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(keys)
    rows = idx.get_indexer(pd.MultiIndex.from_frame(atoms[['global_index', 'layer', 'heap_id']]))
    M = sparse.coo_matrix((atoms.activation.to_numpy(float), (rows, atoms.atom.to_numpy(int))), shape=(len(keys), N_ATOMS)).tocsr()
    M.sum_duplicates()
    return M, keys


# ------------------------------------------------------------------------------------------------ helpers
def wmean(x, w):
    x = np.asarray(x, float); w = np.asarray(w, float); ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() and w[ok].sum() > 0 else np.nan


def wsd(x, w):
    m = wmean(x, w)
    if not np.isfinite(m): return np.nan
    x = np.asarray(x, float); w = np.asarray(w, float); ok = np.isfinite(x) & (w > 0)
    return float(np.sqrt(((x[ok] - m) ** 2 * w[ok]).sum() / w[ok].sum()))


def wcorr(x, y, w, min_n=3):
    x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float); ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    if ok.sum() < min_n: return np.nan
    x, y, w = x[ok], y[ok], w[ok]; mx, my = wmean(x, w), wmean(y, w)
    cov = (w * (x - mx) * (y - my)).sum(); vx = (w * (x - mx) ** 2).sum(); vy = (w * (y - my) ** 2).sum()
    return float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan


def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]; p = p / p.sum()
    return float(-(p * np.log(p)).sum()) if len(p) else np.nan


# ------------------------------------------------------------------------------------------------ B spatial
def spatial_features(parts):
    out = []
    for (gi, L), q in parts.groupby(['global_index', 'layer'], sort=True):
        w = q.area.to_numpy(float); W = w.sum(); wn = w / W
        f = dict(global_index=gi, layer=L)
        f['support_area_share'] = W
        f['n_parts'] = len(q)
        f['pos_row_mean'] = wmean(q.row, w); f['pos_row_sd'] = wsd(q.row, w)
        f['pos_col_mean'] = wmean(q.col, w); f['pos_col_sd'] = wsd(q.col, w)
        f['area_sd'] = float(np.std(w)); f['area_max_share'] = float(w.max() / W)
        f['extent_mean'] = wmean(q.extent, w); f['pieces_mean'] = wmean(q.pieces, w); f['pieces8_mean'] = wmean(q.pieces_8c, w)
        f['largest_piece_mean'] = wmean(q.largest_piece, w); f['boundary_share_mean'] = wmean(q.boundary_share, w)
        for b in BANDS: f['band_' + b] = float(wn[(q.band == b).to_numpy()].sum())
        for t in TIERS: f['tier_' + t] = float(wn[(q.tier == t).to_numpy()].sum())
        v = q.depth_valid.to_numpy(bool)
        f['depth_valid_parts'] = int(v.sum()); f['depth_valid_area'] = float(wn[v].sum())
        f['logd_mean'] = wmean(q.logd, w); f['logd_sd'] = wsd(q.logd, w)
        f['logd_range'] = float(q.logd[v].max() - q.logd[v].min()) if v.sum() >= 2 else np.nan
        f['logd_min'] = float(q.logd[v].min()) if v.any() else np.nan; f['logd_max'] = float(q.logd[v].max()) if v.any() else np.nan
        f['logmad_mean'] = wmean(q.logmad, w); f['logiqr_mean'] = wmean(q.logiqr, w)
        f['valid_depth_share_mean'] = wmean(q.valid_depth_share, w)
        f['corr_row_depth'] = wcorr(q.row, q.logd, w); f['corr_col_depth'] = wcorr(q.col, q.logd, w)
        f['corr_area_depth'] = wcorr(np.log(w), q.logd, w)
        for h in HORIZON: f['horizon_' + h] = float(wn[(q.horizon == h).to_numpy()].sum())
        for o in ORIENT: f['orient_' + o] = float(wn[(q.orient == o).to_numpy()].sum())
        f['frame_camera_axes'] = float(q.frame_camera_axes.any())
        f['ground_abs_logdiff_mean'] = wmean(q.ground_abs_logdiff, w)
        f['ground_pairs_available'] = int(np.isfinite(q.ground_abs_logdiff).sum())
        # content x position coupling by role mass (mass-weighted, so independent of which part carries it)
        Mt = q.mass_total.to_numpy(float).sum()
        for r in ROLES:
            m = q['mass_' + r].to_numpy(float); Mr = m.sum()
            f[f'role_{r}_share'] = float(Mr / Mt) if Mt > 0 else np.nan
            f[f'role_{r}_row'] = wmean(q.row, m); f[f'role_{r}_col'] = wmean(q.col, m)
            f[f'role_{r}_logd'] = wmean(q.logd, m)
            f[f'role_{r}_unknown_depth'] = float(m[~v].sum() / Mr) if Mr > 0 else np.nan
        out.append(f)
    return pd.DataFrame(out)


define('band_*', 'area share of the eight parts in the near (<24 m) / 30 m transition (24-37.5 m) / far (>37.5 m) / unknown depth bands; unknown is its own band')
define('logd_*', 'area-weighted statistics of log camera-to-part distance over parts with valid depth (>=50 % valid pixels)')
define('corr_row_depth', 'area-weighted correlation between normalized centroid row and log distance over valid parts (NaN below 3 valid parts)')
define('role_*_row/col/logd', 'mass-weighted mean image position / log distance of each atom-role mass: content x position coupling')
define('horizon_*, orient_*, tier_*', 'area shares by rendered-horizon relation, surface orientation class and depth reliability tier, unknown explicit')


# ------------------------------------------------------------------------------------------------ C relations
def relation_features(edges, relations, parts):
    P = parts.set_index(['global_index', 'layer', 'heap_id']).sort_index()
    out = []
    rel_groups = {k: v for k, v in relations.groupby(['global_index', 'layer'], sort=False)}
    for (gi, L), e in edges.groupby(['global_index', 'layer'], sort=True):
        e = e[e.both_exist]
        f = dict(global_index=gi, layer=L)
        n = len(e); f['pairs_existing'] = n
        ka = pd.MultiIndex.from_arrays([np.full(n, gi), np.full(n, L), e.node_a.to_numpy()]); kb = pd.MultiIndex.from_arrays([np.full(n, gi), np.full(n, L), e.node_b.to_numpy()])
        Pa = P.reindex(ka); Pb = P.reindex(kb)
        if Pa.area.isna().any() or Pb.area.isna().any(): raise ValueError('pair references a missing part')
        touch = e.touches.fillna(False).to_numpy(bool)
        f['touching_pairs'] = int(touch.sum()); f['touching_share'] = float(touch.mean()) if n else np.nan
        f['contact_8c_only_pairs'] = int(e.contact_8c_only.fillna(False).to_numpy(bool).sum())
        bl = e.shared_boundary_4c.fillna(0).to_numpy(float)
        f['boundary_length_total'] = float(bl.sum()); f['boundary_length_mean_touching'] = float(bl[touch].mean()) if touch.any() else np.nan
        sc = e.semantic_cos.to_numpy(float)
        f['semcos_mean'] = float(np.nanmean(sc)) if n else np.nan
        f['semcos_touching'] = float(np.nanmean(sc[touch])) if touch.any() else np.nan
        f['semcos_nontouching'] = float(np.nanmean(sc[~touch])) if (~touch).any() else np.nan
        f['semcos_touch_minus_nontouch'] = f['semcos_touching'] - f['semcos_nontouching'] if np.isfinite(f['semcos_touching']) and np.isfinite(f['semcos_nontouching']) else np.nan
        f['semcos_boundary_weighted'] = wmean(sc, bl)
        sa = e.shared_top_atoms.to_numpy(float); f['shared_top_atoms_mean'] = float(sa.mean()) if n else np.nan
        f['shared_atoms_mean'] = float(np.mean([len(x) for x in e.shared_atoms])) if n else np.nan
        # qualified depth order
        rd = e.relative_depth.astype(object)
        elig = rd.notna().to_numpy(); det = rd.isin(['a_nearer', 'b_nearer']).to_numpy()
        f['depth_order_eligible_pairs'] = int(elig.sum()); f['depth_order_unsupported_pairs'] = int((~elig).sum())
        f['depth_order_determined_pairs'] = int(det.sum()); f['depth_order_indeterminate_pairs'] = int((elig & ~det).sum())
        f['depth_order_determined_share'] = float(det.sum() / elig.sum()) if elig.any() else np.nan
        a_near = (rd == 'a_nearer').to_numpy(); b_near = (rd == 'b_nearer').to_numpy()
        a_above = e.a_above_b_in_image.to_numpy(bool); a_left = e.a_left_of_b.to_numpy(bool)
        lower_nearer = (a_near & ~a_above) | (b_near & a_above)
        f['lower_part_nearer_share'] = float(lower_nearer[det].mean()) if det.any() else np.nan
        left_nearer = (a_near & a_left) | (b_near & ~a_left)
        f['left_part_nearer_share'] = float(left_nearer[det].mean()) if det.any() else np.nan
        fb = e.front_behind.astype(object)
        f['front_behind_undetermined_pairs'] = int((fb == 'undetermined').sum())
        f['ground_contradiction_pairs'] = int((e.depth_reason.astype(str) == 'ground geometry contradicts depth order').sum())
        # occlusion
        br = e.boundary_relation.astype(object)
        f['boundary_evidence_pairs'] = int(br.notna().sum()); f['occlusion_boundary_pairs'] = int((br == 'occlusion_boundary').sum())
        oc = e.occludes.astype(object)
        f['occlusion_eligible_pairs'] = int(oc.notna().sum())
        f['occlusion_determined_pairs'] = int(oc.isin(['a_occludes_b', 'b_occludes_a']).sum())
        f['occlusion_none_pairs'] = int((oc == 'none').sum()); f['occlusion_undetermined_pairs'] = int((oc == 'undetermined').sum())
        f['occlusion_determined_share'] = float(f['occlusion_determined_pairs'] / f['occlusion_eligible_pairs']) if f['occlusion_eligible_pairs'] else np.nan
        f['occlusion_boundary_share_of_evidence'] = float(f['occlusion_boundary_pairs'] / f['boundary_evidence_pairs']) if f['boundary_evidence_pairs'] else np.nan
        # content x adjacency and content x depth-order coupling by role: mass-weighted
        ra = np.stack([Pa['mass_' + r].to_numpy(float) for r in ROLES], 1)
        rb = np.stack([Pb['mass_' + r].to_numpy(float) for r in ROLES], 1)
        Ma = ra.sum(1) + EPS; Mb = rb.sum(1) + EPS
        # boundary length between role r of a and role s of b (symmetric)
        RR = np.zeros((5, 5))
        for i in range(n):
            if bl[i] > 0: RR += bl[i] * (np.outer(ra[i] / Ma[i], rb[i] / Mb[i]) + np.outer(rb[i] / Mb[i], ra[i] / Ma[i])) / 2
        tot = RR.sum()
        for i, r in enumerate(ROLES):
            for j, s in enumerate(ROLES):
                if j >= i: f[f'rolepair_boundary_{r}_{s}'] = float(RR[i, j] + (RR[j, i] if j != i else 0)) / tot if tot > 0 else np.nan
        # nearer role: among determined pairs, mass of the nearer part by role minus mass of the farther part by role
        near_mass = np.zeros(5); far_mass = np.zeros(5)
        for i in range(n):
            if a_near[i]: near_mass += ra[i]; far_mass += rb[i]
            elif b_near[i]: near_mass += rb[i]; far_mass += ra[i]
        for k, r in enumerate(ROLES):
            f[f'role_{r}_nearer_minus_farther'] = float((near_mass[k] - far_mass[k]) / (near_mass.sum() + far_mass.sum())) if det.any() else np.nan
        # ternary
        t = rel_groups.get((gi, L))
        if t is not None and len(t):
            db = t.depth_between.astype(object); valid = db.notna().to_numpy()
            f['triples_total'] = int(len(t)); f['triples_depth_valid'] = int(valid.sum()); f['triples_depth_unsupported'] = int((~valid).sum())
            tv = db[valid].astype(bool).to_numpy()
            f['depth_between_share'] = float(tv.mean()) if valid.any() else np.nan
            res = t.image_line_residual.to_numpy(float)
            f['image_residual_between'] = float(np.nanmean(res[valid][tv])) if valid.any() and tv.any() else np.nan
            f['image_residual_not_between'] = float(np.nanmean(res[valid][~tv])) if valid.any() and (~tv).any() else np.nan
            f['image_residual_mean'] = float(np.nanmean(res)) if len(res) else np.nan
        out.append(f)
    return pd.DataFrame(out)


define('depth_order_*', 'qualified depth order under the x1.25 band on pairs with both depths valid and tiers <= rough; eligible / determined / indeterminate / unsupported counts are columns')
define('occlusion_*', 'occlusion requires qualified depth order AND four-neighbour boundary depth evidence; counts by evidence class are columns')
define('lower_part_nearer_share', 'among determined pairs, the share where the part lower in the image is nearer (ground-plane consistency)')
define('rolepair_boundary_*', 'shared boundary length between role masses of adjacent parts, mass-weighted, normalized to 1 (sparse role x role relation table)')
define('depth_between_share', 'share of triples with all three depths valid whose middle part lies strictly between the other two in depth (ordering only, not 3-D betweenness)')


# ------------------------------------------------------------------------------------------------ D attention
def attention_features(edges, parts):
    P = parts.set_index(['global_index', 'layer', 'heap_id']).sort_index()
    out = []
    for (gi, L), e in edges.groupby(['global_index', 'layer'], sort=True):
        e = e[e.both_exist]; q = P.loc[(gi, L)]
        ids = q.index.to_numpy(); pos = {h: i for i, h in enumerate(ids)}; k = len(ids)
        A = np.zeros((k, k))
        for r in e.itertuples():
            A[pos[r.node_a], pos[r.node_b]] = r.attention_a_to_b; A[pos[r.node_b], pos[r.node_a]] = r.attention_b_to_a
        nonE = q.nonE_share.to_numpy(float)
        self_share = np.clip(1.0 - nonE - A.sum(1), 0, 1)      # attention conservation: pp row sum + nonE = 1
        np.fill_diagonal(A, self_share)
        w = q.area.to_numpy(float); wn = w / w.sum()
        f = dict(global_index=gi, layer=L)
        f['self_share_area'] = float((wn * self_share).sum()); f['offdiag_mass_area'] = float((wn * (A.sum(1) - self_share)).sum())
        f['nonE_share_area'] = float((wn * nonE).sum())
        up = np.triu_indices(k, 1); s = A[up] + A.T[up]
        f['asymmetry'] = float(np.abs(A[up] - A.T[up]).sum() / s.sum()) if s.sum() > 0 else np.nan
        sd = np.r_[e.attention_a_to_b_head_sd.to_numpy(float), e.attention_b_to_a_head_sd.to_numpy(float)]
        f['head_sd_mean'] = float(np.nanmean(sd)); f['head_sd_max'] = float(np.nanmax(sd))
        rows = A / np.maximum(A.sum(1, keepdims=True), EPS)
        f['row_entropy_area'] = float((wn * np.array([entropy(r) for r in rows])).sum() / np.log(k))
        # attention x adjacency: observed share of off-diagonal mass on touching pairs vs area expectation
        touch = np.zeros((k, k), bool)
        for r in e.itertuples():
            if bool(r.touches): touch[pos[r.node_a], pos[r.node_b]] = touch[pos[r.node_b], pos[r.node_a]] = True
        off = A.copy(); np.fill_diagonal(off, 0)
        f['attn_on_touching_share'] = float(off[touch].sum() / off.sum()) if off.sum() > 0 else np.nan
        Wpair = np.outer(wn, wn); np.fill_diagonal(Wpair, 0)
        f['attn_on_touching_expected'] = float(Wpair[touch].sum() / Wpair.sum()) if Wpair.sum() > 0 else np.nan
        f['attn_touching_excess'] = f['attn_on_touching_share'] - f['attn_on_touching_expected']
        # attention x depth order (determined pairs only)
        near_to_far = far_to_near = 0.0
        for r in e.itertuples():
            a, b = pos[r.node_a], pos[r.node_b]
            if r.relative_depth == 'a_nearer': near_to_far += A[a, b]; far_to_near += A[b, a]
            elif r.relative_depth == 'b_nearer': near_to_far += A[b, a]; far_to_near += A[a, b]
        f['attn_near_to_far_share'] = float(near_to_far / (near_to_far + far_to_near)) if near_to_far + far_to_near > 0 else np.nan
        ld = q.logd.to_numpy(float); v = np.isfinite(ld)
        if v.sum() >= 2:
            recv = off[:, v].sum(0); f['attn_receiver_logd_minus_area'] = float((recv * ld[v]).sum() / recv.sum() - wmean(ld, w)) if recv.sum() > 0 else np.nan
        else: f['attn_receiver_logd_minus_area'] = np.nan
        # CLS
        c = q.cls_mass.to_numpy(float); cn = c / max(c.sum(), EPS)
        f['cls_entropy'] = float(entropy(cn) / np.log(k)); f['cls_max_share'] = float(cn.max())
        f['cls_head_sd_mean'] = float(q.cls_head_sd.mean())
        f['cls_minus_area_l1'] = float(np.abs(cn - wn).sum())
        for b in BANDS: f['cls_band_' + b] = float(cn[(q.band == b).to_numpy()].sum())
        Mt = q.mass_total.to_numpy(float)
        for r in ROLES:
            m = q['mass_' + r].to_numpy(float)
            f[f'cls_role_{r}'] = float((cn * m).sum() / max((cn * Mt).sum(), EPS))
            f[f'cls_role_{r}_minus_area'] = f[f'cls_role_{r}'] - float((wn * m).sum() / max((wn * Mt).sum(), EPS))
        f['cls_removed_cls'] = float(q.cls_removed_cls.mean()); f['cls_removed_registers'] = float(q.cls_removed_registers.mean())
        f['patch_removed_cls'] = float((wn * q.patch_removed_cls).sum()); f['patch_removed_registers'] = float((wn * q.patch_removed_registers).sum())
        f['pp_head_dispersion_mean'] = float((wn * q.head_dispersion_mean).sum())
        f['cls_on_depth_valid'] = float(cn[q.depth_valid.to_numpy(bool)].sum())
        out.append(f)
    return pd.DataFrame(out)


define('asymmetry', 'sum |a->b - b->a| / sum (a->b + b->a) over the 28 unordered pairs of directed part-to-part attention (head means)')
define('attn_touching_excess', 'share of off-diagonal attention mass on touching pairs minus the area-product expectation')
define('attn_near_to_far_share', 'among pairs with qualified depth order, attention from the nearer to the farther part as a share of both directions')
define('cls_role_*', 'CLS attention mass-weighted role composition of the parts (what the CLS mass rests on), minus the area-weighted composition')


# ------------------------------------------------------------------------------------------------ finer-than-node diagnostics (Q3)
def cell_band_shares(store, images, part_labels_layers=LAYERS):
    """From the store's 33x33 cell depth medians: band shares at cell level (finer than parts), the share of cell
    log-depth variance explained by part membership per layer, and part-level reconstruction of the cell band shares."""
    rows = []
    for gi in images:
        z = store[gi]; cd = np.asarray(z['cell_depth'], float).ravel()
        fin = np.isfinite(cd) & (cd > 0)
        f = dict(global_index=gi, cells_total=int(cd.size), cells_depth_valid=int(fin.sum()))
        f['cell_band_near'] = float(((cd < 24) & fin).sum() / cd.size); f['cell_band_30m_transition'] = float(((cd >= 24) & (cd <= 37.5) & fin).sum() / cd.size)
        f['cell_band_far'] = float(((cd > 37.5) & fin).sum() / cd.size); f['cell_band_unknown'] = float((~fin).sum() / cd.size)
        ld = np.log(np.where(fin, cd, 1.0))
        for li, L in enumerate(part_labels_layers):
            lab = np.asarray(z['labels'][li]).astype(int)
            ok = fin & (lab != 255)
            if ok.sum() < 4: f[f'part_r2_logd_L{L}'] = np.nan; continue
            tot = ((ld[ok] - ld[ok].mean()) ** 2).sum(); within = 0.0
            for j in np.unique(lab[ok]):
                m = ok & (lab == j); within += ((ld[m] - ld[m].mean()) ** 2).sum()
            f[f'part_r2_logd_L{L}'] = float(1 - within / tot) if tot > 0 else np.nan
        # content-free eight-region baselines: fixed 2 x 4 and 4 x 2 grids of the 33 x 33 cells
        rr = np.arange(G * G) // G; cc = np.arange(G * G) % G
        for name, grid in (('grid2x4', (rr * 2 // G) * 4 + (cc * 4 // G)), ('grid4x2', (rr * 4 // G) * 2 + (cc * 2 // G))):
            ok = fin; tot = ((ld[ok] - ld[ok].mean()) ** 2).sum(); within = 0.0
            for j in np.unique(grid[ok]):
                m = ok & (grid == j); within += ((ld[m] - ld[m].mean()) ** 2).sum()
            f[f'{name}_r2_logd'] = float(1 - within / tot) if tot > 0 else np.nan
        rows.append(f)
    return pd.DataFrame(rows)


define('part_r2_logd_L*', 'share of the variance of cell-level log depth (33x33 medians) explained by the eight-part membership at each layer; grid2x4_r2_logd / grid4x2_r2_logd = the same for fixed content-free eight-region grids')


# ------------------------------------------------------------------------------------------------ assembly
def build_all(tables, store=None, part_rows_max=None):
    parts = part_table(tables['nodes'])
    images = np.array(sorted(tables['scenes'].loc[tables['scenes'].status == 'ok', 'global_index'].astype(int)))
    if 'part_atoms' in tables:
        pa = tables['part_atoms']; comp = {w: composition_from_part_atoms(pa, images, w) for w in ('activation', 'presence', 'area')}
        pc, pkeys = part_composition_from_part_atoms(pa, max_rows=part_rows_max)
        mats = [composition_from_part_atoms(pa, images, 'activation', L) for L in LAYERS]
        inv = float(max(abs(mats[0] - m).max() if (mats[0] - m).nnz else 0.0 for m in mats[1:]))
    else:
        comp = {w: composition(tables['atoms'], images, w) for w in ('activation', 'presence', 'area')}
        pc, pkeys = part_composition(tables['atoms']); inv = composition_layer_invariance(tables['atoms'], images)
    F = dict(images=images, parts=parts, composition=comp, part_composition=(pc, pkeys),
             spatial=spatial_features(parts), relations=relation_features(tables['edges'], tables['relations'], parts),
             attention=attention_features(tables['edges'], parts),
             layer_invariance_max_abs=inv)
    if store is not None: F['cells'] = cell_band_shares(store, images)
    return F


def family_columns(df):
    return [c for c in df.columns if c not in ('global_index', 'layer')]


def combine_layers(df, layers=LAYERS):
    """One row per image: the per-layer feature rows concatenated with a layer suffix (image identity preserved)."""
    pieces = []
    for L in layers:
        d = df[df.layer == L].drop(columns='layer').set_index('global_index'); d.columns = [f'{c}@L{L}' for c in d.columns]; pieces.append(d)
    return pd.concat(pieces, axis=1).reset_index()


def layer_redundancy(df, layers=LAYERS):
    """Correlation of each feature between layers (pairwise, over images)."""
    rows = []
    cols = family_columns(df)
    for c in cols:
        for i, La in enumerate(layers):
            for Lb in layers[i + 1:]:
                a = df[df.layer == La].set_index('global_index')[c]; b = df[df.layer == Lb].set_index('global_index')[c]
                j = pd.concat([a, b], axis=1, join='inner').dropna()
                r = float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]) if len(j) >= 5 and j.iloc[:, 0].std() > 0 and j.iloc[:, 1].std() > 0 else np.nan
                rows.append(dict(feature=c, layer_a=La, layer_b=Lb, r=r, n=len(j)))
    return pd.DataFrame(rows)
