"""Evaluation of the multiscale field (recipe s.4): descriptive fidelity and held-out persistence are separate outputs.

Per scored row (held-out complete captures; nothing of theirs entered atoms, references, nodes, fit or stop statistics), in the native
fixed measurement space: energy score on the 2 x 2 band configuration (es_bands, the joint content-arrangement target) and on the image mean
(es_image), presence and supported co-occurrence Brier, exchangeable ensemble ranks (calibration) and the effective number of atoms, for
every learned variant, every reference rung (metric radii, k nearest captures), the restricted-context references (other capture campaigns,
other providers), the within-source coordinate-reassignment controls, the geography-blind laws and, on identical rows, the existing
coordinate heads of campaign 2 (their saved per-row scores). Intervals: block bootstrap over 500 m blocks with capture weights, as in
campaign 2. Strata are COLUMNS (provider, support, other-campaign support, rarity, distinctiveness), never filters.

Area level, per metric rung, on overlapping lattice neighbourhoods holding >= 2 scored and >= 2 fit captures:
  persistence   unbiased energy distances ED(held-out sample, fit sample), ED(held-out, field aggregate at the held-out locations),
                ED(held-out, geography-blind law); persistence share = 1 - mean ED(., reference) / mean ED(., blind)
  contrasts     node-pair contrasts ED(A, B) from fit captures, from held-out captures and from the field; their rank correlation and
                the configuration variogram (mean contrast by separation) - between-place structure and its variation across distance
Every number is computed, printed and written before any reading is made."""
import json, time
import numpy as np, torch
from .scores import es_mixture, energy_distance, energy_distance_clustered, within_clustered, presence_brier_mix, cooccurrence_brier_mix, sample_atoms
from .spatial import CaptureIndex, lattice_nodes, sample_members


def bb(values, blocks, weights, n=400, seed=0):
    import biel_field.evaluate as BE
    return BE.block_bootstrap(values, blocks, n=n, seed=seed, weights=weights)


@torch.no_grad()
def law_rows(pi, d_b, d_i, Dpp_b, Dpp_i, atom_bands, atom_img, y_bands, y_img, P_atoms=None, pres_packed=None, V=None, Q_atoms=None, t2=None, S=32, seed=0, device='cpu', batch=1024):
    """Per-row panel of a prototype mixture law pi (n, M) (numpy float32). d_* (n, M) distances of the rows to the atoms; atom_* (M, D)
    atom vectors; y_* (n, D) the rows' targets; P_atoms (M, V) / Q_atoms (M, npairs) float presence; pres (n, V) bool; t2 (n, npairs) bool."""
    import biel_field.evaluate as BE
    dev = torch.device(device); n = len(pi); out = {k: np.full(n, np.nan, np.float32) for k in ('es_bands', 'es_image', 'presence_brier', 'cooccurrence_brier', 'eff_atoms')}
    out['rank_image'] = np.zeros(n, np.int16); out['rank_bands'] = np.zeros(n, np.int16); g = torch.Generator().manual_seed(seed)
    Db, Di = torch.as_tensor(Dpp_b, dtype=torch.float32).to(dev), torch.as_tensor(Dpp_i, dtype=torch.float32).to(dev); Ab = torch.from_numpy(np.asarray(atom_bands, np.float32)); Ai = torch.from_numpy(np.asarray(atom_img, np.float32))
    Pa = torch.from_numpy(np.asarray(P_atoms, np.float32)).to(dev) if P_atoms is not None else None; Qa = torch.from_numpy(np.asarray(Q_atoms, np.float32)).to(dev) if Q_atoms is not None else None
    for s in range(0, n, batch):
        sl = slice(s, s + batch); p = torch.from_numpy(np.asarray(pi[sl], np.float32)).to(dev)
        out['es_bands'][sl] = es_mixture(p, torch.from_numpy(np.asarray(d_b[sl], np.float32)).to(dev), Db).cpu().numpy(); out['es_image'][sl] = es_mixture(p, torch.from_numpy(np.asarray(d_i[sl], np.float32)).to(dev), Di).cpu().numpy()
        out['eff_atoms'][sl] = (1.0 / (p ** 2).sum(-1)).cpu().numpy()
        if Pa is not None: out['presence_brier'][sl] = presence_brier_mix(p, Pa, torch.from_numpy(unpack(pres_packed[sl], V)).to(dev)).cpu().numpy()
        if Qa is not None: out['cooccurrence_brier'][sl] = cooccurrence_brier_mix(p, Qa, torch.from_numpy(np.asarray(t2[sl])).to(dev)).cpu().numpy()
        idx = sample_atoms(p.cpu(), S, g)
        r_i, _ = BE.ensemble_rank(Ai[idx], torch.from_numpy(np.asarray(y_img[sl], np.float32)), g); r_b, _ = BE.ensemble_rank(Ab[idx], torch.from_numpy(np.asarray(y_bands[sl], np.float32)), g)
        out['rank_image'][sl] = r_i.numpy(); out['rank_bands'][sl] = r_b.numpy()
    return out


def pairs_targets(presence_packed, V, pairs):
    """(n, npairs) bool joint presence of each supported pair, from packed presence bits, without unpacking the full vocabulary."""
    a, b = pairs[:, 0], pairs[:, 1]; byte_a, bit_a = a // 8, 7 - (a % 8); byte_b, bit_b = b // 8, 7 - (b % 8)
    pa = (presence_packed[:, byte_a] >> bit_a) & 1; pb = (presence_packed[:, byte_b] >> bit_b) & 1; return (pa & pb).astype(bool)


def unpack(presence_packed, V):
    import biel_field.targets as BT
    return BT.unpack_bits(presence_packed, V)


@torch.no_grad()
def area_level(T, fit_idx, sc_idx, r, footprint, pis, pos_in_scored, d_sc_b, Dpp_b, blind_name, cap=32, max_nodes=2000, max_pairs=4000, seed=0, device='cpu', nearest_atom_fit=None, pos_in_fit=None, row_laws=None, certification=None):
    """Persistence and contrasts on overlapping lattice nodes of radius r with >= 2 held-out and >= 2 fit captures. pis: {law name: (n_scored, M)}.
    Returns (rung summary dict, node table dict of arrays)."""
    g = np.random.default_rng(seed); dev = torch.device(device); Fi = CaptureIndex(T.coords, T.capture, fit_idx, T.campaign, T.provider); Si = CaptureIndex(T.coords, T.capture, sc_idx, T.campaign, T.provider)
    centres, smembers, rep = lattice_nodes(Si, r, footprint, min_captures=2); fm = Fi.tree.query_ball_point(centres, r, return_sorted=True); keep = np.flatnonzero(np.array([len(x) for x in fm]) >= 2)
    if len(keep) > max_nodes: keep = np.sort(g.choice(keep, max_nodes, replace=False))
    row_laws = row_laws or {}; Db = torch.as_tensor(Dpp_b, dtype=torch.float32).to(dev); recs = {k: [] for k in ['ed_fit'] + (['ed_fit_quantised'] if nearest_atom_fit is not None else []) + [f'ed_{n}' for n in pis] + [f'ed_{n}' for n in row_laws] + ['centre_e', 'centre_n', 'held_captures', 'fit_captures']}; samples = []
    for j in keep:
        rs, ws = sample_members(Si, smembers[j], cap, g); rf, wf = sample_members(Fi, np.asarray(fm[j], np.int64), cap, g)
        Ys = torch.from_numpy(T.bands(rs)).to(dev); Yf = torch.from_numpy(T.bands(rf)).to(dev); ws_t = torch.from_numpy(ws.astype(np.float32)).to(dev); wf_t = torch.from_numpy(wf.astype(np.float32)).to(dev)
        cs_t = torch.from_numpy(T.capture[rs]).to(dev); cf_t = torch.from_numpy(T.capture[rf]).to(dev)
        recs['ed_fit'].append(float(energy_distance_clustered(Ys, ws_t, cs_t, Yf, wf_t, cf_t))); within = float(within_clustered(Ys, ws_t, cs_t))   # capture-level: pairs of different captures
        p = pos_in_scored[rs]; dm = torch.from_numpy(np.asarray(d_sc_b[p], np.float32)).to(dev); off = (cs_t[:, None] != cs_t[None, :]).float(); Wo = ws_t[:, None] * ws_t[None] * off; Wo = Wo / Wo.sum()
        if nearest_atom_fit is not None:   # the fit sample snapped to its nearest atoms: the same discrete support as the field (quantisation floor); independent of the held-out positions
            piQ = torch.zeros(Db.shape[0], device=dev); piQ.index_add_(0, torch.from_numpy(nearest_atom_fit[pos_in_fit[rf]]).to(dev), wf_t); recs['ed_fit_quantised'].append(float(2 * (ws_t * (dm @ piQ)).sum() - piQ @ Db @ piQ - within))
        for name, pi in pis.items():
            # the field's laws AT the held-out positions: compare the law at member s with photographs of OTHER captures t only (and laws of different
            # members with each other); pairing a photograph with the law at its own position would bias the energy distance downwards (Var-type term)
            P = torch.from_numpy(np.asarray(pi[p], np.float32)).to(dev); cross = (Wo * (P @ dm.T)).sum(); pair = (Wo * (P @ Db @ P.T)).sum()
            recs[f'ed_{name}'].append(float(2 * cross - pair - within))
        for name, fn in row_laws.items():   # neighbour-field laws over real fit rows: per member capture, draws from its law; off-diagonal member pairs only
            Xs, cx = fn(rs, ws); recs[f'ed_{name}'].append(_ed_member_laws_vs_sample(T, Xs, cx, rs, ws_t, cs_t, Ys, within, dev))
        recs['centre_e'].append(centres[j, 0]); recs['centre_n'].append(centres[j, 1]); recs['held_captures'].append(len(smembers[j])); recs['fit_captures'].append(len(fm[j])); samples.append((rs, ws, rf, wf))
    nodes = {k: np.asarray(v) for k, v in recs.items()}; n = len(keep); out = dict(radius_m=float(r), nodes=int(n), lattice=rep)
    if n == 0: out['status'] = 'no node with >= 2 held-out and >= 2 fit captures'; return out, nodes
    blind = nodes[f'ed_{blind_name}'] if blind_name in pis else None
    from .blocks import labelled_interval   # review F3 (r3): certified dependence-aware interval, or withheld; descriptive means always
    nxy = np.stack([nodes['centre_e'], nodes['centre_n']], 1)
    out['persistence'] = {k: labelled_interval(nodes[k], nxy, r, footprint, certification, seed=seed + 7) for k in recs if k.startswith('ed_')}
    if blind is not None:
        for k in recs:
            if k.startswith('ed_') and k != f'ed_{blind_name}': out['persistence'][k]['share_vs_blind_descriptive'] = float(1 - np.nanmean(nodes[k]) / max(np.nanmean(blind), 1e-12))
    # contrasts: half random node pairs, half nearest-neighbour node pairs (short separations)
    if n >= 3:
        from scipy.spatial import cKDTree
        xy = np.stack([nodes['centre_e'], nodes['centre_n']], 1); kt = cKDTree(xy); _, nnb = kt.query(xy, k=2); pa = np.stack([np.arange(n), nnb[:, 1]], 1)
        pr = np.stack([g.integers(0, n, max_pairs), g.integers(0, n, max_pairs)], 1); pr = pr[pr[:, 0] != pr[:, 1]]; pairs = np.unique(np.sort(np.concatenate([pa, pr]), 1), axis=0)
        if len(pairs) > max_pairs: pairs = pairs[g.choice(len(pairs), max_pairs, replace=False)]
        C = {k: [] for k in ['fit', 'held'] + list(pis) + list(row_laws)}; sep = []
        def disjoint(ra, wa, rb, wb):   # remove from b the captures already in a (overlapping neighbourhoods share photographs; shared rows bias the energy distance downwards)
            keep = ~np.isin(T.capture[rb], T.capture[ra]); return rb[keep], (wb[keep] / wb[keep].sum()) if keep.any() else wb[keep]
        def ed(ra, wa, rb, wb): return float(energy_distance_clustered(torch.from_numpy(T.bands(ra)).to(dev), torch.from_numpy(wa.astype(np.float32)).to(dev), torch.from_numpy(T.capture[ra]).to(dev),
                                                                       torch.from_numpy(T.bands(rb)).to(dev), torch.from_numpy(wb.astype(np.float32)).to(dev), torch.from_numpy(T.capture[rb]).to(dev)))
        for a, b in pairs:
            ra, wa, fa, wfa = samples[a]; rb, wb, fb, wfb = samples[b]; rb, wb = disjoint(ra, wa, rb, wb); fb, wfb = disjoint(fa, wfa, fb, wfb)
            if len(np.unique(T.capture[rb])) < 2 or len(np.unique(T.capture[fb])) < 2: continue   # a single remaining capture has no capture-level dispersion
            C['held'].append(ed(ra, wa, rb, wb)); C['fit'].append(ed(fa, wfa, fb, wfb))
            for name, fn in row_laws.items():
                Xa, ca = fn(ra, wa); Xb, cb = fn(rb, wb); C[name].append(_ed_member_laws_pair(Xa, ca, ra, wa, Xb, cb, rb, wb, T, dev))
            for name, pi in pis.items():   # the field's laws at the SAME (disjoint) held-out member positions; within-node terms over different captures only
                C[name].append(_ed_mixtures_pair(pi, pos_in_scored, ra, wa, rb, wb, T, Db, dev))
            sep.append(float(np.linalg.norm(xy[a] - xy[b])))
        C = {k: np.asarray(v) for k, v in C.items()}; sep = np.asarray(sep)
        from scipy.stats import spearmanr
        out['contrasts'] = dict(pairs=int(len(sep)), note='DESCRIPTIVE: node-pair contrasts on DISJOINT capture sets (shared captures removed from the second node); rank correlations carry no interval (pairs share nodes)', spearman_held_vs_fit=float(spearmanr(C['held'], C['fit']).correlation), **{f'spearman_held_vs_{k}': float(spearmanr(C['held'], C[k]).correlation) for k in list(pis) + list(row_laws)},
                                mean=dict({k: float(v.mean()) for k, v in C.items()}))
        edges = np.unique(np.quantile(sep, np.linspace(0, 1, 7))); vg = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (sep >= lo) & (sep <= hi); vg.append(dict(sep_m=[float(lo), float(hi)], pairs=int(m.sum()), **{k: float(v[m].mean()) for k, v in C.items()}))
        out['variogram'] = vg
    return out, nodes


def _law_sample(T, rows, w, g, cap=1500):
    if len(rows) <= cap: return rows, w, False
    pick = g.choice(len(rows), cap, replace=True, p=w); return rows[pick], np.full(cap, 1.0 / cap), True


@torch.no_grad()
def _ed_law_vs_sample(T, lr, lw, Ys, ws_t, within_s, g, dev):
    """ED between a discrete law over real fit rows (lr, lw) and a held-out capture-clustered sample (Ys, ws): cross term exact over the law's
    rows; the law's pair term exact (or from weighted draws with replacement, U-statistic over draws: unbiased for the law's own V-statistic)."""
    X = torch.from_numpy(T.bands(lr)).to(dev); w = torch.from_numpy(lw.astype(np.float32)).to(dev); cross = (w[:, None] * ws_t[None] * torch.cdist(X, Ys)).sum()
    sr, sw, sampled = _law_sample(T, lr, lw, g); Xs = torch.from_numpy(T.bands(sr)).to(dev); W = torch.from_numpy(sw.astype(np.float32)).to(dev); Dx = torch.cdist(Xs, Xs)
    pair = (W[:, None] * W[None] * Dx).sum() / ((1 - (W ** 2).sum()) if sampled else 1.0); return float(2 * cross - pair - within_s)


@torch.no_grad()
def _ed_law_law(T, la, wa, lb, wb, g, dev):
    sa, swa, xa = _law_sample(T, la, wa, g); sb, swb, xb = _law_sample(T, lb, wb, g); A = torch.from_numpy(T.bands(sa)).to(dev); B = torch.from_numpy(T.bands(sb)).to(dev)
    Wa = torch.from_numpy(swa.astype(np.float32)).to(dev); Wb = torch.from_numpy(swb.astype(np.float32)).to(dev); cross = (Wa[:, None] * Wb[None] * torch.cdist(A, B)).sum()
    pa = (Wa[:, None] * Wa[None] * torch.cdist(A, A)).sum() / ((1 - (Wa ** 2).sum()) if xa else 1.0); pb = (Wb[:, None] * Wb[None] * torch.cdist(B, B)).sum() / ((1 - (Wb ** 2).sum()) if xb else 1.0)
    return float(2 * cross - pa - pb)


def _offw(c, w):
    off = (c[:, None] != c[None, :]).float(); W = w[:, None] * w[None] * off; return W / W.sum().clamp(min=1e-12)


@torch.no_grad()
def _ed_mixtures_pair(pi, pos, ra, wa, rb, wb, T, Db, dev):
    """ED between two nodes' field laws (atom mixtures at their held-out member positions): cross over all member pairs (the nodes are
    disjoint), within-node pair terms over members of DIFFERENT captures (consistent with the capture-clustered held-out contrast)."""
    Pa = torch.from_numpy(np.asarray(pi[pos[ra]], np.float32)).to(dev); Pb = torch.from_numpy(np.asarray(pi[pos[rb]], np.float32)).to(dev); wa_t = torch.from_numpy(wa.astype(np.float32)).to(dev); wb_t = torch.from_numpy(wb.astype(np.float32)).to(dev)
    cross = (wa_t[:, None] * wb_t[None] * (Pa @ Db @ Pb.T)).sum(); ca = torch.from_numpy(T.capture[ra]).to(dev); cb = torch.from_numpy(T.capture[rb]).to(dev)
    return float(2 * cross - (_offw(ca, wa_t) * (Pa @ Db @ Pa.T)).sum() - (_offw(cb, wb_t) * (Pb @ Db @ Pb.T)).sum())


@torch.no_grad()
def _ed_member_laws_vs_sample(T, Xs, cx, rs, ws_t, cs_t, Ys, within, dev):
    """Xs (n_members, m, D) draws from each held-out member capture's law, cx (n_members,) their capture ids. Cross term: law of member capture
    a vs held-out views of OTHER captures; pair term: draws of different member captures. Unbiased for the capture-level ED of a model that is
    the true conditional law (tested)."""
    Xs = Xs.to(dev); n, m, D = Xs.shape; cxa = torch.from_numpy(cx).to(dev); wcap = {}
    for c, w in zip(T.capture[rs].tolist(), ws_t.tolist()): wcap[c] = wcap.get(c, 0.0) + w
    wl = torch.tensor([wcap[int(c)] for c in cx], dtype=torch.float32, device=dev); wl = wl / wl.sum()
    dc = torch.cdist(Xs.reshape(-1, D), Ys).reshape(n, m, -1).mean(1); mo = (cxa[:, None] != cs_t[None, :]).float(); Wc = wl[:, None] * ws_t[None] * mo; cross = (Wc * dc).sum() / Wc.sum().clamp(min=1e-12)
    dp = torch.cdist(Xs.reshape(-1, D), Xs.reshape(-1, D)).reshape(n, m, n, m).mean((1, 3)); Wp = _offw(cxa, wl); pair = (Wp * dp).sum()
    return float(2 * cross - pair - within)


@torch.no_grad()
def _ed_member_laws_pair(Xa, ca, ra, wa, Xb, cb, rb, wb, T, dev):
    """ED between two nodes' neighbour-field laws from per-member-capture draws (cross over all member pairs; within over different captures)."""
    def lw(cx, rows, w):
        d = {}
        for c, ww in zip(T.capture[rows].tolist(), w.tolist()): d[c] = d.get(c, 0.0) + ww
        v = torch.tensor([d[int(c)] for c in cx], dtype=torch.float32, device=dev); return v / v.sum()
    Xa, Xb = Xa.to(dev), Xb.to(dev); na, m, D = Xa.shape; nb = Xb.shape[0]; wla, wlb = lw(ca, ra, wa), lw(cb, rb, wb)
    dab = torch.cdist(Xa.reshape(-1, D), Xb.reshape(-1, D)).reshape(na, m, nb, m).mean((1, 3)); cross = (wla[:, None] * wlb[None] * dab).sum()
    daa = torch.cdist(Xa.reshape(-1, D), Xa.reshape(-1, D)).reshape(na, m, na, m).mean((1, 3)); dbb = torch.cdist(Xb.reshape(-1, D), Xb.reshape(-1, D)).reshape(nb, m, nb, m).mean((1, 3))
    return float(2 * cross - (_offw(torch.from_numpy(ca).to(dev), wla) * daa).sum() - (_offw(torch.from_numpy(cb).to(dev), wlb) * dbb).sum())



@torch.no_grad()
def es_mixture_space(pi, Y_sc, A, device='cpu', batch=4096):
    """Energy score of an atom-mixture law (weights pi (n, M) over atoms with vectors A (M, d)) for observations Y_sc (n, d) in any fixed
    measurement space (used for the relation-profile space, review F5): sum_m pi_m |y - a_m| - 1/2 sum_mm' pi_m pi_m' |a_m - a_m'|."""
    dev = torch.device(device); A_t = torch.from_numpy(np.asarray(A, np.float32)).to(dev); Dpp = torch.cdist(A_t, A_t); out = np.empty(len(Y_sc), np.float32)
    for s in range(0, len(Y_sc), batch):
        p = torch.from_numpy(np.asarray(pi[s:s + batch], np.float32)).to(dev); y = torch.from_numpy(np.asarray(Y_sc[s:s + batch], np.float32)).to(dev)
        out[s:s + batch] = ((p * torch.cdist(y, A_t)).sum(-1) - 0.5 * ((p @ Dpp) * p).sum(-1)).cpu().numpy()
    return out


def _law_key(v, space):
    if space == 'img': return v.get('es_img', v.get('es_image'))
    return v.get(f'es_{space}')


def matched_cells(laws, comparisons, dist_bin, prov_match, blocks, w, B, seed, edges, min_rows=200, min_blocks=20):
    """Review F1: paired differences a - b per cell of (distance to the nearest fit capture bin) x (nearest fit capture shares the provider).
    A cell with >= min_rows rows and >= min_blocks 500 m blocks gets the row-block bootstrap interval; smaller cells report the descriptive
    capture-weighted mean only. comparisons: list of [a, b] law names; spaces bands / img / rel where both laws carry them."""
    out = dict(edges_m=list(edges), cells={}, note='cell = (nearest fit capture distance bin, provider match); intervals: 500 m row-block bootstrap where the cell holds enough rows and blocks, otherwise descriptive')
    for a, b in comparisons:
        if a not in laws or b not in laws: continue
        for sp in ('bands', 'img', 'rel'):
            va, vb = _law_key(laws[a], sp), _law_key(laws[b], sp)
            if va is None or vb is None: continue
            dlt = va - vb; rec = {}
            for db in np.unique(dist_bin):
                for pm in (0, 1):
                    m = (dist_bin == db) & (prov_match == pm) & np.isfinite(dlt)
                    if not m.any(): continue
                    nb_ = int(len(np.unique(blocks[m]))); cell = dict(rows=int(m.sum()), blocks=nb_, mean=float(np.sum(dlt[m] * w[m]) / np.sum(w[m])))
                    if m.sum() >= min_rows and nb_ >= min_blocks: cell['interval'] = bb(dlt[m], blocks[m], w[m], B, seed)
                    rec[f'd{int(db)}_p{pm}'] = cell
            out['cells'][f'{a}_minus_{b}__{sp}'] = rec
    return out


def matched_across(rows_a, rows_b, comparisons, edges):
    """Review F1 cross-protocol comparison (descriptive): for each comparison, the capture-weighted mean difference per cell (distance bin x
    provider match) in protocols A and B, A's overall mean re-weighted to B's cell shares (direct standardisation), and B's own mean. Shows
    whether a gap between, e.g., capture folds (A) and campaign folds (B) survives matching on distance to the nearest fit capture and provider."""
    def cells(R, a, b, sp):
        ka = f'{a}__es_{sp}' if f'{a}__es_{sp}' in R else (f'{a}__es_image' if sp == 'img' and f'{a}__es_image' in R else None)
        kb = f'{b}__es_{sp}' if f'{b}__es_{sp}' in R else (f'{b}__es_image' if sp == 'img' and f'{b}__es_image' in R else None)
        if ka is None or kb is None: return None
        d = R[ka] - R[kb]; w = R['weight']; db = np.digitize(R['covariate__nearest_fit_m'], edges); pm = R['covariate__nearest_provider_match']; o = {}
        for x in np.unique(db):
            for p in (0, 1):
                m = (db == x) & (pm == p) & np.isfinite(d)
                if m.any(): o[(int(x), p)] = (float(np.sum(d[m] * w[m]) / np.sum(w[m])), float(np.sum(w[m])), int(m.sum()))
        return o
    out = {}
    for a, b in comparisons:
        for sp in ('bands', 'img', 'rel'):
            ca, cb = cells(rows_a, a, b, sp), cells(rows_b, a, b, sp)
            if not ca or not cb: continue
            shared = sorted(set(ca) & set(cb)); wb = np.array([cb[c][1] for c in shared]); wb = wb / wb.sum() if wb.sum() else wb
            out[f'{a}_minus_{b}__{sp}'] = dict(A_raw=float(sum(v[0] * v[1] for v in ca.values()) / sum(v[1] for v in ca.values())), B_raw=float(sum(v[0] * v[1] for v in cb.values()) / sum(v[1] for v in cb.values())),
                                               A_standardised_to_B=float(sum(ca[c][0] * x for c, x in zip(shared, wb))), B_on_shared_cells=float(sum(cb[c][0] * x for c, x in zip(shared, wb))),
                                               cells={f'd{c[0]}_p{c[1]}': dict(A=ca[c][0], A_rows=ca[c][2], B=cb[c][0], B_rows=cb[c][2]) for c in shared},
                                               B_weight_outside_shared=float(1 - sum(cb[c][1] for c in shared) / sum(v[1] for v in cb.values())))
    return out
