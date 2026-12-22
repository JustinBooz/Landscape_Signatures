"""Fixed-target panel (engineering generation 2026-10-16, WP4): targets derived from the teacher arrays of a row, fixed independently of
any candidate fit, in the bound measurement space of `evaluate` (Q = 64 row-seeded exterior cells, unit DINO.txt-aligned cell vectors):

  image      the mean of the unit cell vectors (the existing image-level target; an image-mean descriptor cannot see arrangement)
  bands      the mean of the unit cell vectors inside each of 2 x 2 position bands of the grid (upper / lower x left / right), concatenated:
             a position-sensitive configuration target (swapping band contents changes it; the image mean does not change)
  presence   image-level presence of each vocabulary atom over the row's cells (a bitset over the frozen fit's training vocabulary)
  pairs      supported co-occurrence pairs: the M most frequent co-present atom pairs on the TRAINING side only (list recorded)
  relations  the directed part relation labels (depth order / occlusion / touch, -1 = unsupported) and the parts' positions / extents

Scores on decoded predictive samples (lower is better unless stated): the energy score on the band-concatenated vector (configuration
energy score), the variogram / contrast score of order 1 over band pairs (Scheuerer & Hamill 2015: squared difference between the
observed band-pair distance and the forecast's mean band-pair distance; it sees whether a forecast reproduces the CONTRAST between
bands, not their placement; it is blind to a swap), the Brier score of image-level presence and of pair co-occurrence under the decoder's
factorised cell law. Every added score is tested on synthetic known answers (identical marginals with swapped arrangement, smoothing) in
`scripts/biel_field/test_biel_field_20261016.py`. No landscape names, no linguistic relation targets."""
import numpy as np, torch, torch.nn.functional as F
from .evaluate import query_cells, unit_cells, image_mean, energy_score_mc, _decode_unit, _project

N_BANDS = 4


def band_of(cell_index, grid):
    """(B, Q) cell indices -> (B, Q) band ids in {0 upper-left, 1 upper-right, 2 lower-left, 3 lower-right} on a grid x grid lattice."""
    r, c = cell_index // grid, cell_index % grid; return (r >= grid // 2).long() * 2 + (c >= grid // 2).long()


def band_means(U, ok, bands):
    """Unit cell vectors U (B, ..., Q, D), validity ok (B, Q), band ids (B, Q) -> (B, ..., N_BANDS * D): the mean of the unit vectors in each
    band (zero for an empty band), concatenated in band order."""
    outs = []
    for b in range(N_BANDS):
        m = ok & (bands == b); outs.append(image_mean(U, m))
    return torch.cat(outs, -1)


def presence_bits(atom_ids, ok, V):
    """Image-level presence over the row's cells: atom_ids (B, Q, A) vocabulary ids (0 = none), ok (B, Q) -> (B, V) bool (index = id - 1)."""
    B, Q, A = atom_ids.shape; ids = atom_ids.masked_fill(~ok[..., None], 0).reshape(B, -1); pres = torch.zeros(B, V + 1, dtype=torch.bool, device=atom_ids.device)
    pres.scatter_(1, ids, True); return pres[:, 1:]


def pack_bits(pres): return np.packbits(np.asarray(pres, bool), axis=1)
def unpack_bits(packed, V): return np.unpackbits(np.asarray(packed, np.uint8), axis=1)[:, :V].astype(bool)


def supported_pairs(pres_train, M=256, min_count=20):
    """The M most frequent co-present atom pairs on the training side (bounded: only atoms present in at least `min_count` training rows enter
    the pair count; the pair matrix is over those atoms only). Returns (pairs (M, 2) int64, counts, record)."""
    P = np.asarray(pres_train, bool); n = len(P); cnt = P.sum(0); keep = np.flatnonzero(cnt >= min_count)
    if len(keep) < 2: return np.zeros((0, 2), np.int64), np.zeros(0, np.int64), dict(atoms_considered=int(len(keep)), pairs=0, training_rows=int(n))
    Pk = P[:, keep].astype(np.float32); C = Pk.T @ Pk; iu = np.triu_indices(len(keep), 1); c = C[iu]; order = np.argsort(-c, kind='stable')[:M]; order = order[c[order] > 0]
    pairs = np.stack([keep[iu[0][order]], keep[iu[1][order]]], 1).astype(np.int64)
    return pairs, c[order].astype(np.int64), dict(atoms_considered=int(len(keep)), min_count=int(min_count), pairs=int(len(pairs)), training_rows=int(n), top_pair_count=int(c[order][0]) if len(order) else 0, note='pairs chosen on the training side only; a co-occurrence target, not a named element type')


def fixed_targets(b, rows, grid, V, Q=64):
    """The panel's per-row targets from one collated batch (teacher arrays only): cells (B, Q) and validity, y_img (B, D), y_bands (B, 4 D),
    presence (B, V) bool, plus the relation labels and part geometry as given. Pure function of the batch; no model."""
    from .model import part_geometry, RELATION_SLICES
    e = b['e_cell']; top, ok = query_cells(rows, e, Q); r = torch.arange(len(rows), device=e.device)[:, None]
    ci = b['cell_index'].gather(1, top); ps = b['pos'].gather(1, top[..., None].expand(-1, -1, 2)); U = unit_cells(b['aligned'][r, top], ok); bands = band_of(ci, grid)
    rel = torch.stack([b[key] for _, _, key in RELATION_SLICES], -1)   # (B, P, 3) labels, -1 unsupported
    return dict(cells=ci, cells_ok=ok, pos=ps, bands=bands, y_img=image_mean(U, ok), y_bands=band_means(U, ok, bands), presence=presence_bits(b['atom_ids'][r, top], ok, V), relations=rel, pair_a=b['pair_a'], pair_b=b['pair_b'], part_geometry=part_geometry(b))


# ============================================================================================================== scores
def configuration_energy(Xb, yb):
    """Energy score (MC, U-statistic pair term) on the band-concatenated vectors: Xb (B, S, 4 D) samples, yb (B, 4 D)."""
    return energy_score_mc(Xb, yb)


def band_pair_distances(Yb, D):
    """(B, ..., 4 D) -> (B, ..., 6) distances between the six band pairs."""
    Y = Yb.reshape(*Yb.shape[:-1], N_BANDS, D); out = []
    for i in range(N_BANDS):
        for j in range(i + 1, N_BANDS): out.append(torch.linalg.vector_norm(Y[..., i, :] - Y[..., j, :], dim=-1))
    return torch.stack(out, -1)


def contrast_variogram(Xb, yb, D, p=1.0):
    """Variogram score of order p over the six band pairs (Scheuerer & Hamill): sum_pairs (|y_i - y_j|^p - mean_s |x_si - x_sj|^p)^2. The
    'components' are the band means and the pair statistic is their distance, so the score asks whether the forecast reproduces how
    different the bands are from each other; it cannot tell a swapped arrangement from the right one (pair distances are symmetric)."""
    dy = band_pair_distances(yb, D) ** p; dx = (band_pair_distances(Xb, D) ** p).mean(1); return ((dy - dx) ** 2).sum(-1)


def presence_probabilities(model, codes, cell_index, pos, ok):
    """codes (B, K, d_z) -> (B, K, V) probability that each atom is present somewhere in the row's valid cells under the decoder's factorised
    Bernoulli cell law: 1 - prod_cells (1 - sigmoid(logit))."""
    B, K, d = codes.shape; out = []; okf = ok[:, :, None].float()
    for k0 in range(0, K, 4):   # chunked over samples: the (B, K, Q, V) logit tensor over the full vocabulary would be tens of GB at K = 32
        ck = codes[:, k0:k0 + 4]; kk = ck.shape[1]; hid = model.decoder.cells(ck.reshape(B * kk, d), cell_index.repeat_interleave(kk, 0), pos.repeat_interleave(kk, 0)); lg = model.decoder.atoms(hid).reshape(B, kk, cell_index.shape[1], -1)
        out.append(1 - torch.exp((F.logsigmoid(-lg) * okf[:, None]).sum(2)))
    return torch.cat(out, 1)


def presence_brier(Pk, w, pres):
    """Brier score of image-level presence: predictive probability = sum_k w_k P_k(atom) (w: (B, K) sample / component weights); pres (B, V) bool. Mean over atoms."""
    p = (Pk * w[..., None]).sum(1); return ((p - pres.float()) ** 2).mean(-1)


def cooccurrence_brier(Pk, w, pres, pairs):
    """Brier score of pair co-occurrence over the supported pairs: under one sample the two presences are independent (factorised cell law), so
    P_s(a and b) = P_s(a) P_s(b); the predictive is the weighted mean over samples. pairs (M, 2) atom indices. Mean over pairs; None if no pairs."""
    if len(pairs) == 0: return None
    pa, pb = Pk[..., pairs[:, 0]], Pk[..., pairs[:, 1]]; p = (pa * pb * w[..., None]).sum(1); t = (pres[:, pairs[:, 0]] & pres[:, pairs[:, 1]]).float(); return ((p - t) ** 2).mean(-1)


def relation_log_score(model, codes, w, geom, pair_a, pair_b, rel):
    """Predictive distribution over the relation classes from decoded samples (weighted mean of the per-sample softmax), scored by the log score
    (proper) and the accuracy of its mode on supported pairs. codes (B, K, d_z), w (B, K). Returns dict of (B,) tensors (nan where unsupported)."""
    from .model import RELATION_SLICES
    B, K, d = codes.shape; r = torch.arange(B, device=codes.device)[:, None]; ga, gb = geom[r, pair_a], geom[r, pair_b]
    logits = model.decoder.relation(codes.reshape(B * K, d), ga.repeat_interleave(K, 0), gb.repeat_interleave(K, 0)).reshape(B, K, pair_a.shape[1], -1); out = {}
    for i, (name, sl, _) in enumerate(RELATION_SLICES):
        pr = (torch.softmax(logits[..., sl], -1) * w[:, :, None, None]).sum(1); t = rel[..., i]; sup = t >= 0; tc = t.clamp(min=0)
        lp = torch.log(pr.gather(-1, tc[..., None])[..., 0].clamp(min=1e-12)); acc = (pr.argmax(-1) == tc).float()
        n = sup.float().sum(1); out[f'relation_{name}_logscore'] = torch.where(n > 0, -(lp * sup.float()).sum(1) / n.clamp(min=1), torch.full_like(n, float('nan'))); out[f'relation_{name}_accuracy'] = torch.where(n > 0, (acc * sup.float()).sum(1) / n.clamp(min=1), torch.full_like(n, float('nan')))
    return out


@torch.no_grad()
def panel_from_samples(model, Zs, wk, T, pairs, D=1024, discrete=False):
    """The panel for one batch from predictive codes Zs (B, S, d_z) with weights wk (B, S) (equal for MC samples), decoded with the frozen
    decoder at the row's fixed cells; T = fixed_targets(...) of the batch. Returns per-row tensors. `discrete`: the codes ARE the law (a point
    prediction or weighted atoms): the energy score is then the exact weighted one, not the Monte Carlo U-statistic (undefined for one sample)."""
    from .evaluate import energy_score
    Us = _decode_unit(model, Zs, T['cells'], T['pos'], T['cells_ok']); Xi = image_mean(Us, T['cells_ok']); Xb = band_means(Us, T['cells_ok'], T['bands'])
    if discrete: out = dict(es_image=energy_score(Xi, wk, T['y_img']), es_bands=energy_score(Xb, wk, T['y_bands']), contrast=contrast_variogram(Xb, T['y_bands'], D))
    else: out = dict(es_image=energy_score_mc(Xi, T['y_img']), es_bands=configuration_energy(Xb, T['y_bands']), contrast=contrast_variogram(Xb, T['y_bands'], D))
    Pk = presence_probabilities(model, Zs, T['cells'], T['pos'], T['cells_ok']); out['presence_brier'] = presence_brier(Pk, wk, T['presence']); cb = cooccurrence_brier(Pk, wk, T['presence'], pairs)
    if cb is not None: out['cooccurrence_brier'] = cb
    out.update(relation_log_score(model, Zs, wk, T['part_geometry'], T['pair_a'], T['pair_b'], T['relations'])); return out


def panel_reference_point(model, z, T, pairs, D=1024):
    """The same panel for a point prediction (the row's own code or a bank code): a one-sample law."""
    return panel_from_samples(model, z[:, None, :], torch.ones(len(z), 1, device=z.device), T, pairs, D, discrete=True)
