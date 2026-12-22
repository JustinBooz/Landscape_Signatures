"""Proper scores and distribution distances in the FIXED native measurement space (no projection, no compression).

  es_mixture         exact energy score of a discrete law over prototype atoms (weights pi) from precomputed distances
  es_empirical       energy score of an empirical (weighted) member set; with ustat=True the pair term is the weighted U-statistic, i.e. an
                     unbiased estimate for the full law the members were sampled from (used when a neighbourhood is subsampled)
  energy_distance    weighted energy distance between two member sets with U-statistic within-terms (unbiased; zero in expectation for two
                     samples of one law; Szekely & Rizzo)
  ed_mixture_sample  energy distance between a prototype mixture and an empirical member set, from precomputed distances
  presence / co-occurrence Brier of a prototype mixture: the mixture's presence probability is the weighted share of atoms in which the
                     element (pair) is present (exact for the exemplar law; no factorisation)
  energy_distance_clustered / within_clustered: the same with CAPTURE-CLUSTERED samples: the views of one capture (headings at one camera
                     position and time) are not independent draws, so expected distances are taken over pairs of DIFFERENT captures only. View pairs
                     inside a capture bias the within-terms in whichever direction they differ from between-capture pairs (in Biel they are MORE
                     dispersed: headings face different directions; the ladder reports both), and shared photographs bias contrasts downwards
Synthetic known answers for each are in scripts/biel_field_ms/test_biel_field_ms.py."""
import torch


def es_mixture(pi, d, Dpp):
    """pi (B, M) weights (rows sum to 1), d (B, M) distances from each observation to the M atoms, Dpp (M, M) atom-atom distances."""
    return (pi * d).sum(-1) - 0.5 * ((pi @ Dpp) * pi).sum(-1)


def _pair_term(X, w, ustat):
    Dxx = torch.cdist(X, X); s = (w[..., :, None] * w[..., None, :] * Dxx).sum((-1, -2))
    if not ustat: return s
    return s / (1 - (w ** 2).sum(-1)).clamp(min=1e-12)   # diagonal of Dxx is zero, so s already excludes s == t


def es_empirical(X, w, y, ustat=False):
    """X (B, S, D) member vectors, w (B, S) weights summing to 1 (0 = padding), y (B, D)."""
    d1 = (torch.linalg.vector_norm(X - y[:, None, :], dim=-1) * w).sum(-1); return d1 - 0.5 * _pair_term(X, w, ustat)


def energy_distance(Xa, wa, Xb, wb):
    """Weighted energy distance between member sets a (S, D) / b (T, D) with weights summing to 1; within-terms as U-statistics."""
    cross = (wa[:, None] * wb[None, :] * torch.cdist(Xa, Xb)).sum(); return 2 * cross - _pair_term(Xa, wa, True) - _pair_term(Xb, wb, True)


def ed_mixture_sample(piN, d_members, w_members, Dpp, within_members=None):
    """Energy distance between a prototype mixture piN (M,) and an empirical member set (distances d_members (S, M) to the atoms, weights
    w_members (S,)). within_members: the U-statistic E|Y - Y'| of the member set (a constant for optimisation; needed for reporting)."""
    cross = (w_members * (d_members @ piN)).sum(); self_ = piN @ Dpp @ piN; out = 2 * cross - self_
    return out if within_members is None else out - within_members


def presence_brier_mix(pi, P_atoms, t):
    """pi (B, M), P_atoms (M, V) float {0, 1}, t (B, V) bool -> (B,) mean over the V elements of (p - t)^2."""
    p = pi @ P_atoms; return ((p - t.float()) ** 2).mean(-1)


def cooccurrence_brier_mix(pi, Q_atoms, t2):
    """pi (B, M), Q_atoms (M, npairs) float {0, 1} joint presence of each supported pair in each atom, t2 (B, npairs) bool."""
    p = pi @ Q_atoms; return ((p - t2.float()) ** 2).mean(-1)


def sample_atoms(pi, S, gen):
    """S iid atom indices per row from the mixture (for calibration ranks)."""
    return torch.multinomial(pi, S, replacement=True, generator=gen)


def within_clustered(X, w, c):
    """E|Y - Y'| over pairs of different captures: X (S, D), w (S,) weights, c (S,) capture ids."""
    m = (c[:, None] != c[None, :]).to(X.dtype); W = w[:, None] * w[None, :] * m; tot = W.sum()
    return (W * torch.cdist(X, X)).sum() / tot if tot > 0 else torch.tensor(float('nan'), device=X.device)


def energy_distance_clustered(Xa, wa, ca, Xb, wb, cb):
    """Energy distance between two capture-clustered samples (expected distances over pairs of different captures; a capture present on both
    sides contributes no cross pair with itself)."""
    m = (ca[:, None] != cb[None, :]).to(Xa.dtype); W = wa[:, None] * wb[None, :] * m; cross = (W * torch.cdist(Xa, Xb)).sum() / W.sum().clamp(min=1e-12)
    return 2 * cross - within_clustered(Xa, wa, ca) - within_clustered(Xb, wb, cb)


def capture_cluster_pair(Dxx, w_view, cap, m, C):
    """Estimate of the pair term E|X - X'| of the FULL capture-weighted empirical law of a neighbourhood with C captures (each capture total
    weight 1/C, split equally over its views) from a simple random sample (without replacement) of m of its captures (review F2).
    Target: (1/C^2) [sum_{c != d} Dbar_cd + sum_c Dbar_cc], Dbar_cd = mean over views of c x views of d (Dbar_cc includes the zero self pairs).
    Unbiased: sum_{c != d} estimated by C(C-1)/(m(m-1)) x the sample sum, sum_c Dbar_cc by C/m x the sample sum. Exact when m = C; invariant
    to duplicating views (Dbar_cc = 0 for identical views, Dbar_cd unchanged). Dxx (B, R, R) view distances; w_view (B, R) = 1 / (m n_c) on the
    sampled captures' views (0 = padding); cap (B, R) capture id within the sample (padding any); m, C (B,) tensors."""
    same = (cap[..., :, None] == cap[..., None, :]); W = w_view[..., :, None] * w_view[..., None, :]
    within = (W * same * Dxx).sum((-1, -2)); between = (W * (~same) * Dxx).sum((-1, -2)); m = m.to(Dxx.dtype); C = C.to(Dxx.dtype)
    mean_between = torch.where(m > 1, between * m / (m - 1).clamp(min=1), torch.zeros_like(between)); mean_within = within * m
    return torch.where(C > 1, (1 - 1 / C) * mean_between + mean_within / C, mean_within)
