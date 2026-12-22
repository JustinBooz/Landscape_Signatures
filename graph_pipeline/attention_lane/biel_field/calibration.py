"""Calibration of a predictive law from the exchangeable leave-one-out ensemble rank (engineering generation 2026-10-16, WP2).

Rank r in {0, ..., S}: r = the number of ensemble members farther from the ensemble's leave-one-out centre than the observation is from
its own. Under a correctly specified predictive the rank is uniform on {0, ..., S} (checked in the 2026-10-14 battery). Direction (verified
here on known answers, correcting the inherited prose):
  rank 0  the observation lies farther from the centre than every member: the forecast is too NARROW or DISPLACED (shifted) relative to the
          observation; the two cannot be told apart from the rank alone, which is why the spread ratio below is reported with it;
  rank S  the observation lies nearer the centre than every member: the forecast is too WIDE (overdispersed) around the observation, or the
          observation sits at the centre of a spread that is larger than needed. A high rank-S share is NOT underdispersion.
The spread ratio ||y - centre|| / mean_s ||x_s - centre|| separates the two rank-0 readings in combination with the centre displacement.
Code-space diagnostics (z_std, effective rank) describe the representation; calibration here describes the DECODED prediction against the
fixed teacher target and is a different question."""
import numpy as np, torch

INTERPRETATION = dict(rank_0='observation farther from the ensemble centre than every member: forecast too narrow or displaced',
                      rank_S='observation nearer the centre than every member: forecast too wide around the observation (overdispersed), not underdispersed',
                      uniform='correct dispersion and placement on average; the full histogram is the evidence, not one bin',
                      spread_ratio='||y - centre|| / mean member distance to the centre: > 1 too narrow or displaced, < 1 too wide; with a small centre displacement a ratio > 1 means too narrow')


def ensemble_geometry(X, y):
    """X (B, S, D) members, y (B, D): centre (mean of the members), spread (mean member distance to the centre), displacement (distance of the
    observation to the centre), spread ratio = displacement / spread."""
    c = X.mean(1); spread = torch.linalg.vector_norm(X - c[:, None, :], dim=-1).mean(1); disp = torch.linalg.vector_norm(y - c, dim=-1); return dict(spread=spread, displacement=disp, spread_ratio=disp / spread.clamp(min=1e-12))


def histogram(rank, S, weights=None):
    """Full rank histogram over {0..S} as shares (weighted if weights are given), with the discrete null, the chi-square against uniform, the
    rank-0 / rank-S shares and the mean rank fraction. Returns a dict (JSON-ready)."""
    rank = np.asarray(rank, np.int64); n = len(rank); w = np.ones(n) if weights is None else np.asarray(weights, np.float64); h = np.bincount(rank, weights=w, minlength=S + 1)[:S + 1] / max(w.sum(), 1e-12)
    p0 = 1.0 / (S + 1); exp = n * p0; hc = np.bincount(rank, minlength=S + 1)[:S + 1]; chi2 = float(((hc - exp) ** 2 / max(exp, 1e-12)).sum()) if n else None; se = (p0 * (1 - p0) / max(n, 1)) ** 0.5
    return dict(n=int(n), ensemble_size=int(S), histogram=h.round(5).tolist(), null_share=p0, null_share_95=[p0 - 1.96 * se, p0 + 1.96 * se], share_rank0=float(h[0]), share_rankS=float(h[S]), chi2_uniform=chi2, degrees_of_freedom=int(S),
                mean_rank_fraction=float((rank * w).sum() / max(w.sum(), 1e-12) / S) if n else None, lower_half_share=float(h[:(S + 1) // 2].sum()), interpretation=INTERPRETATION)


def by_strata(rank, S, strata, names=None, weights=None, min_rows=50):
    """Histogram summaries per stratum (e.g. provider, capture multiplicity, support tercile); strata with fewer than `min_rows` rows are reported
    as unsupported rather than summarised."""
    rank = np.asarray(rank); strata = np.asarray(strata); out = {}
    for s in np.unique(strata):
        m = strata == s; key = str(names[s]) if names is not None else str(s)
        if m.sum() < min_rows: out[key] = dict(rows=int(m.sum()), status='unsupported (fewer than %d rows)' % min_rows); continue
        h = histogram(rank[m], S, None if weights is None else np.asarray(weights)[m]); out[key] = dict(rows=int(m.sum()), share_rank0=h['share_rank0'], share_rankS=h['share_rankS'], mean_rank_fraction=h['mean_rank_fraction'], chi2_uniform=h['chi2_uniform'], histogram=h['histogram'])
    return out


def summary(rank, S, X=None, y=None, weights=None):
    """Histogram plus the ensemble-geometry read-outs when members and observations are given."""
    out = histogram(rank, S, weights)
    if X is not None and y is not None:
        g = ensemble_geometry(X, y); out['geometry'] = {k: dict(mean=float(v.mean()), median=float(v.median()), p10=float(v.quantile(0.1)), p90=float(v.quantile(0.9))) for k, v in g.items()}
    return out


# ============================================================================================================== known answers
def known_answer(S=32, n=2000, D=1024, seed=0):
    """Rank behaviour of three mis-specified forecasts against a Gaussian observation (unit per-dimension scale / sqrt D): too narrow (0.2 x),
    too wide (5 x) and shifted (centre displaced by 3 standard spreads): the directions the interpretation text claims."""
    from .evaluate import ensemble_rank
    g = torch.Generator().manual_seed(seed); s = 1.0 / D ** 0.5; y = torch.randn(n, D, generator=g) * s; out = {}
    for name, centre, scale in (('calibrated', 0.0, 1.0), ('too_narrow', 0.0, 0.2), ('too_wide', 0.0, 5.0), ('shifted', 3.0, 1.0)):
        X = centre * s * torch.ones(n, S, D) / D ** 0.5 * D ** 0.5 + scale * s * torch.randn(n, S, D, generator=g); r, _ = ensemble_rank(X, y, g); h = histogram(r.numpy(), S); geo = ensemble_geometry(X, y)
        out[name] = dict(share_rank0=h['share_rank0'], share_rankS=h['share_rankS'], mean_rank_fraction=h['mean_rank_fraction'], spread_ratio_mean=float(geo['spread_ratio'].mean()))
    return out
