"""Photograph pair sets for the recurring pair term (training pool), its stop rule and the held-out pair endpoints (design sections 5, 7, 8).

Sampling law of one set (deterministic for its seed; built from ONE row population only: fit rows for the training pool, stop rows for the
stop set, the scored rows of a fold for its evaluation set):
  per separation bin [lo, hi) (EDGES_M): an ANCHOR capture uniform over the population's captures; a PARTNER capture uniform among the
  population's captures at separation in [lo, hi) whose campaign unit differs from the anchor's (relation 'different_unit'; the same-unit
  evaluation set uses the anchor's own unit instead); one view of each capture uniform. Fine bins (hi <= BALL_MAX_M) enumerate the annulus
  with a KD-tree ball; coarse bins draw candidate partners uniformly and keep the first one in the annulus (the same conditional law, without
  enumerating thousands of captures). An anchor without an admissible partner is skipped and counted; a bin that cannot reach its target
  size keeps what exists (counted, never padded).
Every set records its population digest, seed, edges, counts and attempts; the training pool is fit-only (no stop or scored row enters)."""
import numpy as np
from biel_field_ms_r3.spatial import CaptureIndex

EDGES_M = (0.0, 12.5, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, float('inf'))
BALL_MAX_M = 400.0


def bin_names(edges=EDGES_M): return [f'{lo:g}_{hi:g}' for lo, hi in zip(edges[:-1], edges[1:])]


def build(T, rows, unit, n_per_bin, seed, relation='different_unit', edges=EDGES_M, anchors_factor=8, candidates=4096, chunk=2048):
    """dict(i, j (table rows), bin (P,), sep_m (P,), counts, attempts, skipped) for the population `rows`."""
    if relation not in ('different_unit', 'same_unit'): raise ValueError(f'unknown relation {relation}')
    rows = np.asarray(rows, np.int64); I = CaptureIndex(T.coords, T.capture, rows, T.campaign, T.provider); g = np.random.default_rng(seed)
    cap_unit = unit[I.rows_by_capture[I.start]]
    if (cap_unit < 0).any(): raise ValueError('a population capture has no campaign unit')
    def view(ci):
        r0 = I.start[ci]; return I.rows_by_capture[r0 + g.integers(I.count[ci])]
    out_i, out_j, out_b, out_s = [], [], [], []; counts, attempts, skipped = {}, {}, {}
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        got, tried, skip = 0, 0, 0; target = int(n_per_bin); n_anchor_max = anchors_factor * target
        while got < target and tried < n_anchor_max:
            n = min(chunk, n_anchor_max - tried); anc = g.integers(I.n_captures, size=n); tried += n
            if hi <= BALL_MAX_M:
                balls = I.tree.query_ball_point(I.xy[anc], hi)
                for a, lst in zip(anc, balls):
                    if got >= target: break
                    lst = np.asarray(lst, np.int64); lst = lst[lst != a]
                    if len(lst):
                        d = np.linalg.norm(I.xy[lst] - I.xy[a], axis=1); ok = (d >= lo) & ((cap_unit[lst] != cap_unit[a]) if relation == 'different_unit' else (cap_unit[lst] == cap_unit[a])); lst = lst[ok]
                    if not len(lst): skip += 1; continue
                    c = lst[g.integers(len(lst))]; out_i.append(view(a)); out_j.append(view(c)); out_b.append(b); out_s.append(float(np.linalg.norm(I.xy[c] - I.xy[a]))); got += 1
            else:
                cand = g.integers(I.n_captures, size=(n, candidates))
                for a, cs in zip(anc, cand):
                    if got >= target: break
                    d = np.linalg.norm(I.xy[cs] - I.xy[a], axis=1); ok = (d >= lo) & (d < hi) & ((cap_unit[cs] != cap_unit[a]) if relation == 'different_unit' else (cap_unit[cs] == cap_unit[a])) & (cs != a)
                    k = np.flatnonzero(ok)
                    if not len(k): skip += 1; continue
                    c = cs[k[0]]; out_i.append(view(a)); out_j.append(view(c)); out_b.append(b); out_s.append(float(d[k[0]])); got += 1
        nm = f'{lo:g}_{hi:g}'; counts[nm], attempts[nm], skipped[nm] = got, tried, skip
    return dict(i=np.asarray(out_i, np.int64), j=np.asarray(out_j, np.int64), bin=np.asarray(out_b, np.int16), sep_m=np.asarray(out_s, np.float32),
                counts=counts, attempts=attempts, skipped=skipped, relation=relation, edges=[float(e) for e in edges], n_per_bin=int(n_per_bin), seed=int(seed), population=int(len(rows)), captures=int(I.n_captures))


def batch(pool, n_per_bin, rng):
    """Indices into the pool: n_per_bin pairs per bin drawn uniformly with replacement from that bin's pairs (bins with no pair are skipped)."""
    out = []
    for b in np.unique(pool['bin']):
        idx = np.flatnonzero(pool['bin'] == b); out.append(idx[rng.integers(len(idx), size=n_per_bin)])
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def by_bin(pool):
    """{bin id: indices} (cached per pool for the batch sampler)."""
    return {int(b): np.flatnonzero(pool['bin'] == b) for b in np.unique(pool['bin'])}


def batch_from(bins_idx, n_per_bin, rng):
    return np.concatenate([v[rng.integers(len(v), size=n_per_bin)] for _, v in sorted(bins_idx.items())]) if bins_idx else np.zeros(0, np.int64)
