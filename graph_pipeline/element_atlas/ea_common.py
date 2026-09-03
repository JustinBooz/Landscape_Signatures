"""Shared primitives for the Element Atlas steps (array-level, path-free where
possible so the certification battery drives the SAME code on planted data).

Contracts (v2/ELEMENT_ATLAS_WORKFLOW.md):
  * element = one SAE atom of the ANCHOR backbone's production dictionary;
    elements are cited by id + exemplars + measured terms, never named here.
  * geography = cell fields on the registered LV95 lattice; capture-nuisance
    residualized by within-cell fixed effects (Plate-I rule: coefficients
    identified ONLY from frames sharing a cell, subtracted with global centering).
  * every geographic test = toroidal-shift null on the cell lattice
    (autocorrelation-preserving), pooled-standardised permutation p (Amendment 5
    idiom), ONE global BH family per verdict table; power prerequisites decide
    what ENTERS the family — nothing is ever filtered from the description.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_GP = os.path.dirname(_HERE)
REPO = os.path.dirname(_GP)
for p in (_GP, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

REG_PATH = os.path.join(REPO, "config", "element_atlas_registration.yaml")
BATTERY_MARKER_NAME = "ELEMENT_ATLAS_BATTERY_CERTIFIED.marker"
CODE_FILES = ("ea_common.py", "ea02_fields.py", "ea03_units.py", "ea04_membership.py", "ea06_synthesis.py",
              "ea05_language.py")


def log(step, msg):
    print(f"[{step} {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_registration(path=REG_PATH):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def atlas_dir(variant):
    from interrogation import io as iio
    d = os.path.join(iio.out_dir(variant), "element_atlas")
    os.makedirs(d, exist_ok=True)
    return d


def exists_all(*paths):
    return all(os.path.exists(p) for p in paths)


def code_sha1():
    h = hashlib.sha1()
    for f in CODE_FILES:
        with open(os.path.join(_HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def write_marker(path, verdict, extra=None):
    with open(path, "w") as f:
        json.dump({"verdict": verdict, "code_sha1": code_sha1(),
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   **(extra or {})}, f, indent=1)


def marker_valid(path):
    if not os.path.exists(path):
        return False, "missing"
    m = json.load(open(path))
    if m.get("verdict") != "PASS":
        return False, f"verdict={m.get('verdict')}"
    if m.get("code_sha1") != code_sha1():
        return False, "code changed since certification"
    return True, "ok"


def require_battery(step, synthetic_root=None):
    """ea04/ea05/ea06 REFUSE to run on real data without a sha-pinned PASS."""
    root = synthetic_root or os.path.join(_GP, "outputs_synthetic",
                                          "element_atlas_battery")
    ok, why = marker_valid(os.path.join(root, BATTERY_MARKER_NAME))
    if not ok:
        raise SystemExit(f"[{step}] REFUSED: battery marker {why} "
                         f"({root}/{BATTERY_MARKER_NAME}); run ea_battery first")


# ----------------------------------------------------------------------------
# lattice
# ----------------------------------------------------------------------------
def cell_coords(xy, cell_m):
    """Integer lattice coords (gx, gy) of LV95 points on a `cell_m` grid."""
    gx = np.floor(xy[:, 0] / cell_m).astype(np.int64)
    gy = np.floor(xy[:, 1] / cell_m).astype(np.int64)
    return gx, gy


def cell_key(gx, gy):
    return (gx << 20) + gy


def block_key(xy, block_m):
    gx, gy = cell_coords(xy, block_m)
    return cell_key(gx, gy)


# ----------------------------------------------------------------------------
# capture design (Plate-I factors) — dummies with a per-factor level cap
# ----------------------------------------------------------------------------
def capture_design(factors: dict, max_levels=12):
    """factors: name -> 1-D array of str labels (N). Returns (X float32 N x p,
    column names). First (most frequent) level of each factor is the reference
    (dropped) so the FE-OLS is identified without ridge tricks; rare levels
    beyond `max_levels` are pooled into '<other>'."""
    cols, names = [], []
    n = None
    for name, v in factors.items():
        v = np.asarray(v).astype(str)
        n = len(v)
        lv, cnt = np.unique(v, return_counts=True)
        order = np.argsort(-cnt)
        keep = list(lv[order][:max_levels])
        v2 = np.where(np.isin(v, keep), v, "<other>")
        levels = [l for l in keep if l in set(v2)]
        if "<other>" in set(v2):
            levels.append("<other>")
        for l in levels[1:]:            # drop the reference level
            cols.append((v2 == l).astype(np.float32))
            names.append(f"{name}={l}")
    if not cols:
        return np.zeros((n or 0, 0), np.float32), []
    return np.stack(cols, 1), names


# ----------------------------------------------------------------------------
# cell fields from a CSR code matrix (the ea02 core)
# ----------------------------------------------------------------------------
def cell_fields(codes, cell_id, X, ridge=1e-3, chunk_cells=512, out=None,
                step="ea02"):
    """codes: scipy CSR (N x M) non-negative activations; cell_id: int64 (N);
    X: (N x p) capture dummies. Returns dict with
      cells (n_cells int64, sorted), n (frames per cell),
      mean_raw (n_cells x M f32), inc (n_cells x M f32, fraction firing),
      mean_resid (n_cells x M f32), beta (p x M), r2_within (M),
      xbar_cells (n_cells x p), xbar_global (p).
    `out` (optional dir) receives memmaps instead of RAM arrays."""
    from scipy import sparse
    N, M = codes.shape
    order = np.argsort(cell_id, kind="stable")
    cells, start, n_c = np.unique(cell_id[order], return_index=True,
                                  return_counts=True)
    n_cells = len(cells)
    p = X.shape[1]

    def _alloc(name, shape):
        if out is None:
            return np.zeros(shape, np.float32)
        return np.lib.format.open_memmap(os.path.join(out, name + ".npy"),
                                         mode="w+", dtype=np.float32,
                                         shape=shape)
    mean_raw = _alloc("field_mean_raw", (n_cells, M))
    inc = _alloc("field_incidence", (n_cells, M))
    xbar = np.zeros((n_cells, p), np.float64)
    sq = np.asarray(codes.multiply(codes).sum(0)).ravel()   # order-invariant
    codes_s = codes[order]                      # rows in cell order
    Xs = X[order].astype(np.float64)
    for c0 in range(0, n_cells, chunk_cells):
        c1 = min(c0 + chunk_cells, n_cells)
        r0 = start[c0]; r1 = start[c1] if c1 < n_cells else N
        rows = np.repeat(np.arange(c0, c1), n_c[c0:c1]) - c0
        Cc = sparse.csr_matrix((np.ones(r1 - r0, np.float32),
                                (rows, np.arange(r1 - r0))),
                               shape=(c1 - c0, r1 - r0))
        blk = codes_s[r0:r1]
        mean_raw[c0:c1] = (Cc @ blk).toarray() / n_c[c0:c1, None]
        b = blk.copy(); b.data[:] = 1.0
        inc[c0:c1] = (Cc @ b).toarray() / n_c[c0:c1, None]
        xbar[c0:c1] = (Cc @ Xs[r0:r1]) / n_c[c0:c1, None]
        if (c0 // chunk_cells) % 20 == 0:
            log(step, f"cells {c1:,}/{n_cells:,}")
    # FE-OLS moments (within-cell demeaned X), all closed-form
    XtY = np.asarray((codes_s.T @ Xs).T)                       # p x M
    XtX = Xs.T @ Xs
    XtY_w = XtY - (xbar * n_c[:, None]).T @ np.asarray(mean_raw, np.float64)
    XtX_w = XtX - (xbar * n_c[:, None]).T @ xbar
    beta = np.linalg.solve(XtX_w + ridge * np.eye(p), XtY_w) if p else \
        np.zeros((0, M))
    xbar_g = Xs.mean(0)
    mean_resid = _alloc("field_mean_resid", (n_cells, M))
    for c0 in range(0, n_cells, 4096):
        c1 = min(c0 + 4096, n_cells)
        mean_resid[c0:c1] = mean_raw[c0:c1] - ((xbar[c0:c1] - xbar_g) @ beta)
    # within-cell R^2 per atom
    ss_w = sq - (n_c[:, None] * np.asarray(mean_raw, np.float64) ** 2).sum(0)
    ss_expl = (beta * XtY_w).sum(0) if p else np.zeros(M)
    r2 = np.where(ss_w > 0, ss_expl / np.maximum(ss_w, 1e-30), 0.0)
    return {"cells": cells, "n": n_c, "mean_raw": mean_raw, "inc": inc,
            "mean_resid": mean_resid, "beta": beta.astype(np.float32),
            "r2_within": np.clip(r2, 0, 1).astype(np.float32),
            "xbar_cells": xbar.astype(np.float32),
            "xbar_global": xbar_g.astype(np.float32)}


# ----------------------------------------------------------------------------
# toroidal-shift membership statistics (the ea04 core)
# ----------------------------------------------------------------------------
class TorusNull:
    """Class maps on the cell lattice shifted cyclically against the fixed
    atom fields. One-hot (all layers stacked) @ F per draw. Two-pass:
    pass 1 accumulates per-pair null moments; pass 2 re-draws the SAME shifts
    for the per-pair two-sided empirical p with a GPD tail below the floor."""

    def __init__(self, gx, gy, class_maps, n_perm=500, seed=0,
                 min_shift_m=10_000.0, cell_m=1000.0, min_kept_frac=0.5,
                 z_bin=1e-2, z_max=40.0, n_exceed=500, min_draws=100):
        self.gx = gx - gx.min(); self.gy = gy - gy.min()
        self.W = int(self.gx.max()) + 1; self.H = int(self.gy.max()) + 1
        self.layers = []       # (name, class_grid W x H int32, n_classes)
        self.offsets = [0]
        for name, cls, n_cls in class_maps:
            G = np.full((self.W, self.H), -1, np.int32)
            G[self.gx, self.gy] = cls
            self.layers.append((name, G, n_cls))
            self.offsets.append(self.offsets[-1] + n_cls)
        self.C = self.offsets[-1]
        self.n_perm, self.seed = n_perm, seed
        self.min_shift_cells = max(1, int(round(min_shift_m / cell_m)))
        # Every draw is SELF-MASKED (stat): the class's own cells are removed
        # from both the shifted class and its baseline, so a draw never samples
        # the class sitting on its own field (the alternative) — battery v2
        # showed unmasked partial overlaps generate a self-contaminated heavy
        # tail that no pooling or tail fit repairs. A draw is admissible for a
        # class only if >= min_kept_frac of the shifted class survives the mask
        # (very large classes lose draws); a pair needs >= min_draws to enter.
        self.min_kept_frac = float(min_kept_frac)
        self.min_draws = int(min_draws)
        self.z_bin, self.z_max = z_bin, z_max
        self.n_exceed = int(n_exceed)

    def _shift(self, i):
        rng = np.random.default_rng(self.seed + 1000003 * (i + 1))
        for _ in range(1000):
            dx = int(rng.integers(0, self.W)); dy = int(rng.integers(0, self.H))
            tx = min(dx, self.W - dx); ty = min(dy, self.H - dy)
            if max(tx, ty) >= self.min_shift_cells:
                return dx, dy
        raise RuntimeError("no admissible torus shift")

    def onehot(self, dx=0, dy=0):
        """Stacked one-hot (C x n_cells) sparse for the shifted class maps +
        per-column validity."""
        from scipy import sparse
        rows, cols = [], []
        sx = (self.gx + dx) % self.W; sy = (self.gy + dy) % self.H
        for li, (name, G, n_cls) in enumerate(self.layers):
            c = G[sx, sy]
            ok = c >= 0
            rows.append(c[ok] + self.offsets[li]); cols.append(np.nonzero(ok)[0])
        rows = np.concatenate(rows); cols = np.concatenate(cols)
        return sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                                 shape=(self.C, len(self.gx)))

    def set_reference(self, F):
        """Cache the unshifted one-hot and its field sums; every draw is
        evaluated OUTSIDE each class's own footprint (self-masked)."""
        self.O0 = self.onehot()
        self.n0 = np.asarray(self.O0.sum(1)).ravel()
        self.S0 = self.O0 @ F                                   # C x M

    def stat_observed(self, F):
        """Shift-0 statistic: in-class mean minus out-of-class mean (same
        layer coverage), i.e. the self-masked statistic's observed value."""
        n_per = self.n0
        mean_c = self.S0 / np.maximum(n_per, 1)[:, None]
        d = np.empty_like(mean_c)
        for li, (name, G, n_cls) in enumerate(self.layers):
            o0, o1 = self.offsets[li], self.offsets[li + 1]
            cov = np.asarray(self.O0[o0:o1].sum(0)).ravel() > 0
            S_cov = F[cov].sum(0); n_cov = int(cov.sum())
            base = (S_cov[None, :] - self.S0[o0:o1]) / np.maximum(n_cov - n_per[o0:o1], 1)[:, None]
            d[o0:o1] = mean_c[o0:o1] - base
        d[n_per == 0] = np.nan
        return d, n_per

    def stat(self, F, O, min_kept_frac=0.5):
        """d[c, a] = mean over (shifted class c \ own footprint of c) of F_a
        minus mean over (cells the shifted layer covers \ own footprint of c).
        Self-masking removes the class's own cells from BOTH terms so a draw
        never samples the class's own field (the alternative); under H0 the
        removed cells are exchangeable with the rest. Rows whose masked
        shifted class keeps < min_kept_frac of its cells are NaN (inadmissible
        draw for that class). At shift 0 this is in-class vs out-of-class.
        Returns (d, n_kept_per_class)."""
        Om = O - O.multiply(self.O0)                            # shifted minus own cells
        n_sh = np.asarray(O.sum(1)).ravel()                     # shifted class on observed cells
        n_m = np.asarray(Om.sum(1)).ravel()
        S = Om @ F                                              # C x M
        mean_c = S / np.maximum(n_m, 1)[:, None]
        d = np.empty_like(mean_c)
        for li, (name, G, n_cls) in enumerate(self.layers):
            o0, o1 = self.offsets[li], self.offsets[li + 1]
            cov = np.asarray(O[o0:o1].sum(0)).ravel() > 0
            n_cov = int(cov.sum())
            if n_cov == 0:
                d[o0:o1] = np.nan
                continue
            S_cov = F[cov].sum(0)                                # M
            # own cells of class c inside the coverage: O0[c] restricted to cov
            O0c = self.O0[o0:o1][:, cov]
            n_own = np.asarray(O0c.sum(1)).ravel()
            S_own = O0c @ F[cov]
            base = (S_cov[None, :] - S_own) / np.maximum(n_cov - n_own, 1)[:, None]
            d[o0:o1] = mean_c[o0:o1] - base
        # inadmissible: self-mask removed > (1 - min_kept_frac) of the shifted
        # class, or the shifted class lands on too few observed cells (< 25 %
        # of its own size: coverage of the observed lattice is partial)
        bad = (n_m < min_kept_frac * np.maximum(n_sh, 1)) | (n_sh < 0.25 * np.maximum(self.n0, 1))
        d[bad] = np.nan
        return d, n_m

    def run(self, F, powered, step="ea04", log_every=50):
        """F (n_cells x M) float32 in RAM. powered (C x M bool): pairs that
        enter the pooled family. Returns dict(obs d, mu, sd, z, p_two_sided,
        n_pool, homogeneity, n_per_class)."""
        self.set_reference(F)
        d_obs, n_per = self.stat_observed(F)
        C, M = d_obs.shape
        s1 = np.zeros((C, M)); s2 = np.zeros((C, M)); cnt = np.zeros((C, M))
        shifts = [self._shift(i) for i in range(self.n_perm)]
        keep = np.zeros((self.n_perm, C), bool)                 # draw admissible for class
        for i, (dx, dy) in enumerate(shifts):
            d, _ = self.stat(F, self.onehot(dx, dy), self.min_kept_frac)
            keep[i] = np.isfinite(d).all(1)
            ok = np.isfinite(d)
            s1[ok] += d[ok]; s2[ok] += d[ok] ** 2; cnt[ok] += 1
            if i % log_every == 0:
                log(step, f"null pass1 {i}/{self.n_perm}")
        mu = s1 / np.maximum(cnt, 1)
        sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mu ** 2, 0))
        sd_floor = 1e-12
        z = (d_obs - mu) / np.maximum(sd, sd_floor)
        # pass 2: PER-PAIR two-sided empirical p on |z| (floor 1/(n_perm+1)),
        # keeping each pair's n_top largest |z| draws so pairs on the floor get a
        # peaks-over-threshold GPD tail estimate. Battery lessons (v1/v2): a
        # pooled |z| null — global or per element — is NOT exchangeable here: an
        # element with a real hotspot yields large draws for every class whose
        # shifted copy lands on the hotspot, and the size of that excursion
        # depends on class size, so pooling mixes tails and loses the true pair.
        # The per-pair null is the honest question ("how often does THIS class,
        # displaced, sit on a field this elevated?"); its floor is resolved by
        # the GPD tail (shape clamped >= 0 — the sae_match 2026-09-01 review:
        # negative shapes declare finite endpoints and are anti-conservative).
        pw = powered & (cnt >= self.min_draws) & (sd > sd_floor)
        za = np.abs(np.nan_to_num(z))
        n_top = int(min(self.n_exceed, max(16, self.min_draws // 4)))
        top = np.full((n_top, C, M), -np.inf, np.float32)
        ge = np.zeros((C, M), np.int64)
        for i, (dx, dy) in enumerate(shifts):
            d, _ = self.stat(F, self.onehot(dx, dy), self.min_kept_frac)
            zz = np.abs((d - mu) / np.maximum(sd, sd_floor))
            ok = pw & np.isfinite(zz)
            ge += (ok & (zz >= za))
            zz = np.where(ok, zz, -np.inf).astype(np.float32)
            # running top-k per pair: replace the current minimum when beaten
            j = np.argmin(top, axis=0)
            cur = np.take_along_axis(top, j[None], 0)[0]
            beat = zz > cur
            if beat.any():
                np.put_along_axis(top, j[None], np.where(beat, zz, cur)[None], 0)
            if i % log_every == 0:
                log(step, f"null pass2 {i}/{self.n_perm}")
        p_emp = (ge + 1.0) / (cnt + 1.0)
        p_emp[~pw] = np.nan
        p = p_emp.copy()
        on_floor = pw & (ge == 0)
        n_gpd = 0
        if on_floor.any():
            idx = np.nonzero(on_floor.ravel())[0]
            X = np.sort(top.reshape(n_top, -1)[:, idx].T.astype(np.float64), axis=1)
            fin = np.isfinite(X).all(1) & (X.shape[1] >= 16)
            if fin.any():
                pg = gpd_tail_vectorised(X[fin], za.ravel()[idx[fin]], cnt.ravel()[idx[fin]])
                pf = p.ravel()
                pf[idx[fin]] = np.minimum(pg, pf[idx[fin]])
                p = pf.reshape(C, M)
                n_gpd = int(fin.sum())
        return {"d_obs": d_obs, "mu": mu, "sd": sd, "z": z, "p": p, "p_emp": p_emp,
                "z_null_max": top.max(0).astype(np.float32), "n_draws": cnt.astype(np.int32),
                "draws_kept_per_class": keep.sum(0),
                "n_pool": int(cnt[pw].sum()), "n_gpd_pairs": n_gpd,
                "n_per_class": n_per, "powered": pw,
                "floor": float(1.0 / (self.n_perm + 1.0)),
                "floor_median_pair": float(1.0 / (np.median(cnt[pw]) + 1.0)) if pw.any() else 1.0}


def gpd_tail_vectorised(X, obs, n_draws, n_grid=48):
    """Peaks-over-threshold GPD tail p for many pairs at once.

    X (P x k) = each pair's k largest null draws (any order per row; sorted
    here), obs (P,) the observed statistic (beyond every draw), n_draws (P,)
    the number of null draws. Threshold = the smallest of the k; exceedances =
    the other k-1; tail_frac = (k-1)/n_draws. Profile-likelihood MLE over
    theta = xi/sigma on a log grid (Grimshaw parametrisation: for fixed theta
    xi = mean(log1p(theta x)), sigma = xi/theta), restricted to xi >= 0 and
    compared with the exponential (xi = 0) MLE. Returns p = tail_frac * sf."""
    X = np.sort(np.asarray(X, np.float64), axis=1)
    thresh = X[:, :1]
    E = X[:, 1:] - thresh                                    # P x (k-1) exceedances >= 0
    E = np.maximum(E, 0.0)
    P, n = E.shape
    mean_e = np.maximum(E.mean(1), 1e-12)
    y = np.maximum(np.asarray(obs, np.float64) - thresh[:, 0], 0.0)
    tail_frac = n / np.asarray(n_draws, np.float64)
    # exponential baseline
    ll_best = -n * np.log(mean_e) - n
    xi_best = np.zeros(P); sig_best = mean_e.copy()
    grid = np.logspace(-2.5, 2.0, n_grid)
    for t in grid:
        theta = t / mean_e                                   # P
        L = np.log1p(theta[:, None] * E)                     # P x n
        xi = L.mean(1)
        ok = xi > 1e-9
        sig = np.where(ok, xi / theta, mean_e)
        ll = -n * np.log(sig) - (1.0 + 1.0 / np.maximum(xi, 1e-9)) * L.sum(1)
        better = ok & (ll > ll_best)
        ll_best = np.where(better, ll, ll_best)
        xi_best = np.where(better, xi, xi_best)
        sig_best = np.where(better, sig, sig_best)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sf_exp = np.exp(-y / sig_best)
        base = 1.0 + xi_best * y / sig_best
        sf_gpd = np.where(base > 0, base ** (-1.0 / np.maximum(xi_best, 1e-12)), 0.0)
    sf = np.where(xi_best > 1e-9, sf_gpd, sf_exp)
    return np.clip(tail_frac * sf, 0.0, 1.0)


def log2_lift(mean_in, mean_all, alpha=0.01):
    """Pseudo-count log2 lift (alpha of the global mean) — the reported effect."""
    g = np.maximum(mean_all, 1e-30)
    return np.log2((mean_in + alpha * g) / (g * (1 + alpha)))


def bh_q(p):
    """BH q-values over a flat family with NaN = not in family."""
    from rigor import benjamini_hochberg
    p = np.asarray(p, dtype=np.float64)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    if ok.any():
        q[ok] = benjamini_hochberg(p[ok])
    return q


def neff_blocks_per_class(cls, blk):
    """Occupied 5-km blocks per class (n_eff, s23 rule)."""
    ok = cls >= 0
    pairs = np.unique(cls[ok].astype(np.int64) * (1 << 40) + (blk[ok] % (1 << 40)))
    c = (pairs >> 40).astype(np.int64)
    return np.bincount(c, minlength=int(cls.max()) + 1 if ok.any() else 0)


def majority_per_cell(cell_id, cls, cells_sorted):
    """Majority class per cell (cls = -1 missing). Returns int32 (n_cells)."""
    out = np.full(len(cells_sorted), -1, np.int32)
    ok = cls >= 0
    if not ok.any():
        return out
    ci = np.searchsorted(cells_sorted, cell_id[ok])
    key = ci.astype(np.int64) * (1 << 24) + cls[ok].astype(np.int64)
    u, n = np.unique(key, return_counts=True)
    uc = (u >> 24); ucl = (u & ((1 << 24) - 1))
    order = np.lexsort((-n, uc))
    uc, ucl = uc[order], ucl[order]
    first = np.r_[True, uc[1:] != uc[:-1]]
    out[uc[first]] = ucl[first].astype(np.int32)
    return out
