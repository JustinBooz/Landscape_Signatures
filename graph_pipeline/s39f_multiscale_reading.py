#!/usr/bin/env python
"""s39f — Gaussian-kernel multi-scale reading of the regional atoms (design note Amendment 1, 2026-09-07;
user ruling ~01:00: "where an atom concentrates as a function of scale, regardless of the refit outcome").

Input: the capture-residualized 1-km cell field of every powered atom (`fields/field_mean_resid.npy`, observed
cells) on the frame lattice with occupancy O. For σ in {1, 2, 5} km the Nadaraya-Watson smoothed field
F_σ = (G_σ * (F·O)) / (G_σ * O) (Gaussian, truncated at 3σ; masked where the kernel occupancy weight < 0.5 of one
cell). Per atom × σ: peak z (max standardized F_σ over observed cells), concentration (share of the positive
smoothed mass in the top 1 % of cells), peak location, hot area (cells with z ≥ 3 in the peak's component).
Null: block permutation of the atom's cell values among observed cells with blocks of side 2σ (within-block
structure kept), K draws, empirical p + POT-GPD tail (ea04), one BH family per scale (q = 0.01) — a badge, never
a filter; percentile among all atoms reported beside. Battery (planted blobs of known σ) marker-gated.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
from element_atlas.ea_common import bh_q, gpd_tail_vectorised, log  # noqa: E402

STEP = "s39f"
SCALES_KM = (1, 2, 5)
K_DRAWS = 200
SEED = 20260902
CHUNK = 256
Z_HOT = 3.0
TOP_FRAC = 0.01
BATTERY_ROOT = os.path.join(_HERE, "outputs_synthetic", "regional_atoms_battery")
MARKER = os.path.join(BATTERY_ROOT, "MULTISCALE_BATTERY_CERTIFIED.marker")


def code_sha1():
    h = hashlib.sha1()
    for f in ("s39f_multiscale_reading.py", os.path.join("element_atlas", "ea_common.py")):
        h.update(open(os.path.join(_HERE, f), "rb").read())
    return h.hexdigest()


def marker_valid():
    if not os.path.exists(MARKER):
        return False, "missing"
    m = json.load(open(MARKER))
    if m.get("verdict") != "PASS":
        return False, f"verdict={m.get('verdict')}"
    if m.get("code_sha1") != code_sha1():
        return False, "code changed since certification"
    return True, "ok"


class Lattice:
    def __init__(self, gx, gy, cell_m=1000.0):
        self.x0, self.y0 = int(gx.min()), int(gy.min())
        self.gx = gx - self.x0; self.gy = gy - self.y0
        self.W, self.H = int(self.gx.max()) + 1, int(self.gy.max()) + 1
        self.O = np.zeros((self.W, self.H), np.float32); self.O[self.gx, self.gy] = 1.0
        self.n = len(gx); self.cell_m = cell_m
        self.den = {}; self.w0 = {}
        for s in SCALES_KM:
            sig = s * 1000.0 / cell_m
            self.den[s] = ndimage.gaussian_filter(self.O, sig, truncate=3.0, mode="constant")
            delta = np.zeros((self.W, self.H), np.float32); delta[self.W // 2, self.H // 2] = 1.0
            self.w0[s] = float(ndimage.gaussian_filter(delta, sig, truncate=3.0, mode="constant").max())

    def smooth(self, X, s, O=None):
        """X: (W, H, c) field on the grid (zeros off-lattice). Returns F_σ on the grid and the valid mask.
        O: alternative occupancy (a permuted draw carries its holes with it)."""
        sig = s * 1000.0 / self.cell_m
        num = ndimage.gaussian_filter(X, (sig, sig, 0), truncate=3.0, mode="constant")
        if O is None:
            den, Oc = self.den[s], self.O
        else:
            den, Oc = ndimage.gaussian_filter(O, sig, truncate=3.0, mode="constant"), O
        valid = (den >= 0.5 * self.w0[s]) & (Oc > 0)
        Fs = np.zeros_like(num)
        Fs[valid] = num[valid] / den[valid][:, None]
        return Fs, valid

    def log_response(self, X, s):
        """Scale-normalized Laplacian response σ²·(−∇²F_σ) at scale σ (Lindeberg's blob-scale statistic, maximal at
        σ ≈ the blob's own width), computed on the HOLE-FILLED Nadaraya–Watson field (the raw field's zeros at unobserved
        cells would dominate the Laplacian at small σ) with a 5-point finite-difference Laplacian in cell units."""
        sig = s * 1000.0 / self.cell_m
        num = ndimage.gaussian_filter(X, (sig, sig, 0), truncate=3.0, mode="constant")
        den = self.den[s]
        fill = np.zeros_like(num); ok = den > 1e-6 * self.w0[s]
        fill[ok] = num[ok] / den[ok][:, None]
        lap = (np.roll(fill, 1, 0) + np.roll(fill, -1, 0) + np.roll(fill, 1, 1) + np.roll(fill, -1, 1) - 4 * fill)
        return -(sig ** 2) * lap                                     # averaged over the peak's hot component in stats()

    def stats(self, Fs, valid, R=None):
        """Per atom: peak z, peak cell index (grid), concentration, hot area, blob-scale response over the hot component."""
        V = Fs[valid]                                              # (n_valid, c)
        mu = V.mean(0); sd = V.std(0) + 1e-12
        Z = (V - mu) / sd
        peak = Z.max(0)
        arg = Z.argmax(0)
        vi = np.argwhere(valid)                                    # (n_valid, 2)
        pk = vi[arg]                                               # (c, 2) grid coords of the peak
        P = np.clip(V, 0, None)
        k = max(1, int(np.ceil(TOP_FRAC * V.shape[0])))
        top = -np.partition(-P, k - 1, axis=0)[:k]
        conc = top.sum(0) / np.maximum(P.sum(0), 1e-30)
        hot = np.zeros(V.shape[1], np.int64); resp = np.zeros(V.shape[1], np.float32)
        Zg = np.zeros(Fs.shape, np.float32); Zg[valid] = Z
        for j in range(V.shape[1]):
            lab, _ = ndimage.label(Zg[:, :, j] >= Z_HOT)
            l0 = lab[pk[j, 0], pk[j, 1]]
            comp = (lab == l0) if l0 > 0 else None
            hot[j] = int(comp.sum()) if comp is not None else 0
            if R is not None:                                      # blob-scale response averaged over the peak's hot component
                resp[j] = float(R[:, :, j][comp].mean()) if comp is not None else float(R[pk[j, 0], pk[j, 1], j])
        return peak, pk, conc, hot, resp

    def block_permute(self, X, s, rng):
        """Permute blocks of side σ/2 (min 1 cell; values AND their occupancy holes together) among occupied block
        positions: structure below the block side is kept, structure beyond it is broken — a blob of width σ is split
        into ≥ 4 pieces through its core, so its smoothed peak drops under the null. X: (W,H,c). Returns (Xn, On)."""
        b = max(1, int(round(0.5 * s * 1000.0 / self.cell_m)))
        nbx, nby = -(-self.W // b), -(-self.H // b)
        Wp, Hp = nbx * b, nby * b
        Xp = np.zeros((Wp, Hp, X.shape[2]), X.dtype); Xp[:self.W, :self.H] = X
        Op = np.zeros((Wp, Hp), np.float32); Op[:self.W, :self.H] = self.O
        blocks = Xp.reshape(nbx, b, nby, b, -1).transpose(0, 2, 1, 3, 4).reshape(nbx * nby, b, b, -1)
        oblk = Op.reshape(nbx, b, nby, b).transpose(0, 2, 1, 3).reshape(nbx * nby, b, b)
        occupied = np.flatnonzero(oblk.reshape(nbx * nby, -1).sum(1) > 0)
        perm = rng.permutation(occupied)
        blocks_new = blocks.copy(); blocks_new[occupied] = blocks[perm]
        oblk_new = oblk.copy(); oblk_new[occupied] = oblk[perm]
        Xn = blocks_new.reshape(nbx, nby, b, b, -1).transpose(0, 2, 1, 3, 4).reshape(Wp, Hp, -1)[:self.W, :self.H]
        On = oblk_new.reshape(nbx, nby, b, b).transpose(0, 2, 1, 3).reshape(Wp, Hp)[:self.W, :self.H]
        return np.ascontiguousarray(Xn), np.ascontiguousarray(On)


def run_reading(F, gx, gy, cells_id, atoms, out, k_draws=K_DRAWS, seed=SEED, step=STEP, cell_m=1000.0):
    """F: (n_obs, M) residual field over observed cells; gx, gy their grid coords; atoms: atom ids (M)."""
    t0 = time.time()
    L = Lattice(gx, gy, cell_m)
    n, M = F.shape
    rows = []
    n_top = 25
    for a0 in range(0, M, CHUNK):
        a1 = min(a0 + CHUNK, M)
        X = np.zeros((L.W, L.H, a1 - a0), np.float32); X[L.gx, L.gy] = F[:, a0:a1]
        for s in SCALES_KM:
            Fs, valid = L.smooth(X, s)
            peak, pk, conc, hot, log_resp = L.stats(Fs, valid, R=L.log_response(X, s))
            rng = np.random.default_rng(seed + 7919 * s)
            top_pk = np.full((n_top, a1 - a0), -np.inf, np.float32); top_cc = np.full((n_top, a1 - a0), -np.inf, np.float32)
            ge_pk = np.zeros(a1 - a0, np.int64); ge_cc = np.zeros(a1 - a0, np.int64)
            for d in range(k_draws):
                Xn, On = L.block_permute(X, s, rng)
                Fn, vn = L.smooth(Xn, s, O=On)
                Vn = Fn[vn]; Zn = (Vn - Vn.mean(0)) / (Vn.std(0) + 1e-12); pk_n = Zn.max(0)
                Pn = np.clip(Vn, 0, None); kk = max(1, int(np.ceil(TOP_FRAC * Vn.shape[0])))
                cc_n = (-np.partition(-Pn, kk - 1, axis=0)[:kk]).sum(0) / np.maximum(Pn.sum(0), 1e-30)
                ge_pk += pk_n >= peak; ge_cc += cc_n >= conc
                for arr, val in ((top_pk, pk_n), (top_cc, cc_n)):
                    j = arr.argmin(0); cur = np.take_along_axis(arr, j[None], 0)[0]; beat = val > cur
                    if beat.any():
                        np.put_along_axis(arr, j[None], np.where(beat, val, cur)[None], 0)
            p_pk = (ge_pk + 1.0) / (k_draws + 1.0); p_cc = (ge_cc + 1.0) / (k_draws + 1.0)
            for ge, top, obs, p in ((ge_pk, top_pk, peak, p_pk), (ge_cc, top_cc, conc, p_cc)):
                fl = ge == 0
                if fl.any():
                    Xt = np.sort(top[:, fl].T.astype(np.float64), axis=1)
                    ok = np.isfinite(Xt).all(1)
                    if ok.any():
                        pg = gpd_tail_vectorised(Xt[ok], obs[fl][ok].astype(np.float64), np.full(int(ok.sum()), k_draws))
                        idx = np.flatnonzero(fl)[ok]; p[idx] = np.minimum(pg, p[idx])
            for j in range(a1 - a0):
                rows.append({"atom": int(atoms[a0 + j]), "scale_km": s, "peak_z": float(peak[j]), "p_peak": float(p_pk[j]),
                             "log_response": float(log_resp[j]),
                             "concentration": float(conc[j]), "p_conc": float(p_cc[j]), "hot_area_cells": int(hot[j]),
                             "peak_gx": int(pk[j, 0] + L.x0), "peak_gy": int(pk[j, 1] + L.y0),
                             "peak_E": float((pk[j, 0] + L.x0 + 0.5) * cell_m), "peak_N": float((pk[j, 1] + L.y0 + 0.5) * cell_m)})
        if (a0 // CHUNK) % 5 == 0:
            log(step, f"atoms {a1:,}/{M:,} ({(time.time() - t0) / 60:.1f} min)")
    prof = pd.DataFrame(rows)
    for s in SCALES_KM:
        m = prof.scale_km == s
        prof.loc[m, "q_peak"] = bh_q(prof.loc[m, "p_peak"].to_numpy())
        prof.loc[m, "q_conc"] = bh_q(prof.loc[m, "p_conc"].to_numpy())
        prof.loc[m, "peak_pct"] = prof.loc[m, "peak_z"].rank(pct=True)
        prof.loc[m, "conc_pct"] = prof.loc[m, "concentration"].rank(pct=True)
    prof["sig_peak"] = prof.q_peak <= 0.01
    piv = prof.pivot(index="atom", columns="scale_km", values="peak_z")
    pivR = prof.pivot(index="atom", columns="scale_km", values="log_response")
    summ = pd.DataFrame({"atom": piv.index.to_numpy(),
                         "characteristic_scale_km": pivR.idxmax(axis=1).to_numpy(),
                         **{f"log_response_{s}km": pivR[s].to_numpy() for s in SCALES_KM},
                         **{f"peak_z_{s}km": piv[s].to_numpy() for s in SCALES_KM},
                         "n_sig_scales": prof.groupby("atom").sig_peak.sum().reindex(piv.index).to_numpy()})
    mdir = os.path.join(out, "multiscale"); os.makedirs(mdir, exist_ok=True)
    prof.to_parquet(os.path.join(mdir, "atom_scale_profile.parquet"), index=False)
    summ.to_parquet(os.path.join(mdir, "atom_scale_summary.parquet"), index=False)
    meta = {"scales_km": list(SCALES_KM), "k_draws": k_draws, "seed": seed, "n_atoms": int(M), "n_cells": int(n),
            "grid": [L.W, L.H], "null": "block permutation (values + occupancy), block side σ/2 (min 1 cell)", "characteristic_scale": "argmax over σ of the scale-normalized LoG response at the peak", "top_frac": TOP_FRAC, "z_hot": Z_HOT,
            "characteristic_scale_counts": summ.characteristic_scale_km.value_counts().to_dict(),
            "n_sig_peak_per_scale": {int(s): int(prof[(prof.scale_km == s)].sig_peak.sum()) for s in SCALES_KM},
            "seconds": time.time() - t0}
    with open(os.path.join(mdir, "multiscale_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(step, f"multi-scale reading: characteristic scales {meta['characteristic_scale_counts']}; significant peaks per scale "
              f"{meta['n_sig_peak_per_scale']} ({meta['seconds'] / 60:.1f} min)")
    return prof, summ


def run_real(out, k_draws=K_DRAWS):
    ok, why = marker_valid()
    if not ok:
        raise SystemExit(f"[s39f] REFUSED: battery marker {why}; run `s39f_multiscale_reading.py battery` first")
    if os.path.exists(os.path.join(out, "multiscale", "atom_scale_summary.parquet")):
        log(STEP, "SKIP (exists)"); return 0
    cells = pd.read_parquet(os.path.join(out, "cells.parquet"))
    el = pd.read_parquet(os.path.join(out, "elements.parquet"))
    obs = cells.powered.to_numpy()
    eidx = np.flatnonzero(el.powered.to_numpy() & ~el.dead.to_numpy())
    Fr = np.load(os.path.join(out, "fields", "field_mean_resid.npy"), mmap_mode="r")
    F = np.ascontiguousarray(Fr[obs][:, eidx], np.float32)
    log(STEP, f"{len(eidx):,} atoms x {int(obs.sum()):,} observed cells; K = {k_draws}")
    run_reading(F, cells.gx.to_numpy()[obs], cells.gy.to_numpy()[obs], cells.cell.to_numpy()[obs], el.atom.to_numpy()[eidx], out, k_draws)
    return 0


def run_battery(k_draws=100, seed=20260907):
    from scipy.ndimage import gaussian_filter
    t0 = time.time(); rng = np.random.default_rng(seed)
    W, H = 300, 200
    occ = rng.uniform(size=(W, H)) < 0.85                         # observed lattice with holes
    gx, gy = np.nonzero(occ); n = len(gx)
    kinds, truth, cols = [], [], []
    for s in SCALES_KM:                                            # 15 planted blobs per scale
        for _ in range(15):
            cx, cy = rng.uniform(20, W - 20), rng.uniform(20, H - 20)
            f = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * s ** 2)) * 1.0 + rng.normal(0, 0.15, n)
            cols.append(f); kinds.append("planted"); truth.append((s, cx, cy))
    for _ in range(40):                                            # smooth low-amplitude nulls (no blob)
        g = gaussian_filter(rng.normal(size=(W, H)), 5.0); g = g / g.std()
        cols.append(0.08 * g[gx, gy] + rng.normal(0, 0.15, n)); kinds.append("null"); truth.append((None, None, None))
    for _ in range(5):                                             # global atoms: flat + noise
        cols.append(0.5 + rng.normal(0, 0.15, n)); kinds.append("global"); truth.append((None, None, None))
    for _ in range(20):                                            # SPIKY nulls: heavy-tailed single-cell values, NO spatial clustering
        f = rng.normal(0, 0.15, n)                                 # (the real atom fields look like this — the 2026-09-09 finding)
        spikes = rng.choice(n, 40, replace=False); f[spikes] += rng.lognormal(1.5, 0.6, 40)
        cols.append(f); kinds.append("spiky_null"); truth.append((None, None, None))
    F = np.stack(cols, 1).astype(np.float32); kinds = np.array(kinds)
    out = os.path.join(BATTERY_ROOT, "multiscale_battery"); os.makedirs(out, exist_ok=True)
    prof, summ = run_reading(F, gx, gy, np.arange(n), np.arange(F.shape[1]), out, k_draws=k_draws, seed=seed, step="s39f-battery")
    # verdicts
    pl = np.flatnonzero(kinds == "planted")
    cs = summ.set_index("atom").characteristic_scale_km
    ok_scale = np.mean([cs[a] == truth[a][0] for a in pl])
    dist_ok = []
    sig_own = []
    for a in pl:
        s, cx, cy = truth[a]
        r = prof[(prof.atom == a) & (prof.scale_km == s)].iloc[0]
        dist_ok.append(np.hypot(r.peak_gx - cx, r.peak_gy - cy) <= 2 * s)
        sig_own.append(bool(r.q_peak <= 0.01))
    nl = np.flatnonzero(kinds == "null"); gl = np.flatnonzero(kinds == "global"); sp = np.flatnonzero(kinds == "spiky_null")
    null_ok = np.mean([prof[(prof.atom == a) & (prof.scale_km == 5)].q_peak.iloc[0] > 0.01 for a in nl])
    glob_ok = np.mean([(prof[prof.atom == a].q_peak > 0.01).all() for a in gl])
    # concentration arms (the statistic reported as primary on real data, 2026-09-09): planted blobs must be
    # concentration-significant at their own scale; smooth nulls, spiky nulls and global atoms must not be.
    sig_conc = [bool(prof[(prof.atom == a) & (prof.scale_km == truth[a][0])].q_conc.iloc[0] <= 0.01) for a in pl]
    conc_null = np.mean([(prof[prof.atom == a].q_conc > 0.01).all() for a in nl])
    conc_spiky = np.mean([(prof[prof.atom == a].q_conc > 0.01).all() for a in sp])
    conc_glob = np.mean([(prof[prof.atom == a].q_conc > 0.01).all() for a in gl])
    arms = {"characteristic_scale": {"frac": float(ok_scale), "pass": bool(ok_scale >= 0.8)},
            "peak_location": {"frac": float(np.mean(dist_ok)), "pass": bool(np.mean(dist_ok) >= 0.9)},
            "null_not_significant_5km": {"frac": float(null_ok), "pass": bool(null_ok >= 0.95)},
            "global_never_significant": {"frac": float(glob_ok), "pass": bool(glob_ok >= 0.99)},
            "planted_significant_own_scale": {"frac": float(np.mean(sig_own)), "pass": bool(np.mean(sig_own) >= 0.9)},
            "conc_planted_significant": {"frac": float(np.mean(sig_conc)), "pass": bool(np.mean(sig_conc) >= 0.9)},
            "conc_smooth_null_not_significant": {"frac": float(conc_null), "pass": bool(conc_null >= 0.95)},
            "conc_spiky_null_not_significant": {"frac": float(conc_spiky), "pass": bool(conc_spiky >= 0.95)},
            "conc_global_not_significant": {"frac": float(conc_glob), "pass": bool(conc_glob >= 0.95)}}
    verdict = "PASS" if all(v["pass"] for v in arms.values()) else "FAIL"
    with open(MARKER, "w") as f:
        json.dump({"verdict": verdict, "code_sha1": code_sha1(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "arms": arms, "k_draws": k_draws, "seconds": time.time() - t0}, f, indent=1)
    log("s39f-battery", f"{verdict} {json.dumps(arms)} ({time.time() - t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["battery", "run"])
    ap.add_argument("--out", default=os.path.join(_HERE, "outputs_v2_7b", "regional_atoms"))
    ap.add_argument("--k-draws", type=int, default=None)
    a = ap.parse_args()
    if a.step == "battery":
        return run_battery(k_draws=a.k_draws or 100)
    return run_real(a.out, k_draws=a.k_draws or K_DRAWS)


if __name__ == "__main__":
    raise SystemExit(main())
