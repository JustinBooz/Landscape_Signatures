"""Diagnosis of the s19c matched-stratum probe residual (2026-08-10).

The probe's own diagnostic reports rho(rank90_stratified, n_strata) = 0.45 on the
qualifying h3_r6 cells — it did NOT drop versus the uniform arm. This script asks
WHY, with three cheap manifest-only measurements:

  1. do the matched and water-filling arms coincide at c = 1?  (if they do, the
     whole compensation reduces to EXCLUDING under-covered cells)
  2. is n_strata simply the cell's OBSERVED AREA?  (1000 strata drawn from a
     wide support are farther apart than 1000 drawn from a narrow one)
  3. does the residual survive conditioning on that spatial extent?

CPU-only, no embeddings, ~1 min.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

SFX = sys.argv[1] if len(sys.argv) > 1 else "_capstrat_probe"
OUT = config.OUTPUT_DIR


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 3 else np.nan


def partial_rho(x, y, z):
    """Spearman partial correlation of x,y given z (rank-linear residuals)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    rx, ry, rz = (rankdata(v[ok]) for v in (x, y, z))
    Z = np.c_[np.ones(rz.size), rz]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


diag = pd.read_parquet(os.path.join(OUT, f"ws1_capture_bias_diagnostic{SFX}.parquet"))
d = diag[diag.eligible_both].copy()
print(f"measured comparison set: {len(d)} h3_r6 cells\n")

print("1. DO THE ARMS COINCIDE AT c = 1?")
for a, b in (("stratified", "waterfill"), ("uniform", "stratified"),
             ("uniform", "waterfill")):
    ca, cb = f"rank90_{a}", f"rank90_{b}"
    if ca in d.columns and cb in d.columns:
        print(f"   rho(rank90_{a}, rank90_{b}) = {rho(d[ca], d[cb]):.3f}  "
              f"median|diff| = {float((d[ca]-d[cb]).abs().median()):.1f}")

# ---- spatial extent of each cell's occupied support -------------------------
man = pd.read_parquet(os.path.join(OUT, "manifest.parquet"),
                      columns=["lv95_easting", "lv95_northing"])
e = man["lv95_easting"].to_numpy(np.float64)
n = man["lv95_northing"].to_numpy(np.float64)
del man
units = pd.read_parquet(os.path.join(OUT, "ws1_units.parquet"),
                        columns=["h3_r6"])["h3_r6"]
want = set(d.unit.astype(str))
ucode, cats = pd.factorize(units, use_na_sentinel=True)
keep_code = {i: str(c) for i, c in enumerate(cats) if str(c) in want}
order = np.argsort(ucode, kind="stable")
uc_s = ucode[order]
starts = np.searchsorted(uc_s, np.arange(len(cats)), side="left")
ends = np.searchsorted(uc_s, np.arange(len(cats)), side="right")

recs = []
for code, uname in keep_code.items():
    rows = order[starts[code]:ends[code]]
    ex = np.floor(e[rows] / 50.0).astype(np.int64)
    ny = np.floor(n[rows] / 50.0).astype(np.int64)
    key = ex * np.int64(1 << 24) + (ny - ny.min())
    uk, idx = np.unique(key, return_index=True)
    sx, sy = e[rows][idx], n[rows][idx]           # one point per occupied site
    cx, cy = sx.mean(), sy.mean()
    disp = float(np.sqrt(((sx - cx) ** 2 + (sy - cy) ** 2).mean()))
    recs.append({"unit": uname, "n_sites": int(uk.size),
                 "support_rms_radius_m": disp,
                 "support_bbox_km2": float((sx.max() - sx.min())
                                           * (sy.max() - sy.min()) / 1e6)})
sp = pd.DataFrame(recs)
d = d.merge(sp, left_on=d.unit.astype(str), right_on="unit", suffixes=("", "_sp"))

print("\n2. IS n_strata JUST THE OBSERVED AREA?")
print(f"   rho(n_strata, support_rms_radius_m) = "
      f"{rho(d.n_strata, d.support_rms_radius_m):.3f}")
print(f"   rho(n_strata, support_bbox_km2)     = "
      f"{rho(d.n_strata, d.support_bbox_km2):.3f}")

print("\n3. WHAT DOES THE MATCHED FIELD TRACK?")
for cov in ("n_strata", "support_rms_radius_m", "support_bbox_km2", "n_frames"):
    print(f"   rho(rank90_stratified, {cov:22s}) = {rho(d.rank90_stratified, d[cov]):+.3f}"
          f"   [uniform {rho(d.rank90_uniform, d[cov]):+.3f}]")
print(f"\n   partial rho(rank90_stratified, n_strata | support_rms_radius) = "
      f"{partial_rho(d.rank90_stratified, d.n_strata, d.support_rms_radius_m):+.3f}")
print(f"   partial rho(rank90_stratified, support_rms_radius | n_strata) = "
      f"{partial_rho(d.rank90_stratified, d.support_rms_radius_m, d.n_strata):+.3f}")

out = os.path.join(OUT, f"ws1_capture_probe_diagnosis{SFX}.parquet")
d[["unit", "n_frames", "n_strata", "n_sites", "support_rms_radius_m",
   "support_bbox_km2", "rank90_uniform", "rank90_stratified"]
  + ([f"rank90_{w}" for w in ("waterfill",) if f"rank90_waterfill" in d.columns])
  ].to_parquet(out, index=False)
print(f"\nwrote {out}")
