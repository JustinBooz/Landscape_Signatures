#!/usr/bin/env python
"""grounding.inventories — BLN / ISOS institutional-designation concordance (Tier 2).

PROXY KIND: institutional designation. BLN (Bundesinventar der Landschaften und
Naturdenkmäler) marks landscapes the federal inventory deems of national importance;
ISOS (Bundesinventar der schützenswerten Ortsbilder) marks townscapes. Both encode a
committee's judgement of landscape/townscape character — an interim human-perception
proxy for validating that the embedding space measures human landscape perception
(the construct; real field experiments are future work).

QUESTION: do BLN areas occupy DISTINCTIVE embedding regions / axis scores versus
MATCHED non-BLN terrain? The matching is the point: BLN over-samples the Alps, so an
unmatched comparison mostly re-measures elevation. Members are matched to non-member
rows on (elevation band × STL class) strata, killing the trivial Alps effect; the
naive (unmatched) effect is reported alongside so the elevation share is visible.
ISOS runs through the same machinery; `--highlight-axes` puts the (externally named,
e.g. architecture-relevant) axes first in the report — relevance is an input, never
hard-coded here.

NULL (spatial, never i.i.d.): torus-shift of the cell-level membership field over the
LV95 lattice (the s20 cell-mosaic / interrogation.cav convention) — the inventory
footprint's spatial granularity is preserved, its placement is broken, and the full
match-then-measure pipeline is re-run per shift. An axis whose matched effect does
not exceed this null is spatially generic, not inventory-specific.

REPORTING: characterization, not pass/fail (standing feedback). Outputs:
<outputs>/grounding/inventory_{bln|isos}_concordance.parquet + _report.md + _meta.json.

DATA-GATED: refuses loudly when the fetched geodata is absent —
  conda run -n baukultur_vpr python scripts/one_off/fetch_grounding_data.py --only bln,isos
CPU-only. Known-answer check: python -m graph_pipeline.grounding.inventories --selftest
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import glob
import json
import sys

import numpy as np

try:
    from ..interrogation import io as iio
except ImportError:  # pragma: no cover — direct-script invocation
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    from graph_pipeline.interrogation import io as iio  # type: ignore

_REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")
DEFAULT_DATA_DIR = os.environ.get(
    "GROUNDING_DATA_DIR", os.path.join(_REPO, "data", "grounding"))

N_TORUS_SHIFTS = 20
TORUS_CELL_M = 5000.0
ELEV_BAND_M = 100.0
MAX_PER_STRATUM = 2000
FETCH_HINT = ("conda run -n baukultur_vpr python "
              "scripts/one_off/fetch_grounding_data.py --only {src}")


# ---------------------------------------------------------------------------
# pure primitives (selftest-covered; no file IO)
# ---------------------------------------------------------------------------
def points_in_polygons(xy: np.ndarray, geoms) -> np.ndarray:
    """Boolean membership of (n,2) LV95 points in a list of shapely polygons
    (STRtree bulk query — never a python loop over 7.2M rows)."""
    import shapely
    from shapely.strtree import STRtree
    pts = shapely.points(np.asarray(xy, dtype=np.float64))
    tree = STRtree(list(geoms))
    hit = tree.query(pts, predicate="intersects")   # (2, n_matches): [pt_i, geom_i]
    member = np.zeros(len(xy), dtype=bool)
    if hit.size:
        member[np.unique(hit[0])] = True
    return member


def elevation_band(elev: np.ndarray, band_m: float = ELEV_BAND_M) -> np.ndarray:
    """Integer elevation band per row; -1 for non-finite elevations."""
    out = np.full(len(elev), -1, dtype=np.int64)
    ok = np.isfinite(elev)
    out[ok] = np.floor(elev[ok] / band_m).astype(np.int64)
    return out


def strata_ids(bands: np.ndarray, stl: np.ndarray) -> np.ndarray:
    """Factorized (elevation band × STL class) stratum id; -1 where either is missing."""
    ok = (bands >= 0) & (stl >= 0)
    key = bands * 10_000 + stl          # STL TYP_NR < 10k by construction
    out = np.full(len(bands), -1, dtype=np.int64)
    _, inv = np.unique(key[ok], return_inverse=True)
    out[ok] = inv
    return out


def matched_cohort(member: np.ndarray, strata: np.ndarray, rng,
                   max_per_stratum: int = MAX_PER_STRATUM):
    """Exact stratified matching: within every stratum containing BOTH members and
    non-members, draw an equal number from each side (min of the two counts, capped).
    Returns (mem_idx, ctl_idx) row-index arrays of equal length."""
    valid = strata >= 0
    mem_idx_all, ctl_idx_all = [], []
    for s in np.unique(strata[valid]):
        rows = np.flatnonzero(strata == s)
        m = rows[member[rows]]
        c = rows[~member[rows]]
        if len(m) == 0 or len(c) == 0:
            continue
        k = min(len(m), len(c), max_per_stratum)
        mem_idx_all.append(m if len(m) == k else rng.choice(m, k, replace=False))
        ctl_idx_all.append(c if len(c) == k else rng.choice(c, k, replace=False))
    if not mem_idx_all:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(mem_idx_all), np.concatenate(ctl_idx_all)


def standardized_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with pooled SD; NaN-safe; 0 when both sides are constant."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def axis_effects(scores: np.ndarray, mem_idx: np.ndarray,
                 ctl_idx: np.ndarray) -> np.ndarray:
    """Per-column standardized mean difference member-vs-control."""
    return np.array([standardized_diff(scores[mem_idx, j], scores[ctl_idx, j])
                     for j in range(scores.shape[1])])


def balance_report(elev: np.ndarray, stl: np.ndarray, member: np.ndarray,
                   mem_idx: np.ndarray, ctl_idx: np.ndarray) -> dict:
    """Covariate balance before (all members vs all non-members) and after matching:
    elevation SMD + STL-class total-variation distance. Post-match values ≈ 0 are the
    evidence that the trivial-Alps channel is closed."""
    def stl_tvd(ia, ib):
        classes = np.unique(np.concatenate([stl[ia], stl[ib]]))
        classes = classes[classes >= 0]
        if len(classes) == 0:
            return float("nan")
        pa = np.array([(stl[ia] == c).mean() for c in classes])
        pb = np.array([(stl[ib] == c).mean() for c in classes])
        return float(0.5 * np.abs(pa - pb).sum())

    all_m, all_c = np.flatnonzero(member), np.flatnonzero(~member)
    return {
        "elev_smd_pre": standardized_diff(elev[all_m], elev[all_c]),
        "elev_smd_post": standardized_diff(elev[mem_idx], elev[ctl_idx]),
        "stl_tvd_pre": stl_tvd(all_m, all_c),
        "stl_tvd_post": stl_tvd(mem_idx, ctl_idx),
        "n_matched_pairs": int(len(mem_idx)),
        "member_frac": float(member.mean()),
    }


def torus_shift_membership(member: np.ndarray, xy: np.ndarray, rng,
                           cell_m: float = TORUS_CELL_M) -> np.ndarray:
    """One torus-shifted null membership field: the CELL-level majority-membership
    field is toroidally shifted over the LV95 lattice; each row takes its donor
    cell's majority. Footprint granularity preserved, placement broken (the s20 /
    cav spatial-null convention). Empty donor cells draw from the marginal rate."""
    ix = np.floor(xy[:, 0] / cell_m).astype(np.int64)
    iy = np.floor(xy[:, 1] / cell_m).astype(np.int64)
    ix -= ix.min()
    iy -= iy.min()
    nx, ny = ix.max() + 1, iy.max() + 1
    key = ix * ny + iy
    n_cells = nx * ny
    cnt = np.bincount(key, minlength=n_cells)
    mem_cnt = np.bincount(key, weights=member.astype(np.float64), minlength=n_cells)
    majority = np.full(n_cells, -1, dtype=np.int8)
    pop = cnt > 0
    majority[pop] = (mem_cnt[pop] * 2 >= cnt[pop]).astype(np.int8)
    sx = rng.integers(1, max(2, nx))
    sy = rng.integers(1, max(2, ny))
    donor = ((ix + sx) % nx) * ny + (iy + sy) % ny
    out = majority[donor]
    empty = out < 0
    if empty.any():
        out[empty] = (rng.random(int(empty.sum())) < member.mean()).astype(np.int8)
    return out.astype(bool)


def torus_null_effects(scores: np.ndarray, member: np.ndarray, strata: np.ndarray,
                       xy: np.ndarray, rng, n_shifts: int = N_TORUS_SHIFTS,
                       cell_m: float = TORUS_CELL_M,
                       max_per_stratum: int = MAX_PER_STRATUM) -> np.ndarray:
    """(n_shifts, n_axes) matched effects under the torus null — the FULL
    match-then-measure pipeline runs on every shifted membership field."""
    out = np.full((n_shifts, scores.shape[1]), np.nan)
    for b in range(n_shifts):
        mem_b = torus_shift_membership(member, xy, rng, cell_m=cell_m)
        mi, ci = matched_cohort(mem_b, strata, rng, max_per_stratum=max_per_stratum)
        if len(mi) == 0:
            continue
        out[b] = axis_effects(scores, mi, ci)
    return out


def empirical_p_two_sided(null_effects: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Per-axis two-sided empirical p vs the torus null (|d_null| >= |d_obs|)."""
    absn = np.abs(null_effects)
    p = np.empty(len(observed))
    for j, d in enumerate(observed):
        col = absn[:, j]
        col = col[np.isfinite(col)]
        p[j] = (1.0 + (col >= abs(d)).sum()) / (1.0 + len(col))
    return p


def probe_separability(X: np.ndarray, mem_idx: np.ndarray, ctl_idx: np.ndarray,
                       blocks: np.ndarray, seed: int = 0) -> float:
    """Balanced accuracy of a logistic member-vs-matched-control probe on the
    embedding-region features, scored on held SPATIAL blocks (never a row split)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    idx = np.concatenate([mem_idx, ctl_idx])
    y = np.concatenate([np.ones(len(mem_idx)), np.zeros(len(ctl_idx))])
    b = blocks[idx]
    rng = np.random.default_rng(seed)
    uniq = np.unique(b)
    if len(uniq) < 3:
        return float("nan")
    test_blocks = rng.choice(uniq, size=max(1, int(round(0.3 * len(uniq)))),
                             replace=False)
    te = np.isin(b, test_blocks)
    tr = ~te
    if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
        return float("nan")
    m = LogisticRegression(max_iter=1000).fit(X[idx[tr]], y[tr])
    return float(balanced_accuracy_score(y[te], m.predict(X[idx[te]])))


# ---------------------------------------------------------------------------
# data loading (run mode; every load fails loudly)
# ---------------------------------------------------------------------------
def load_inventory_polygons(inventory: str, data_dir: str):
    """Fetched BLN/ISOS geodata -> list of shapely geometries in EPSG:2056.
    Refuses loudly (naming the fetch command) when nothing has been landed."""
    sub = os.path.join(data_dir, inventory)
    manifest_p = os.path.join(data_dir, "grounding_manifest.json")
    hint = FETCH_HINT.format(src=inventory)
    if not os.path.isdir(sub):
        raise FileNotFoundError(
            f"{inventory.upper()} geodata not fetched: {sub} does not exist. Run:\n  {hint}")
    cands = []
    for pat in ("*.gpkg", "*.gpkg.zip", "*.zip", "*.shp", "*.geojson"):
        cands += sorted(glob.glob(os.path.join(sub, "**", pat), recursive=True))
    if not cands:
        raise FileNotFoundError(
            f"no readable geodata under {sub} (looked for gpkg/zip/shp/geojson). Run:\n  {hint}")
    if os.path.exists(manifest_p):
        with open(manifest_p) as f:
            ent = json.load(f).get("sources", {}).get(inventory, {})
        if ent.get("status") != "complete":
            raise RuntimeError(
                f"{inventory.upper()} present but grounding manifest does not mark it "
                f"complete (status={ent.get('status')!r}) — partial fetch. Re-run:\n  {hint}")
    import geopandas as gpd
    path = cands[0]
    gdf = gpd.read_file(f"zip://{path}" if path.endswith(".zip") else path)
    if gdf.crs is None:
        raise RuntimeError(f"{path} has no CRS — refusing to guess (expected LV95/EPSG:2056)")
    gdf = gdf.to_crs("EPSG:2056")
    geoms = [g for g in gdf.geometry.values if g is not None and not g.is_empty]
    if not geoms:
        raise RuntimeError(f"{path} contains no non-empty geometries")
    print(f"[inventories] {inventory}: {len(geoms)} polygons from {path}")
    return geoms


def load_stl_rows(variant: str, n: int) -> np.ndarray:
    """Per-row STL TYP_NR (int, -1 = missing), positionally aligned — with a LOUD
    alignment check: row count must equal n, and where both the sidecar and the
    manifest carry image_id a sampled equality check must pass."""
    import pyarrow.parquet as pq
    import pandas as pd
    p = os.path.join(iio.out_dir(variant), "stl_point_validation.parquet")
    if not os.path.exists(p):
        raise FileNotFoundError(f"STL sidecar not found: {p} (run s12 for {variant})")
    if pq.ParquetFile(p).metadata.num_rows != n:
        raise RuntimeError(
            f"{p} has {pq.ParquetFile(p).metadata.num_rows} rows but the row space is "
            f"n={n} — cannot use positionally; refusing")
    stl = pd.read_parquet(p, columns=["TYP_NR", "image_id"])
    try:
        man_id = iio.manifest_cols(["image_id"], variant)["image_id"]
        rng = np.random.default_rng(0)
        chk = rng.choice(n, size=min(50_000, n), replace=False)
        if not (stl["image_id"].to_numpy()[chk] == man_id.to_numpy()[chk]).all():
            raise RuntimeError(
                f"{p} image_id does not match the manifest positionally — the sidecar "
                "is not row-aligned; refusing (silent mis-assignment class)")
    except KeyError:
        pass  # manifest without image_id column: row-count check is the best available
    return stl["TYP_NR"].fillna(-1).to_numpy(dtype=np.int64)


def load_axis_scores(variant: str, n: int):
    """Registered axis scores mapped into the row space: (n, n_axes) float32 with
    NaN where a row has no score. Returns (matrix, axis_names)."""
    import pandas as pd
    p = os.path.join(iio.out_dir(variant), "axis_atlas", "axis_scores.parquet")
    if not os.path.exists(p):
        raise FileNotFoundError(f"axis scores not found: {p} (run make_axis_atlas for {variant})")
    df = pd.read_parquet(p)
    key_cols = [c for c in df.columns if c.startswith("global_index")]
    if len(key_cols) != 1:
        raise RuntimeError(f"{p}: expected exactly one global_index* key column, "
                           f"got {key_cols}")
    axis_cols = [c for c in df.columns if c != key_cols[0]]
    gid = df[key_cols[0]].to_numpy(dtype=np.int64)
    if gid.min() < 0 or gid.max() >= n:
        raise RuntimeError(f"{p}: {key_cols[0]} out of range for row space n={n}")
    out = np.full((n, len(axis_cols)), np.nan, dtype=np.float32)
    out[gid] = df[axis_cols].to_numpy(dtype=np.float32)
    return out, axis_cols


# ---------------------------------------------------------------------------
# run mode
# ---------------------------------------------------------------------------
def run_inventory(inventory: str, args) -> dict:
    import pandas as pd
    variant = args.variant
    geoms = load_inventory_polygons(inventory, args.data_dir)
    n, _ = iio.embeddings_shape(variant)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n, size=min(args.sample, n), replace=False))
    xy = iio.lv95(variant)[idx]
    print(f"[inventories] {inventory}/{variant}: {len(idx):,} sampled rows")

    member = points_in_polygons(xy, geoms)
    if member.sum() < 200:
        raise RuntimeError(
            f"only {int(member.sum())} sampled rows fall inside {inventory.upper()} "
            "polygons — sample too small or geodata/CRS mismatch; refusing")

    elev = iio.geodata(cols=["elevation_m"], variant=variant)[
        "elevation_m"].to_numpy(dtype=np.float64)[idx]
    stl = load_stl_rows(variant, n)[idx]
    scores_full, axis_names = load_axis_scores(variant, n)
    scores = scores_full[idx]

    bands = elevation_band(elev, args.elev_band_m)
    strata = strata_ids(bands, stl)
    mem_idx, ctl_idx = matched_cohort(member, strata, rng,
                                      max_per_stratum=args.max_per_stratum)
    if len(mem_idx) < 100:
        raise RuntimeError(
            f"matching produced only {len(mem_idx)} pairs — strata too fine "
            "(--elev-band-m) or covariates too missing; refusing")

    balance = balance_report(elev, stl, member, mem_idx, ctl_idx)
    d_naive = axis_effects(scores, np.flatnonzero(member), np.flatnonzero(~member))
    d_matched = axis_effects(scores, mem_idx, ctl_idx)
    null = torus_null_effects(scores, member, strata, xy, rng,
                              n_shifts=args.n_torus, cell_m=args.torus_cell_m,
                              max_per_stratum=args.max_per_stratum)
    p_torus = empirical_p_two_sided(null, d_matched)

    blocks = ((xy[:, 0] // args.block_m).astype(np.int64) << 20) + \
        (xy[:, 1] // args.block_m).astype(np.int64)
    score_ok = np.all(np.isfinite(scores), axis=1)
    probe_ba = probe_separability(
        np.nan_to_num(scores), mem_idx[score_ok[mem_idx]],
        ctl_idx[score_ok[ctl_idx]], blocks, seed=args.seed)

    df = pd.DataFrame({
        "axis": axis_names, "d_naive": d_naive, "d_matched": d_matched,
        "null_abs_q95": np.nanquantile(np.abs(null), 0.95, axis=0),
        "null_abs_mean": np.nanmean(np.abs(null), axis=0),
        "p_torus": p_torus,
        "elevation_share": np.where(np.abs(d_naive) > 1e-9,
                                    1.0 - np.abs(d_matched) / np.abs(d_naive), np.nan),
    })
    hi = [a.strip() for a in args.highlight_axes.split(",") if a.strip()]
    df["highlighted"] = df["axis"].isin(hi)

    outd = os.path.join(iio.out_dir(variant), "grounding")
    os.makedirs(outd, exist_ok=True)
    base = os.path.join(outd, f"inventory_{inventory}_concordance")
    df.to_parquet(base + ".parquet", index=False)
    meta = {"inventory": inventory, "variant": variant, "n_polygons": len(geoms),
            "sample": int(len(idx)), "seed": args.seed,
            "elev_band_m": args.elev_band_m, "torus_cell_m": args.torus_cell_m,
            "n_torus": args.n_torus, "max_per_stratum": args.max_per_stratum,
            "balance": balance, "probe_balanced_accuracy": probe_ba,
            "p_floor": 1.0 / (1.0 + args.n_torus),
            "highlight_axes": hi}
    with open(base + "_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    _write_report(base + "_report.md", inventory, df, meta)
    print(f"[inventories] wrote {base}.parquet / _report.md")
    return meta


def _write_report(path: str, inventory: str, df, meta: dict) -> None:
    b = meta["balance"]
    lines = [
        f"# {inventory.upper()} concordance — matched institutional-designation proxy",
        "",
        f"Variant `{meta['variant']}` · {meta['sample']:,} sampled rows · "
        f"{meta['n_polygons']} polygons · member fraction {b['member_frac']:.3f} · "
        f"{b['n_matched_pairs']:,} matched pairs.",
        "",
        "Matching on (elevation band × STL class). Balance: elevation SMD "
        f"{b['elev_smd_pre']:.2f} → {b['elev_smd_post']:.2f}; STL TVD "
        f"{b['stl_tvd_pre']:.2f} → {b['stl_tvd_post']:.2f}. "
        f"Probe balanced accuracy (spatial-block folds, matched cohort): "
        f"{meta['probe_balanced_accuracy']:.3f}.",
        "",
        "Per-axis standardized effects (member vs matched control), two-sided torus "
        f"p (floor {meta['p_floor']:.3f}). CHARACTERIZATION, not a gate: `d_naive` "
        "includes the trivial Alps channel; `elevation_share` = fraction of the naive "
        "effect the matching removed.",
        "",
        "| axis | d_naive | d_matched | null |d| q95 | p_torus | elev share |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    order = np.argsort(-np.abs(df["d_matched"].to_numpy()))
    hi_first = np.concatenate([
        [i for i in order if df["highlighted"].iloc[i]],
        [i for i in order if not df["highlighted"].iloc[i]]]).astype(int)
    for i in hi_first:
        r = df.iloc[i]
        star = " **" if r["highlighted"] else ""
        lines.append(f"| {r['axis']}{star} | {r['d_naive']:.3f} | {r['d_matched']:.3f} "
                     f"| {r['null_abs_q95']:.3f} | {r['p_torus']:.3f} "
                     f"| {r['elevation_share']:.2f} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# selftest — synthetic fixtures, known answers
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] inventories.py")
    from shapely.geometry import box
    rng = np.random.default_rng(0)
    n = 24_000
    # a 100x100 km LV95 window; elevation rises east; STL = 3 elevation belts + noise
    xy = np.column_stack([rng.uniform(2_500_000, 2_600_000, n),
                          rng.uniform(1_100_000, 1_200_000, n)])
    elev = (xy[:, 0] - 2_500_000) / 100_000 * 3000.0 + rng.normal(0, 60, n)
    stl = np.digitize(elev + rng.normal(0, 150, n), [1000, 2000]).astype(np.int64)

    # "inventory": two boxes in the HIGH-elevation east (the trivial-Alps situation),
    # covering only part of that zone so same-elevation control terrain exists
    polys = [box(2_570_000, 1_110_000, 2_585_000, 1_140_000),
             box(2_575_000, 1_160_000, 2_590_000, 1_185_000)]
    member = points_in_polygons(xy, polys)
    assert 0.02 < member.mean() < 0.5, member.mean()
    # membership sanity: a point in the first box is a member
    inside = (xy[:, 0] > 2_572_000) & (xy[:, 0] < 2_583_000) & \
             (xy[:, 1] > 1_112_000) & (xy[:, 1] < 1_138_000)
    assert member[inside].all()

    # axis A = pure elevation proxy (the trivial Alps effect the matching must kill);
    # axis B = planted inventory-specific signal (elevation-independent);
    # axis C = pure noise
    scores = np.column_stack([
        (elev - elev.mean()) / elev.std() + rng.normal(0, 0.3, n),
        member * 1.0 + rng.normal(0, 0.5, n),
        rng.normal(0, 1, n)])

    bands = elevation_band(elev)
    strata = strata_ids(bands, stl)
    assert (strata[bands < 0].size == 0) or (strata[bands < 0] == -1).all()
    mem_idx, ctl_idx = matched_cohort(member, strata, rng)
    assert len(mem_idx) == len(ctl_idx) > 500
    # matched controls come from the same strata — elevation balance holds
    bal = balance_report(elev, stl, member, mem_idx, ctl_idx)
    assert abs(bal["elev_smd_pre"]) > 1.0, bal      # the Alps effect is real pre-match
    assert abs(bal["elev_smd_post"]) < 0.1, bal     # and dead post-match
    assert bal["stl_tvd_post"] < 0.05, bal

    d_naive = axis_effects(scores, np.flatnonzero(member), np.flatnonzero(~member))
    d_matched = axis_effects(scores, mem_idx, ctl_idx)
    # KNOWN ANSWERS: matching kills the trivial Alps axis, keeps the planted one
    assert d_naive[0] > 1.0, d_naive                 # naive: huge elevation effect
    assert abs(d_matched[0]) < 0.15, d_matched       # matched: gone
    assert d_matched[1] > 0.8, d_matched             # planted survives matching
    assert abs(d_matched[2]) < 0.15, d_matched       # noise stays null

    null = torus_null_effects(scores, member, strata, xy, rng, n_shifts=10)
    p = empirical_p_two_sided(null, d_matched)
    floor = 1.0 / (1.0 + 10)
    assert p[1] <= floor + 1e-9, p                   # planted: at the null floor
    assert p[2] > 0.2, p                             # noise: comfortably null
    # torus machinery: shifted membership keeps a comparable footprint area
    mem_b = torus_shift_membership(member, xy, np.random.default_rng(7))
    assert abs(mem_b.mean() - member.mean()) < 0.15

    # probe separability on the matched cohort sees the planted channel
    blocks = ((xy[:, 0] // 5000).astype(np.int64) << 20) + \
        (xy[:, 1] // 5000).astype(np.int64)
    ba = probe_separability(scores, mem_idx, ctl_idx, blocks)
    assert ba > 0.7, ba

    # standardized_diff edge cases
    assert standardized_diff(np.ones(10), np.ones(10)) == 0.0
    assert np.isnan(standardized_diff(np.array([1.0]), np.ones(10)))
    print(f"[selftest] inventories.py OK (naive Alps d={d_naive[0]:.2f} -> matched "
          f"{d_matched[0]:.2f}; planted matched d={d_matched[1]:.2f} p={p[1]:.3f}; "
          f"probe BA={ba:.2f})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--inventory", default="bln,isos",
                    help="comma list from {bln,isos}")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--sample", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--elev-band-m", type=float, default=ELEV_BAND_M)
    ap.add_argument("--torus-cell-m", type=float, default=TORUS_CELL_M)
    ap.add_argument("--n-torus", type=int, default=N_TORUS_SHIFTS)
    ap.add_argument("--max-per-stratum", type=int, default=MAX_PER_STRATUM)
    ap.add_argument("--block-m", type=float, default=5000.0)
    ap.add_argument("--highlight-axes", default="",
                    help="comma list of axis columns to report first (e.g. the "
                         "architecture-relevant axes for ISOS) — an input, never "
                         "hard-coded interpretation")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    invs = [s.strip() for s in args.inventory.split(",") if s.strip()]
    bad = [i for i in invs if i not in ("bln", "isos")]
    if bad:
        raise SystemExit(f"unknown inventory {bad}; choose from bln,isos")
    for inv in invs:
        run_inventory(inv, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
