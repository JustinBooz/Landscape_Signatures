#!/usr/bin/env python
"""flickr_even_sample.py — build the EVENLY-SAMPLED, off-road-weighted, quality-gated Flickr
SUBSET id-list that folds into the v2 main dataset (USER DECISION 2026-07-20;
v2/flickr_commons_gbif_ingestion.md §4). CPU-only, deterministic, no network, no GPU.

The problem it solves: Flickr is *aesthetically* sampled — people photograph the photogenic, so a
naive merge would drown the corpus in Zermatt/Interlaken. But Flickr also reaches places road
photography (Mapillary/Google/Apple) structurally cannot — trails, summits, forests, lakeshores.
This sampler keeps the reach and kills the bias AT SAMPLING TIME:

  1. Grid CH by H3. Per cell, weight the take ∝ 1/(1+existing-corpus density) — so Flickr fills the
     OFF-ROAD gaps and cannot pile onto cells the road corpus already saturates.
  2. Within a cell, select by OWNER round-robin — one tourist's 500-shot Matterhorn burst can fill
     at most one slot per round, so hotspot density can't sneak back in through a single account.
  3. "Quality" = technical validity + geo present + a real capture date. Structural pre-gate only
     (resolution/aspect from width_o/height_o, geo accuracy floor). The SEMANTIC outdoor-scene gate
     needs embeddings and runs POST-extraction (qc_archetype_images) — so this sampler OVER-PROVISIONS
     (default 1.3×) to absorb that later drop. Deliberately NO aesthetic/NIMA score: curating for
     "pretty" re-injects the exact gaze bias the even-sampling removes.

Output: a filtered parquet with the IDENTICAL flickr photos.parquet schema (+ diagnostic columns),
consumed directly by `flickr_fetch_pack.py --in <subset.parquet>` — no edit to fetch-pack, no schema
drift. Determinism: every tiebreak is by (owner, photo_id); same inputs -> byte-identical selection.

Usage:
  python flickr_even_sample.py --flickr v2_data/flickr/photos.parquet \
      --manifest graph_pipeline/outputs_v2_7b/manifest.parquet \
      --out v2_data/flickr/flickr_subset.parquet --target-n 300000
  python flickr_even_sample.py --selftest      # offline synthetic end-to-end
"""
import os
# thread caps BEFORE numpy/pandas import (repo convention: no BLAS oversubscription on shared box)
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import argparse
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")

# The manifest sources whose density Flickr should fill AROUND. Everything already in the corpus
# counts (road AND the off-road mapillary_expansion — if a dashcam already covers a trail, Flickr
# adds less there). Flickr/commons rows themselves are excluded (they'd be self-referential).
_SELF_SOURCES = {"flickr", "commons"}

# Flickr photos.parquet schema (flickr_harvest._row) — the subset MUST preserve every column so
# flickr_fetch_pack.build_meta finds owner/datetaken/license/url_*/width_o/height_o intact.
FLICKR_COLS = ["photo_id", "owner", "ownername", "lat", "lon", "accuracy", "datetaken",
               "dateupload", "license_id", "license", "title", "tags", "views",
               "url_l", "url_c", "url_o", "width_o", "height_o", "secret", "server"]


def _h3_cells(lat, lon, res):
    """Vectorized (lat,lon)->H3 cell at `res`. h3 v4 API (latlng_to_cell)."""
    import h3
    out = np.empty(len(lat), dtype=object)
    la = lat.to_numpy(); lo = lon.to_numpy()
    for i in range(len(la)):
        out[i] = h3.latlng_to_cell(float(la[i]), float(lo[i]), res)
    return out


def parse_capture_year(series):
    """Capture YEAR from heterogeneous date strings -> float Series (NaN = genuinely unknown).

    Flickr dates are clean ISO. COMMONS dates are not, and the naive
    `pd.to_datetime(errors="coerce")` silently NaN'd 99% of them (2026-08-03): pandas raises
    "Mixed timezones detected" across the column and coerce swallows it, so a subset that was
    supposed to be post-2013 quietly admitted 1968/1971/1976 material. Handled forms, in order:
      1. ISO / RFC with or without offsets            -> utc=True (mixed offsets are the point)
      2. Wikidata QS payloads in embedded HTML        -> '+YYYY-00-00T00:00:00Z' (min year for
         'between YYYY and YYYY' ranges = the conservative reading)
      3. prose after tag-stripping ('Taken on 1 January 2003')
      4. a bare 19xx/20xx year anywhere in the string
    """
    s = series.astype(str)
    year = pd.to_datetime(series, errors="coerce", format="mixed", utc=True).dt.year.astype(float)
    todo = year.isna() & s.str.strip().ne("") & s.str.lower().ne("nan")
    if todo.any():
        qs = s[todo].str.findall(r"\+(\d{4})-\d{2}-\d{2}T")      # QS timestamps (may be a range)
        qs_year = qs.map(lambda v: min(int(x) for x in v)
                         if isinstance(v, (list, tuple)) and v else float("nan"))
        year.loc[todo] = qs_year
        todo = year.isna() & s.str.strip().ne("") & s.str.lower().ne("nan")
    if todo.any():
        prose = (s[todo].str.replace(r"<[^>]*>", " ", regex=True)
                        .str.replace(r"(?i)\btaken on\b", " ", regex=True).str.strip())
        year.loc[todo] = pd.to_datetime(prose, errors="coerce", format="mixed",
                                        utc=True).dt.year.astype(float)
        todo = year.isna() & s.str.strip().ne("") & s.str.lower().ne("nan")
    if todo.any():
        bare = s[todo].str.extract(r"\b((?:19|20)\d{2})\b", expand=False)
        year.loc[todo] = pd.to_numeric(bare, errors="coerce")
    return year


def _load_prefilter(path):
    """Registered exclude-terms list; returns None when disabled/absent."""
    if not path:
        return None
    import yaml
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get("exclude_terms") or None


def content_prefilter(df, terms):
    """Drop rows whose metadata text matches a registered non-landscape term.
    Returns (kept_df, per_term_drop_counts). Cheap pre-pass only — the embedding-space
    semantic gate is the authority (config/additive_content_prefilter.yaml explains why)."""
    text = pd.Series("", index=df.index, dtype=object)
    for c in ("categories", "tags", "title", "ownername", "artist"):
        if c in df.columns:
            text = text + " " + df[c].fillna("").astype(str)
    text = text.str.lower()
    import re
    drops, mask = {}, pd.Series(False, index=df.index)
    for t in terms:
        # WORD-BOUNDARY matching, never bare substring: 'iss ' as a substring matched 136,344
        # rows via "swISS " (2026-08-03) — the single most common word in a Swiss corpus.
        pat = r"\b" + re.escape(t.lower().strip()).replace(r"\ ", r"\s+") + r"\b"
        hit = text.str.contains(pat, regex=True, na=False) & ~mask   # count each row once
        n = int(hit.sum())
        if n:
            drops[t] = n
        mask |= hit
    return df[~mask].copy(), drops


def _ch_prepared(geojson_path):
    """Prepared CH border polygon (largest feature) for point-in-country tests."""
    import json as _json
    from shapely.geometry import shape
    from shapely.prepared import prep
    gj = _json.load(open(geojson_path))
    geoms = [shape(f["geometry"]) for f in gj["features"]]
    return prep(max(geoms, key=lambda g: g.area) if len(geoms) > 1 else geoms[0])


def structural_gate(df, min_accuracy, min_short_edge, max_aspect, min_capture_year=0,
                    ch_geojson=None):
    """Metadata-only quality gate. Returns (kept_df, drop_counts). fetch_pack + the semantic pass
    are the AUTHORITATIVE downstream drops; this only removes rows that provably can't qualify."""
    drops = {}
    n0 = len(df)
    geo = df["lat"].notna() & df["lon"].notna()
    drops["no_geo"] = int((~geo).sum()); df = df[geo]
    # INSIDE-CH gate (2026-08-02): the harvests cover cross-border cells, and the coverage-fill
    # weighting REWARDS foreign cells (the in-corpus reference is CH-only, so anywhere abroad
    # reads as a perfect zero-coverage gap). Without this the subset came out 66-77% foreign.
    # The corpus is Switzerland; the border is a hard membership condition, not a weighting.
    if ch_geojson:
        from shapely.geometry import Point
        ch = _ch_prepared(ch_geojson)
        inside = pd.Series([ch.contains(Point(lo, la))
                            for la, lo in zip(df["lat"], df["lon"])], index=df.index)
        drops["outside_ch"] = int((~inside).sum()); df = df[inside]
    dt = df["datetaken"].notna()
    drops["no_datetaken"] = int((~dt).sum()); df = df[dt]
    # contemporaneity gate (user 2026-08-01): core-subset photos must be contemporary with the
    # street-level corpus (its capture years run 2013-2026, p1=2013) — a 2006 hillside is not
    # the same landscape. Applied BEFORE allocation so cells refill from contemporary supply.
    if min_capture_year > 0:
        yr = parse_capture_year(df["datetaken"])
        stale = yr.notna() & (yr < min_capture_year)
        drops[f"pre_{min_capture_year}"] = int(stale.sum()); df = df[~stale]
        # UNKNOWN capture year is DROPPED for the core: contemporaneity is a hard membership
        # condition (user 2026-08-01), and "unparseable" must not become a loophole.
        yr = yr[df.index]
        unknown = yr.isna()
        drops["capture_year_unknown"] = int(unknown.sum()); df = df[~unknown]
    # geo-accuracy floor. Present-but-coarse dropped; null KEPT but counted (absent precision is a
    # real risk for the H3-scale binning — surfaced in the report, not silently accepted).
    drops["null_accuracy_kept"] = int(df["accuracy"].isna().sum())
    if min_accuracy > 0:
        acc = pd.to_numeric(df["accuracy"], errors="coerce")
        bad_acc = acc.notna() & (acc < min_accuracy)
        drops["coarse_geo"] = int(bad_acc.sum()); df = df[~bad_acc]
    # Resolution/aspect from ORIGINAL dims, but gate on the PREDICTED FETCHED short edge: fetch_pack
    # pulls url_l (1024-longest) FIRST, so the delivered short edge = orig_short·min(1, fetched_long/
    # orig_long). Gating on orig_short alone would pass tall frames (aspect>~1.98) that fetch_pack
    # then rejects at its 518 check — inflating the real post-download drop past the over-provision.
    # Unknown dims can't be pre-screened (counted; fetch_pack gates them at download).
    w = pd.to_numeric(df["width_o"], errors="coerce").to_numpy()
    h = pd.to_numeric(df["height_o"], errors="coerce").to_numpy()
    known = np.isfinite(w) & np.isfinite(h) & (w > 0) & (h > 0)
    drops["dims_unknown"] = int((~known).sum())
    short = np.minimum(w, h); long_ = np.maximum(w, h)
    have_l = df["url_l"].notna().to_numpy(); have_c = df["url_c"].notna().to_numpy()
    fetched_long = np.where(have_l, 1024.0, np.where(have_c, 800.0, long_))  # mirror pick_url order
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(long_ > 0, np.minimum(1.0, fetched_long / long_), 1.0)
        pred_short = short * scale
        aspect = np.where(short > 0, long_ / short, np.inf)
    too_small = known & (pred_short < min_short_edge)
    bad_ar = known & (aspect > max_aspect)
    drops["too_small"] = int(too_small.sum())
    drops["bad_aspect"] = int(bad_ar.sum())
    df = df[~(too_small | bad_ar)]
    drops["_kept"] = len(df); drops["_input"] = n0
    return df.copy(), drops


def road_density(manifest_path, res):
    """Per-H3-cell count of EXISTING v2 corpus rows (all non-flickr/commons sources). Returns a
    dict cell->count, or {} (+ a warning) if the manifest isn't on disk yet (pre-finalization)."""
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    # PROJECT to the 3 columns actually used — the v2 manifest is ~17M rows × 25+ (wide object)
    # columns (bigger than v1's 7.2M×23); columns=None would pull the whole table (multi-GB) into
    # RAM on an oomd-sensitive box. This is the v2 manifest (outputs_v2_7b), NOT v1.
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(manifest_path).schema_arrow.names)
    if not ({"lat", "lon"} <= names):
        raise SystemExit(f"[even-sample] manifest {manifest_path} lacks lat/lon — cannot weight")
    want = [c for c in ("lat", "lon", "source") if c in names]
    sc = pd.read_parquet(manifest_path, columns=want)
    keep = sc["lat"].notna() & sc["lon"].notna()
    if "source" in sc.columns:               # exclude flickr/commons rows (self-referential weight)
        keep &= ~sc["source"].astype(str).isin(_SELF_SOURCES)
    sc = sc.loc[keep, ["lat", "lon"]]
    cells = _h3_cells(sc["lat"], sc["lon"], res)
    return pd.Series(cells).value_counts().to_dict()


def allocate(cell_avail, cell_weight, target, hard_cell_max):
    """Water-filling: hand out `target` slots across cells ∝ cell_weight, capped per cell by
    min(availability, hard_cell_max). Deterministic; cells iterated in sorted order so remainder
    distribution is reproducible. Returns dict cell->n_alloc (sum == min(target, total_cap))."""
    cells = sorted(cell_avail)
    cap = {c: min(cell_avail[c], hard_cell_max) for c in cells}
    alloc = {c: 0 for c in cells}
    total_cap = sum(cap.values())
    target = int(min(target, total_cap))
    remaining = target
    for _ in range(64):
        if remaining <= 0:
            break
        active = [c for c in cells if alloc[c] < cap[c] and cell_weight.get(c, 0.0) > 0]
        if not active:
            break
        wsum = sum(cell_weight[c] for c in active)
        if wsum <= 0:
            break
        # proportional floor pass
        given = 0
        for c in active:
            want = int((remaining * cell_weight[c]) / wsum)  # floor
            add = min(want, cap[c] - alloc[c])
            alloc[c] += add; given += add
        if given == 0:
            # remainder < #active: hand out 1 each to the highest-weight active cells, deterministically
            for c in sorted(active, key=lambda c: (-cell_weight[c], c)):
                if remaining - given <= 0:
                    break
                alloc[c] += 1; given += 1
        remaining -= given
    return {c: n for c, n in alloc.items() if n > 0}


def select_in_cell(rows, n, res_short, owner_budget=None):
    """Owner round-robin selection of n rows from a cell's candidate rows (list of dicts).
    Owners sorted by NSID; within owner, best-resolution-first then photo_id. Round-robin across
    owners guarantees maximal owner spread (anti-hotspot). Fully deterministic.
    owner_budget: optional shared mutable {owner: remaining} enforcing a GLOBAL per-owner cap
    (2026-08-01: one account held 7.6% of the subset — per-cell round-robin alone cannot bound
    a geographically-spread prolific owner). Exhausted owners are skipped; budget decremented
    on pick. Callers iterate thin cells first so gap-coverage claims shared owners before
    supply-rich cells do."""
    by_owner = {}
    for r in rows:
        by_owner.setdefault(r["owner"], []).append(r)
    for o in by_owner:
        # best first: larger short edge, then stable photo_id
        by_owner[o].sort(key=lambda r: (-res_short.get(r["photo_id"], 0), str(r["photo_id"])))
    owners = sorted(by_owner, key=lambda o: str(o))
    picked, round_i = [], 0
    while len(picked) < n:
        progressed = False
        for o in owners:
            if owner_budget is not None and owner_budget.get(o, 0) <= 0:
                continue
            if round_i < len(by_owner[o]):
                r = dict(by_owner[o][round_i]); r["_sample_round"] = round_i
                picked.append(r); progressed = True
                if owner_budget is not None:
                    owner_budget[o] = owner_budget.get(o, 0) - 1
                if len(picked) >= n:
                    break
        if not progressed:
            break
        round_i += 1
    return picked[:n]


def run(flickr_path, manifest_path, out_path, res, target_n, overprovision,
        min_accuracy, min_short_edge, max_aspect, hard_cell_max, report_path, log=print,
        max_per_owner=0, min_capture_year=0, coverage_soft=50, ch_geojson=None,
        prefilter_terms=None):
    df = pd.read_parquet(flickr_path)
    for c in FLICKR_COLS:
        if c not in df.columns:
            df[c] = None            # tolerate older harvest schemas; fetch_pack .get()s everything
    log(f"[even-sample] loaded {len(df):,} flickr rows from {flickr_path}")
    if res >= 8 and min_accuracy < 13:   # accuracy floor should track the H3 scale
        log(f"[even-sample] NOTE: --h3-res r{res} (~sub-km) is finer than --min-accuracy "
            f"{min_accuracy} implies (~city+); coarse geo may dominate cell binning — consider "
            f"raising --min-accuracy toward 13-16.")

    gated, drops = structural_gate(df, min_accuracy, min_short_edge, max_aspect,
                                   min_capture_year=min_capture_year, ch_geojson=ch_geojson)
    prefilter_drops = {}
    if prefilter_terms:
        n_before = len(gated)
        gated, prefilter_drops = content_prefilter(gated, prefilter_terms)
        drops["content_prefilter"] = n_before - len(gated)
        log(f"[even-sample] content pre-filter: {n_before:,} -> {len(gated):,} "
            f"(-{n_before - len(gated):,}); top terms "
            f"{sorted(prefilter_drops.items(), key=lambda kv: -kv[1])[:6]}")
    log(f"[even-sample] structural gate: {drops['_input']:,} -> {drops['_kept']:,} "
        f"(drops: { {k:v for k,v in drops.items() if not k.startswith('_')} })")
    if not len(gated):
        raise SystemExit("[even-sample] no rows survived the structural gate — check the harvest")
    unk = drops.get("dims_unknown", 0)
    if unk and unk / max(1, drops["_kept"]) > 0.20:
        log(f"[even-sample] WARNING: {unk:,} kept rows ({unk/drops['_kept']:.0%}) lack "
            f"width_o/height_o — the resolution pre-filter was skipped for them (fetch_pack gates "
            f"at download). Raise --overprovision or expect a larger post-download drop.")
    # photo_id dtype parity: res_short is str-keyed, and select_in_cell / fetch_pack look it up by
    # value — coerce once so ordering is robust to an int-typed photo_id column (older schemas).
    gated["photo_id"] = gated["photo_id"].astype(str)

    gated["h3_cell"] = _h3_cells(gated["lat"], gated["lon"], res)
    wo = pd.to_numeric(gated["width_o"], errors="coerce")
    ho = pd.to_numeric(gated["height_o"], errors="coerce")
    short_edge = np.minimum(wo, ho).fillna(0).astype(int)
    res_short = dict(zip(gated["photo_id"].astype(str), short_edge))

    rd = road_density(manifest_path, res)
    if rd is None:
        log(f"[even-sample] WARNING: manifest {manifest_path!r} absent — UNIFORM weights "
            f"(no off-road weighting). This is expected pre-finalization; re-run post-v2 for the "
            f"road-inverse allocation.")
        rd = {}

    avail = gated.groupby("h3_cell").size().to_dict()
    weight = {c: 1.0 / (1.0 + float(rd.get(c, 0))) for c in avail}

    meta_target = int(round(target_n * overprovision))
    if target_n and target_n > 0:
        alloc = allocate(avail, weight, meta_target, hard_cell_max)
        log(f"[even-sample] allocation: {sum(alloc.values()):,} slots over {len(alloc):,} cells "
            f"(metadata target {meta_target:,} = {target_n:,} × {overprovision} over-provision; "
            f"hard per-cell max {hard_cell_max})")
    else:
        # COVERAGE-FILL mode (user 2026-08-01: geographic evenness over any size target —
        # "even geographic distribution across areas that don't already contain photographs").
        # Per-cell cap decays with EXISTING in-corpus image count (the reference density):
        # empty cells get the full per-cell bound; well-covered cells taper toward ~0.
        # Subset size is an OUTCOME = sum(min(supply, cap)) — reported, never targeted.
        alloc = {}
        for c, n_avail in avail.items():
            existing = int(rd.get(c, 0)) if rd else 0
            cap = int(round(hard_cell_max / (1.0 + existing / float(coverage_soft))))
            if cap > 0 and n_avail > 0:
                alloc[c] = min(n_avail, cap)
        n_zero = sum(v for c, v in alloc.items() if (rd.get(c, 0) if rd else 0) == 0)
        log(f"[even-sample] COVERAGE-FILL: {sum(alloc.values()):,} slots over {len(alloc):,} "
            f"cells (cap = {hard_cell_max}/(1+existing/{coverage_soft}); "
            f"{n_zero:,} slots in zero-coverage cells; size is an outcome, not a target)")

    picked = []
    grp = {c: g.to_dict("records") for c, g in gated.groupby("h3_cell")}
    owner_budget = None
    if max_per_owner and max_per_owner > 0:
        all_owners = gated["owner"].unique()
        owner_budget = {o: int(max_per_owner) for o in all_owners}
        log(f"[even-sample] global per-owner cap: {max_per_owner:,} "
            f"({len(all_owners):,} owners)")
    # thin cells first when a global owner budget applies: gap-coverage cells claim
    # shared prolific owners before supply-rich cells exhaust them; stable tiebreak.
    cell_order = (sorted(alloc, key=lambda c: (len(grp.get(c, ())), str(c)))
                  if owner_budget is not None else sorted(alloc))
    for c in cell_order:
        picked.extend(select_in_cell(grp[c], alloc[c], res_short, owner_budget))
    if not picked:
        raise SystemExit("[even-sample] nothing allocated — check --target-n/--overprovision "
                         "(0?) and that the manifest weighting left any cell positive")
    out = pd.DataFrame(picked)

    # diagnostics + preserve exact input schema for fetch_pack
    out["road_count"] = out["h3_cell"].map(lambda c: int(rd.get(c, 0)))
    out["cell_weight"] = out["h3_cell"].map(lambda c: weight.get(c, 0.0))
    out["is_offroad"] = out["road_count"] == 0
    out = out.rename(columns={"_sample_round": "sample_round"})
    col_order = FLICKR_COLS + ["h3_cell", "road_count", "cell_weight", "is_offroad", "sample_round"]
    out = out[[c for c in col_order if c in out.columns]]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    out.to_parquet(tmp, index=False); os.replace(tmp, out_path)
    log(f"[even-sample] wrote {len(out):,} rows -> {out_path}")

    rep = _report(out, gated, drops, rd, res, target_n, overprovision)
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        open(report_path, "w").write(rep)
        log(f"[even-sample] report -> {report_path}")
    return out, rep


def _gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def _report(out, gated, drops, rd, res, target_n, overprovision):
    per_cell = out.groupby("h3_cell").size()
    per_owner = out.groupby("owner").size()
    # does allocation track inverse road density? Spearman(alloc_per_cell, 1/(1+road))
    cells = per_cell.index.tolist()
    inv = np.array([1.0 / (1.0 + float(rd.get(c, 0))) for c in cells])
    a = per_cell.values.astype(float)
    if len(cells) > 2 and inv.std() > 0 and a.std() > 0:
        ar, ir = pd.Series(a).rank().values, pd.Series(inv).rank().values
        spearman = float(np.corrcoef(ar, ir)[0, 1])
    else:
        spearman = float("nan")
    offroad_frac = float(out["is_offroad"].mean()) if len(out) else 0.0
    L = []
    L.append("# Flickr even-sampled subset — allocation report\n")
    L.append(f"- selected: **{len(out):,}** rows (target {target_n:,} × {overprovision} "
             f"over-provision for the post-extraction semantic-QC drop; final corpus is post-semantic)")
    L.append(f"- H3 resolution: r{res} · cells used: {len(per_cell):,}")
    L.append(f"- **coverage weighting check (vs EXISTING corpus images per cell)** — Spearman(cell allocation, 1/(1+road density)) = "
             f"**{spearman:.3f}** (want strongly positive: Flickr going where the road corpus isn't)")
    L.append(f"- fraction of selection from ZERO-COVERAGE cells (no corpus images): **{offroad_frac:.1%}** (the coverage win)")
    L.append("\n## Spatial evenness (per-cell counts)")
    L.append(f"- min {int(per_cell.min())} · median {int(per_cell.median())} · "
             f"max {int(per_cell.max())} · Gini {_gini(per_cell.values):.3f} "
             f"(0 = perfectly even; the hard per-cell max bounds the tail)")
    L.append("\n## Owner diversity (anti-hotspot)")
    L.append(f"- distinct photographers: {out['owner'].nunique():,}")
    L.append(f"- max photos from one owner: {int(per_owner.max()) if len(per_owner) else 0} · "
             f"owner-count Gini {_gini(per_owner.values):.3f}")
    L.append("\n## License mix (for the public-display layer only — not an inclusion gate)")
    for lic, n in out["license"].value_counts().items():
        L.append(f"- {lic}: {n:,}")
    L.append("\n## Structural drops (metadata gate; fetch_pack + semantic gate drop more downstream)")
    for k, v in drops.items():
        if not k.startswith("_"):
            L.append(f"- {k}: {v:,}")
    L.append(f"\n_Note: the semantic outdoor-scene gate (qc_archetype_images) and fetch_pack's "
             f"518-short-edge check run at/after download — this list is the metadata screen only._")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- selftest
def _selftest():
    import h3
    rng = np.random.RandomState(0)
    rows = []
    # a HOTSPOT: one owner, 400 near-identical photos in one tight spot (tourist burst).
    hlat, hlon = 46.00, 7.75
    for i in range(400):
        rows.append(dict(photo_id=f"H{i}", owner="tourist_burst", ownername="T",
                         lat=hlat + rng.randn() * 1e-4, lon=hlon + rng.randn() * 1e-4,
                         accuracy=16, datetaken="2023-07-01 12:00:00", dateupload="1",
                         license_id="4", license="CC-BY", title="x", tags="", views=1,
                         url_l="u", url_c=None, url_o=None, width_o=2000, height_o=1500,
                         secret="s", server="1"))
    # OFF-ROAD cells: many distinct owners, few photos each, spread across a grid (no road coverage).
    for gi in range(60):
        clat, clon = 46.5 + (gi // 10) * 0.05, 8.0 + (gi % 10) * 0.05
        for j in range(3):
            rows.append(dict(photo_id=f"O{gi}_{j}", owner=f"local_{gi}_{j}", ownername="L",
                             lat=clat, lon=clon, accuracy=14, datetaken="2021-05-01 09:00:00",
                             dateupload="1", license_id="0", license="All Rights Reserved",
                             title="y", tags="", views=1, url_l="u", url_c=None, url_o=None,
                             width_o=1600, height_o=1200, secret="s", server="1"))
    # rows that MUST be dropped by the structural gate
    rows.append(dict(photo_id="NOGEO", owner="z", ownername="z", lat=None, lon=None, accuracy=16,
                     datetaken="2020-01-01 00:00:00", dateupload="1", license_id="0",
                     license="x", title="", tags="", views=0, url_l="u", url_c=None, url_o=None,
                     width_o=1000, height_o=800, secret="s", server="1"))
    rows.append(dict(photo_id="TALL", owner="z", ownername="z", lat=46.6, lon=8.1, accuracy=16,
                     datetaken="2020-01-01 00:00:00", dateupload="1", license_id="0", license="x",
                     title="", tags="", views=0, url_l="u", url_c=None, url_o=None,
                     width_o=3000, height_o=500, secret="s", server="1"))   # aspect 6 > 2.8
    rows.append(dict(photo_id="TINY", owner="z", ownername="z", lat=46.6, lon=8.1, accuracy=16,
                     datetaken="2020-01-01 00:00:00", dateupload="1", license_id="0", license="x",
                     title="", tags="", views=0, url_l="u", url_c=None, url_o=None,
                     width_o=300, height_o=200, secret="s", server="1"))    # short 200 < 518
    rows.append(dict(photo_id="NODATE", owner="z", ownername="z", lat=46.6, lon=8.1, accuracy=16,
                     datetaken=None, dateupload="1", license_id="0", license="x", title="", tags="",
                     views=0, url_l="u", url_c=None, url_o=None, width_o=1000, height_o=800,
                     secret="s", server="1"))
    fdf = pd.DataFrame(rows)

    # a manifest with HEAVY road coverage exactly on the hotspot cell, none off-road.
    hcell = h3.latlng_to_cell(hlat, hlon, 8)
    mrows = [dict(lat=hlat + rng.randn() * 1e-4, lon=hlon + rng.randn() * 1e-4,
                  source="mapillary_sequence") for _ in range(5000)]
    mdf = pd.DataFrame(mrows)

    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "photos.parquet"); fdf.to_parquet(fp, index=False)
        mp = os.path.join(td, "manifest.parquet"); mdf.to_parquet(mp, index=False)
        op = os.path.join(td, "subset.parquet"); rp = os.path.join(td, "report.md")
        out, _ = run(fp, mp, op, res=8, target_n=120, overprovision=1.0, min_accuracy=6,
                     min_short_edge=518, max_aspect=2.8, hard_cell_max=200, report_path=rp,
                     log=lambda *a: None)

        ids = set(out["photo_id"])
        assert {"NOGEO", "TALL", "TINY", "NODATE"}.isdisjoint(ids), "gate let a bad row through"
        assert set(FLICKR_COLS).issubset(out.columns), "schema not preserved for fetch_pack"
        # hotspot (high road density -> weight ~0) must be crushed vs its 400 availability
        hot = int((out["h3_cell"] == hcell).sum())
        assert hot < 30, f"hotspot not suppressed: {hot} selected from a saturated cell"
        # off-road cells (zero road) must dominate the selection
        assert out["is_offroad"].mean() > 0.8, "off-road cells not preferred"
        # owner round-robin: no single owner dominates
        assert int(out.groupby("owner").size().max()) <= 5, "an owner dominated the subset"
        # determinism: identical re-run
        out2, _ = run(fp, mp, os.path.join(td, "s2.parquet"), res=8, target_n=120,
                      overprovision=1.0, min_accuracy=6, min_short_edge=518, max_aspect=2.8,
                      hard_cell_max=200, report_path=None, log=lambda *a: None)
        assert list(out["photo_id"]) == list(out2["photo_id"]), "non-deterministic selection"
        # manifest-absent path: uniform weights, still runs
        out3, _ = run(fp, None, os.path.join(td, "s3.parquet"), res=8, target_n=120,
                      overprovision=1.0, min_accuracy=6, min_short_edge=518, max_aspect=2.8,
                      hard_cell_max=200, report_path=None, log=lambda *a: None)
        assert len(out3) > 0, "manifest-absent path produced nothing"
    print("[selftest] PASS — gate drops bad rows, schema preserved, hotspot suppressed "
          f"(<30 of 400), off-road>80%, owner-cap<=5, deterministic, manifest-optional.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flickr", default=f"{REPO}/v2_data/flickr/photos.parquet")
    ap.add_argument("--manifest", default=f"{REPO}/graph_pipeline/outputs_v2_7b/manifest.parquet",
                    help="v2 corpus manifest for the road-density inverse weighting; if absent "
                         "(pre-finalization) the sampler falls back to UNIFORM weights + warns")
    ap.add_argument("--out", default=f"{REPO}/v2_data/flickr/flickr_subset.parquet")
    ap.add_argument("--report", default=f"{REPO}/v2_data/flickr/flickr_subset_report.md")
    ap.add_argument("--h3-res", type=int, default=7)
    ap.add_argument("--target-n", type=int, default=300000)
    ap.add_argument("--overprovision", type=float, default=1.3,
                    help="metadata target = target-n × this, to absorb the post-extraction "
                         "semantic-QC + fetch_pack resolution drops")
    ap.add_argument("--min-accuracy", type=int, default=12,
                    help="Flickr geo accuracy floor 1..16 (6≈region/tens-of-km, 11≈city, 16=street). "
                         "Default 12 (~1-2 km) roughly matches H3-r7 cells so coarse geo can't "
                         "mis-bin the road-density weighting / is_offroad flag; TRACK this to "
                         "--h3-res (raise for finer grids). Present-but-coarser dropped; null kept "
                         "but counted in the report. Lowering trades spatial fidelity for N.")
    ap.add_argument("--min-short-edge", type=int, default=518)
    ap.add_argument("--max-aspect", type=float, default=2.8)
    ap.add_argument("--hard-cell-max", type=int, default=200,
                    help="absolute per-cell ceiling regardless of weight — bounds the densest cell")
    ap.add_argument("--max-per-owner", type=int, default=0,
                    help="GLOBAL per-owner photo cap across the whole subset (0 = off); "
                         "thin cells claim shared owners first")
    ap.add_argument("--min-capture-year", type=int, default=0,
                    help="contemporaneity gate: drop photos taken before this year "
                         "(street-level corpus runs 2013-2026; 0 = off)")
    ap.add_argument("--prefilter", default=f"{REPO}/config/additive_content_prefilter.yaml",
                    help="registered metadata content pre-filter YAML (pass '' to disable)")
    ap.add_argument("--ch-geojson", default=f"{REPO}/geodata/switzerland.geojson",
                    help="CH border polygon; rows outside are DROPPED (pass '' to disable)")
    ap.add_argument("--coverage-soft", type=int, default=50,
                    help="coverage-fill softness S: per-cell cap = hard-cell-max/(1+existing/S) "
                         "(used when --target-n 0 = coverage-fill mode)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not os.path.exists(a.flickr):
        sys.exit(f"no flickr parquet at {a.flickr} — run flickr_harvest.py --finalize first")
    run(a.flickr, a.manifest, a.out, a.h3_res, a.target_n, a.overprovision, a.min_accuracy,
        a.min_short_edge, a.max_aspect, a.hard_cell_max, a.report,
        max_per_owner=a.max_per_owner, min_capture_year=a.min_capture_year,
        coverage_soft=a.coverage_soft, ch_geojson=(a.ch_geojson or None),
        prefilter_terms=_load_prefilter(a.prefilter))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
