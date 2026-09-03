"""Step 16b: SCENE-WEIGHTED / CAPTURE-MATCHED cell aggregation of the gradient field.

WHAT THIS FIXES (defect D4)
---------------------------
`gradient_field_grid.parquet` aggregates the per-frame gradient to cells as a
FRAME-weighted mean. A cell photographed 50,000 times from one road and a cell
photographed 40 times are therefore not comparable: the dense cell's value is
whatever the most-photographed road looks like. Region discovery consumes that
field for R_grad and R_joint, and (D1) region discovery sizes the caption
budget -- so the capture-density bias the dimension field is being cleaned of
is still sitting, unmeasured and ungated, in the other input.

WHAT THIS EMITS (never overwriting anything registered)
-------------------------------------------------------
A NEW cell table, `gradient_field_grid_scene*.parquet`, carrying FOUR
conventions of the same cell value side by side so the difference is a
measurement rather than a claim:

  <value>_frame     mean over frames                     (the legacy convention)
  <value>_scene     mean over SCENE means                (scene = exact-LV95-
                    coordinate group, the registered primary estimand: a
                    400-frame burst at one spot counts once)
  <value>_capture   mean over CAPTURE means              (capture = the s26
                    certified identity: sequence/pano key refined by a 10 m
                    cell -- the coverage variable named in D3)
  <value>_matched   MATCHED STRATUM COUNT: a fixed number `--n-match` of
                    distinct captures is drawn per cell and averaged; cells
                    that cannot supply that many are EXCLUDED, never padded.

Why both scene/capture weighting AND matched count, stated plainly:

  * weighting removes the within-cell density BIAS (whose road dominates);
  * matching removes the between-cell PRECISION gradient. A cell mean's
    expectation does not depend on how many captures it averages, but its
    VARIANCE does -- and a top-decile "edge" ranking is exactly the statistic
    that heteroscedasticity corrupts, because thinly-sampled cells supply the
    extreme values. Matching makes every qualifying cell's value carry the same
    sampling variance.

Both are measured against the capture count with the shared diagnostic in
`field_confound.py` and written into a `<field>.provenance.json` sidecar
through `field_provenance.write_provenance` -- the SAME contract module the
dimension field uses -- so s21's `compensation_gate` gates BOTH fields through
one code path, on measurements rather than attestations (D3).

NO RE-RUN OF THE EXPENSIVE PASS IS NEEDED. This is a pure post-process of
`gradient_per_image*.parquet` (the ~1 h variogram pass) plus the manifest, so a
suffixed s16 run already in flight can be post-processed when it lands.

Run (CPU-only, minutes):
  LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
    /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
    s16b_gradient_scene_weighted.py aggregate
  ... aggregate --in-suffix _sig            # post-process the suffixed s16 run
  ... aggregate --grid-m 5000 --n-match 12  # coarser, cleaner lattice
  ... selftest                              # known-answer, no real data
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import field_confound as fc  # noqa: E402
import field_provenance as fprov  # noqa: E402

logger = config.setup_logging("s16b_gradient_scene_weighted")

PRODUCED_BY = "s16b_gradient_scene_weighted.py"

#: Artifacts this script must never write over, whatever the flags say.
REGISTERED_FORBIDDEN = (
    "gradient_field_grid.parquet", "gradient_per_image.parquet",
    "gradient_report.json", "ws1_unit_geometry.parquet",
    "ws1_unit_geometry_r7.parquet", "manifest.parquet",
)

#: Cost-curve grid reported for every run: how much of the lattice survives the
#: matched-count floor at each (pitch, n_match). The user's D3 decision -- take
#: the coarser clean field over the finer biased one -- is made from this table.
CENSUS_PITCHES_M = (1000.0, 2000.0, 5000.0, 10000.0)
CENSUS_N_MATCH = (2, 4, 8, 12, 16, 24, 32)

#: Tolerance the SYNTHETIC self-test arms are judged against. Deliberately its
#: own number: the consumer's bar is a policy that can move (and did, mid-session,
#: 0.15 -> 0.10), while a known-answer battery must assert the same thing today
#: as yesterday. `assert_bar_in_sync` is what tracks the consumer's bar.
SELFTEST_TOL = 0.10

#: A cell resting on very few scenes produces extreme values by sampling noise.
#: Reported (and available as a separate qualification) alongside the matched
#: rule; the verifier measured 19.3% of frame-flagged edge cells below this.
SMALL_SCENE_N = 5


# ---------------------------------------------------------------------------
# small primitives
# ---------------------------------------------------------------------------
def _pack_cells(e, n, pitch):
    """Cell codes for finite coordinates. Non-finite input is a hard error.

    The guard is BEFORE the packing, not after: a NaN cast to int64 becomes
    INT64_MIN, which silently blows the span up and collides distinct cells
    into one. (Same defect class as s19c's _pack2 ordering bug.)
    """
    e = np.asarray(e, np.float64)
    n = np.asarray(n, np.float64)
    if not (np.isfinite(e).all() and np.isfinite(n).all()):
        raise ValueError("_pack_cells: non-finite coordinates reached the packer "
                         "(filter them, and COUNT them, before calling)")
    cx = np.floor(e / float(pitch)).astype(np.int64)
    cy = np.floor(n / float(pitch)).astype(np.int64)
    x0, y0 = int(cx.min()), int(cy.min())
    span_y = int(cy.max() - y0) + 1
    span_x = int(cx.max() - x0) + 1
    if span_x * span_y > (1 << 62):                       # pragma: no cover
        raise ValueError(f"_pack_cells: lattice span {span_x}x{span_y} overflows int64")
    key = (cx - x0) * span_y + (cy - y0)
    uniq, code = np.unique(key, return_inverse=True)
    ux = (uniq // span_y) + x0
    uy = (uniq % span_y) + y0
    return code.astype(np.int64), ux.astype(np.int64), uy.astype(np.int64)


def _group_mean(codes, values, n_groups):
    """Mean of `values` per group. bincount only -- no dense N x N anywhere."""
    cnt = np.bincount(codes, minlength=n_groups).astype(np.float64)
    tot = np.bincount(codes, weights=np.asarray(values, np.float64),
                      minlength=n_groups)
    out = np.full(n_groups, np.nan)
    nz = cnt > 0
    out[nz] = tot[nz] / cnt[nz]
    return out, cnt


def _distinct_per_cell(cell_of_item, n_cells):
    """How many items (scenes / captures) each cell holds."""
    return np.bincount(cell_of_item, minlength=n_cells).astype(np.int64)


def matched_draw(item_value, item_cell, n_cells, n_match, seed):
    """MATCHED STRATUM COUNT: exactly `n_match` distinct items per cell.

    Returns (mean, sd, qualifies). Cells with fewer than `n_match` items get
    NaN and qualifies=False -- EXCLUDED, never padded (D3).

    ONE draw, deliberately. Averaging many draws would converge back to the
    all-items mean and hand the precision advantage back to the densely
    photographed cells, which is the bias being removed. `--reps` exists only
    as a stability diagnostic and is reported separately, never folded in.
    """
    rng = np.random.default_rng(seed)
    n_items = len(item_value)
    counts = _distinct_per_cell(item_cell, n_cells)
    qual = counts >= int(n_match)
    if n_items == 0:
        z = np.full(n_cells, np.nan)
        return z, z.copy(), np.zeros(n_cells, bool)
    r = rng.random(n_items)
    order = np.lexsort((r, item_cell))              # random order within cell
    cs = item_cell[order]
    start = np.zeros(n_cells + 1, np.int64)
    start[1:] = np.cumsum(np.bincount(cs, minlength=n_cells))
    rank = np.arange(n_items, dtype=np.int64) - start[cs]
    sel = rank < int(n_match)
    sc, sv = cs[sel], np.asarray(item_value, np.float64)[order][sel]
    tot = np.bincount(sc, weights=sv, minlength=n_cells)
    tot2 = np.bincount(sc, weights=sv * sv, minlength=n_cells)
    cnt = np.bincount(sc, minlength=n_cells).astype(np.float64)
    mean = np.full(n_cells, np.nan)
    sd = np.full(n_cells, np.nan)
    ok = qual & (cnt >= int(n_match))
    mean[ok] = tot[ok] / cnt[ok]
    var = np.maximum(tot2[ok] / cnt[ok] - mean[ok] ** 2, 0.0)
    sd[ok] = np.sqrt(var * cnt[ok] / np.maximum(cnt[ok] - 1, 1))
    return mean, sd, ok


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------
def load_inputs(args):
    """per-frame gradient values + coordinates + capture identity, all aligned.

    Alignment is by `global_index` against the positional manifest row order
    (the data contract). Any deviation is a hard error -- a scrambled join here
    would silently rewire the whole field (the F8 lesson).
    """
    import pyarrow.parquet as pq
    import pyarrow.compute as pc

    t0 = time.time()
    tbl = pq.read_table(args.per_image, columns=["global_index", args.value_col])
    gi = tbl.column("global_index").to_numpy(zero_copy_only=False)
    val = tbl.column(args.value_col).to_numpy(zero_copy_only=False).astype(np.float64)
    del tbl
    n_rows = len(gi)
    if not (np.diff(gi) == 1).all() or gi[0] != 0:
        raise SystemExit(
            f"[s16b] {args.per_image}: global_index is not the identity ordering "
            f"(first={gi[0]}, monotone_step1={bool((np.diff(gi)==1).all())}). "
            f"This file must be positionally aligned with the manifest.")

    mf = pq.ParquetFile(args.manifest)
    names = set(mf.schema_arrow.names)
    if mf.metadata.num_rows != n_rows:
        raise SystemExit(
            f"[s16b] row-count mismatch: per-image {n_rows:,} vs manifest "
            f"{mf.metadata.num_rows:,} ({args.manifest})")
    from s26_local_spectrum import CAPTURE_KEY_COLUMNS
    key_col = next((c for c in CAPTURE_KEY_COLUMNS if c in names), None)
    cols = ["lv95_easting", "lv95_northing"] + ([key_col] if key_col else [])
    man = pq.read_table(args.manifest, columns=cols)

    e_all = man.column("lv95_easting").to_numpy(zero_copy_only=False).astype(np.float64)
    n_all = man.column("lv95_northing").to_numpy(zero_copy_only=False).astype(np.float64)
    finite_xy = np.isfinite(e_all) & np.isfinite(n_all)
    keep = finite_xy & np.isfinite(val)
    if args.limit_rows:
        lim = np.zeros(n_rows, bool)
        lim[:int(args.limit_rows)] = True
        keep &= lim
    idx = np.flatnonzero(keep)
    drop = {
        "n_rows_total": int(n_rows),
        "n_rows_nonfinite_coords": int((~finite_xy).sum()),
        "n_rows_nonfinite_value": int((~np.isfinite(val)).sum()),
        "n_rows_kept": int(len(idx)),
        "limit_rows": int(args.limit_rows or 0),
    }
    logger.info(f"  kept {len(idx):,}/{n_rows:,} rows "
                f"({drop['n_rows_nonfinite_value']:,} without a gradient estimate, "
                f"{drop['n_rows_nonfinite_coords']:,} without finite coordinates)")

    sub = {"lv95_easting": e_all[idx], "lv95_northing": n_all[idx]}
    if key_col:
        import pyarrow as pa
        arr = pc.take(man.column(key_col), pa.array(idx, type=pa.int64()))
        sub[key_col] = pd.Series(pc.cast(arr, pa.string()).to_pandas())
    del man
    frame = pd.DataFrame(sub)
    from s26_local_spectrum import capture_codes_from_frame
    ccodes, capture_key_name = capture_codes_from_frame(frame)
    # per-cell frame totals INCLUDING rows without a gradient estimate: the
    # coverage of the place, not of the estimate.
    logger.info(f"  capture identity: {capture_key_name} "
                f"({int(pd.unique(ccodes).size):,} distinct captures) "
                f"[{time.time()-t0:.0f}s]")
    return {
        "e": frame["lv95_easting"].to_numpy(np.float64),
        "n": frame["lv95_northing"].to_numpy(np.float64),
        "v": val[idx],
        "capture_code": np.asarray(ccodes, np.int64),
        "capture_key_name": capture_key_name,
        "e_all": e_all[finite_xy], "n_all": n_all[finite_xy],
        "drop": drop,
    }


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def aggregate(data, pitch, n_match, seed, reps=1):
    """All four conventions on one lattice, plus counts. Pure bincount work."""
    from s16_gradient_field import scene_ids

    e, n, v = data["e"], data["n"], data["v"]
    cell, ux, uy = _pack_cells(e, n, pitch)
    nc = len(ux)

    frame_mean, n_frames = _group_mean(cell, v, nc)

    sid, n_sc = scene_ids(e, n)
    scene_val, _ = _group_mean(sid, v, n_sc)
    # a scene sits in exactly one cell (identical coordinates by construction)
    scene_cell = np.full(n_sc, -1, np.int64)
    scene_cell[sid] = cell
    scene_mean, n_scenes = _group_mean(scene_cell, scene_val, nc)

    ccode = data["capture_code"]
    _, cidx = np.unique(ccode, return_inverse=True)
    n_cap = int(cidx.max()) + 1 if len(cidx) else 0
    cap_val, _ = _group_mean(cidx, v, n_cap)
    cap_cell_first = np.full(n_cap, -1, np.int64)
    cap_cell_first[cidx[::-1]] = cell[::-1]
    cap_cell_last = np.full(n_cap, -1, np.int64)
    cap_cell_last[cidx] = cell
    n_captures_straddling = int((cap_cell_first != cap_cell_last).sum())
    cap_mean, n_captures = _group_mean(cap_cell_first, cap_val, nc)

    matched, matched_sd, qual = matched_draw(cap_val, cap_cell_first, nc,
                                             n_match, seed)
    matched_alt, _, _ = matched_draw(cap_val, cap_cell_first, nc, n_match,
                                     seed + 1_000_003)
    rep_means = []
    for r in range(max(int(reps) - 1, 0)):
        m, _, _ = matched_draw(cap_val, cap_cell_first, nc, n_match,
                               seed + 7_000_019 * (r + 1))
        rep_means.append(m)

    cells = pd.DataFrame({
        "cell_x": ux, "cell_y": uy,
        "e_center": (ux + 0.5) * pitch, "n_center": (uy + 0.5) * pitch,
        "n_frames": n_frames.astype(np.int64),
        "n_scenes": n_scenes.astype(np.int64),
        "n_captures": n_captures.astype(np.int64),
        "frame": frame_mean, "scene": scene_mean, "capture": cap_mean,
        "matched": matched, "matched_sd": matched_sd,
        "matched_alt": matched_alt,
        "qualifies_matched": qual,
    })
    aux = {
        "n_scenes_total": int(n_sc),
        "n_captures_total": int(n_cap),
        "n_captures_straddling_cells": n_captures_straddling,
        "capture_cell": cap_cell_first, "capture_value": cap_val,
        "rep_means": rep_means,
    }
    return cells, aux


def coverage_census(data, pitches=CENSUS_PITCHES_M, n_matches=CENSUS_N_MATCH):
    """The COST CURVE: what fraction of the lattice survives each floor.

    This is the table the resolution-vs-cleanliness decision is made from (the
    dimension field's equivalent numbers were 7.3% at ~2.7 km vs 67.9% at ~5 km).
    """
    e, n = data["e"], data["n"]
    ccode = data["capture_code"]
    _, cidx = np.unique(ccode, return_inverse=True)
    n_cap = int(cidx.max()) + 1 if len(cidx) else 0
    first = np.full(n_cap, -1, np.int64)
    first[cidx[::-1]] = np.arange(len(cidx) - 1, -1, -1)
    ce, cn = e[first], n[first]
    out = []
    for p in pitches:
        code, ux, _ = _pack_cells(ce, cn, p)
        cnt = np.bincount(code, minlength=len(ux))
        row = {"pitch_m": float(p), "n_cells": int(len(ux)),
               "median_captures_per_cell": float(np.median(cnt))}
        for m in n_matches:
            row[f"qualifying_fraction_n{m}"] = float(np.mean(cnt >= m))
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# diagnostics + provenance
# ---------------------------------------------------------------------------
def diagnose(cells, value_col, n_match, min_scenes=SMALL_SCENE_N):
    """Everything the gate and the report read. Measurements only."""
    counts = {c: cells[c].to_numpy(np.float64)
              for c in ("n_captures", "n_frames", "n_scenes")}
    qual = cells["qualifies_matched"].to_numpy(bool)
    diags, diags_all = {}, {}
    for conv in ("frame", "scene", "capture", "matched"):
        col = f"{value_col}_{conv}"
        v = cells[conv].to_numpy(np.float64)
        diags[col] = fc.confound_diagnostic(v, counts, mask=qual,
                                            scope="qualified_cells")
        diags_all[col] = fc.confound_diagnostic(v, counts, mask=None, scope="all_cells")
    agree = {}
    ns = cells["n_scenes"].to_numpy(np.float64)
    for a, b in (("frame", "scene"), ("frame", "capture"), ("frame", "matched"),
                 ("scene", "capture"), ("scene", "matched"), ("capture", "matched")):
        agree[f"{a}_vs_{b}"] = fc.top_decile_agreement(
            cells[a].to_numpy(np.float64), cells[b].to_numpy(np.float64),
            weights_n=ns, small_n=min_scenes)
    ma, mb = cells["matched"].to_numpy(np.float64), cells["matched_alt"].to_numpy(np.float64)
    ok = np.isfinite(ma) & np.isfinite(mb)
    agree["matched_draw_stability"] = {
        "n_common": int(ok.sum()),
        "pearson_two_independent_draws": (float(np.corrcoef(ma[ok], mb[ok])[0, 1])
                                          if ok.sum() > 30 else None),
        "note": ("two independent matched draws of the SAME cells; low agreement "
                 "means n_match is too small for a stable cell value"),
    }
    # how much of a frame-weighted top decile is thin-sample noise
    fv = cells["frame"].to_numpy(np.float64)
    okf = np.isfinite(fv)
    k = max(int(round(0.10 * okf.sum())), 1)
    top = np.zeros(len(cells), bool)
    top[np.flatnonzero(okf)[np.argsort(-fv[okf], kind="stable")[:k]]] = True
    thin = {
        "n_top_decile_frame": int(top.sum()),
        f"frac_top_decile_frame_lt{min_scenes}_scenes": float(
            np.mean(ns[top] < min_scenes)),
        f"frac_top_decile_frame_lt{n_match}_captures": float(
            np.mean(cells["n_captures"].to_numpy()[top] < n_match)),
        "median_scenes_top_decile_frame": float(np.median(ns[top])),
        "median_scenes_all_cells": float(np.median(ns)),
    }
    return diags, diags_all, agree, thin


def _out_paths(args):
    sfx = f"{args.in_suffix}{args.out_suffix}"
    base = os.path.join(config.OUTPUT_DIR, f"gradient_field_grid_scene{sfx}")
    out = base + ".parquet"
    if os.path.basename(out) in REGISTERED_FORBIDDEN or "_scene" not in os.path.basename(out):
        raise SystemExit(f"[s16b] refusing to write {out}: registered artifacts are "
                         f"never overwritten and the output must carry '_scene'")
    return out, base + "_excluded_cells.parquet", base + "_report.json", base + "_report.md"


def run_aggregate(args):
    t0 = time.time()
    out_p, out_excl, out_rep, out_md = _out_paths(args)
    if os.path.exists(out_p) and not args.force:
        logger.info(f"[CHECKPOINT] {out_p} exists — skip (--force to rebuild)")
        return json.load(open(out_rep)) if os.path.exists(out_rep) else {}

    logger.info(f"STEP 16b: scene-weighted / capture-matched gradient cells | "
                f"variant={config.VARIANT} pitch={args.grid_m:g}m "
                f"n_match={args.n_match} seed={args.seed}")
    logger.info(f"  in : {args.per_image}")
    logger.info(f"  out: {out_p}  (registered gradient_field_grid* untouched)")

    data = load_inputs(args)
    cells, aux = aggregate(data, args.grid_m, args.n_match, args.seed, args.reps)
    if aux["n_captures_straddling_cells"]:
        logger.warning(
            f"  {aux['n_captures_straddling_cells']:,} captures span more than one "
            f"cell (assigned to their first frame's cell, COUNTED not hidden) — "
            f"expected 0 whenever --grid-m is a multiple of the 10 m capture cell")

    diags, diags_all, agree, thin = diagnose(cells, args.value_col, args.n_match)
    census = coverage_census(data)

    qual_block = fc.qualification_block(
        cells["n_captures"].to_numpy(), args.n_match,
        rule_col="n_captures", excluded_artifact=out_excl)
    qual_block["also_reported_min_scenes_rule"] = {
        "rule": f"n_scenes >= {SMALL_SCENE_N}",
        "frac_qualified": float(np.mean(
            cells["n_scenes"].to_numpy() >= SMALL_SCENE_N)),
    }

    vc = args.value_col
    ren = {c: f"{vc}_{c}" for c in ("frame", "scene", "capture", "matched",
                                    "matched_alt")}
    ren["matched_sd"] = f"{vc}_matched_sd"
    cells = cells.rename(columns=ren)
    # aliases the s21 field loader already looks for, so the consumer needs no
    # special-casing: `n` (rows) and `n_distinct_captures` (the gate count).
    cells["n"] = cells["n_frames"]
    cells["n_distinct_captures"] = cells["n_captures"]
    cells["qualifies_min_scenes"] = cells["n_scenes"] >= SMALL_SCENE_N

    excl = cells.loc[~cells["qualifies_matched"],
                     ["cell_x", "cell_y", "e_center", "n_center",
                      "n_frames", "n_scenes", "n_captures"]].copy()
    excl["reason"] = f"n_captures < n_match({args.n_match})"

    # ---- the sidecar, through the consumer lane's contract module -----------
    # `field_provenance` owns the schema and validates before writing; this
    # module only supplies the measurements. One sidecar describes all four
    # conventions, and EACH carries its own sampling mode inside its
    # capture_confound block, so a consumer pointed at (say) the frame column
    # reads the frame column's uncompensated number and fails, as it should.
    gated_col = f"{vc}_matched"
    value_cols = [f"{vc}_{c}" for c in ("frame", "scene", "capture", "matched")]
    ref_rho = diags[f"{vc}_frame"].get("spearman_vs_log_n_captures")
    modes = {f"{vc}_frame": "uniform_frames", f"{vc}_scene": "scene_weighted",
             f"{vc}_capture": "capture_weighted",
             f"{vc}_matched": "matched_stratum_count"}
    measured_on = (f"qualifying cells only (>= {args.n_match} distinct captures); "
                   f"{args.grid_m:.0f} m lattice; capture identity "
                   f"{data['capture_key_name']}")
    capture_confound = {
        col: fc.capture_confound_block(
            diags[col], modes[col], measured_on,
            reference_rho=(None if col == f"{vc}_frame" else ref_rho),
            reference_value_col=(None if col == f"{vc}_frame" else f"{vc}_frame"))
        for col in value_cols}
    sampling = {
        "mode": "matched_stratum_count",          # describes `certified_value_col`
        "stratum_kind": "capture",
        "n_strata_matched": int(args.n_match),
        "rows_per_stratum": 1,
        "n_match": int(args.n_match),
        "reps": int(args.reps),
        "seed": int(args.seed),
        "certified_value_col": gated_col,
        "stratum_name": data["capture_key_name"],
        "scene_key": "lv95_exact_coords",
        "per_value_col_mode": modes,
        "source_per_image": os.path.abspath(args.per_image),
        "source_manifest": os.path.abspath(args.manifest),
        "source_value_col": vc,
    }

    cells.to_parquet(out_p + ".tmp", index=False); os.replace(out_p + ".tmp", out_p)
    excl.to_parquet(out_excl + ".tmp", index=False); os.replace(out_excl + ".tmp", out_excl)
    prov_p = fprov.write_provenance(
        out_p, producer=PRODUCED_BY, value_cols=value_cols, sampling=sampling,
        qualification=qual_block, capture_confound=capture_confound,
        level=f"lattice_{args.grid_m:.0f}m",
        producer_cmd=" ".join(sys.argv),
        extra={"variant": config.VARIANT,
               "unit": {"unit_kind": "lattice_cell", "pitch_m": float(args.grid_m),
                        "crs": "EPSG:2056", "n_units": int(len(cells))},
               "confound_diagnostic_all_cells": json.loads(
                   json.dumps(diags_all, default=fc._json_default)),
               "agreement": json.loads(json.dumps(agree, default=fc._json_default)),
               "thin_sample": json.loads(json.dumps(thin, default=fc._json_default)),
               "coverage_census": json.loads(
                   json.dumps(census, default=fc._json_default)),
               "row_accounting": data["drop"],
               "n_scenes_total": aux["n_scenes_total"],
               "n_captures_total": aux["n_captures_total"],
               "n_captures_straddling_cells": aux["n_captures_straddling_cells"]})

    report = {"variant": config.VARIANT, "produced_by": PRODUCED_BY,
              "field": out_p, "excluded_cells": out_excl, "provenance": prov_p,
              "pitch_m": float(args.grid_m), "n_match": int(args.n_match),
              "certified_value_col": gated_col,
              "n_cells": int(len(cells)), "qualification": qual_block,
              "capture_confound": capture_confound,
              "confound_diagnostic_qualified": diags,
              "confound_diagnostic_all_cells": diags_all,
              "agreement": agree, "thin_sample": thin,
              "coverage_census": census, "row_accounting": data["drop"],
              "consumer_bar": {"bar_abs_rho": fc.BAR_ABS_RHO_MIRROR,
                               "warn_abs_rho": fc.WARN_ABS_RHO_MIRROR,
                               "authority": "s21_region_discovery.MAX_CAPTURE_RHO"},
              "elapsed_s": round(time.time() - t0, 1)}
    with open(out_rep + ".tmp", "w") as f:
        json.dump(report, f, indent=1, default=fc._json_default)
    os.replace(out_rep + ".tmp", out_rep)
    _write_md(out_md, report)

    for col in value_cols:
        b = capture_confound[col]
        rho = b["spearman_vs_log_n_captures"]
        passes = rho is not None and abs(rho) <= fc.BAR_ABS_RHO_MIRROR
        d = b.get("compensation_delta")
        (logger.info if passes else logger.warning)(
            f"  [{col}] |rho vs log captures| = "
            f"{('%.3f' % abs(rho)) if rho is not None else 'n/a'} "
            f"{'<=' if passes else '>'} consumer bar {fc.BAR_ABS_RHO_MIRROR:.2f}"
            + (f" (marginal, > warn {fc.WARN_ABS_RHO_MIRROR:.2f})"
               if passes and rho is not None
               and abs(rho) > fc.WARN_ABS_RHO_MIRROR else "")
            + (f"; compensation moved |rho| by {d:+.3f} vs {vc}_frame"
               + (" — INERT" if b.get("compensation_inert") else "")
               if d is not None else ""))
    logger.info(f"wrote {out_p} ({len(cells):,} cells, "
                f"{qual_block['n_units_qualified']:,} qualifying = "
                f"{qual_block['frac_qualified']*100:.1f}%) "
                f"+ {os.path.basename(prov_p)} [{report['elapsed_s']}s]")
    return report


def run_sweep(args):
    """(pitch x n_match) -> measured confound, qualifying fraction, draw stability.

    The instrument behind the resolution-vs-cleanliness decision: it says, in
    numbers, what a clean gradient field costs. It writes only a report -- no
    field, so it can never be mistaken for one.
    """
    t0 = time.time()
    out_json = os.path.join(config.OUTPUT_DIR,
                            f"gradient_field_grid_scene{args.in_suffix}_sweep.json")
    out_md = out_json.replace(".json", ".md")
    data = load_inputs(args)
    rows = []
    for pitch in [float(x) for x in args.pitches.split(",")]:
        for nm in [int(x) for x in args.n_matches.split(",")]:
            cells, _ = aggregate(data, pitch, nm, args.seed, reps=1)
            counts = {c: cells[c].to_numpy(np.float64)
                      for c in ("n_captures", "n_frames", "n_scenes")}
            q = cells["qualifies_matched"].to_numpy(bool)
            row = {"pitch_m": pitch, "n_match": nm, "n_cells": int(len(cells)),
                   "n_qualifying": int(q.sum()),
                   "qualifying_fraction": float(q.mean())}
            for conv in ("frame", "scene", "capture", "matched"):
                d = fc.confound_diagnostic(cells[conv].to_numpy(np.float64),
                                           counts, mask=q, scope="qualified_cells")
                row[f"rho_{conv}"] = d["spearman_vs_log_n_captures"]
            ma = cells["matched"].to_numpy(np.float64)
            mb = cells["matched_alt"].to_numpy(np.float64)
            ok = np.isfinite(ma) & np.isfinite(mb)
            row["draw_stability_pearson"] = (float(np.corrcoef(ma[ok], mb[ok])[0, 1])
                                             if ok.sum() > 30 else None)
            row["passes_gate"] = bool(row["rho_matched"] is not None
                                      and abs(row["rho_matched"]) <= fc.BAR_ABS_RHO_MIRROR)
            row["marginal"] = bool(row["passes_gate"]
                                   and abs(row["rho_matched"]) > fc.WARN_ABS_RHO_MIRROR)
            rows.append(row)
            logger.info(
                f"  pitch {pitch:>7.0f} m · n_match {nm:>3d} · cells {len(cells):>6,} · "
                f"qual {row['qualifying_fraction']*100:5.1f}% · rho frame "
                f"{row['rho_frame']:+.3f} scene {row['rho_scene']:+.3f} capture "
                f"{row['rho_capture']:+.3f} matched {row['rho_matched']:+.3f} · "
                f"draw r {row['draw_stability_pearson']:.3f} · "
                f"{'PASS' if row['passes_gate'] else 'FAIL'}")
    rep = {"variant": config.VARIANT, "produced_by": PRODUCED_BY,
           "source_per_image": os.path.abspath(args.per_image),
           "bar_abs_rho": fc.BAR_ABS_RHO_MIRROR,
           "warn_abs_rho": fc.WARN_ABS_RHO_MIRROR,
           "bar_authority": "s21_region_discovery.MAX_CAPTURE_RHO",
           "seed": int(args.seed),
           "row_accounting": data["drop"], "grid": rows,
           "elapsed_s": round(time.time() - t0, 1)}
    with open(out_json + ".tmp", "w") as f:
        json.dump(rep, f, indent=1, default=fc._json_default)
    os.replace(out_json + ".tmp", out_json)
    L = ["# Gradient field — confound vs lattice pitch and matched capture count", "",
         f"variant `{rep['variant']}` · consumer bar |rho| <= "
         f"{fc.BAR_ABS_RHO_MIRROR:.2f} (warn above {fc.WARN_ABS_RHO_MIRROR:.2f}) "
         f"vs log distinct captures per cell", "",
         "| pitch (m) | n_match | cells | qualifying | rho frame | rho scene | "
         "rho capture | rho matched | draw r | gate |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['pitch_m']:.0f} | {r['n_match']} | {r['n_cells']:,} | "
                 f"{r['qualifying_fraction']*100:.1f}% | {r['rho_frame']:+.3f} | "
                 f"{r['rho_scene']:+.3f} | {r['rho_capture']:+.3f} | "
                 f"{r['rho_matched']:+.3f} | {r['draw_stability_pearson']:.3f} | "
                 f"{'PASS' if r['passes_gate'] else 'FAIL'}"
                 f"{' (marginal)' if r['marginal'] else ''} |")
    with open(out_md, "w") as f:
        f.write("\n".join(L) + "\n")
    logger.info(f"wrote {out_json} + {out_md} [{rep['elapsed_s']}s]")
    return rep


def _write_md(path, rep):
    q = rep["qualification"]
    bar = rep["consumer_bar"]["bar_abs_rho"]
    L = ["# Gradient field — scene-weighted / capture-matched cells", "",
         f"variant `{rep['variant']}` · pitch {rep['pitch_m']:.0f} m · "
         f"n_match {rep['n_match']} captures per cell", "",
         f"* cells: **{rep['n_cells']:,}**; qualifying under "
         f"`{q['exclusion_rule']}`: **{q['n_units_qualified']:,} "
         f"({q['frac_qualified']*100:.1f}%)**; excluded "
         f"{q['n_units_excluded']:,} (median {q['excluded_median_count']} captures) "
         f"— listed in `{os.path.basename(q['excluded_units_artifact'] or '')}`",
         f"* certified column: `{rep['certified_value_col']}`", "",
         "## Capture confound, per convention (qualifying cells)", "",
         "| column | sampling | rho vs log captures | rho vs log frames | "
         "rho vs log scenes | moved abs rho by | gate |",
         "|---|---|---|---|---|---|---|"]
    for col, d in rep["confound_diagnostic_qualified"].items():
        b = rep["capture_confound"].get(col, {})
        rho = d.get("spearman_vs_log_n_captures")
        passes = rho is not None and abs(rho) <= bar
        dd = b.get("compensation_delta")

        def f(x):
            return "n/a" if x is None else f"{x:+.3f}"
        L.append(f"| `{col}` | {b.get('sampling_mode','?')} | "
                 f"{f(rho)} | {f(d.get('spearman_vs_log_n_frames'))} | "
                 f"{f(d.get('spearman_vs_log_n_scenes'))} | "
                 f"{('reference' if dd is None else f'{dd:+.3f}')}"
                 f"{' INERT' if b.get('compensation_inert') else ''} | "
                 f"{'PASS' if passes else 'FAIL'} |")
    L += ["", f"Consumer bar: |rho vs log n_captures| <= {bar:.2f} "
          f"(warn above {rep['consumer_bar']['warn_abs_rho']:.2f}); authority "
          f"`{rep['consumer_bar']['authority']}`.", "",
          "## Do the conventions flag the same cells?", ""]
    for k, v in rep["agreement"].items():
        if "top_decile_jaccard" in v:
            L.append(f"* **{k}**: top-decile Jaccard "
                     f"{v['top_decile_jaccard']:.3f}, spearman "
                     f"{v['spearman']:.3f} (n={v['n_common']:,})")
    t = rep["thin_sample"]
    L += ["", "## Thin-sample flags (the heteroscedasticity the matching removes)", "",
          f"* frame-weighted top decile: {t['n_top_decile_frame']:,} cells; "
          f"{t[[k for k in t if k.startswith('frac_top_decile_frame_lt') and 'scenes' in k][0]]*100:.1f}% "
          f"rest on < {SMALL_SCENE_N} scenes (median {t['median_scenes_top_decile_frame']:.0f} "
          f"scenes vs {t['median_scenes_all_cells']:.0f} for all cells)", "",
          "## Cost curve — qualifying fraction by lattice pitch and matched count", "",
          "| pitch (m) | cells | median captures | " +
          " | ".join(f"n={m}" for m in CENSUS_N_MATCH) + " |",
          "|---" * (3 + len(CENSUS_N_MATCH)) + "|"]
    for row in rep["coverage_census"]:
        L.append(f"| {row['pitch_m']:.0f} | {row['n_cells']:,} | "
                 f"{row['median_captures_per_cell']:.0f} | " +
                 " | ".join(f"{row[f'qualifying_fraction_n{m}']*100:.1f}%"
                            for m in CENSUS_N_MATCH) + " |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# selftest — known answers, no real data, and ARMS THAT CAN FAIL
# ---------------------------------------------------------------------------
def _synth(rng, n_cells=250, delta=2.0, burst_share=0.2, burst_frames_max=40,
           burst_mode="road", planted_field=True, noise=1.0,
           cap_lo=3, cap_hi=100, cell_m=1000.0):
    """A synthetic corpus with a KNOWN answer, planting the REAL mechanism.

    A cell reaches a high frame count BECAUSE sequences drove through it and
    each one ran longer: the SHARE of burst-type captures is held constant
    across coverage, only the number of FRAMES each burst contributes grows
    with it. Burst frames carry a value offset `delta` (they all look like the
    road they were shot from), so the FRAME-weighted cell mean slides from "the
    place" toward "the road" as coverage rises while the CAPTURE mix -- what is
    actually there -- never changes. That is a pure coverage artefact, and a
    correct compensation must remove ALL of it, not merely reduce it.

    (Holding the capture mix constant is deliberate. If dense cells genuinely
    held a different mix of captures, no weighting could remove that and none
    should: it would be measure-dependence, a different problem, and calling it
    a compensation failure would be wrong.)

    `burst_mode` decides where those frames sit, and the two modes separate the
    two compensations:
      "pano" -- all frames of a burst at ONE exact coordinate (a panorama's
                crops). Scene collapse alone removes it.
      "road" -- frames at DISTINCT coordinates inside the capture's 10 m cell
                (a driven sequence). Scene collapse does NOT remove it, because
                every frame is then its own scene; only capture-level weighting
                or the matched capture draw does.
    """
    rows = []
    spacing = 9.0                      # m between captures inside a cell
    if cap_hi * spacing >= cell_m:     # captures must not spill into the next cell
        raise ValueError(f"_synth: cap_hi={cap_hi} captures at {spacing} m spacing "
                         f"do not fit in a {cell_m} m cell")
    for c in range(n_cells):
        ncap = int(np.exp(rng.uniform(np.log(cap_lo), np.log(cap_hi))))
        # frames per burst grow IN PROPORTION to coverage (a cell is busy
        # because the sequences through it ran longer), so the frame-weighted
        # mean keeps sliding toward the burst value across the whole range
        # instead of saturating within the first decade.
        nbf = max(1, int(round(float(burst_frames_max) * ncap / float(cap_hi))))
        n_burst = int(round(float(burst_share) * ncap))      # SHARE held fixed
        base = rng.normal(0, 1.0) if planted_field else 0.0
        for k in range(ncap):
            is_burst = k < n_burst
            capv = base + (delta if is_burst else 0.0) + rng.normal(0, noise)
            nf = nbf if is_burst else 1
            # every capture gets its OWN coordinate: two captures sharing an
            # exact coordinate would merge into one scene and smuggle a
            # frame-weighted mean back into the scene convention.
            be = 2_500_000.0 + c * cell_m + spacing * k
            bn = 1_100_000.0
            for j in range(nf):
                ex = be + (0.1 * j if (is_burst and burst_mode == "road") else 0.0)
                rows.append((ex, bn, capv + rng.normal(0, 0.05), c, k))
    a = np.array(rows, np.float64)
    return {"e": a[:, 0], "n": a[:, 1], "v": a[:, 2],
            "capture_code": (a[:, 3] * 1e6 + a[:, 4]).astype(np.int64),
            "capture_key_name": "synthetic", "true_cell": a[:, 3].astype(np.int64)}


def _raises_prov(fn):
    try:
        fn()
    except fprov.ProvenanceError:
        return True
    except Exception:
        return False
    return False


def run_selftest(args):
    checks, failures = [], []

    skipped = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        if not ok:
            failures.append(name)
        logger.info(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    def skip(name, detail=""):
        """Recorded as NOT VERIFIED — never counted as a pass."""
        checks.append({"check": name, "pass": None, "skipped": True,
                       "detail": detail})
        skipped.append(name)
        logger.warning(f"  [SKIP — UNVERIFIED] {name} {detail}")

    rng = np.random.default_rng(0)

    def rhos(cells, cols=("frame", "scene", "capture", "matched")):
        counts = {c: cells[c].to_numpy(np.float64)
                  for c in ("n_captures", "n_frames", "n_scenes")}
        q = cells["qualifies_matched"].to_numpy(bool)
        return {c: fc.confound_diagnostic(cells[c].to_numpy(np.float64), counts,
                                          mask=q)["spearman_vs_log_n_captures"]
                for c in cols}

    # ARM A — a planted PURE COVERAGE artefact carried by DRIVEN SEQUENCES
    # (frames at distinct coordinates). This is the arm that can fail: scene
    # collapse alone is NOT enough here, and the gated column must clear the
    # bar outright, not merely improve on the frame convention.
    d = _synth(rng, burst_mode="road", delta=2.0, noise=0.5)
    cells, _ = aggregate(d, 1000.0, 8, seed=1)
    rho = rhos(cells)
    check("ARM A (road bursts): frame convention SEES the coverage artefact",
          abs(rho["frame"]) > 2 * SELFTEST_TOL, f"rho_frame={rho['frame']:+.3f}")
    check("ARM A (road bursts): scene collapse alone does NOT fix it",
          abs(rho["scene"]) > SELFTEST_TOL, f"rho_scene={rho['scene']:+.3f}")
    check("ARM A (road bursts): CAPTURE weighting clears the bar",
          abs(rho["capture"]) <= SELFTEST_TOL
          and abs(rho["capture"]) < 0.4 * abs(rho["frame"]),
          f"rho_capture={rho['capture']:+.3f} vs bar {SELFTEST_TOL} "
          f"and frame {rho['frame']:+.3f}")
    check("ARM A (road bursts): MATCHED draw clears the bar",
          abs(rho["matched"]) <= SELFTEST_TOL,
          f"rho_matched={rho['matched']:+.3f}")

    # ARM A' — the same artefact carried by PANORAMA bursts (one coordinate).
    # Here scene collapse is sufficient, and saying so is the point: the two
    # conventions are not interchangeable and the battery shows which is which.
    dp = _synth(rng, burst_mode="pano", delta=2.0, noise=0.5)
    cp, _ = aggregate(dp, 1000.0, 8, seed=11)
    rp = rhos(cp)
    check("ARM A' (pano bursts): frame convention SEES it",
          abs(rp["frame"]) > 2 * SELFTEST_TOL, f"rho_frame={rp['frame']:+.3f}")
    check("ARM A' (pano bursts): scene collapse IS sufficient here",
          abs(rp["scene"]) <= SELFTEST_TOL, f"rho_scene={rp['scene']:+.3f}")

    # ARM B — NULL: no planted relation. Nothing may invent one. The tolerance
    # is the sampling error of a Spearman on the cells actually used, not a
    # number chosen to make the arm pass.
    d0 = _synth(rng, n_cells=500, delta=0.0, burst_frames_max=0, planted_field=True,
                noise=1.0)
    c0, _ = aggregate(d0, 1000.0, 8, seed=2)
    cnt0 = {c: c0[c].to_numpy(np.float64) for c in ("n_captures", "n_frames", "n_scenes")}
    q0 = c0["qualifies_matched"].to_numpy(bool)
    r0 = {c: fc.confound_diagnostic(c0[c].to_numpy(np.float64), cnt0, mask=q0)
          ["spearman_vs_log_n_captures"] for c in ("frame", "scene", "capture", "matched")}
    tol0 = max(SELFTEST_TOL, 3.0 / np.sqrt(max(int(q0.sum()) - 1, 1)))
    check("ARM B (null): no convention invents a capture correlation",
          all(abs(v) <= tol0 for v in r0.values()),
          ", ".join(f"{k}={v:+.3f}" for k, v in r0.items())
          + f" (tol {tol0:.3f}, n={int(q0.sum())})")

    # ARM C — HETEROSCEDASTICITY, the arm that can actually fail. No mean
    # structure at all; the only thing that varies with coverage is PRECISION.
    # A frame/capture mean therefore puts thin cells in the tails; a matched
    # draw must NOT.
    dh = _synth(rng, n_cells=500, delta=0.0, burst_frames_max=0, planted_field=False,
                noise=3.0)
    ch, _ = aggregate(dh, 1000.0, 8, seed=3)
    okh = np.isfinite(ch["capture"].to_numpy(np.float64)) & ch["qualifies_matched"].to_numpy(bool)
    ncap = ch["n_captures"].to_numpy(np.float64)
    spread_cap = fc._spearman(np.abs(ch["capture"].to_numpy(np.float64))[okh],
                              np.log(ncap[okh]))
    spread_match = fc._spearman(np.abs(ch["matched"].to_numpy(np.float64))[okh],
                                np.log(ncap[okh]))
    tolc = max(SELFTEST_TOL, 3.0 / np.sqrt(max(int(okh.sum()) - 1, 1)))
    check("ARM C: capture-mean spread SHRINKS with coverage (heteroscedastic)",
          spread_cap < -0.2, f"rho(|value|, log captures)={spread_cap:+.3f}")
    check("ARM C: matched draw REMOVES the precision gradient",
          abs(spread_match) <= tolc and abs(spread_match) < 0.6 * abs(spread_cap),
          f"matched rho(|value|, log captures)={spread_match:+.3f} "
          f"(tol {tolc:.3f}, n={int(okh.sum())})")

    # ARM D — exclusion is real: no padding, and the cost is reported.
    qb = fc.qualification_block(ch["n_captures"].to_numpy(), 8)
    n_excl_finite = int(np.isfinite(ch.loc[~ch.qualifies_matched, "matched"]).sum())
    check("ARM D: cells below the floor are EXCLUDED, never padded",
          n_excl_finite == 0 and qb["n_units_excluded"] > 0,
          f"{qb['n_units_excluded']} excluded, {n_excl_finite} of them carry a value")
    check("ARM D: the qualifying fraction is reported",
          0.0 < qb["frac_qualified"] < 1.0, f"{qb['frac_qualified']*100:.1f}%")

    # ARM E — THE CONTRACT. Everything round-trips through the CONSUMER's
    # module (field_provenance), so the producer cannot drift from the gate.
    import tempfile
    tmp = tempfile.mkdtemp(prefix="s16b_selftest_")
    fp = os.path.join(tmp, "field.parquet")
    diag_bad = {"spearman_vs_log_n_captures": 0.344, "n_cells": 500}
    diag_ref = {"spearman_vs_log_n_captures": 0.336, "n_cells": 500}
    cc = {"v_frame": fc.capture_confound_block(diag_ref, "uniform_frames", "q"),
          "v_matched": fc.capture_confound_block(
              diag_bad, "matched_stratum_count", "q",
              reference_rho=diag_ref["spearman_vs_log_n_captures"],
              reference_value_col="v_frame")}
    sp = fprov.write_provenance(
        fp, producer=PRODUCED_BY, value_cols=["v_frame", "v_matched"],
        sampling={"mode": "matched_stratum_count", "stratum_kind": "capture",
                  "n_strata_matched": 8, "rows_per_stratum": 1},
        qualification=fc.qualification_block(np.array([10, 20, 30]), 8),
        capture_confound=cc, extra={"capture_stratified": True})
    prov = fprov.read_provenance(fp, value_col="v_matched")
    check("ARM E: the sidecar validates against the CONSUMER's contract",
          prov["schema"] == fprov.SCHEMA, sp)
    blk = fprov.capture_confound_for(prov, "v_matched")
    check("ARM E: the log-alias key is read as spearman_vs_n_captures",
          abs(blk["spearman_vs_n_captures"] - 0.344) < 1e-12, "")
    check("ARM E: attestation TRUE + measured rho 0.344 is OVER the bar",
          abs(blk["spearman_vs_n_captures"]) > fc.BAR_ABS_RHO_MIRROR
          and prov.get("capture_stratified") is True,
          f"bar {fc.BAR_ABS_RHO_MIRROR}")
    check("ARM E: a column the sidecar does not attest is REFUSED",
          _raises_prov(lambda: fprov.read_provenance(fp, value_col="v_absent")), "")
    check("ARM E: a missing sidecar is REFUSED",
          _raises_prov(lambda: fprov.read_provenance(
              os.path.join(tmp, "nope.parquet"))), "")

    # ARM E' — INERTNESS. The first D3 attempt moved rho by -0.008 while
    # attesting compensation. A compensation that changes nothing is reported
    # as inert even when the absolute number would pass.
    check("ARM E': a compensation that moves rho by ~0 is flagged INERT",
          blk["compensation_inert"] is True
          and abs(blk["compensation_delta"] + 0.008) < 1e-9,
          f"delta {blk['compensation_delta']:+.3f}")
    eff = fc.compensation_effect(0.22, 0.04)
    check("ARM E': an effective compensation is NOT flagged inert",
          eff["compensation_inert"] is False
          and abs(eff["compensation_delta"] - 0.18) < 1e-9,
          f"delta {eff['compensation_delta']:+.3f}")
    small = fc.compensation_effect(0.05, 0.045)
    check("ARM E': a SMALL number with no movement is still INERT",
          small["compensation_inert"] is True,
          "under the bar is not the same as compensated")

    # ARM E'' — the producer's mirrored bar has not drifted from the consumer's.
    # A consumer that cannot be imported right now (mid-edit in another
    # session) is recorded as UNVERIFIED, never as agreement.
    try:
        sync = fc.assert_bar_in_sync()
        check("ARM E'': producer bar mirrors the consumer's registered bar",
              True, f"bar {sync['bar']} warn {sync['warn']} from {sync['authority']}")
    except fc.BarUnavailable as ex:
        skip("ARM E'': producer bar mirrors the consumer's registered bar",
             str(ex)[:200])
    except Exception as ex:
        check("ARM E'': producer bar mirrors the consumer's registered bar",
              False, str(ex)[:200])

    # ARM F — guards. Non-finite coordinates never reach the packer, and the
    # registered artifacts are unwritable.
    try:
        _pack_cells(np.array([1.0, np.nan]), np.array([1.0, 2.0]), 1000.0)
        check("ARM F: non-finite coordinates are refused by the packer", False)
    except ValueError as ex:
        check("ARM F: non-finite coordinates are refused by the packer", True, str(ex)[:60])
    ap = argparse.Namespace(in_suffix="", out_suffix="")
    try:
        p, _, _, _ = _out_paths(ap)
        check("ARM F: output path is a NEW artifact",
              os.path.basename(p) not in REGISTERED_FORBIDDEN, os.path.basename(p))
    except SystemExit as ex:                                   # pragma: no cover
        check("ARM F: output path is a NEW artifact", False, str(ex))

    # ARM G — scene collapse is exact: one burst at one coordinate = one scene.
    from s16_gradient_field import scene_ids
    sid, nsc = scene_ids(np.array([10.0, 10.0, 25.0]), np.array([1.0, 1.0, 2.0]))
    check("ARM G: exact-coordinate frames collapse to one scene",
          nsc == 2 and sid[0] == sid[1] and sid[0] != sid[2], f"n_scenes={nsc}")

    rep = {"checks": checks,
           "n_pass": len(checks) - len(failures) - len(skipped),
           "n_fail": len(failures), "n_skipped": len(skipped),
           "failures": failures, "skipped": skipped}
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(rep, f, indent=1, default=fc._json_default)
    logger.info(f"selftest: {rep['n_pass']}/{len(checks)} passed"
                + (f", {rep['n_skipped']} UNVERIFIED: {skipped}" if skipped else ""))
    if failures:
        raise SystemExit(f"[s16b] SELFTEST FAILED: {failures}")
    return rep


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("aggregate", help="scene-weighted / matched cell field")
    a.add_argument("--per-image", default=None,
                   help="default: OUTPUT_DIR/gradient_per_image{--in-suffix}.parquet")
    a.add_argument("--manifest", default=None)
    a.add_argument("--value-col", default="gradient_corrected")
    a.add_argument("--in-suffix", default="",
                   help="suffix of the s16 run to post-process, e.g. _sig")
    a.add_argument("--out-suffix", default="")
    a.add_argument("--grid-m", type=float, default=1000.0)
    a.add_argument("--n-match", type=int, default=8,
                   help="distinct captures drawn per cell (matched stratum count)")
    a.add_argument("--reps", type=int, default=1,
                   help="extra matched draws, reported as stability only — never averaged in")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--limit-rows", type=int, default=0, help="probe only")
    a.add_argument("--force", action="store_true")

    w = sub.add_parser("sweep", help="(pitch x n_match) confound / cost table")
    w.add_argument("--per-image", default=None)
    w.add_argument("--manifest", default=None)
    w.add_argument("--value-col", default="gradient_corrected")
    w.add_argument("--in-suffix", default="")
    w.add_argument("--pitches", default="1000,2000,5000")
    w.add_argument("--n-matches", default="8,16,32,64")
    w.add_argument("--seed", type=int, default=42)
    w.add_argument("--limit-rows", type=int, default=0)

    s = sub.add_parser("selftest", help="known-answer battery, no real data")
    s.add_argument("--out-json", default=None)

    args = ap.parse_args()
    if args.cmd == "selftest":
        run_selftest(args)
        return
    if args.per_image is None:
        args.per_image = os.path.join(
            config.OUTPUT_DIR, f"gradient_per_image{args.in_suffix}.parquet")
    if args.manifest is None:
        args.manifest = config.manifest_path()
    for p in (args.per_image, args.manifest):
        if not os.path.exists(p):
            raise SystemExit(f"[s16b] required input missing: {p}")
    (run_sweep if args.cmd == "sweep" else run_aggregate)(args)


if __name__ == "__main__":
    main()
