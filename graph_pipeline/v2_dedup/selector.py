#!/usr/bin/env python
"""
selector.py — deterministic scene-level dedup + G6 population rowsets (WSF_READINESS M3.2; D5).

Consumes a v2 manifest (build_corrected_manifest.py output) + optionally the pHash sidecar
(v2_dedup/phash.py) and emits, per registered G6 population, sorted int64 row-index (.npy)
files for the {full, deduped} × partition rowsets that the subset exporter (export_subsets.py)
then materializes for the certified s04→s07i→s07g route.

Dedup recipe (deterministic; order-independent; NEVER edits the manifest)
-------------------------------------------------------------------------
Registered G6 wording (PREREGISTRATION §2): "one frame per pano per 10 m cell, deterministic
via image_uid + perceptual hash". Realized as three stages, each "keep the row with the LOWEST
image_uid in the group" (mirroring o3b_id_protocol.thinned_indices' deterministic-first
convention, with image_uid — content-independent and generation-scoped — as the tiebreak key
per the M3 spec):

  stage 0  EXACT physical duplicates, cell-independent:
             (a) rows sharing `mapillary_image_id` — the seq cross-pano exact-duplicate key
                 (the sliding pairing re-references the same physical Mapillary image under
                 up to 13 pano_ids; reshard_sequence_v2 O12 contract);
             (b) rows sharing an identical 64-bit pHash (byte/pixel-identical crops),
                 when the sidecar is provided.
  stage 1  SCENE thinning: one frame per (scene_key, 10 m LV95 cell), where
             scene_key = pano_id (non-empty) else phash else image_uid (self-group), and
             cell = (floor(easting/10) << 32) | (floor(northing/10) & 0xFFFFFFFF)
             — bit-identical to o3b_id_protocol / _run_seqprobe_s07g's cell key.

Populations (registered; PREREGISTRATION §2 G6):
    m1_pooled                source ∈ {google, apple, mapillary_pano, mapillary_sequence}
    within_corrected_google  source == google
    within_corrected_apple   source == apple
    within_seq               source == mapillary_sequence
    within_expansion         source == mapillary_expansion   (M3 only; skipped+logged if the
                                                              manifest has no expansion rows)

Partition: --partition dev (default) keeps only spatial_split == "dev" rows (holdout + buffer
excluded until the logged freeze, PREREGISTRATION §5); --partition all keeps everything (the
confirmatory pass). The partition is applied BEFORE dedup so the deduped set is a subset of
the emitted full set.

Content gate (WSF phase-0 corpus membership; producer = s_content_gate.py `apply`):
--content-gate PARQUET (or env CONTENT_GATE_PARQUET; the flag wins, empty env = unset) joins
the gate's row_key (= the manifest image_uid; a literal image_uid column is also accepted)
onto the manifest and drops every gate_exclude row BEFORE the partition/population/dedup
machinery — the gate defines the analysis corpus EVERY emitted rowset (full and deduped, all
populations) is drawn from, and a gated-out row can never be a dedup keep-representative.
HARD FAIL if the parquet is unreadable, lacks row_key/gate_exclude, has duplicate or null
verdict rows, or covers < 99% of the manifest image_uids (the gate then does not describe
this manifest). Excluded counts per source are reported in selector_report.json under
"content_gate" and in the log.

Outputs (to <out-dir>, default <variant OUTPUT_DIR>/dedup/):
    population_<name>_<partition>_full.npy       sorted int64 global_index
    population_<name>_<partition>_deduped.npy    sorted int64 global_index
    selector_report.json                         counts + recipe + inputs fingerprint

Guards: *_v2 manifest with V2_ALIGNMENT_ATTESTED.marker (unless --skip-marker-check);
spatial_split column required for --partition dev; pHash sidecar (when given) must be
image_uid-unique and is joined by image_uid — rows without a hash are a HARD FAIL when
--phash is passed (a partial sidecar silently weakens the dedup).
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd

MARKER_NAME = "V2_ALIGNMENT_ATTESTED.marker"
CELL_M = 10.0
CONTENT_GATE_ENV = "CONTENT_GATE_PARQUET"
CONTENT_GATE_MIN_COVERAGE = 0.99

POPULATIONS = {
    "m1_pooled": ("google", "apple", "mapillary_pano", "mapillary_sequence"),
    "within_corrected_google": ("google",),
    "within_corrected_apple": ("apple",),
    "within_seq": ("mapillary_sequence",),
    "within_expansion": ("mapillary_expansion",),
}

MANIFEST_COLS = ["global_index", "image_uid", "source", "pano_id",
                 "lv95_easting", "lv95_northing", "spatial_split"]


def _fail(msg):
    raise RuntimeError(f"[selector] {msg}")


def _log(msg):
    print(f"[selector] {msg}", flush=True)


def cell_key(easting, northing, cell_m=CELL_M):
    """10 m LV95 cell — bit-identical to o3b_id_protocol / _run_seqprobe_s07g."""
    return ((np.floor(np.asarray(easting) / cell_m).astype(np.int64) << 32)
            | (np.floor(np.asarray(northing) / cell_m).astype(np.int64) & 0xFFFFFFFF))


def _keep_min_uid(df, group_cols):
    """Boolean keep-mask over df: within each group, keep the row with the lowest
    image_uid (deterministic, order-independent)."""
    order = df.sort_values(group_cols + ["image_uid"], kind="mergesort")
    first = ~order.duplicated(subset=group_cols, keep="first")
    keep = pd.Series(False, index=df.index)
    keep.loc[order.index[first]] = True
    return keep


def load_exclusion_list(path, manifest_uids):
    """A SMALL attested exclusion parquet (same row_key/gate_exclude schema as the
    content gate, e.g. the 62 expansion identity suspects) — unlike the full gate it
    has NO coverage floor, but EVERY listed excluded uid must exist in the manifest
    (a miss means the list and manifest do not describe the same corpus)."""
    import pyarrow.parquet as pq
    try:
        names = set(pq.read_schema(path).names)
    except Exception as e:
        _fail(f"exclusion list {path} is unreadable: {e}")
    key_col = "row_key" if "row_key" in names else (
        "image_uid" if "image_uid" in names else None)
    if key_col is None or "gate_exclude" not in names:
        _fail(f"exclusion list {path} lacks row_key/image_uid + gate_exclude "
              f"(columns: {sorted(names)})")
    g = pd.read_parquet(path, columns=[key_col, "gate_exclude"])
    if g[key_col].duplicated().any():
        _fail(f"exclusion list {path} has duplicate {key_col} rows")
    excluded = g.loc[g["gate_exclude"].astype(bool), key_col]
    missing = int((~excluded.isin(manifest_uids)).sum())
    if missing:
        _fail(f"exclusion list {path}: {missing} excluded uid(s) absent from the "
              f"manifest — list/manifest mismatch; refusing")
    return excluded, {"parquet": os.path.abspath(path), "key_column": key_col,
                      "n_excluded": int(len(excluded))}


def _resolve_content_gate(cli_value):
    """--content-gate wins; else env CONTENT_GATE_PARQUET (empty/whitespace = unset)."""
    if cli_value:
        return cli_value
    env = os.environ.get(CONTENT_GATE_ENV, "").strip()
    return env or None


def load_content_gate(gate_path, manifest_uids):
    """Read the content-gate parquet (s_content_gate.py `apply` output: row_key
    = manifest image_uid, gate_exclude bool) and return (excluded_uid_series,
    gate_report_dict). HARD FAILS if the parquet is unreadable, lacks the
    key/gate_exclude columns, has duplicate or null verdict rows, or covers
    < CONTENT_GATE_MIN_COVERAGE of the manifest image_uids."""
    import pyarrow.parquet as pq
    try:
        names = set(pq.read_schema(gate_path).names)
    except Exception as e:
        _fail(f"content-gate parquet {gate_path} is unreadable: {e}")
    key_col = "row_key" if "row_key" in names else (
        "image_uid" if "image_uid" in names else None)
    if key_col is None or "gate_exclude" not in names:
        _fail(f"content-gate parquet {gate_path} lacks row_key/image_uid + "
              f"gate_exclude (columns: {sorted(names)}) — not an "
              f"s_content_gate.py apply output")
    try:
        g = pd.read_parquet(gate_path, columns=[key_col, "gate_exclude"])
    except Exception as e:
        _fail(f"content-gate parquet {gate_path} is unreadable: {e}")
    if g[key_col].duplicated().any():
        _fail(f"content-gate parquet {gate_path} has duplicate {key_col} rows "
              f"— the per-uid verdict is ambiguous; rebuild the gate")
    if g["gate_exclude"].isna().any():
        _fail(f"content-gate parquet {gate_path} has null gate_exclude rows")
    covered = manifest_uids.isin(g[key_col])
    coverage = float(covered.mean()) if len(manifest_uids) else 0.0
    if coverage < CONTENT_GATE_MIN_COVERAGE:
        _fail(f"content-gate parquet {gate_path} covers only {coverage:.2%} of "
              f"the manifest image_uids (< {CONTENT_GATE_MIN_COVERAGE:.0%}) — "
              f"the gate does not describe this manifest; re-run "
              f"s_content_gate.py apply on the current corpus")
    excluded = g.loc[g["gate_exclude"].astype(bool), key_col]
    rep = {"parquet": os.path.abspath(gate_path), "key_column": key_col,
           "n_gate_rows": int(len(g)), "n_gate_excluded": int(len(excluded)),
           "manifest_uid_coverage": round(coverage, 6),
           "min_coverage": CONTENT_GATE_MIN_COVERAGE}
    return excluded, rep


def dedup_rows(sub, use_phash):
    """sub: manifest slice (already partition/population-filtered). Returns the kept
    slice + per-stage counts. Deterministic: keep lowest image_uid per group."""
    counts = {"input": int(len(sub))}
    sub = sub.copy()

    # ---- stage 0a: exact physical duplicates via mapillary_image_id ----
    if "mapillary_image_id" in sub.columns:
        has_mid = sub["mapillary_image_id"].notna() & (sub["mapillary_image_id"] != "")
        if has_mid.any():
            mid_rows = sub[has_mid]
            keep_mid = _keep_min_uid(mid_rows, ["mapillary_image_id"])
            drop_idx = mid_rows.index[~keep_mid]
            sub = sub.drop(index=drop_idx)
        counts["after_exact_mapillary_image_id"] = int(len(sub))

    # ---- stage 0b: exact pHash duplicates ----
    if use_phash:
        has_ph = sub["phash"].notna()
        if has_ph.any():
            ph_rows = sub[has_ph]
            keep_ph = _keep_min_uid(ph_rows, ["phash"])
            sub = sub.drop(index=ph_rows.index[~keep_ph])   # rows without a hash are untouched
        counts["after_exact_phash"] = int(len(sub))
        counts["phash_exempt_rows"] = int((~has_ph).sum())

    # ---- stage 1: one frame per (scene_key, 10 m cell) ----
    sub["_cell"] = cell_key(sub["lv95_easting"].to_numpy(),
                            sub["lv95_northing"].to_numpy())
    scene = sub["pano_id"].fillna("").astype(str)
    empty = scene.isin(["", "nan", "None", "NaN", "none"])
    if use_phash:
        ph_str = sub["phash"].astype(str)
        fallback = np.where(sub["phash"].notna(), "ph:" + ph_str,
                            "uid:" + sub["image_uid"].astype(str))
        scene = scene.where(~empty, pd.Series(fallback, index=sub.index))
    else:
        scene = scene.where(~empty, "uid:" + sub["image_uid"].astype(str))
    sub["_scene"] = scene
    keep_sc = _keep_min_uid(sub, ["_scene", "_cell"])
    sub = sub[keep_sc]
    counts["after_scene_cell"] = int(len(sub))
    return sub.drop(columns=["_cell", "_scene"]), counts


def run(manifest_path, out_dir, phash_path=None, populations=None, partition="dev",
        skip_marker_check=False, content_gate_path=None, exclusion_lists=None,
        phash_exempt_sources=None):
    t0 = time.time()
    man_dir = os.path.dirname(os.path.abspath(manifest_path))
    marker = os.path.join(man_dir, MARKER_NAME)
    if not os.path.exists(marker) and not skip_marker_check:
        _fail(f"{marker} missing — the manifest is not attested "
              f"(build_corrected_manifest --write-marker); pass --skip-marker-check "
              f"only for development.")

    import pyarrow.parquet as pq
    have = set(pq.read_schema(manifest_path).names)
    cols = [c for c in MANIFEST_COLS if c in have]
    for c in ("global_index", "image_uid", "source", "pano_id",
              "lv95_easting", "lv95_northing"):
        if c not in have:
            _fail(f"manifest {manifest_path} lacks required column {c!r}")
    if "mapillary_image_id" in have:
        cols.append("mapillary_image_id")
    df = pd.read_parquet(manifest_path, columns=cols)
    n = len(df)
    if not np.array_equal(df["global_index"].to_numpy(), np.arange(n, dtype=np.int64)):
        _fail("global_index != arange(N) — manifest row order corrupted")
    _log(f"manifest: {n:,} rows ({manifest_path})")

    use_phash = phash_path is not None
    if use_phash:
        ph = pd.read_parquet(phash_path, columns=["image_uid", "phash"])
        if ph["image_uid"].duplicated().any():
            _fail(f"pHash sidecar {phash_path} has duplicate image_uid rows")
        df = df.merge(ph, on="image_uid", how="left", validate="one_to_one")
        # D14-DELETED SOURCES (2026-08-04): a source whose crop tars were deleted after an
        # attested reconcile can NEVER be hashed — the images are gone. That is a permanent
        # structural condition, not an unfinished pass, so it gets an EXPLICIT, COUNTED
        # exemption rather than a weakened global guard. Exempt rows keep every non-phash
        # dedup stage (exact mapillary_image_id + scene/10m-cell, both of which they support
        # because pano_id and mapillary_image_id are populated); they are simply not eligible
        # for the exact-phash stage. Anything missing WITHOUT an exemption still hard-fails.
        exempt_sources = set(phash_exempt_sources or [])
        miss = df["phash"].isna()
        if exempt_sources:
            is_exempt = df["source"].astype(str).isin(exempt_sources)
            n_exempt = int((miss & is_exempt).sum())
            if n_exempt:
                by_src = {str(k): int(v) for k, v in
                          df.loc[miss & is_exempt, "source"].value_counts().items()}
                _log(f"pHash exemption (D14-deleted sources): {n_exempt:,} row(s) have no "
                     f"pHash by construction {by_src} — they keep exact-id + scene/cell dedup "
                     f"but skip the exact-phash stage")
            miss = miss & ~is_exempt
        n_missing = int(miss.sum())
        if n_missing:
            _fail(f"{n_missing:,} manifest row(s) have NO pHash in {phash_path} — a "
                  f"partial sidecar silently weakens the dedup; finish the phash pass "
                  f"(or run without --phash, recorded as pano-only dedup; or register the "
                  f"source with --phash-exempt-source if its tars are D14-deleted).")
        df["phash"] = df["phash"].astype("UInt64")      # nullable: exempt rows stay <NA>

    # ---- content-gate filter: applied BEFORE partition/population/dedup so
    # the gate defines the analysis corpus every rowset is drawn from (and a
    # gated-out row can never be a dedup keep-representative). The phash
    # completeness guard above stays full-manifest-strict on purpose.
    gate_rep = None
    if content_gate_path is not None:
        excluded_uids, gate_rep = load_content_gate(content_gate_path,
                                                    df["image_uid"])
        drop = df["image_uid"].isin(excluded_uids)
        by_src = {str(k): int(v)
                  for k, v in df.loc[drop, "source"].value_counts().items()}
        gate_rep["n_manifest_excluded"] = int(drop.sum())
        gate_rep["excluded_by_source"] = by_src
        df = df[~drop]
        _log(f"content gate: dropped {gate_rep['n_manifest_excluded']:,} "
             f"gate_exclude row(s) by source {by_src} — analysis corpus = "
             f"{len(df):,} rows ({content_gate_path})")
    else:
        _log("content gate: NONE — rowsets are drawn from the UNGATED manifest "
             "(pass --content-gate / set CONTENT_GATE_PARQUET for the "
             "certified analysis corpus)")

    # ---- attested exclusion lists (small, strict-match; e.g. the 62 expansion
    # identity suspects) — applied with the same before-everything placement.
    excl_reps = []
    for xp in (exclusion_lists or []):
        ex_uids, ex_rep = load_exclusion_list(xp, df["image_uid"])
        drop = df["image_uid"].isin(ex_uids)
        ex_rep["n_manifest_excluded"] = int(drop.sum())
        df = df[~drop]
        excl_reps.append(ex_rep)
        _log(f"exclusion list: dropped {ex_rep['n_manifest_excluded']:,} row(s) "
             f"({xp})")

    if partition == "dev":
        if "spatial_split" not in df.columns:
            _fail("manifest lacks spatial_split — required for --partition dev "
                  "(PREREGISTRATION §5); rebuild the manifest.")
        df = df[df["spatial_split"] == "dev"]
        _log(f"dev partition: {len(df):,} rows ({len(df) / n:.1%} of manifest)")
    elif partition != "all":
        _fail(f"unknown partition {partition!r}")

    populations = populations or list(POPULATIONS)
    os.makedirs(out_dir, exist_ok=True)
    report = {"manifest": os.path.abspath(manifest_path), "n_manifest_rows": int(n),
              "partition": partition, "phash_sidecar":
              (os.path.abspath(phash_path) if use_phash else None),
              "content_gate": gate_rep,
              "exclusion_lists": excl_reps,
              "cell_m": CELL_M, "keep_rule": "lowest image_uid per group",
              "stages": ("exact mapillary_image_id → exact phash → "
                         "(pano_id-or-phash-bucket × 10 m LV95 cell)"),
              "populations": {}}

    present_sources = set(df["source"].unique())
    for name in populations:
        if name not in POPULATIONS:
            _fail(f"unknown population {name!r} (registered: {sorted(POPULATIONS)})")
        sources = POPULATIONS[name]
        if not present_sources & set(sources):
            _log(f"population {name!r}: no rows for sources {sources} in this manifest "
                 f"— SKIPPED (logged; within_expansion only exists at M3)")
            report["populations"][name] = {"status": "skipped_no_rows",
                                           "sources": list(sources)}
            continue
        sub = df[df["source"].isin(sources)]
        full_idx = np.sort(sub["global_index"].to_numpy(dtype=np.int64))
        deduped, counts = dedup_rows(sub, use_phash)
        dedup_idx = np.sort(deduped["global_index"].to_numpy(dtype=np.int64))
        assert np.isin(dedup_idx, full_idx).all(), "deduped set escaped the full set"

        pf = os.path.join(out_dir, f"population_{name}_{partition}_full.npy")
        pdd = os.path.join(out_dir, f"population_{name}_{partition}_deduped.npy")
        np.save(pf, full_idx)
        np.save(pdd, dedup_idx)
        report["populations"][name] = {
            "status": "ok", "sources": list(sources),
            "n_full": int(len(full_idx)), "n_deduped": int(len(dedup_idx)),
            "dedup_kept_frac": round(float(len(dedup_idx) / max(1, len(full_idx))), 5),
            "stage_counts": counts, "full_npy": pf, "deduped_npy": pdd}
        _log(f"population {name!r}: full={len(full_idx):,} → deduped={len(dedup_idx):,} "
             f"({len(dedup_idx) / max(1, len(full_idx)):.1%} kept)")

    report["elapsed_s"] = round(time.time() - t0, 1)
    rp = os.path.join(out_dir, "selector_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    _log(f"report: {rp}")
    return report


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest():
    import tempfile
    with tempfile.TemporaryDirectory(prefix="selector_selftest_") as root:
        # fixture manifest: engineered groups (coords in LV95 metres)
        rows = [
            # google pano gA: two frames in the SAME 10 m cell -> 1 kept
            dict(image_uid="u01", source="google", pano_id="gA",
                 lv95_easting=2600000.0, lv95_northing=1200000.0, mid=None),
            dict(image_uid="u02", source="google", pano_id="gA",
                 lv95_easting=2600003.0, lv95_northing=1200003.0, mid=None),
            # same pano gA in a DIFFERENT cell -> kept
            dict(image_uid="u03", source="google", pano_id="gA",
                 lv95_easting=2600050.0, lv95_northing=1200000.0, mid=None),
            # different pano gB in the first cell -> kept (scene key differs)
            dict(image_uid="u04", source="google", pano_id="gB",
                 lv95_easting=2600004.0, lv95_northing=1200004.0, mid=None),
            # seq: cross-pano exact duplicates (same mapillary_image_id) in
            # DIFFERENT cells -> stage 0a collapses to lowest uid
            dict(image_uid="u05", source="mapillary_sequence", pano_id="s1_s2",
                 lv95_easting=2610000.0, lv95_northing=1210000.0, mid="777"),
            dict(image_uid="u06", source="mapillary_sequence", pano_id="s2_s3",
                 lv95_easting=2610100.0, lv95_northing=1210100.0, mid="777"),
            # apple lone frame -> kept
            dict(image_uid="u07", source="apple", pano_id="aA",
                 lv95_easting=2620000.0, lv95_northing=1220000.0, mid=None),
            # expansion: two frames, NO pano collapse (distinct pano_ids), same cell,
            # phash-identical -> stage 0b collapses when --phash given
            dict(image_uid="u08", source="mapillary_expansion", pano_id="e1",
                 lv95_easting=2630000.0, lv95_northing=1230000.0, mid=None),
            dict(image_uid="u09", source="mapillary_expansion", pano_id="e2",
                 lv95_easting=2630002.0, lv95_northing=1230002.0, mid=None),
            # holdout row — must be excluded from the dev partition entirely
            dict(image_uid="u10", source="google", pano_id="gC",
                 lv95_easting=2640000.0, lv95_northing=1240000.0, mid=None,
                 split="holdout"),
        ]
        man = pd.DataFrame({
            "global_index": np.arange(len(rows), dtype=np.int64),
            "image_uid": [r["image_uid"] for r in rows],
            "source": [r["source"] for r in rows],
            "pano_id": [r["pano_id"] for r in rows],
            "lv95_easting": [r["lv95_easting"] for r in rows],
            "lv95_northing": [r["lv95_northing"] for r in rows],
            "mapillary_image_id": [r["mid"] for r in rows],
            "spatial_split": [r.get("split", "dev") for r in rows],
        })
        man_path = os.path.join(root, "manifest.parquet")
        man.to_parquet(man_path, index=False)
        with open(os.path.join(root, MARKER_NAME), "w") as f:
            json.dump({"schema": "v2_alignment_attestation/v1"}, f)
        # phash sidecar: u08/u09 identical, everything else distinct
        ph = pd.DataFrame({
            "image_uid": [r["image_uid"] for r in rows],
            "phash": np.array([100, 101, 102, 103, 104, 105, 106, 777, 777, 108],
                              dtype=np.uint64)})
        ph_path = os.path.join(root, "phash_sidecar.parquet")
        ph.to_parquet(ph_path, index=False)

        out = os.path.join(root, "dedup")
        rep = run(man_path, out, phash_path=ph_path, partition="dev")

        gp = rep["populations"]
        # m1_pooled excludes expansion + the holdout row: full = u01..u07 -> 7
        assert gp["m1_pooled"]["n_full"] == 7, gp["m1_pooled"]
        # dedup: u01/u02 -> u01; u03; u04; u05/u06 -> u05; u07  => 5
        assert gp["m1_pooled"]["n_deduped"] == 5, gp["m1_pooled"]
        kept = set(np.load(gp["m1_pooled"]["deduped_npy"]).tolist())
        uid_of = dict(zip(man["global_index"], man["image_uid"]))
        assert {uid_of[i] for i in kept} == {"u01", "u03", "u04", "u05", "u07"}
        # within_expansion: phash collapses u08/u09 -> u08
        assert gp["within_expansion"]["n_full"] == 2
        assert gp["within_expansion"]["n_deduped"] == 1
        kept_e = set(np.load(gp["within_expansion"]["deduped_npy"]).tolist())
        assert {uid_of[i] for i in kept_e} == {"u08"}
        # within_seq: the cross-pano duplicate collapsed despite different cells
        assert gp["within_seq"]["n_full"] == 2 and gp["within_seq"]["n_deduped"] == 1
        print("[selftest] dedup recipe PASS")

        # WITHOUT phash: expansion rows keep both (distinct pano_ids, no hash bucket)
        rep2 = run(man_path, os.path.join(root, "dedup_nophash"), phash_path=None,
                   partition="dev")
        assert rep2["populations"]["within_expansion"]["n_deduped"] == 2
        # 'all' partition includes the holdout row
        rep3 = run(man_path, os.path.join(root, "dedup_all"), phash_path=ph_path,
                   partition="all")
        assert rep3["populations"]["m1_pooled"]["n_full"] == 8
        print("[selftest] partition/no-phash variants PASS")

        # determinism: identical outputs on a re-run
        rep4 = run(man_path, os.path.join(root, "dedup_rerun"), phash_path=ph_path,
                   partition="dev")
        a = np.load(gp["m1_pooled"]["deduped_npy"])
        b = np.load(rep4["populations"]["m1_pooled"]["deduped_npy"])
        assert np.array_equal(a, b)
        print("[selftest] determinism PASS")

        # ---- content gate: planted-excluded uids vanish from EVERY rowset ----
        # u01 = the gA-cell dedup keep-representative (proves the gate beats the
        # keep rule: u02 must replace it); u07 = apple's only row (population
        # goes skipped_no_rows); u08 = the expansion phash keep-representative.
        excl_uids = {"u01", "u07", "u08"}
        gate = pd.DataFrame({
            "row_key": [r["image_uid"] for r in rows],
            "landscape_score": np.full(len(rows), 0.9, dtype=np.float32),
            "gate_exclude": [r["image_uid"] in excl_uids for r in rows],
            "gate_reason": [("indoor" if r["image_uid"] in excl_uids else None)
                            for r in rows]})
        gate_path = os.path.join(root, "content_gate.parquet")
        gate.to_parquet(gate_path, index=False)
        rep5 = run(man_path, os.path.join(root, "dedup_gated"), phash_path=ph_path,
                   partition="dev", content_gate_path=gate_path)
        excl_gid = {i for i, u in uid_of.items() if u in excl_uids}
        for name, info in rep5["populations"].items():
            if info["status"] != "ok":
                continue
            for kind in ("full_npy", "deduped_npy"):
                got = set(np.load(info[kind]).tolist())
                assert not (got & excl_gid), (name, kind, got & excl_gid)
        gp5 = rep5["populations"]
        assert gp5["m1_pooled"]["n_full"] == 5 and gp5["m1_pooled"]["n_deduped"] == 4
        kept5 = {uid_of[i] for i in np.load(gp5["m1_pooled"]["deduped_npy"]).tolist()}
        assert kept5 == {"u02", "u03", "u04", "u05"}, kept5  # u02 replaces gated-out u01
        kept5e = {uid_of[i] for i in
                  np.load(gp5["within_expansion"]["deduped_npy"]).tolist()}
        assert kept5e == {"u09"}, kept5e                     # u09 replaces gated-out u08
        assert gp5["within_corrected_apple"]["status"] == "skipped_no_rows"
        cg = rep5["content_gate"]
        assert cg["excluded_by_source"] == {"google": 1, "apple": 1,
                                            "mapillary_expansion": 1}, cg
        assert cg["n_manifest_excluded"] == 3 and cg["manifest_uid_coverage"] == 1.0
        # ungated runs record the gate as absent
        assert rep4["content_gate"] is None

        # ---- exclusion lists (strict-match small parquets, 2026-08-01) ----
        ex_uid = "u03"
        ex = pd.DataFrame({"row_key": [ex_uid], "landscape_score": [np.nan],
                           "gate_exclude": [True], "gate_reason": ["identity_test"]})
        ex_path = os.path.join(root, "excl_list.parquet")
        ex.to_parquet(ex_path, index=False)
        rep6 = run(man_path, os.path.join(root, "dedup_excl"), phash_path=ph_path,
                   partition="dev", exclusion_lists=[ex_path])
        ex_gid = {i for i, u in uid_of.items() if u == ex_uid}
        for name, info in rep6["populations"].items():
            if info["status"] != "ok":
                continue
            for kind in ("full_npy", "deduped_npy"):
                got = set(np.load(info[kind]).tolist())
                assert not (got & ex_gid), (name, kind, "excluded uid leaked")
        assert rep6["exclusion_lists"][0]["n_excluded"] == 1
        assert rep6["exclusion_lists"][0]["n_manifest_excluded"] == 1
        print("[selftest] exclusion lists PASS")
        print("[selftest] content gate PASS "
              "(planted-excluded uids vanish from every rowset)")

        # env resolution: CLI wins; env honored when CLI absent; empty env = unset
        old_env = os.environ.get(CONTENT_GATE_ENV)
        try:
            os.environ[CONTENT_GATE_ENV] = gate_path
            assert _resolve_content_gate(None) == gate_path
            assert _resolve_content_gate("/cli/wins.parquet") == "/cli/wins.parquet"
            os.environ[CONTENT_GATE_ENV] = ""
            assert _resolve_content_gate(None) is None
        finally:
            if old_env is None:
                os.environ.pop(CONTENT_GATE_ENV, None)
            else:
                os.environ[CONTENT_GATE_ENV] = old_env
        print("[selftest] content gate env resolution PASS")

        # negatives
        def expect_fail(desc, fn):
            try:
                fn()
            except RuntimeError as e:
                print(f"[selftest] negative '{desc}' correctly raised: "
                      f"{str(e).splitlines()[0][:90]}")
                return
            raise AssertionError(f"negative '{desc}' did NOT raise")

        # partial phash sidecar
        ph.iloc[:-1].to_parquet(os.path.join(root, "phash_partial.parquet"), index=False)
        expect_fail("partial phash sidecar", lambda: run(
            man_path, os.path.join(root, "x1"),
            phash_path=os.path.join(root, "phash_partial.parquet")))
        # content gate covering <99% of manifest uids (8/10 = 80%)
        gate.iloc[:-2].to_parquet(os.path.join(root, "gate_lowcov.parquet"),
                                  index=False)
        expect_fail("content gate under-coverage", lambda: run(
            man_path, os.path.join(root, "x_g1"), phash_path=ph_path,
            content_gate_path=os.path.join(root, "gate_lowcov.parquet")))
        # present-but-unreadable content gate
        bad_gate = os.path.join(root, "gate_unreadable.parquet")
        with open(bad_gate, "wb") as f:
            f.write(b"this is not a parquet file")
        expect_fail("unreadable content gate", lambda: run(
            man_path, os.path.join(root, "x_g2"), phash_path=ph_path,
            content_gate_path=bad_gate))
        # duplicate row_key in the gate
        pd.concat([gate, gate.iloc[:1]], ignore_index=True).to_parquet(
            os.path.join(root, "gate_dup.parquet"), index=False)
        expect_fail("duplicate content-gate keys", lambda: run(
            man_path, os.path.join(root, "x_g3"), phash_path=ph_path,
            content_gate_path=os.path.join(root, "gate_dup.parquet")))
        # missing marker
        os.remove(os.path.join(root, MARKER_NAME))
        # an exclusion uid absent from the manifest must hard-fail (mismatch guard)
        pd.DataFrame({"row_key": ["not-a-real-uid"], "gate_exclude": [True]}
                     ).to_parquet(os.path.join(root, "excl_bad.parquet"), index=False)
        expect_fail("exclusion-list uid absent from manifest", lambda: run(
            man_path, os.path.join(root, "x_e1"), phash_path=ph_path,
            skip_marker_check=True,
            exclusion_lists=[os.path.join(root, "excl_bad.parquet")]))
        expect_fail("missing attestation marker", lambda: run(
            man_path, os.path.join(root, "x2"), phash_path=ph_path))
        run(man_path, os.path.join(root, "x3"), phash_path=ph_path,
            skip_marker_check=True)                     # escape hatch works

        print("[selftest] ALL PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="deterministic scene-dedup + G6 population rowsets "
                    "(WSF_READINESS M3.2; D5)")
    ap.add_argument("--variant", default=None,
                    help="v2 variant — resolves manifest/out dirs via graph_pipeline.config "
                         "(sets LANDSCAPE_VARIANT)")
    ap.add_argument("--manifest", default=None, help="explicit manifest.parquet path "
                    "(overrides --variant)")
    ap.add_argument("--phash", default=None,
                    help="pHash sidecar parquet (v2_dedup/phash.py --consolidate output); "
                         "omitting it is recorded as pano-only dedup")
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default <variant OUTPUT_DIR>/dedup)")
    ap.add_argument("--population", action="append", dest="populations", default=None,
                    choices=sorted(POPULATIONS),
                    help="restrict to specific population(s); default = all registered")
    ap.add_argument("--partition", choices=("dev", "all"), default="dev",
                    help="dev = spatial_split=='dev' only (default; PREREGISTRATION §5); "
                         "all = confirmatory full-data pass")
    ap.add_argument("--content-gate", default=None, dest="content_gate",
                    help="content_gate.parquet (s_content_gate.py apply output: "
                         "row_key = image_uid + gate_exclude) — gate_exclude rows "
                         "are dropped from EVERY emitted rowset; also honored via "
                         "env CONTENT_GATE_PARQUET (the flag wins); HARD FAIL if "
                         "unreadable or covering <99%% of the manifest image_uids")
    ap.add_argument("--phash-exempt-source", action="append", default=[],
                    dest="phash_exempt_sources", metavar="SOURCE",
                    help="source whose tars are D14-deleted and therefore CANNOT be hashed "
                         "(repeatable); its rows are exempted from the phash completeness "
                         "guard and the exact-phash stage, counted in the report, and keep "
                         "every other dedup stage")
    ap.add_argument("--exclusion-list", action="append", default=[],
                    dest="exclusion_lists", metavar="PARQUET",
                    help="attested exclusion parquet (repeatable; row_key/gate_exclude "
                         "schema, NO coverage floor, every excluded uid must exist in "
                         "the manifest) — e.g. expansion_identity_suspects.parquet")
    ap.add_argument("--skip-marker-check", action="store_true",
                    help="proceed without V2_ALIGNMENT_ATTESTED.marker (development only)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if args.manifest:
        manifest_path = args.manifest
        out_dir = args.out_dir or os.path.join(os.path.dirname(
            os.path.abspath(manifest_path)), "dedup")
    elif args.variant:
        if not args.variant.endswith("_v2"):
            _fail(f"variant {args.variant!r} is not a v2 variant")
        env_v = os.environ.get("LANDSCAPE_VARIANT")
        if env_v and env_v != args.variant:
            _fail(f"LANDSCAPE_VARIANT={env_v!r} conflicts with --variant {args.variant!r}")
        os.environ["LANDSCAPE_VARIANT"] = args.variant
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import config                                    # noqa: E402
        manifest_path = config.manifest_path()
        out_dir = args.out_dir or os.path.join(config.OUTPUT_DIR, "dedup")
    else:
        ap.error("pass --variant or --manifest (or --selftest)")

    run(manifest_path, out_dir, phash_path=args.phash, populations=args.populations,
        partition=args.partition, skip_marker_check=args.skip_marker_check,
        content_gate_path=_resolve_content_gate(args.content_gate),
        exclusion_lists=args.exclusion_lists,
        phash_exempt_sources=args.phash_exempt_sources)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
