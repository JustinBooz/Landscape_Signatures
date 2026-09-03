#!/usr/bin/env python
"""
build_corrected_manifest.py — the v2 manifest builder (WSF_READINESS B1 / M1; audit V2-28; D16).

v2 manifests are built HERE, never by s01 (`s01_manifest._check_v2_stems` hard-fails on v2 stems,
and `S01_ALLOW_V2_STEMS` must never be set): s01 would drop the image_uid/crop_version provenance
chain that every v2 gate keys on.

The meta flow (pinned from the extractors, 2026-07-16)
------------------------------------------------------
Row ORDER cannot be derived from the tars: the extractors batch-block rows within a shard
(`collate_fn` emits B img1 rows then the same pairs' B img2 rows — the exact F8 bug class), and the
block width is a runtime knob. The only artifact that knows the true row order is the .pt itself,
so this builder reads BOTH sides and joins them:

  * `.pt` shard (extract_7b/aim/vjepa2, all identical contract):
        {embeddings [N,D] bf16, coords [N,2] f32 normalized-LV95, sample_keys [N], image_type [N]}
    gives row ORDER + coords + per-row (sample_key, image_type). v2 .pt stems are
    `<parent-dir>__<tar-basename>` (extractor v2_shard_key, review C7 — dual-FOV twins).
  * tar `<sample_key>.meta.json` members (reproject_fix / reshard_sequence_v2 /
    mapillary_expansion_scrape build_meta) give the identity payload: image_uid (per image_type:
    `image_uid_img1`/`image_uid_img2` for pair samples, `image_uid` for single-frame expansion),
    provider/source, pano_id, suffix, crop_version, license, fov_deg/fov_variant, camera_type,
    capture metadata, and the seq cross-pano exact-duplicate key `mapillary_image_id_*`.

Manifest row order == extraction order == `sorted(glob(pt_dir/*.pt))` file order × in-file row
order — byte-identical to the order s02 writes `embeddings_normed.mmap` in, so `global_index`
(=arange(N)) is positionally valid against the mmap by construction. Rows are NEVER dropped or
reordered here (dedup is a downstream SELECTION — graph_pipeline/v2_dedup — not a manifest edit).

Schema (pinned; WSF_READINESS B1): all v1 manifest column names
    image_id, global_index, embedding_file, file_index, row_index_in_file, norm_easting,
    norm_northing, lv95_easting, lv95_northing, source_dataset, embedding_norm, is_zero_vector,
    is_low_norm, is_duplicate_coord, sample_key, image_type, lat, lon, capture_date, source,
    is_ugc, pano_id, suffix
PLUS the v2 identity/nuisance payload
    image_uid (THE v2 join key), crop_version (int8), license, fov (deg, per image),
    fov_variant, resolve, camera_type, camera_make, camera_model,
    mapillary_image_id (seq cross-pano exact-dup physical key; None elsewhere),
    dup_group_size (its group size), spatial_split.

`spatial_split` ∈ {dev, holdout, buffer} is the seeded spatial-block split from the COMMITTED
holdout artifact `confirmatory_holdout_r6.json` (seed 0, generated before any v2 embedding
existed; PREREGISTRATION.md §5). Assignment replicates make_confirmatory_holdout.py exactly:
holdout = r6 cell ∈ holdout_cells_r6; buffer = r7 cell ∈ (buffer_cells_r7 ∪ r7-children of the
holdout r6 cells) — children included because H3 children do not tile their parent (the ~0.7%
leak the artifact's own generator sealed).

Audits (all FAIL LOUDLY — raise, never warn)
--------------------------------------------
  * crop_version audit (D16 am. #8 + 2026-07-17 ext.): values ⊆ {0,2,3}; seq/expansion → {0,3}; reprojected
    google/apple/mapillary_pano → 2; NO row carries 1 (a bare "==2" audit is exactly the bug the
    amendment exists to prevent).
  * image_uid: present on every row, globally unique within the variant.
  * meta join: every .pt row's sample_key must have a meta.json in its tar (missing = hard fail).
  * coords: meta lat/lon → LV95 (pyproj) must match the .pt coords to < 1 m on EVERY row
    (float32 normalized-coord quantization is ~0.06 m).
  * one fov_variant per reprojected provider (mixing fov90+fov72 in one extraction dir doubles N
    silently — the M2 same-N staleness class); --allow-mixed-fov is the explicit escape hatch.
  * stale/partial extractions: any *.pt.partial / *.pt.stale in the pt dir is a hard fail; a 7B
    fingerprint sidecar (<stem>.rows.json) whose stat AND sha1 disagree with the tar is a hard
    fail (the .pt embeds different pixels than the tar carries).

The attestation marker: V2_ALIGNMENT_ATTESTED.marker
----------------------------------------------------
`--write-marker` writes `<out_dir>/V2_ALIGNMENT_ATTESTED.marker` (JSON) — the GENERATION-SCOPED
replacement for v1's `META_ALIGNMENT_REPAIRED.marker`. Semantics: "this dir's manifest.parquet
describes its own rows (row order == extraction order == mmap order), the crop_version {0,2,3}
provenance audit PASSED, meta↔coords alignment was verified, and any geodata/LABES sidecars
present were image_uid-re-join validated". The WS1 family gates (s15/s16/s17/s20 — WSF_READINESS
B19) accept THIS marker under `*_v2` variants instead of the v1-only marker. Sidecars are
location-DERIVED from this manifest, so they may legitimately not exist yet at marker time; the
marker records their status (`validated` | `absent`) and a sidecar that exists but fails
validation blocks the marker. Re-run `--write-marker` after sidecar enrichment to refresh.

CLI
---
    --variant {7b_v2,aim_v2,vjepa2_v2}   (required; sets LANDSCAPE_VARIANT for config)
    --tar-dir DIR                        (repeatable allow-list, scanned non-recursively — the
                                          same dirs the extractor's --shard-dir got)
    --pt-dir / --out-dir / --holdout-json   overrides (defaults from graph_pipeline.config)
    --audit-only          re-audit an existing manifest (+ sampled .pt/tar re-join), no writes
    --write-marker        audits + sidecar validation + write V2_ALIGNMENT_ATTESTED.marker
    --sample-shards N     shards re-joined per sampled audit (default 25)
    --allow-mixed-fov     permit >1 fov_variant per reprojected provider (explicit only)
    --selftest            tiny synthetic tar+pt fixture, full positive + negative battery (CPU)

Typical M1 flow (per variant):
    python build_corrected_manifest.py --variant 7b_v2 \
        --tar-dir .../corrected_crops/google/fov90 --tar-dir .../corrected_crops/apple/fov_capped \
        --tar-dir .../corrected_crops/mapillary_pano/fov90 \
        --tar-dir .../corrected_crops/mapillary_sequence/native
    python build_corrected_manifest.py --variant 7b_v2 --tar-dir ... --write-marker
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import tarfile
import time

import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
GRAPH_DIR = os.path.join(REPO, "graph_pipeline")
MARKER_NAME = "V2_ALIGNMENT_ATTESTED.marker"
REPORT_NAME = "manifest_build_report.json"
HOLDOUT_JSON_DEFAULT = os.path.join(
    GRAPH_DIR, "outputs", "crop_audit", "confirmatory_holdout_r6.json")

V2_VARIANTS = ("7b_v2", "aim_v2", "vjepa2_v2")
# v1 canonical output dirs — this builder must NEVER write into them (they hold
# registered artifacts; code may only READ them, e.g. the holdout json above).
V1_OUTPUT_DIRS = (
    os.path.join(GRAPH_DIR, "outputs"),
    os.path.join(GRAPH_DIR, "outputs_vith16plus"),
    os.path.join(GRAPH_DIR, "outputs_vjepa2"),
)

# D16 amendment #8 (+ 2026-07-17 extension) — the crop_version provenance contract,
# per source/provider. Allowed set is now {0, 2, 3}:
#   2 = reprojected (google/apple/mapillary_pano/mapillary_pano_ch)
#   0 = verbatim native bytes (seq/expansion frames whose lens params were
#       unestimated/excluded — identity passthrough, byte-equal to source)
#   3 = LENS-CORRECTED native (undistort_expansion.py Disto24 inverse, re-encoded
#       q95, image_uid RECOMPUTED with crop_version in the key — so 0/3 rows can
#       never collide). Value 1 (v1 distorted) remains FATAL everywhere.
# A set value means "any of these is legal for this provider".
CROP_VERSION_EXPECTED = {
    "google": 2, "apple": 2, "mapillary_pano": 2,
    "mapillary_pano_ch": 2,                                # new CH pano lane (2026-07-17)
    "mapillary_sequence": {0, 3},                          # identity | lens-corrected
    "mapillary_expansion": {0, 3},
    "flickr": {0, 3},                                      # additive lane (2026-07-30 go): native
                                                           # EXIF-oriented full-frame | lens-corrected
    "commons": {0, 3},                                     # additive lane (2026-07-30 go): same contract
}
REPROJECTED_SOURCES = ("google", "apple", "mapillary_pano", "mapillary_pano_ch")

# EPSG:2056 fixed bounds — MUST equal the extractor constants (extract_7b_embeddings.py)
# and graph_pipeline/config.py; asserted against config at runtime in main().
MIN_EASTING, MAX_EASTING = 2_400_000.0, 2_900_000.0
MIN_NORTHING, MAX_NORTHING = 1_000_000.0, 1_350_000.0

COORD_TOL_M = 1.0          # meta lat/lon vs .pt coords agreement (f32 quantization ≈ 0.06 m)
LOW_NORM_THRESHOLD = 0.1   # v1 semantics (s01)
ZERO_NORM_THRESHOLD = 1e-6


def _fail(msg):
    raise RuntimeError(f"[build_corrected_manifest] {msg}")


def _log(msg):
    print(f"[manifest] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------
def lv95_from_norm(ne, nn):
    """Reverse of the extractor normalization (s01 formula, byte-identical)."""
    e = (np.asarray(ne, dtype=np.float64) + 1.0) / 2.0 * (MAX_EASTING - MIN_EASTING) + MIN_EASTING
    n = (np.asarray(nn, dtype=np.float64) + 1.0) / 2.0 * (MAX_NORTHING - MIN_NORTHING) + MIN_NORTHING
    return e, n


_TRANSFORMER = None


def lv95_from_latlon(lat, lon):
    """WGS84 → EPSG:2056, vectorized (pyproj, always_xy)."""
    global _TRANSFORMER
    if _TRANSFORMER is None:
        from pyproj import Transformer
        _TRANSFORMER = Transformer.from_crs("epsg:4326", "epsg:2056", always_xy=True)
    e, n = _TRANSFORMER.transform(np.asarray(lon, dtype=np.float64),
                                  np.asarray(lat, dtype=np.float64))
    return np.asarray(e), np.asarray(n)


# ---------------------------------------------------------------------------
# Tar / .pt enumeration (mirrors the extractors' v2_shard_key, review C7)
# ---------------------------------------------------------------------------
def v2_shard_key(path):
    rp = os.path.realpath(path)
    return f"{os.path.basename(os.path.dirname(rp))}__{os.path.basename(rp)}"


def enumerate_tar_map(tar_dirs):
    """{'<parent>__<basename>.tar': path} over the allow-listed dirs (non-recursive).
    Refuses v1 'dataset-*' tars and key collisions — same rules as the extractors."""
    by_realpath = {}
    for d in tar_dirs:
        if not os.path.isdir(d):
            _fail(f"--tar-dir {d!r} is not a directory")
        for p in sorted(glob.glob(os.path.join(d, "*.tar"))):
            by_realpath.setdefault(os.path.realpath(p), p)
    offenders = sorted(os.path.basename(rp) for rp in by_realpath
                       if os.path.basename(rp).startswith("dataset-"))
    if offenders:
        _fail(f"{len(offenders)} v1 'dataset-*' tar(s) inside the allow-list "
              f"(e.g. {offenders[:3]}) — v2 manifests only cover corrected-*/expansion-* tars.")
    tar_map = {}
    for rp in sorted(by_realpath):
        key = v2_shard_key(rp)
        if key in tar_map:
            _fail(f"shard-key collision {key!r}: {tar_map[key]!r} vs {by_realpath[rp]!r} — "
                  f"two allow-listed tars share parent-dir name AND basename (review C7).")
        tar_map[key] = by_realpath[rp]
    return tar_map


def enumerate_pt_files(pt_dir):
    """Sorted .pt list — the EXACT enumeration s02 uses, so manifest row order ==
    mmap row order. Hard-fails on stale/partial quarantine files."""
    if not os.path.isdir(pt_dir):
        _fail(f"pt dir {pt_dir!r} does not exist")
    bad = (sorted(glob.glob(os.path.join(pt_dir, "*.pt.partial")))
           + sorted(glob.glob(os.path.join(pt_dir, "*.pt.stale"))))
    if bad:
        _fail(f"{len(bad)} quarantined shard file(s) in {pt_dir} (e.g. "
              f"{[os.path.basename(b) for b in bad[:3]]}) — the extraction is not "
              f"complete/clean; re-extract before building a manifest.")
    # Layer-A/B patch sidecars are .pt files SIDE BY SIDE with the embedding shards; they are
    # not shards and have no tar (2026-08-02: they reached the tar-join and killed manifest
    # pass 1 — the 6th site of this glob-pollution class. Any NEW '*.pt' glob in this repo
    # must carry this exclusion.)
    pt_files = sorted(f for f in glob.glob(os.path.join(pt_dir, "*.pt"))
                      if not f.endswith((".patch16x256.pt", ".patchfull256.pt")))
    if not pt_files:
        _fail(f"0 .pt files in {pt_dir} — nothing to build a manifest from "
              f"(a run that finds no input is a misconfiguration, not a success).")
    for p in pt_files:
        stem = os.path.basename(p)[:-3]
        if "__" not in stem:
            _fail(f".pt stem {stem!r} lacks the v2 '<parent>__<basename>' shard-key shape — "
                  f"foreign/legacy .pt in the v2 pt dir {pt_dir}.")
    return pt_files


def check_fingerprint_sidecar(pt_dir, stem, tar_path):
    """7B extractor .rows.json sidecar: if present, the tar must still match it
    (stat fast path, sha1 tiebreak). Mismatch = the .pt embeds different pixels
    than the tar carries → hard fail. Missing sidecar (aim/vjepa2 extractors
    don't write one) → None (the per-row meta join below is the alignment check)."""
    p = os.path.join(pt_dir, stem + ".rows.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            rec = json.load(f)
    except Exception as e:                                          # noqa: BLE001
        _fail(f"{stem}: unreadable fingerprint sidecar ({type(e).__name__}: {e})")
    st = os.stat(tar_path)
    if rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns:
        return "stat"
    h = hashlib.sha1()
    with open(tar_path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    if h.hexdigest() == rec.get("sha1"):
        return "sha1"
    _fail(f"{stem}: tar content CHANGED since extraction (sidecar sha1 "
          f"{str(rec.get('sha1'))[:12]} != current {h.hexdigest()[:12]}) — the .pt is stale; "
          f"re-extract this shard before building a manifest.")


# ---------------------------------------------------------------------------
# Meta payload
# ---------------------------------------------------------------------------
def read_tar_meta(tar_path):
    """{sample_key: meta_dict} from every <key>.meta.json member (headers streamed)."""
    metas = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            if m.name.endswith(".meta.json"):
                key = m.name[:-10]
                f = tf.extractfile(m)
                if f is None:
                    _fail(f"{tar_path}: unreadable meta member {m.name}")
                metas[key] = json.loads(f.read().decode())
    return metas


def source_dataset_of(stem):
    """s01._detect_source semantics on the v2 '<parent>__<basename>' stem."""
    tail = stem.split("__", 1)[1] if "__" in stem else stem
    toks = tail.split("-")
    if tail.startswith("corrected-") and len(toks) >= 2 and toks[1] and not toks[1].isdigit():
        return f"corrected-{toks[1]}"
    if tail.startswith("expansion-"):
        if len(toks) >= 2 and toks[1] and not toks[1].isdigit():
            return f"expansion-{toks[1]}"
        return "expansion"
    _fail(f".pt stem {stem!r}: tar basename is neither corrected-* nor expansion-*")


# ---------------------------------------------------------------------------
# Deleted-source identity (D14): a source whose tars were deleted AFTER a clean
# attested reconcile can register an IDENTITY SIDECAR parquet (built + hard-gated by
# scripts/one_off/build_expansion_identity_sidecar.py: row count == attested crops,
# crop_version totals == the undistorter's logged truth, image_uid verified byte-exact
# against the retained QC-sample tars, zero cv-rule drift on re-fetched params).
# The sidecar synthesizes per-sample meta dicts of the SAME shape read_tar_meta yields,
# so every downstream audit (schema, coord <1 m, uid uniqueness, cv provenance) runs
# unchanged. Registration requires the parquet + its .GATES.json.
# ---------------------------------------------------------------------------
_DELETED_IDENT = {}


def _provider_of_stem(stem):
    sd = source_dataset_of(stem)
    return sd.split("-", 1)[1] if "-" in sd else sd


def register_deleted_source_identity(specs):
    for spec in specs or []:
        if "=" not in spec:
            _fail(f"--deleted-source-identity {spec!r}: expected PROVIDER=PARQUET")
        prov, path = spec.split("=", 1)
        if prov not in CROP_VERSION_EXPECTED:
            _fail(f"--deleted-source-identity: unknown provider {prov!r}")
        gates_path = os.path.splitext(path)[0] + ".GATES.json"
        if not os.path.exists(path):
            _fail(f"--deleted-source-identity: {path} does not exist")
        if not os.path.exists(gates_path):
            _fail(f"--deleted-source-identity: {gates_path} missing — the sidecar was not "
                  f"written by its gated builder; refusing unattested identity.")
        with open(gates_path) as f:
            gates = json.load(f)
        _DELETED_IDENT[prov] = {"path": path, "gates": gates, "df": None}
        _log(f"deleted-source identity registered: {prov} <- {path} "
             f"(gates: rows={gates.get('rows'):,} cv3={gates.get('cv3'):,} "
             f"qc_verified={gates.get('qc_verified')})")


def deleted_source_metas(stem, keys):
    """Per-shard metas dict from a registered identity sidecar — same shape as
    read_tar_meta's, so _meta_fields and every audit consume it unchanged."""
    prov = _provider_of_stem(stem)
    ent = _DELETED_IDENT.get(prov)
    if ent is None:
        return None
    if ent["df"] is None:
        d = pd.read_parquet(ent["path"])
        d["sample_key"] = d["sample_key"].astype(str)
        ent["df"] = d.set_index("sample_key", drop=False)
        _log(f"deleted-source identity loaded for {prov}: {len(d):,} rows")
    dfi = ent["df"]
    metas = {}
    for k in set(keys):
        try:
            r = dfi.loc[k]
        except KeyError:
            _fail(f"{stem}: sample_key {k!r} absent from the {prov} identity sidecar — "
                  f"the sidecar does not describe this shard.")
        m = {"image_uid": str(r["image_uid"]), "image_id": k, "sample_key": k,
             "provider": str(r["provider"]), "pano_id": k, "suffix": str(r["suffix"]),
             "crop_version": int(r["crop_version"]), "captured_at": int(r["captured_at"]),
             "lat": float(r["lat"]), "lon": float(r["lon"]),
             "license": str(r["license"]), "fov_variant": str(r["fov_variant"]),
             "resolve": str(r["resolve"])}
        for c in ("camera_type", "make", "model"):
            v = r[c]
            if pd.notna(v):
                m[c] = v
        metas[k] = m
    return metas


def _meta_fields(meta, image_type, stem, key):
    """Per-row identity payload from one sample's meta dict."""
    cv_per_image = None
    if image_type == "img":                       # single-frame expansion sample
        uid = meta.get("image_uid")
        mid = meta.get("image_id")
        mid = str(mid) if mid is not None else None
        dgs = None
    elif image_type in ("img1", "img2"):
        uid = meta.get(f"image_uid_{image_type}")
        mid = meta.get(f"mapillary_image_id_{image_type}")
        mid = str(mid) if mid is not None else None
        dgs = meta.get(f"dup_group_size_{image_type}")
        # PAIR crop_version sentinel (undistort_seq.py:120): when a pair's two frames got
        # DIFFERENT lens treatments the writer sets the pair-level crop_version to -1 meaning
        # "read per-image". Honour the per-image field exactly like uid/mid/dgs above
        # (2026-08-02: reading the pair value emitted -1 and failed the cv audit).
        cv_per_image = meta.get(f"crop_version_{image_type}")
    else:
        _fail(f"{stem}/{key}: unknown image_type {image_type!r} in the .pt "
              f"(expected img1/img2/img)")
    if not uid:
        _fail(f"{stem}/{key}: meta.json carries no image_uid for image_type "
              f"{image_type!r} — identity payload incomplete; the tar was not written "
              f"by a v2 crop lane.")
    provider = meta.get("provider")
    if provider not in CROP_VERSION_EXPECTED:
        _fail(f"{stem}/{key}: unknown provider {provider!r} in meta.json "
              f"(expected one of {sorted(CROP_VERSION_EXPECTED)})")
    fov = meta.get("fov_deg")
    if isinstance(fov, dict):                     # apple fov_capped: per-image dict
        fov = fov.get(image_type)
    fov = float(fov) if fov is not None else np.nan
    cap = meta.get("capture_date")
    if cap is None and meta.get("captured_at") is not None:
        # expansion lane: captured_at is epoch-ms; render ISO-8601 UTC like v1
        cap = pd.Timestamp(int(meta["captured_at"]), unit="ms", tz="UTC").isoformat()
    is_ugc = meta.get("is_ugc")
    if is_ugc is None:                            # expansion meta has no is_ugc; Mapillary is UGC
        is_ugc = str(provider).startswith("mapillary")
    lat, lon = meta.get("lat"), meta.get("lon")
    if lat is None or lon is None or not (np.isfinite(lat) and np.isfinite(lon)):
        _fail(f"{stem}/{key}: meta.json lat/lon missing or non-finite ({lat!r}, {lon!r})")
    return {
        "image_uid": uid,
        "source": provider,
        "pano_id": str(meta.get("pano_id", "")),
        "suffix": str(meta.get("suffix", "")),
        "is_ugc": bool(is_ugc),
        "capture_date": (str(cap) if cap is not None else None),
        "lat": float(lat),
        "lon": float(lon),
        "license": meta.get("license", "unknown"),
        "crop_version": (cv_per_image if cv_per_image is not None
                         else meta.get("crop_version")),
        "fov": fov,
        "fov_variant": meta.get("fov_variant"),
        "resolve": meta.get("resolve"),
        "camera_type": meta.get("camera_type"),
        "camera_make": meta.get("camera_make", meta.get("make")),
        "camera_model": meta.get("camera_model", meta.get("model")),
        "mapillary_image_id": mid,
        "dup_group_size": (int(dgs) if dgs is not None else None),
    }


# ---------------------------------------------------------------------------
# Per-shard row build
# ---------------------------------------------------------------------------
def build_shard_rows(stem, pt_path, tar_path, file_index, global_offset):
    """One shard → DataFrame in .pt row order (= extraction order). Every audit
    that can be done per-shard happens here and FAILS LOUDLY."""
    import torch
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    emb = d["embeddings"]
    coords = d["coords"].numpy()
    keys = list(d["sample_keys"])
    types = list(d["image_type"])
    n = int(emb.shape[0])
    if not (coords.shape[0] == len(keys) == len(types) == n):
        _fail(f"{stem}: .pt internal row-count mismatch (emb={n}, coords={coords.shape[0]}, "
              f"keys={len(keys)}, types={len(types)})")
    if n == 0:
        _fail(f"{stem}: empty .pt shard")
    norms = np.linalg.norm(emb.to(torch.float32).numpy(), axis=1)
    del emb, d

    if tar_path is not None:
        metas = read_tar_meta(tar_path)
    else:
        metas = deleted_source_metas(stem, keys)          # attested D14 sidecar path
        if metas is None:
            _fail(f"{stem}: no tar and no registered deleted-source identity")
    missing = sorted({k for k in keys if k not in metas})
    if missing:
        _fail(f"{stem}: {len(missing)} sample_key(s) in the .pt have NO meta.json in "
              f"{tar_path} (e.g. {missing[:3]}) — identity payload unavailable; the .pt and "
              f"tar disagree.")
    # tar-vs-.pt row reconciliation (per-schema, matching the extractors' C9/C10 rules)
    n_img = sum(1 for t in types if t == "img")
    n_pair = n - n_img
    if n_img and n_pair:
        _fail(f"{stem}: mixed pair ({n_pair}) and single ({n_img}) rows in one shard — "
              f"ambiguous schema; the extractor never emits this.")
    expected = len(metas) if n_img else 2 * len(metas)
    if n != expected:
        _fail(f"{stem}: rows={n} != expected={expected} from {len(metas)} meta samples "
              f"({'single' if n_img else 'pair'} schema) — extraction incomplete or tar "
              f"changed since extraction.")

    per_key_cache = {}
    rows = {c: [] for c in (
        "image_uid", "source", "pano_id", "suffix", "is_ugc", "capture_date", "lat", "lon",
        "license", "crop_version", "fov", "fov_variant", "resolve", "camera_type",
        "camera_make", "camera_model", "mapillary_image_id", "dup_group_size")}
    for k, t in zip(keys, types):
        ck = (k, t)
        f = per_key_cache.get(ck)
        if f is None:
            f = _meta_fields(metas[k], t, stem, k)
            per_key_cache[ck] = f
        for c in rows:
            rows[c].append(f[c])

    lv95_e, lv95_n = lv95_from_norm(coords[:, 0], coords[:, 1])
    meta_e, meta_n = lv95_from_latlon(np.asarray(rows["lat"]), np.asarray(rows["lon"]))
    delta = np.hypot(lv95_e - meta_e, lv95_n - meta_n)
    max_delta = float(delta.max())
    if max_delta >= COORD_TOL_M:
        i = int(delta.argmax())
        _fail(f"{stem}: meta lat/lon vs .pt coords disagree by {max_delta:.2f} m "
              f"(row {i}, key {keys[i]!r}) — tolerance {COORD_TOL_M} m; the .pt rows do not "
              f"describe this tar's samples (F8 class).")

    df = pd.DataFrame({
        "image_id": [f"{stem}_{i:06d}" for i in range(n)],
        "global_index": np.arange(global_offset, global_offset + n, dtype=np.int64),
        "embedding_file": f"{stem}.pt",
        "file_index": np.int64(file_index),
        "row_index_in_file": np.arange(n, dtype=np.int64),
        "norm_easting": coords[:, 0].astype(np.float64),
        "norm_northing": coords[:, 1].astype(np.float64),
        "lv95_easting": lv95_e,
        "lv95_northing": lv95_n,
        "source_dataset": source_dataset_of(stem),
        "embedding_norm": norms.astype(np.float64),
        "is_zero_vector": norms < ZERO_NORM_THRESHOLD,
        "is_low_norm": norms < LOW_NORM_THRESHOLD,
        "sample_key": keys,
        "image_type": types,
        **{c: rows[c] for c in rows},
    })
    return df, max_delta


# ---------------------------------------------------------------------------
# Spatial-block split (committed holdout artifact; PREREGISTRATION §5)
# ---------------------------------------------------------------------------
def load_holdout(path):
    if not os.path.exists(path):
        _fail(f"holdout artifact {path!r} not found — the spatial-block split column is "
              f"required (PREREGISTRATION §5); pass --holdout-json.")
    with open(path) as f:
        h = json.load(f)
    for k in ("holdout_cells_r6", "buffer_cells_r7", "holdout_resolution",
              "buffer_resolution", "seed"):
        if k not in h:
            _fail(f"holdout artifact {path!r} lacks key {k!r}")
    return h


def assign_spatial_split(lat, lon, holdout):
    """Replicates make_confirmatory_holdout.py membership exactly (children of the
    holdout r6 cells count as buffer — H3 children do not tile their parent)."""
    import h3
    res6 = int(holdout["holdout_resolution"])
    res7 = int(holdout["buffer_resolution"])
    hold_set = set(holdout["holdout_cells_r6"])
    buf_set = set(holdout["buffer_cells_r7"])
    child_set = set()
    for c in hold_set:
        child_set.update(h3.cell_to_children(c, res7))
    buf_or_child = buf_set | child_set

    out = np.empty(len(lat), dtype=object)
    to_cell, to_parent = h3.latlng_to_cell, h3.cell_to_parent
    for i, (a, o) in enumerate(zip(lat, lon)):
        c7 = to_cell(a, o, res7)
        if to_parent(c7, res6) in hold_set:
            out[i] = "holdout"
        elif c7 in buf_or_child:
            out[i] = "buffer"
        else:
            out[i] = "dev"
    return out


# ---------------------------------------------------------------------------
# Corpus-level audits (raise on any FAIL; return the report dict)
# ---------------------------------------------------------------------------
def run_audits(df, allow_mixed_fov=False):
    report = {}
    n = len(df)
    if not np.array_equal(df["global_index"].to_numpy(), np.arange(n, dtype=np.int64)):
        _fail("global_index != arange(N) — row order corrupted")

    # --- image_uid: present + unique ---
    if df["image_uid"].isna().any() or (df["image_uid"] == "").any():
        _fail(f"{int((df['image_uid'].isna() | (df['image_uid'] == '')).sum())} row(s) "
              f"without image_uid")
    dup = df["image_uid"].duplicated()
    if dup.any():
        ex = df.loc[dup, "image_uid"].head(3).tolist()
        _fail(f"image_uid NOT unique: {int(dup.sum())} duplicate row(s) (e.g. {ex}) — "
              f"the same crop was extracted twice (dual-FOV mix-up or overlapping tar dirs).")

    # --- crop_version {0,2} audit (D16 amendment #8) ---
    cv = df["crop_version"]
    if cv.isna().any():
        _fail(f"{int(cv.isna().sum())} row(s) with missing crop_version")
    vals = set(int(v) for v in cv.unique())
    if 1 in vals:
        _fail(f"{int((cv == 1).sum())} row(s) carry crop_version=1 — the v1 DISTORTED "
              f"generation must never enter v2 (D16).")
    if not vals <= {0, 2, 3}:
        _fail(f"crop_version values outside {{0, 2, 3}}: {sorted(vals - {0, 2, 3})}")
    bad_rows = 0
    per_source = {}
    for src, sub in df.groupby("source", sort=True):
        expected = CROP_VERSION_EXPECTED[src]
        allowed = expected if isinstance(expected, set) else {expected}
        wrong = int((~sub["crop_version"].isin(list(allowed))).sum())
        bad_rows += wrong
        per_source[src] = {"n": int(len(sub)),
                           "expected_crop_version": sorted(allowed),
                           "n_wrong": wrong}
        if wrong:
            _fail(f"source {src!r}: {wrong} row(s) with crop_version not in "
                  f"{sorted(allowed)} (reprojected → 2; seq/expansion → 0 identity "
                  f"or 3 lens-corrected; D16 amendment #8 + 2026-07-17 extension).")
    report["crop_version_audit"] = {"status": "PASS", "values_seen": sorted(vals),
                                    "per_source": per_source, "n_wrong": bad_rows}

    # --- fov_variant consistency ---
    fv = {}
    for src, sub in df.groupby("source", sort=True):
        variants = sorted(str(v) for v in sub["fov_variant"].dropna().unique())
        fv[src] = variants
        if src in REPROJECTED_SOURCES and len(variants) != 1 and not allow_mixed_fov:
            _fail(f"source {src!r} carries {len(variants)} fov_variants {variants} in ONE "
                  f"manifest — milestones (M1 fov90 / M2 fov72) must not be mixed; pass "
                  f"--allow-mixed-fov only if this is deliberate.")
        if src not in REPROJECTED_SOURCES and variants not in ([], ["native"]):
            _fail(f"source {src!r}: expected fov_variant 'native', got {variants}")
    report["fov_variants"] = fv

    # --- coords finite ---
    for c in ("lat", "lon", "lv95_easting", "lv95_northing"):
        if not np.isfinite(df[c].to_numpy(dtype=np.float64)).all():
            _fail(f"non-finite values in {c}")

    # --- quality flags (report-only) ---
    report["n_rows"] = int(n)
    report["n_zero_vector"] = int(df["is_zero_vector"].sum())
    report["n_low_norm"] = int(df["is_low_norm"].sum())
    report["sources"] = {s: int(c) for s, c in df["source"].value_counts().items()}
    if "spatial_split" in df.columns:
        report["spatial_split_fractions"] = {
            k: round(float(v), 5)
            for k, v in (df["spatial_split"].value_counts(normalize=True)).items()}
    report["camera_type_composition"] = {
        str(k): int(v) for k, v in df["camera_type"].fillna("<none>")
        .value_counts().head(20).items()}
    return report


# ---------------------------------------------------------------------------
# Sidecar re-join validation (geodata / LABES)
# ---------------------------------------------------------------------------
def validate_sidecars(out_dir, df, sample_n=100_000, rng=None):
    """geodata/LABES sidecars are location-derived FROM this manifest, so absence is
    legal (recorded); a PRESENT sidecar must pass: len==N, image_uid columnwise equality
    (v2 sidecars MUST carry image_uid), and |Δlv95| < 1 m on a sample when it carries
    coordinate columns. Any failure raises."""
    rng = rng or np.random.default_rng(0)
    results = {}
    sidecars = {
        "geodata": os.path.join(out_dir, "geodata_enriched.parquet"),
        "labes": os.path.join(out_dir, "labes", "labes_enriched.parquet"),
    }
    for name, path in sidecars.items():
        if not os.path.exists(path):
            results[name] = {"status": "absent", "path": path}
            continue
        import pyarrow.parquet as pq
        schema_names = set(pq.read_schema(path).names)
        if "image_uid" not in schema_names:
            _fail(f"sidecar {path} lacks the image_uid column — v2 sidecars must be "
                  f"image_uid-keyed (F8 contract); rebuild it from this manifest.")
        cols = ["image_uid"] + [c for c in ("lv95_easting", "lv95_northing")
                                if c in schema_names]
        sc = pd.read_parquet(path, columns=cols)
        if len(sc) != len(df):
            _fail(f"sidecar {path}: {len(sc):,} rows != manifest {len(df):,} — positional "
                  f"alignment broken.")
        k = min(sample_n, len(df))
        idx = np.sort(rng.choice(len(df), size=k, replace=False))
        if not (sc["image_uid"].to_numpy()[idx] == df["image_uid"].to_numpy()[idx]).all():
            _fail(f"sidecar {path}: image_uid mismatch vs manifest on sampled rows — "
                  f"the sidecar describes different rows (F8 class).")
        res = {"status": "validated", "path": path, "n_sampled": int(k)}
        if "lv95_easting" in sc.columns and "lv95_northing" in sc.columns:
            de = sc["lv95_easting"].to_numpy()[idx] - df["lv95_easting"].to_numpy()[idx]
            dn = sc["lv95_northing"].to_numpy()[idx] - df["lv95_northing"].to_numpy()[idx]
            dmax = float(np.hypot(de, dn).max())
            if dmax >= COORD_TOL_M:
                _fail(f"sidecar {path}: sampled |Δlv95| = {dmax:.2f} m ≥ {COORD_TOL_M} m — "
                      f"coordinate disagreement with the manifest.")
            res["max_delta_m"] = round(dmax, 4)
        results[name] = res
    return results


# ---------------------------------------------------------------------------
# Sampled .pt/tar re-join (for --audit-only / --write-marker on an existing manifest)
# ---------------------------------------------------------------------------
def sampled_rejoin(df, pt_dir, tar_map, n_shards=25, rng=None):
    """Re-derive a random sample of shards from .pt+tar and compare row-for-row
    against the stored manifest. Raises on any disagreement."""
    rng = rng or np.random.default_rng(0)
    stems = sorted(df["embedding_file"].unique())
    take = sorted(rng.choice(len(stems), size=min(n_shards, len(stems)), replace=False))
    checked = []
    cmp_cols = ["image_id", "sample_key", "image_type", "image_uid", "source",
                "pano_id", "crop_version", "norm_easting", "norm_northing"]
    for i in take:
        fname = stems[i]
        stem = fname[:-3]
        tar_path = tar_map.get(stem + ".tar")
        if tar_path is None and _provider_of_stem(stem) not in _DELETED_IDENT:
            _fail(f"{stem}: no tar for this manifest shard in the --tar-dir allow-list")
        sub = df[df["embedding_file"] == fname]
        rebuilt, _ = build_shard_rows(stem, os.path.join(pt_dir, fname), tar_path,
                                      int(sub["file_index"].iloc[0]),
                                      int(sub["global_index"].iloc[0]))
        if len(rebuilt) != len(sub):
            _fail(f"{stem}: manifest has {len(sub)} rows, re-derivation has {len(rebuilt)}")
        for c in cmp_cols:
            a = sub[c].to_numpy()
            b = rebuilt[c].to_numpy()
            ok = (np.allclose(a.astype(np.float64), b.astype(np.float64))
                  if a.dtype.kind == "f" else bool((a == b).all()))
            if not ok:
                _fail(f"{stem}: stored manifest disagrees with .pt/tar re-derivation on "
                      f"column {c!r} — the manifest is STALE for this pt/tar set.")
        checked.append(stem)
    return {"n_shards_checked": len(checked), "columns": cmp_cols,
            "shards": checked[:10]}


# ---------------------------------------------------------------------------
# Attestation marker
# ---------------------------------------------------------------------------
def write_marker(out_dir, variant, df, report, sidecar_results, holdout_path):
    manifest_path = os.path.join(out_dir, "manifest.parquet")
    st = os.stat(manifest_path)
    marker = {
        "schema": "v2_alignment_attestation/v1",
        "marker": MARKER_NAME,
        "generation": "v2",
        "variant": variant,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest_path": manifest_path,
        "manifest_size": st.st_size,
        "manifest_mtime_ns": st.st_mtime_ns,
        "n_rows": int(len(df)),
        "attests": (
            "manifest.parquet rows describe their own mmap rows (row order == extraction "
            "order == sorted .pt glob × in-file order); crop_version {0,2} provenance audit "
            "PASSED (seq/expansion→0, reprojected→2, none→1); meta lat/lon vs .pt coords "
            "< 1 m on every row; image_uid unique. Generation-scoped replacement for "
            "META_ALIGNMENT_REPAIRED.marker — WS1 gates accept this under *_v2."),
        "crop_version_audit": report.get("crop_version_audit"),
        "coords_check": report.get("coords_check"),
        "sidecars": sidecar_results,
        "holdout_artifact": {"path": holdout_path},
        "spatial_split_fractions": report.get("spatial_split_fractions"),
    }
    path = os.path.join(out_dir, MARKER_NAME)
    with open(path + ".tmp", "w") as f:
        json.dump(marker, f, indent=2)
    os.replace(path + ".tmp", path)
    _log(f"attestation marker written: {path}")
    return path


# ---------------------------------------------------------------------------
# Build driver
# ---------------------------------------------------------------------------
def build_manifest(pt_dir, tar_dirs, out_dir, variant, holdout_path,
                   allow_mixed_fov=False, expected_dim=None):
    t0 = time.time()
    rp_out = os.path.realpath(out_dir)
    for v1d in V1_OUTPUT_DIRS:
        if rp_out == os.path.realpath(v1d):
            _fail(f"REFUSED out dir {out_dir!r}: resolves to the canonical v1 output dir "
                  f"{v1d!r} — v2 manifests must live in outputs_v2_*.")
    os.makedirs(out_dir, exist_ok=True)

    tar_map = enumerate_tar_map(tar_dirs)
    pt_files = enumerate_pt_files(pt_dir)
    _log(f"{len(pt_files)} .pt shard(s) in {pt_dir}; {len(tar_map)} tar(s) allow-listed")

    holdout = load_holdout(holdout_path)

    frames = []
    global_offset = 0
    max_delta_all = 0.0
    n_sidecar_stat = n_sidecar_sha1 = n_sidecar_missing = 0
    n_deleted_source = 0
    for file_index, pt_path in enumerate(pt_files):
        stem = os.path.basename(pt_path)[:-3]
        tar_path = tar_map.get(stem + ".tar")
        if tar_path is None:
            if _provider_of_stem(stem) in _DELETED_IDENT:
                n_deleted_source += 1                      # identity via attested sidecar;
            else:                                          # fingerprint has no tar to check
                _fail(f"{stem}: no matching tar '<parent>__<basename>' in the --tar-dir "
                      f"allow-list — pass the SAME dirs the extractor's --shard-dir got "
                      f"(or register --deleted-source-identity for a D14-deleted source).")
        else:
            fp = check_fingerprint_sidecar(pt_dir, stem, tar_path)
            if fp == "stat":
                n_sidecar_stat += 1
            elif fp == "sha1":
                n_sidecar_sha1 += 1
            else:
                n_sidecar_missing += 1
        df, max_delta = build_shard_rows(stem, pt_path, tar_path, file_index, global_offset)
        if expected_dim is not None:
            pass  # dim is not stored per-row; embedding_norm ≈ 1 not asserted (raw norms kept)
        max_delta_all = max(max_delta_all, max_delta)
        global_offset += len(df)
        frames.append(df)
        if (file_index + 1) % 100 == 0:
            _log(f"  {file_index + 1}/{len(pt_files)} shards ({global_offset:,} rows, "
                 f"{time.time() - t0:.0f}s)")

    df = pd.concat(frames, ignore_index=True)
    del frames
    _log(f"built {len(df):,} rows from {len(pt_files)} shards "
         f"(max meta-vs-pt coord delta {max_delta_all:.4f} m)")

    # duplicate-coordinate flag (v1 semantics — near-useless but part of the pinned schema)
    coord_pairs = df[["norm_easting", "norm_northing"]].round(8)
    df["is_duplicate_coord"] = coord_pairs.duplicated(keep=False)

    _log("assigning spatial_split (committed holdout artifact, seeded) ...")
    df["spatial_split"] = assign_spatial_split(
        df["lat"].to_numpy(), df["lon"].to_numpy(), holdout)

    df["crop_version"] = df["crop_version"].astype(np.int8)
    df["dup_group_size"] = df["dup_group_size"].astype("Int64")

    report = run_audits(df, allow_mixed_fov=allow_mixed_fov)
    report["coords_check"] = {"max_delta_m": round(max_delta_all, 4),
                              "tolerance_m": COORD_TOL_M, "n_checked": int(len(df)),
                              "coverage": "all rows"}
    report["fingerprint_sidecars"] = {"stat_ok": n_sidecar_stat, "sha1_ok": n_sidecar_sha1,
                                      "missing": n_sidecar_missing}
    if _DELETED_IDENT:
        report["deleted_source_identity"] = {
            p: {"path": e["path"], "gates": e["gates"], "n_shards": n_deleted_source}
            for p, e in _DELETED_IDENT.items()}
    report["variant"] = variant
    report["pt_dir"] = os.path.realpath(pt_dir)
    report["tar_dirs"] = [os.path.realpath(d) for d in tar_dirs]
    report["holdout_artifact"] = holdout_path
    report["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["elapsed_s"] = round(time.time() - t0, 1)

    out_path = os.path.join(out_dir, "manifest.parquet")
    df.to_parquet(out_path + ".tmp", index=False)
    os.replace(out_path + ".tmp", out_path)
    with open(os.path.join(out_dir, REPORT_NAME), "w") as f:
        json.dump(report, f, indent=2)
    _log(f"manifest saved: {out_path} ({len(df):,} rows, {time.time() - t0:.0f}s)")
    return df, report


# ---------------------------------------------------------------------------
# Selftest (tiny synthetic tar + .pt fixture; CPU-only)
# ---------------------------------------------------------------------------
def _selftest():                                                    # noqa: C901
    import io
    import tempfile
    import torch
    from PIL import Image

    def tiny_jpg():
        im = Image.new("RGB", (8, 8), (120, 90, 60))
        b = io.BytesIO()
        im.save(b, format="JPEG")
        return b.getvalue()

    def norm_coords(lat, lon):
        e, n = lv95_from_latlon(np.asarray([lat]), np.asarray([lon]))
        ne = 2.0 * (e[0] - MIN_EASTING) / (MAX_EASTING - MIN_EASTING) - 1.0
        nn = 2.0 * (n[0] - MIN_NORTHING) / (MAX_NORTHING - MIN_NORTHING) - 1.0
        return ne, nn

    def uid(*parts):
        return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()

    def write_tar(path, samples, pair=True):
        with tarfile.open(path, "w") as tf:
            for key, meta in samples:
                members = ([f"{key}.img1.jpg", f"{key}.img2.jpg"] if pair
                           else [f"{key}.img.jpg"])
                for mname in members:
                    data = tiny_jpg()
                    ti = tarfile.TarInfo(mname)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                mb = json.dumps(meta).encode()
                ti = tarfile.TarInfo(f"{key}.meta.json")
                ti.size = len(mb)
                tf.addfile(ti, io.BytesIO(mb))

    def write_pt(path, rows, dim=8, zero_row=None):
        """rows: list of (sample_key, image_type, lat, lon). Order = extraction order."""
        n = len(rows)
        g = torch.Generator().manual_seed(0)
        emb = torch.randn(n, dim, generator=g)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        if zero_row is not None:
            emb[zero_row] = 0.0
        coords = torch.tensor([norm_coords(la, lo) for _, _, la, lo in rows],
                              dtype=torch.float32)
        torch.save({"embeddings": emb.to(torch.bfloat16), "coords": coords,
                    "sample_keys": [r[0] for r in rows],
                    "image_type": [r[1] for r in rows]}, path)

    with tempfile.TemporaryDirectory(prefix="bcm_selftest_") as root:
        tars = {"fov90": os.path.join(root, "tars", "fov90"),
                "fov_capped": os.path.join(root, "tars", "fov_capped"),
                "native": os.path.join(root, "tars", "native")}
        for d in tars.values():
            os.makedirs(d)
        pt_dir = os.path.join(root, "pt")
        out_dir = os.path.join(root, "out")
        os.makedirs(pt_dir)

        # --- google pair tar (crop_version 2, fov90) ---
        g_samples, g_rows = [], []
        for i in range(3):
            key = f"gpano{i}_0_180"
            # keep all google panos inside ONE r6 cell (~3.7 km edge) so the
            # holdout-membership assertion below is cell-stable
            lat, lon = 46.9 + 0.0001 * i, 7.4 + 0.0001 * i
            meta = {"pano_id": f"gpano{i}", "provider": "google", "suffix": "0_180",
                    "crop_version": 2, "resolve": "metadata", "license":
                    "proprietary-restricted", "is_ugc": False,
                    "capture_date": "2021-06-01T00:00:00+00:00", "lat": lat, "lon": lon,
                    "fov_deg": 90.0, "fov_variant": "fov90", "sample_key": key,
                    "image_uid_img1": uid("google", f"gpano{i}", "0_180", "img1", "fov90", 2),
                    "image_uid_img2": uid("google", f"gpano{i}", "0_180", "img2", "fov90", 2)}
            g_samples.append((key, meta))
            g_rows.append((key, lat, lon))
        write_tar(os.path.join(tars["fov90"], "corrected-google-000000.tar"), g_samples)
        # blocked row order (img1 of all pairs, then img2) — proves order comes from the .pt
        pt_rows = ([(k, "img1", la, lo) for k, la, lo in g_rows]
                   + [(k, "img2", la, lo) for k, la, lo in g_rows])
        write_pt(os.path.join(pt_dir, "fov90__corrected-google-000000.pt"), pt_rows,
                 zero_row=1)

        # --- apple pair tar (fov_capped, per-image fov dict) ---
        a_samples, a_rows = [], []
        for i in range(2):
            key = f"apano{i}_face0_face2"
            lat, lon = 47.1 + 0.01 * i, 8.2 + 0.01 * i
            meta = {"pano_id": f"apano{i}", "provider": "apple", "suffix": "face0_face2",
                    "crop_version": 2, "resolve": "metadata_nearest", "license":
                    "proprietary-restricted", "is_ugc": False, "capture_date": None,
                    "lat": lat, "lon": lon,
                    "fov_deg": {"img1": 42.7, "img2": 61.4}, "fov_variant": "fov_capped",
                    "sample_key": key,
                    "image_uid_img1": uid("apple", f"apano{i}", "face0_face2", "img1",
                                          "fov_capped", 2),
                    "image_uid_img2": uid("apple", f"apano{i}", "face0_face2", "img2",
                                          "fov_capped", 2)}
            a_samples.append((key, meta))
            a_rows.append((key, lat, lon))
        write_tar(os.path.join(tars["fov_capped"], "corrected-apple-000000.tar"), a_samples)
        pt_rows = []
        for k, la, lo in a_rows:                        # interleaved order this time
            pt_rows += [(k, "img1", la, lo), (k, "img2", la, lo)]
        write_pt(os.path.join(pt_dir, "fov_capped__corrected-apple-000000.pt"), pt_rows)

        # --- seq pair tar (crop_version 0, camera fields, cross-pano dup key) ---
        s_samples, s_rows = [], []
        for i in range(2):
            key = f"unified_s{i}_seq"
            lat, lon = 46.2 + 0.01 * i, 6.1 + 0.01 * i
            meta = {"pano_id": f"1000{i}_2000{i}", "provider": "mapillary_sequence",
                    "suffix": "seq", "crop_version": 0, "resolve": "native_verbatim",
                    "license": "CC-BY-SA-4.0", "is_ugc": True,
                    "capture_date": "2020-01-01T00:00:00+00:00", "lat": lat, "lon": lon,
                    "fov_variant": "native", "fov_deg": None,
                    "camera_type": "perspective", "camera_make": "GoPro",
                    "camera_model": "HERO8", "camera_verified": True, "is_fisheye": False,
                    "mapillary_image_id_img1": f"1000{i}",
                    "mapillary_image_id_img2": f"2000{i}",
                    "dup_group_size_img1": 1, "dup_group_size_img2": 2,
                    "sample_key": key,
                    "image_uid_img1": uid("mapillary_sequence", f"1000{i}_2000{i}", "seq",
                                          "img1", "native", 0),
                    "image_uid_img2": uid("mapillary_sequence", f"1000{i}_2000{i}", "seq",
                                          "img2", "native", 0)}
            s_samples.append((key, meta))
            s_rows.append((key, lat, lon))
        write_tar(os.path.join(tars["native"], "corrected-mapillary_sequence-000000.tar"),
                  s_samples)
        pt_rows = []
        for k, la, lo in s_rows:
            pt_rows += [(k, "img1", la, lo), (k, "img2", la, lo)]
        write_pt(os.path.join(pt_dir, "native__corrected-mapillary_sequence-000000.pt"),
                 pt_rows)

        # --- expansion single-frame tar (crop_version 0, captured_at epoch-ms) ---
        e_samples, e_rows = [], []
        for i in range(3):
            key = f"9000{i}"
            lat, lon = 46.6 + 0.01 * i, 9.0 + 0.01 * i
            meta = {"pano_id": key, "provider": "mapillary_expansion", "suffix": "expansion",
                    "image_id": int(key), "sample_key": key,
                    "image_uid": uid("mapillary_expansion", key, "expansion", "img",
                                     "native", 0),
                    "crop_version": 0, "resolve": "native_verbatim",
                    "license": "CC-BY-SA-4.0", "lat": lat, "lon": lon,
                    "fov_variant": "native", "camera_type": "perspective",
                    "make": "Apple", "model": "iPhone 12",
                    "captured_at": 1600000000000}
            e_samples.append((key, meta))
            e_rows.append((key, lat, lon))
        write_tar(os.path.join(tars["native"], "expansion-mapillary_expansion-000000.tar"),
                  e_samples, pair=False)
        write_pt(os.path.join(pt_dir, "native__expansion-mapillary_expansion-000000.pt"),
                 [(k, "img", la, lo) for k, la, lo in e_rows])

        # --- holdout fixture: one google r6 cell held out, one apple r7 cell buffered ---
        import h3
        hold_cell = h3.latlng_to_cell(46.9, 7.4, 6)
        buf_cell = h3.latlng_to_cell(47.1, 8.2, 7)
        holdout_path = os.path.join(root, "holdout.json")
        with open(holdout_path, "w") as f:
            json.dump({"holdout_resolution": 6, "buffer_resolution": 7, "seed": 0,
                       "holdout_cells_r6": [hold_cell],
                       "buffer_cells_r7": [buf_cell]}, f)

        tar_dirs = list(tars.values())
        df, report = build_manifest(pt_dir, tar_dirs, out_dir, "selftest_v2", holdout_path)

        # ---- positive assertions ----
        assert len(df) == 3 * 2 + 2 * 2 + 2 * 2 + 3, f"row count {len(df)}"
        assert (df["global_index"].to_numpy() == np.arange(len(df))).all()
        assert df["image_uid"].is_unique
        assert set(df["crop_version"].unique()) <= {0, 2, 3}
        assert (df.loc[df["source"] == "google", "crop_version"] == 2).all()
        assert (df.loc[df["source"] == "mapillary_sequence", "crop_version"] == 0).all()
        assert (df.loc[df["source"] == "mapillary_expansion", "image_type"] == "img").all()
        # blocked .pt order preserved: google shard rows are img1,img1,img1,img2,img2,img2
        g = df[df["source"] == "google"].sort_values("global_index")
        assert list(g["image_type"]) == ["img1"] * 3 + ["img2"] * 3, "row order not from .pt"
        # apple per-image fov dict resolved per row
        a = df[df["source"] == "apple"]
        assert set(a.loc[a["image_type"] == "img1", "fov"]) == {42.7}
        assert set(a.loc[a["image_type"] == "img2", "fov"]) == {61.4}
        # seq cross-pano dup key carried
        s = df[df["source"] == "mapillary_sequence"]
        assert set(s["mapillary_image_id"].dropna()) == {"10000", "10001", "20000", "20001"}
        # expansion capture_date derived from captured_at
        x = df[df["source"] == "mapillary_expansion"]
        assert x["capture_date"].str.startswith("2020-09-13").all()
        assert x["is_ugc"].all()
        # split: google rows in the holdout cell; apple rows buffered; rest dev
        assert (df.loc[df["source"] == "google", "spatial_split"] == "holdout").all()
        assert (df.loc[(df["source"] == "apple")
                       & (np.isclose(df["lat"], 47.1)), "spatial_split"] == "buffer").all()
        assert (df.loc[df["source"] == "mapillary_expansion", "spatial_split"] == "dev").all()
        assert int(df["is_zero_vector"].sum()) == 1
        assert report["crop_version_audit"]["status"] == "PASS"
        print("[selftest] positive battery PASS")

        # ---- sampled re-join on the stored manifest ----
        stored = pd.read_parquet(os.path.join(out_dir, "manifest.parquet"))
        tar_map = enumerate_tar_map(tar_dirs)
        sampled_rejoin(stored, pt_dir, tar_map, n_shards=4)
        print("[selftest] sampled re-join PASS")

        # ---- marker + sidecar validation (absent sidecars recorded, then one present) ----
        sres = validate_sidecars(out_dir, stored)
        assert sres["geodata"]["status"] == "absent"
        geo = stored[["image_uid", "lv95_easting", "lv95_northing"]].copy()
        geo.to_parquet(os.path.join(out_dir, "geodata_enriched.parquet"), index=False)
        sres = validate_sidecars(out_dir, stored)
        assert sres["geodata"]["status"] == "validated"
        write_marker(out_dir, "selftest_v2", stored, report, sres, holdout_path)
        mk = json.load(open(os.path.join(out_dir, MARKER_NAME)))
        assert mk["n_rows"] == len(stored) and mk["variant"] == "selftest_v2"
        print("[selftest] sidecar validation + marker PASS")

        # ---- negative battery: each must RAISE ----
        def expect_fail(desc, fn):
            try:
                fn()
            except (RuntimeError, AssertionError) as e:
                print(f"[selftest] negative '{desc}' correctly raised: "
                      f"{str(e).splitlines()[0][:100]}")
                return
            raise AssertionError(f"negative test '{desc}' did NOT raise")

        # (1) crop_version=1 row
        bad = stored.copy()
        bad.loc[0, "crop_version"] = 1
        expect_fail("crop_version=1", lambda: run_audits(bad))
        # (2) duplicate image_uid
        bad = stored.copy()
        bad.loc[1, "image_uid"] = bad.loc[0, "image_uid"]
        expect_fail("duplicate image_uid", lambda: run_audits(bad))
        # (3) mixed fov variants for one reprojected provider
        bad = stored.copy()
        bad.loc[bad[bad["source"] == "google"].index[:2], "fov_variant"] = "fov72"
        expect_fail("mixed fov_variant", lambda: run_audits(bad))
        assert run_audits(bad.copy(), allow_mixed_fov=True)  # escape hatch works
        # (4) missing meta.json for a .pt sample_key
        tpath = os.path.join(tars["fov90"], "corrected-google-000000.tar")
        write_tar(tpath, g_samples[:-1])                    # drop the last sample's meta
        expect_fail("missing meta.json", lambda: build_shard_rows(
            "fov90__corrected-google-000000",
            os.path.join(pt_dir, "fov90__corrected-google-000000.pt"),
            tpath, 0, 0))
        write_tar(tpath, g_samples)                         # restore
        # (5) coord disagreement (tampered meta lat)
        tampered = [(k, dict(m, lat=m["lat"] + 0.01)) for k, m in g_samples]
        write_tar(tpath, tampered)
        expect_fail("meta-vs-pt coord mismatch", lambda: build_shard_rows(
            "fov90__corrected-google-000000",
            os.path.join(pt_dir, "fov90__corrected-google-000000.pt"),
            tpath, 0, 0))
        write_tar(tpath, g_samples)
        # (6) v1 dataset-* tar in the allow-list
        open(os.path.join(tars["fov90"], "dataset-unified-000.tar"), "wb").close()
        expect_fail("dataset-* tar refused", lambda: enumerate_tar_map(tar_dirs))
        os.remove(os.path.join(tars["fov90"], "dataset-unified-000.tar"))
        # (7) stale sidecar (sha1 mismatch)
        with open(os.path.join(pt_dir, "fov90__corrected-google-000000.rows.json"), "w") as f:
            json.dump({"size": -1, "mtime_ns": -1, "sha1": "0" * 40}, f)
        expect_fail("stale fingerprint sidecar", lambda: check_fingerprint_sidecar(
            pt_dir, "fov90__corrected-google-000000", tpath))

        print("[selftest] ALL PASS")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="v2 manifest builder + provenance auditor + attestation writer "
                    "(WSF_READINESS B1/M1)")
    ap.add_argument("--variant", choices=V2_VARIANTS,
                    help="v2 variant (sets LANDSCAPE_VARIANT for graph_pipeline.config)")
    ap.add_argument("--tar-dir", action="append", dest="tar_dirs", metavar="DIR",
                    help="allow-listed tar directory (repeatable, non-recursive) — the same "
                         "dirs the extractor's --shard-dir got")
    ap.add_argument("--deleted-source-identity", action="append", dest="deleted_ident",
                    metavar="PROVIDER=PARQUET",
                    help="identity sidecar for a D14-deleted source (repeatable): rows for "
                         ".pt shards with no tar are built from this gated parquet "
                         "(requires its .GATES.json next to it)")
    ap.add_argument("--pt-dir", default=None, help="override the variant's .pt dir")
    ap.add_argument("--out-dir", default=None, help="override the variant's output dir")
    ap.add_argument("--holdout-json", default=HOLDOUT_JSON_DEFAULT,
                    help="committed spatial holdout artifact (read-only v1 path is the "
                         "registered default)")
    ap.add_argument("--audit-only", action="store_true",
                    help="re-audit an existing manifest (in-memory audits + sampled "
                         ".pt/tar re-join); writes nothing")
    ap.add_argument("--write-marker", action="store_true",
                    help="audit + sidecar validation + write V2_ALIGNMENT_ATTESTED.marker")
    ap.add_argument("--sample-shards", type=int, default=25,
                    help="shards for the sampled re-join in --audit-only/--write-marker "
                         "against an existing manifest (default 25)")
    ap.add_argument("--allow-mixed-fov", action="store_true",
                    help="permit >1 fov_variant per reprojected provider (explicit only; "
                         "milestones must normally never mix)")
    ap.add_argument("--selftest", action="store_true",
                    help="run the synthetic fixture battery and exit")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if not args.variant:
        ap.error("--variant is required (or --selftest)")
    if not args.variant.endswith("_v2"):
        _fail(f"variant {args.variant!r} is not a v2 variant")
    env_v = os.environ.get("LANDSCAPE_VARIANT")
    if env_v and env_v != args.variant:
        _fail(f"LANDSCAPE_VARIANT={env_v!r} conflicts with --variant {args.variant!r} — "
              f"refusing to guess.")
    os.environ["LANDSCAPE_VARIANT"] = args.variant
    sys.path.insert(0, GRAPH_DIR)
    import config                                            # noqa: E402  (variant-scoped)
    assert (MIN_EASTING, MAX_EASTING, MIN_NORTHING, MAX_NORTHING) == (
        config.MIN_EASTING, config.MAX_EASTING, config.MIN_NORTHING, config.MAX_NORTHING), \
        "coordinate bounds drifted between this script and graph_pipeline/config.py"

    pt_dir = args.pt_dir or config.PT_DIR
    out_dir = args.out_dir or config.OUTPUT_DIR
    if not args.tar_dirs:
        ap.error("--tar-dir is required (repeatable): the tar allow-list carries the "
                 "meta.json identity payload")
    register_deleted_source_identity(args.deleted_ident)

    manifest_path = os.path.join(out_dir, "manifest.parquet")

    if args.audit_only or (args.write_marker and os.path.exists(manifest_path)):
        if not os.path.exists(manifest_path):
            _fail(f"--audit-only: {manifest_path} does not exist")
        _log(f"loading existing manifest {manifest_path} ...")
        df = pd.read_parquet(manifest_path)
        report = run_audits(df, allow_mixed_fov=args.allow_mixed_fov)
        tar_map = enumerate_tar_map(args.tar_dirs)
        report["sampled_rejoin"] = sampled_rejoin(
            df, pt_dir, tar_map, n_shards=args.sample_shards)
        report["coords_check"] = {"mode": "sampled_rejoin",
                                  "n_shards": args.sample_shards,
                                  "tolerance_m": COORD_TOL_M}
        _log(f"audit PASS over {len(df):,} rows "
             f"({report['sampled_rejoin']['n_shards_checked']} shards re-joined)")
        if args.audit_only:
            print(json.dumps({k: report[k] for k in
                              ("n_rows", "crop_version_audit", "sources",
                               "spatial_split_fractions", "sampled_rejoin")}, indent=2))
            return 0
    else:
        df, report = build_manifest(pt_dir, args.tar_dirs, out_dir, args.variant,
                                    args.holdout_json,
                                    allow_mixed_fov=args.allow_mixed_fov,
                                    expected_dim=config.EMBEDDING_DIM)

    if args.write_marker:
        sres = validate_sidecars(out_dir, df)
        write_marker(out_dir, args.variant, df, report, sres, args.holdout_json)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
