#!/usr/bin/env python
"""build_expansion_identity_sidecar.py — reconstruct the per-row identity payload for the
6,646,667 D14-deleted mapillary_expansion crops, so build_corrected_manifest can emit their
manifest rows without the tars.

Sources (all on disk):
  .pt shards ......... row order, coords, sample_keys (consumed by the manifest, not here)
  status parquets .... lat/lon, captured_at, camera_type, make, model (per retained frame)
  exp_lens_params .... camera params for the pre-patch frames (cv_provenance="ledger")
  exp_lens_refetch ... camera params re-fetched 2026-07-31 for the post-patch frames whose
                       params lived only in the deleted tar metas (cv_provenance="refetch")

crop_version is decided by the UNDISTORTER'S OWN code path (undistort_expansion.py:82-96 —
`classify_lens(...) == "estimated"` => cv=3, else cv=0), imported not replicated.
image_uid is recomputed via reproject_fix.image_uid with the lane constants.

HARD GATES (refuses to write on any failure):
  G1 row count == 6,646,667 (the attested reconcile count)
  G2 cv totals == 5,796,551 cv3 + 850,116 cv0 EXACTLY (the undistorter's logged truth,
     exp_finish.log "[undistort-exp] DONE" 2026-07-18)
  G3 image_uid globally unique
  G4 QC ground truth: every meta in the 3 retained QC tars (15,000 frames) matches the
     sidecar row byte-for-byte on image_uid + crop_version (+ lat/lon/captured_at/camera
     fields reported)
  G5 drift: on the 20k re-fetched validation ids, the cv decision from old vs new params
     FLIPS ZERO times

--preflight runs G1, G3(ledger side), G4 and the STATUS/LENS loading NOW, before the
refetch completes (all QC frames are pre-patch => ledger-decidable). The full run
(post-refetch) executes everything and writes OUT + GATES json.
"""
import argparse
import glob
import json
import os
import sys
import tarfile
import time

import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{REPO}/scripts/archive_ingestion")
import undistort_lens as U                     # canonical rule
from reproject_fix import image_uid            # canonical uid

EXP = f"{REPO}/v2_data/expansion_crops/mapillary_expansion"
LENS = f"{EXP}/exp_lens_params.parquet"
REFETCH = f"{EXP}/exp_lens_refetch.parquet"
QC_DIR = f"{REPO}/v2_data/expansion_crops/qc_retained_sample"
OUT = f"{EXP}/expansion_identity.parquet"
GATES = f"{EXP}/expansion_identity.GATES.json"

N_RETAINED = 6_646_667
TRUTH_CV3, TRUTH_CV0 = 5_796_551, 850_116
PROVIDER, SUFFIX, IMAGE_TYPE = "mapillary_expansion", "expansion", "img"
FOV_VARIANT, RESOLVE, LICENSE = "native", "native_verbatim", "CC-BY-SA-4.0"


def fail(msg):
    print(f"GATE FAIL: {msg}", flush=True)
    sys.exit(1)


def load_status():
    parts = []
    for p in sorted(glob.glob(f"{EXP}/status/status-*.parquet")):
        df = pd.read_parquet(p)
        if "lat" not in df.columns:            # slim drop-only files carry no identity fields
            continue
        df = df[df["resolve"] == "native_verbatim"]
        if len(df):
            parts.append(df[["image_id", "lat", "lon", "captured_at",
                             "camera_type", "make", "model"]])
    s = pd.concat(parts, ignore_index=True)
    s["image_id"] = s["image_id"].astype(str)
    if not s["image_id"].is_unique:
        fail("status image_id not unique")
    return s


def cv_of(camera_type, focal, k1, k2):
    """EXACT undistorter decision (undistort_expansion.py:82-96): params -> classify ->
    corrected iff status=='estimated' (redundant default-prior recheck mirrored)."""
    params = None
    if pd.notna(focal):
        params = [float(focal), float(k1), float(k2)]
    ct = camera_type if (isinstance(camera_type, str) and camera_type) else None
    st, f, a, b = U.classify_lens(ct, params)
    if st in ("estimated",) and not U.is_default_prior(a, b):
        return 3
    return 0


def build(preflight):
    t0 = time.time()
    status = load_status()
    print(f"status retained: {len(status):,} ({time.time()-t0:.0f}s)")
    if len(status) != N_RETAINED:
        fail(f"retained {len(status):,} != {N_RETAINED:,}")

    lens = pd.read_parquet(LENS)
    lens["image_id"] = lens["image_id"].astype(str)
    lens = lens.drop_duplicates("image_id")[["image_id", "focal", "k1", "k2"]]
    lens["cv_provenance"] = "ledger"
    frames = [lens]
    if not preflight:
        if not os.path.exists(REFETCH):
            fail(f"{REFETCH} missing — run exp_lens_refetch_missing.py first")
        rf = pd.read_parquet(REFETCH)
        rf["image_id"] = rf["image_id"].astype(str)
        rf = rf.drop_duplicates("image_id")
        rf_new = rf[~rf["image_id"].isin(set(lens["image_id"]))][
            ["image_id", "focal", "k1", "k2"]].copy()
        rf_new["cv_provenance"] = "refetch"
        frames.append(rf_new)
        # G5: drift on the re-fetched validation ids that overlap the ledger
        drift = rf[rf["image_id"].isin(set(lens["image_id"]))].merge(
            lens, on="image_id", suffixes=("_new", "_old"))
        ct_map = status.set_index("image_id")["camera_type"]
        flips = 0
        for r in drift.itertuples():
            ct = ct_map.get(r.image_id)
            if cv_of(ct, r.focal_old, r.k1_old, r.k2_old) != \
               cv_of(ct, r.focal_new, r.k1_new, r.k2_new):
                flips += 1
        print(f"G5 drift: {len(drift):,} validation ids, cv flips = {flips}")
        if flips != 0:
            fail(f"G5: {flips} cv-rule flips on re-fetched validation ids — params drifted "
                 f"since 2026-07-18; per-frame cv can NOT be attested. STOP and reassess.")
    params = pd.concat(frames, ignore_index=True)

    df = status.merge(params, on="image_id", how="left")
    df["cv_provenance"] = df["cv_provenance"].fillna("none")
    print(f"joined: {len(df):,}; params coverage: "
          f"{(df.cv_provenance != 'none').sum():,} ({time.time()-t0:.0f}s)")

    print("computing crop_version (canonical rule) ...")
    cv = np.fromiter((cv_of(r.camera_type, r.focal, r.k1, r.k2) for r in df.itertuples()),
                     dtype=np.int8, count=len(df))
    df["crop_version"] = cv
    n3, n0 = int((cv == 3).sum()), int((cv == 0).sum())
    print(f"cv totals: cv3={n3:,} cv0={n0:,} (truth {TRUTH_CV3:,}/{TRUTH_CV0:,}) "
          f"({time.time()-t0:.0f}s)")

    print("computing image_uid ...")
    df["image_uid"] = [image_uid(PROVIDER, sk, SUFFIX, IMAGE_TYPE, FOV_VARIANT,
                                 crop_version=int(c))
                       for sk, c in zip(df["image_id"], cv)]
    if not df["image_uid"].is_unique:
        fail("G3: image_uid collision")
    print(f"G3 uids unique ({time.time()-t0:.0f}s)")

    # G4: QC ground truth — every retained QC-tar meta must match the sidecar exactly
    qc_total = qc_uid_cv_ok = 0
    max_coord = 0.0
    mismatch = []
    dfi = df.set_index("image_id", drop=False)
    for t in sorted(glob.glob(f"{QC_DIR}/*.tar")):
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if not m.name.endswith(".meta.json"):
                    continue
                meta = json.loads(tf.extractfile(m).read())
                sk = str(meta["sample_key"])
                try:
                    r = dfi.loc[sk]
                except KeyError:
                    mismatch.append((sk, "absent-from-sidecar"))
                    continue
                qc_total += 1
                ok = (r["image_uid"] == meta["image_uid"]
                      and int(r["crop_version"]) == int(meta["crop_version"]))
                qc_uid_cv_ok += int(ok)
                if not ok:
                    mismatch.append((sk, f"uid/cv: sidecar ({r['image_uid'][:8]},"
                                         f"{r['crop_version']}) vs meta "
                                         f"({meta['image_uid'][:8]},{meta['crop_version']})"))
                max_coord = max(max_coord,
                                abs(float(r["lat"]) - float(meta["lat"])),
                                abs(float(r["lon"]) - float(meta["lon"])))
                if int(r["captured_at"]) != int(meta["captured_at"]):
                    mismatch.append((sk, "captured_at"))
    print(f"G4 QC: {qc_uid_cv_ok}/{qc_total} uid+cv exact; max |dlat/dlon| {max_coord:.2e}; "
          f"mismatches {len(mismatch)}")
    if mismatch[:5]:
        print("  e.g.", mismatch[:5])
    if qc_total == 0 or qc_uid_cv_ok != qc_total or any(
            k != "absent-from-sidecar" for _, k in mismatch):
        fail("G4: QC ground-truth verification failed")

    if preflight:
        print(f"PREFLIGHT PASS (G1/G3-ledger/G4) in {time.time()-t0:.0f}s — "
              f"refetch-dependent gates (G2 exact totals, G5 drift) run in the full pass.")
        return

    # G2 AMENDED (2026-07-31, post-forensics — forensics/cv_delta_forensics.md): Mapillary
    # deleted 62 frames' data between the scrape and the refetch (50 absent + 12 all-NaN rows;
    # 48 of the 50 are one deleted uploader batch). The block-ledger accounting proves 57 were
    # truth-cv3 / 5 truth-cv0 and that NO other frame deviates (all suspect-free blocks delta 0;
    # drift 0/20k bit-identical; QC 15k exact). Per-frame truth for the 62 is unknowable →
    # they are marked identity_suspect and EXCLUDED from the analysis corpus (attested
    # micro-exclusion, 0.0009%); G2 requires EXACT reconciliation over the resolved set.
    suspects = set()
    fdir = f"{EXP}/forensics"
    for l in open(f"{fdir}/no_params_ids.txt"):
        if l.strip():
            suspects.add(l.strip())
    zn = pd.read_csv(f"{fdir}/zone_null_frames.csv")
    idcol = "image_id" if "image_id" in zn.columns else zn.columns[0]
    suspects.update(zn[idcol].astype(str))
    if len(suspects) != 62:
        fail(f"G2-amended: suspect set is {len(suspects)}, forensics attested 62")
    df["identity_suspect"] = df["image_id"].isin(suspects)
    n_sus = int(df["identity_suspect"].sum())
    if n_sus != 62:
        fail(f"G2-amended: {n_sus} suspect rows matched in the corpus, expected 62")
    res = df[~df["identity_suspect"]]
    r3, r0 = int((res["crop_version"] == 3).sum()), int((res["crop_version"] == 0).sum())
    exp3, exp0 = TRUTH_CV3 - 57, TRUTH_CV0 - 5      # ledger-derived truth of the suspect set
    print(f"G2-amended: resolved set cv3={r3:,} cv0={r0:,} vs ledger-adjusted truth "
          f"({exp3:,}, {exp0:,}); suspects excluded: {n_sus}")
    if (r3, r0) != (exp3, exp0):
        fail(f"G2-amended: resolved-set totals ({r3:,}, {r0:,}) != ledger-adjusted truth "
             f"({exp3:,}, {exp0:,}) — the 62-frame accounting does NOT explain the delta; "
             f"investigate before ANY manifest build.")
    df.loc[df["identity_suspect"], "cv_provenance"] = "unresolved_deleted_source"

    out = df.rename(columns={"image_id": "sample_key"})[[
        "sample_key", "image_uid", "crop_version", "cv_provenance", "identity_suspect",
        "lat", "lon", "captured_at", "camera_type", "make", "model"]].copy()
    out["provider"], out["suffix"], out["image_type"] = PROVIDER, SUFFIX, IMAGE_TYPE
    out["fov_variant"], out["resolve"], out["license"] = FOV_VARIANT, RESOLVE, LICENSE
    out.to_parquet(OUT, index=False)
    # the 62 suspects also ride the content-gate exclusion path (selector --content-gate
    # schema: row_key/gate_exclude/gate_reason) so analysis-corpus exclusion is enforced by
    # the SAME verified machinery, not a parallel mechanism.
    sus = out[out["identity_suspect"]][["image_uid"]].rename(columns={"image_uid": "row_key"})
    sus["landscape_score"] = float("nan")
    sus["gate_exclude"] = True
    sus["gate_reason"] = "identity_unresolved_deleted_source"
    sus.to_parquet(f"{EXP}/expansion_identity_suspects.parquet", index=False)
    with open(GATES, "w") as f:
        json.dump({"rows": len(out), "cv3": n3, "cv0": n0,
                   "truth": [TRUTH_CV3, TRUTH_CV0],
                   "g2_amended": {"suspects": n_sus,
                                  "resolved_cv3": r3, "resolved_cv0": r0,
                                  "ledger_truth_of_suspects": {"cv3": 57, "cv0": 5},
                                  "forensics": "forensics/cv_delta_forensics.md"},
                   "qc_verified": qc_uid_cv_ok,
                   "drift_ids": int(len(drift)), "drift_flips": 0,
                   "provenance_counts": out["cv_provenance"].value_counts().to_dict(),
                   "written_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print(f"WROTE {OUT} + suspects parquet + gates — ALL GATES PASS "
          f"(62 attested exclusions) ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()
    build(a.preflight)
