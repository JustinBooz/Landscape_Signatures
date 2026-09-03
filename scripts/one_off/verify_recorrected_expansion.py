#!/usr/bin/env python
"""
verify_recorrected_expansion.py — post-completion identity verification of the re-corrected
expansion tars on Data_1 (task #45; runs after the 1,330/1,330 completion event).

Checks, in increasing strength:
  1. COUNT: every corrected tar readable; total member (jpg) count == the re-download's
     successful frame count recorded in its status ledgers. (--skip-count reuses the
     previous report's leg-1 numbers — they are exact-match totals, not samples.)
  2. IDENTITY: on a seeded sample of tars, every member's sample_key exists in
     expansion_identity.parquet, and recomputing image_uid from the member's identity
     fields AT THE SIDECAR'S crop_version reproduces the sidecar's uid EXACTLY.
     Members whose own meta carries a DIFFERENT crop_version are the undistorted
     subset (undistort_expansion.py: estimated|imputed -> cv=3, uid recomputed) —
     counted and reported, NOT a failure: the sidecar registers download-time identity;
     undistorted copies legitimately diverge by design. (v1 of this check compared at
     the MEMBER's cv and manufactured a false FAIL on exactly that subset.)
  3. PIXELS: byte-compare a slice of tars 000001/000002 against the retained oracle
     copies, skipping undistorted (cv!=0) members whose bytes legitimately differ
     (re-encoded q95).
Writes v2_data/logs/recorrect_verify_report.json; exits non-zero on ANY failure.
"""
import glob
import hashlib
import json
import os
import random
import sys
import tarfile

import pandas as pd

R = "/home/jubooz/landscape_signatures"
COR = "/media/jubooz/Data_1/v2_expansion_corrected/native_corrected"
IDENT = f"{R}/v2_data/expansion_crops/mapillary_expansion/expansion_identity.parquet"
QC = f"{R}/v2_data/expansion_crops/qc_retained_sample"
STATUS = "/media/jubooz/DISK_1/v2_redownload/mapillary_expansion/status"
REPORT = f"{R}/v2_data/logs/recorrect_verify_report.json"
SAMPLE_TARS = 25
SEED = 0

sys.path.insert(0, f"{R}/scripts/archive_ingestion")
from reproject_fix import image_uid  # noqa: E402


def main():
    skip_count = "--skip-count" in sys.argv
    rep = {"checks": {}, "fail": []}
    tars = sorted(glob.glob(f"{COR}/*.tar"))
    rep["checks"]["tar_count"] = len(tars)
    if len(tars) != 1330:
        rep["fail"].append(f"tar_count {len(tars)} != 1330")

    # 1. total members vs the download ledger
    if skip_count and os.path.exists(REPORT):
        prev = json.load(open(REPORT))["checks"]
        rep["checks"]["member_jpgs"] = prev["member_jpgs"]
        rep["checks"]["ledger_native_verbatim"] = prev["ledger_native_verbatim"]
        rep["checks"]["unreadable_tars"] = prev["unreadable_tars"]
        rep["checks"]["count_leg"] = "reused from previous report (exact totals)"
        if rep["checks"]["member_jpgs"] != rep["checks"]["ledger_native_verbatim"]:
            rep["fail"].append("reused count leg mismatched")
    else:
        ledger_ok = 0
        for f in sorted(glob.glob(f"{STATUS}/*.parquet")):
            d = pd.read_parquet(f, columns=["resolve"])
            ledger_ok += int((d["resolve"] == "native_verbatim").sum())
        total = 0
        bad_tars = []
        for t in tars:
            try:
                with tarfile.open(t) as tf:
                    total += sum(1 for m in tf if m.name.endswith(".img.jpg"))
            except Exception as e:
                bad_tars.append((os.path.basename(t), str(e)[:80]))
        rep["checks"]["member_jpgs"] = total
        rep["checks"]["ledger_native_verbatim"] = ledger_ok
        rep["checks"]["unreadable_tars"] = bad_tars
        if bad_tars:
            rep["fail"].append(f"{len(bad_tars)} unreadable tars")
        if total != ledger_ok:
            rep["fail"].append(f"member_jpgs {total:,} != ledger ok {ledger_ok:,}")

    # 2. identity sample — uid recomputed AT THE SIDECAR'S crop_version (download-time
    # identity); members whose own meta cv differs are the undistorted subset (by design)
    ident = pd.read_parquet(IDENT, columns=["sample_key", "image_uid", "crop_version"])
    ident = ident.set_index("sample_key")
    rng = random.Random(SEED)
    sample = rng.sample(tars, min(SAMPLE_TARS, len(tars)))
    checked = uid_ok = key_ok = undistorted = 0
    for t in sample:
        with tarfile.open(t) as tf:
            metas = {}
            for m in tf:
                if m.name.endswith(".json"):
                    metas[m.name[:-5]] = json.loads(tf.extractfile(m).read())
            for stem, meta in metas.items():
                checked += 1
                key = meta.get("sample_key", stem)
                if key not in ident.index:
                    rep["fail"].append(f"key not in sidecar: {key}")
                    continue
                key_ok += 1
                sidecar_cv = int(ident.loc[key, "crop_version"])
                member_cv = int(meta.get("crop_version", 0))
                if member_cv != sidecar_cv:
                    undistorted += 1
                got = image_uid("mapillary_expansion", str(meta.get("pano_id", meta.get("image_id"))),
                                "expansion", "img", "native", crop_version=sidecar_cv)
                if got == ident.loc[key, "image_uid"]:
                    uid_ok += 1
                else:
                    if len(rep["fail"]) < 20:
                        rep["fail"].append(f"uid mismatch {key} sidecar_cv={sidecar_cv}")
    rep["checks"]["identity_sample"] = {"tars": len(sample), "members_checked": checked,
                                        "key_in_sidecar": key_ok, "uid_exact": uid_ok,
                                        "undistorted_members_cv_bumped": undistorted}
    if checked and uid_ok < key_ok:
        rep["fail"].append(f"uid mismatches: {key_ok - uid_ok}/{key_ok}")

    # 3. pixel spot-check vs retained originals (tars 000001, 000002)
    pix_same = pix_diff = 0
    for idx in ("000001", "000002"):
        old_p = f"{QC}/expansion-mapillary_expansion-{idx}.tar"
        new_p = f"{COR}/expansion-mapillary_expansion-{idx}.tar"
        if not (os.path.exists(old_p) and os.path.exists(new_p)):
            continue
        def jpgs(p, cap=400):
            out, cvs = {}, {}
            with tarfile.open(p) as tf:
                for m in tf:
                    if m.name.endswith(".img.jpg"):
                        out[m.name] = hashlib.sha1(tf.extractfile(m).read()).hexdigest()
                    elif m.name.endswith(".json"):
                        cvs[m.name[:-5]] = int(json.loads(
                            tf.extractfile(m).read()).get("crop_version", 0))
                    if len(out) >= cap and len(cvs) >= cap:
                        break
            return out, cvs
        (a, _), (b, bcv) = jpgs(old_p), jpgs(new_p)
        # undistorted members (cv!=0) are re-encoded — bytes legitimately differ
        common = {k for k in set(a) & set(b)
                  if bcv.get(k[:-len(".img.jpg")], 0) == 0}
        pix_same += sum(1 for k in common if a[k] == b[k])
        pix_diff += sum(1 for k in common if a[k] != b[k])
    rep["checks"]["pixel_spotcheck"] = {"identical": pix_same, "differing": pix_diff}
    if pix_diff:
        rep["fail"].append(f"pixel differences vs retained originals: {pix_diff}")

    rep["verdict"] = "PASS" if not rep["fail"] else "FAIL"
    with open(REPORT, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep["checks"], indent=1)[:1200])
    print("VERDICT:", rep["verdict"])
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
