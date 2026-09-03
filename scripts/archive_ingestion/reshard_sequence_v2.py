#!/usr/bin/env python
"""
reshard_sequence_v2.py — byte-copy the CLEAN mapillary_sequence crops out of the v1
`dataset-unified-*.tar` shards into fresh `corrected-mapillary_sequence-NNNNNN.tar` shards that the
v2 extractors will accept. Resumable, crash-safe, sequential-IO. Built 2026-07-15 (D6/D12/D16).

WHY THIS EXISTS
---------------
D6 drops the mapillary_sequence embedding reuse: v2 re-extracts all of its rows on the frozen v2
stack. But those crops sit INSIDE the v1 dataset-unified-*.tar shards, mixed with the distorted
google/apple/bing samples, and the v2 extractors REFUSE `dataset-*` basenames (D16 provenance
guard) — correctly, since those tars also hold the corrupt crops v2 exists to remove. So seq cannot
be extracted in place. This script lifts ONLY the seq samples into clean `corrected-*` tars.

THE PIXELS ARE COPIED VERBATIM — NEVER RE-ENCODED
-------------------------------------------------
mapillary_sequence frames are native camera frames (1024x768 / 1024x576): they were never subject to
the pano crop logic. The JPEG bytes are copied byte-for-byte from the v1 tar member into the output
tar. There is NO decode->re-encode step: a re-encode would add a second lossy generation, i.e.
exactly the artifact class v2 exists to kill. (--qc decodes a 64x64 DCT-scaled thumbnail for sanity
flags; it NEVER touches the emitted bytes, and --sha1 records a digest of the copied bytes so
"verbatim" is auditable, not merely asserted.)

*** "ALREADY CLEAN" WAS FALSE — THE CAMERA GATE IS MANDATORY (2026-07-15) ***
----------------------------------------------------------------------------
CROP_FIX.md justified re-extracting all 1.53M seq frames as "native perspective frames, already
clean". That claim had never been measured. It was measured on 2026-07-15 (see
`graph_pipeline/outputs/qc/seq_and_expansion_geometry.md` + PREREG_AMENDMENTS amendment 6): seq
`pano_id` is literally `{img1_id}_{img2_id}`, both halves live Mapillary image ids, so ground-truth
camera metadata is retrievable per frame. 20,000 random rows, 100% resolved:

    perspective 92.77% | FISHEYE 4.99% (~76,443 frames) | null 2.23% | brown 0.01%

~76k fisheye frames is 67% of the ENTIRE `bing` source (113,538) that v2 DROPS as geometrically
unfixable. "Native" does NOT imply "rectilinear": a GoPro HERO7 / BlackVue dashcam shoots a native
fisheye frame. USER DECISION 2026-07-15: these frames must be CORRECTED OR FILTERED — they may NOT
enter v2 silently labelled "clean native". Hence:

  * every sample is gated on Graph-API `camera_type` (see --fisheye / --null), and
  * every emitted meta.json carries camera_type/make/model — needed as an s11b nuisance column and
    a registered G1-G5 covariate whichever policy runs, and
  * the gate needs `seq_camera_lookup.py --run` FIRST. A missing lookup is a HARD ERROR, never a
    silently-open gate.

The gate is METADATA, not pixels, and that is forced: per-image line-bow is INERT on photographs
(AUC 0.478, p=0.71 vs ground truth; injected barrel undetected to k1=0.30). Do not build a pixel
detector. Caveat to quote with the gate: camera_type is the provider's declaration about the CAMERA
MODEL, not a measurement of the DELIVERED PIXELS (GoPro "Linear" mode rectifies in-camera), so the
gate is CONSERVATIVE — it may drop frames whose pixels are fine. That is the correct direction of
error under v2's rule.

    *** DOCS THAT MUST BE AMENDED WITH THIS LANE ***
    `v2/CROP_FIX.md` and D6 still read "already clean". That is false as written for ~5% of seq and
    MUST be replaced by a stated policy: "mapillary_sequence frames are native camera frames; those
    whose Graph-API camera_type is verified `perspective` are copied verbatim at crop_version=0,
    the rest are excluded (or badged) per the recorded gate policy."

crop_version = 0  ("native", NOT 2 — see the D16 amendment below)
-----------------------------------------------------------------
These crops are NOT crop_version=2: nothing was re-cropped or reprojected, so 2 would falsely claim
a correction that never happened. They are NOT crop_version=1 either: 1 is the DISTORTED v1
generation — the exact class v2 exists to remove — and tagging clean native frames as 1 would make
any "crop_version != 2 ⇒ contaminated" audit flag them, with a `clean_native` flag left load-bearing
for correctness. So seq gets its own disjoint generation:

    crop_version = 0      "no crop logic was ever applied; pixels are the source camera frame"
    clean_native = true   reprojection = "none"    fov_variant = "native"

crop_version is part of image_uid, so v2 seq rows can never collide with a v1 or a corrected row.

    *** D16 PROVENANCE AMENDMENT — REQUIRED, DO NOT SKIP ***
    D16 currently reads: "every v2 embedding traces via image_uid to a crop_version=2 crop".
    That sentence is FALSE for the 1.53M seq rows under this design and MUST be amended to:

      "Every v2 embedding traces via image_uid to either a crop_version=2 corrected crop
       (reprojected sources: google, apple, mapillary_pano) or a crop_version=0 clean-native
       frame (mapillary_sequence) that is byte-identical to its v1 archive member, verified by
       the sha1 recorded in its meta.json. NO v2 embedding traces to a crop_version=1 (v1
       distorted) crop."

    The guarantee's INTENT (no distorted pixels enter v2) is preserved exactly; the literal
    "== 2" wording is not. The post-extraction provenance audit must accept {0, 2}, assert
    seq -> 0 and reprojected sources -> 2, and assert that NO row carries 1.

*** RUN ORDER — IO CONTENTION IS LOAD-BEARING ***
-------------------------------------------------
v2run-apple is CONCURRENTLY streaming the SAME USB tars. Three of the four mounts are USB SPINNING
disks (Data_1=sda, Data_2=sdb, EXTERNAL_3=sdc; only "DISK_1"=nvme0n1 is an internal NVMe SSD).
Interleaving two sequential readers on one spindle reintroduces the seek thrashing that cost the
apple lane 29x. Therefore:

  * DEFAULT: run this AFTER v2run-apple finishes, with --drives all.
  * BEFORE THEN: only `--drives ssd` is safe. It touches ONLY the NVMe ("DISK_1"), which apple
    reads LAST (apple orders its groups by mount dirname: Data_1 -> Data_2 -> EXTERNAL_3 ->
    DISK_1) and where seeks are ~free. That lane covers ~39.8% of seq with zero contention.
  * The interlock: if a v2run-* unit is active and the allow-list includes a ROTATIONAL drive, the
    script REFUSES to start unless --force-io-contention is passed.

--drives is REQUIRED (no default): touching a drive is an operator decision, never an accident.
Aliases: `ssd` (non-rotational only) | `usb` (rotational only) | `all` | explicit mount dirs.

DEDUP — WHY THE OUTPUT IS ~988k IMAGES, NOT 1,531,942
-----------------------------------------------------
The v1 backfill scrape emitted the SAME seq frame into up to 9 different tars (and under both
`unified_` and `fill_` sample_key prefixes). Measured on the canonical manifest:

    seq manifest rows            1,531,942
    distinct (pano_id,suffix,image_type)   988,540   <-- distinct image_uid = distinct real images
    redundant physical copies      543,402   (35.5%)

Every duplicate copy agrees on lat/lon/pano_id/suffix/is_ugc/capture_date, and sample_key is
exactly `<unified|fill>_<pano_id>_<suffix>` for ALL rows — the copies are the same physical frame,
so image_uid collapses them CORRECTLY (it is content-independent and keyed on pano_id+suffix+type).
Emitting all 1,531,942 would burn ~10.2 GPU-hours re-embedding 543,402 byte-identical duplicates
that the v2 manifest would then dedup on image_uid anyway. So each identity is copied EXACTLY ONCE
(`--emit all` overrides, for a literal 1:1 row-count reproduction of the v1 manifest).
NOTE: this makes the v2 seq row count 988,540, not 1,531,942 — a REPORTABLE composition fact.

COMPOSITION — TWO CUTS, BOTH REPORTABLE (dedup, then the camera gate)
--------------------------------------------------------------------
    v1 seq manifest rows                          1,531,942
    -> distinct identities (pano_id, suffix)        494,270  samples  (= 988,540 image_uids)
    -> gate `--fisheye exclude --null exclude`     ~458,500  samples  (~917,000 rows)   DEFAULT
       (est. -7.24% of samples: fisheye 4.99% + null 2.23% + brown 0.01%; per-sample because the
        pair is atomic, and pairs are never mixed — 372 both-halves-resolved pairs agree 100%)
    -> gate `--fisheye exclude --null keep`        ~469,600  samples  (~939,100 rows)
    -> gate `--fisheye badge`                       494,270  samples  ( 988,540 rows)

The ~ numbers are ESTIMATES from the 20k-row probe; the gate itself is EXACT per frame, and the true
counts are printed by `seq_camera_lookup.py --report` and by this script's [plan] block once the
lookup is resolved.

CROSS-PANO EXACT DUPLICATES — THE THIRD CUT (measured 2026-07-15, on the canonical manifest)
--------------------------------------------------------------------------------------------
The seq pairing SLIDES, so the same physical Mapillary image is referenced by more than one pano_id.
`image_uid` is keyed on pano_id, so it does NOT collapse them. Measured exactly (not estimated):

    emitted frames (image_uids)                988,540
    DISTINCT physical Mapillary image ids      885,290
    REDUNDANT frames                           103,250   (10.44% — exact duplicate pixels)
    physical ids referenced by >1 frame         99,770   (multiplicity 2..13; 96,570 are x2)

Left alone this ships a corpus that is ~10% exact-duplicate frames under distinct uids: duplicate
points inflate local density, chain the kNN graph, and overstate n_eff — an O12 defect, not a
geometry one.

    NOTE the earlier note in this file said "86,646 ids appear as img1 of one pano AND img2 of
    another". That is a SUBSET and the wrong mechanism to generalize from: 86,646 ids alternate
    img1/img2, but a further 13,124 repeat within the SAME slot, total 99,770, with multiplicity up
    to 13 — not a pairwise phenomenon. The numbers above are the measured ones.

THE FIX: EXACT KEY IN THE META, ROW-LEVEL DEDUP IN THE BRIDGE. NOT exclusion here.
----------------------------------------------------------------------------------
No perceptual/content hash is needed — the physical identity is already known exactly and for free:
seq `pano_id` is `{img1_id}_{img2_id}`, so img1's physical id is partA and img2's is partB. Every
emitted meta.json therefore carries `mapillary_image_id_img1/_img2` (the exact key) and
`dup_group_size_img1/_img2` (how many frames in the gated corpus reference that physical image).
A one-line groupby on that key collapses the duplicates exactly.

Dedup is NOT done here, and that is a correctness requirement, not laziness:

  * SAMPLE-level exclusion is LOSSY. Dropping a sample to kill a duplicate frame also destroys its
    OTHER half, which is usually unique: of the 169,029 identities touching a duplicate group, only
    33,991 have BOTH halves covered elsewhere. Excluding the rest would delete unique physical
    images from v2 — trading a 10% duplicate problem for a data-loss problem.
  * HALF-sample exclusion is IMPOSSIBLE here anyway: extract_7b_embeddings.py decodes
    to_tuple('img1.jpg','img2.jpg','meta.json') and drops any sample missing one, with
    `rows_written == 2 * complete_pairs` as a hard invariant (review C9). A tar cannot carry half a
    sample.
  * The dedup decision needs the EMITTED set, which this script does not know: it runs per
    --drives allow-list and resumes per source tar, so any "canonical copy" it elected could point
    at an identity that is unreachable this run and never gets written — silent loss of the
    physical image. The v2 manifest bridge sees every row that actually exists and can pick a
    canonical among them deterministically (min image_uid within each mapillary_image_id group).

So: the tar layer records identity exactly and reports the count loudly (plan block +
`status/cross_pano_dups.parquet`); the bridge collapses rows. The duplicates are never silent.

SEQUENTIAL IO — ONE FRONT-TO-BACK PASS PER SOURCE TAR
-----------------------------------------------------
Random getmember() on GB-scale USB tars costs ~4.5 s/sample (the apple lane measured 29x from
fixing exactly this). This script copies reproject_fix.py::_apple_collect_group: each source tar is
opened ONCE and streamed header-by-header with incremental next(); wanted members are extracted at
encounter, the scan early-exits once every wanted member has been seen, and a bounded in-memory
buffer (--buf-cap, default 2 GiB) drains completed samples mid-pass so the tar is still read once.
Tars are ordered by (drive priority, tar name) so each drive is read end-to-end. For identities
present on several drives, the copy on the FASTEST allowed drive wins (ties: sorted tar name) —
deterministic, and it keeps work off the spindles when the SSD already has the bytes.

CRASH SAFETY / RESUME (mirrors reproject_fix)
---------------------------------------------
Output shards are written to `.tar.part`, fsync'd, renamed, and the directory fsync'd; the status
parquet is written BEFORE the done ledger, and the done line is written LAST. Resume granularity is
one SOURCE TAR: a tar is done only when every one of its samples is either sitting in a FINALIZED
output shard or permanently dropped. A crash mid-shard re-processes that tar (the orphan .part is
discarded), which can duplicate samples already finalized in an earlier shard — acceptable and
identical to the reproject_fix contract: the v2 bridge dedups on image_uid.

Output: /home/jubooz/landscape_signatures/v2_data/corrected_crops/mapillary_sequence/native/
        corrected-mapillary_sequence-NNNNNN.tar
Members: <sample_key>.img1.jpg, <sample_key>.img2.jpg, <sample_key>.meta.json (extractor
convention; WebDataset groups on the pre-first-dot stem, and sample_key contains no dots).

Usage:
  python reshard_sequence_v2.py --selftest                     # offline fixture test, no real tars
  python reshard_sequence_v2.py --drives ssd --plan-only       # print the plan, touch nothing
  python reshard_sequence_v2.py --drives ssd --pilot 2 --limit 50   # smoke
  python reshard_sequence_v2.py --drives ssd                   # safe lane, OK while apple runs
  python reshard_sequence_v2.py --drives all                   # full run, ONLY after v2run-apple ends
"""
import os, sys, io, json, glob, time, random, argparse, tarfile, hashlib, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Single source of truth for identity + license + QC (never re-implemented here — the image_uid
# hash string must NEVER drift from reproject_fix; _selftest_image_uid pins it).
from reproject_fix import image_uid, LICENSE, crop_qc_flags
# Single source of truth for the camera gate (never re-implemented here — the reshard and the
# lookup/report MUST agree on what "verified perspective" means).
from seq_camera_lookup import (load_lookup, sample_camera, split_pano, CLS_PERSPECTIVE,
                               CLS_NON_PERSPECTIVE, CLS_UNVERIFIED, LOOKUP as CAMERA_LOOKUP)

# ---------------------------------------------------------------- config
REPO = "/home/jubooz/landscape_signatures"
MANIFEST = os.environ.get("RESHARD_MANIFEST", f"{REPO}/graph_pipeline/outputs/manifest.parquet")
OUT_ROOT = os.environ.get("REPROJECT_OUT", f"{REPO}/v2_data/corrected_crops")
SOURCE = "mapillary_sequence"
VARIANT = "native"                  # seq has no FOV variant: it IS the native camera frame
CROP_VERSION = 0                    # see the module docstring + the D16 amendment
SHARD_SIZE = 5000                   # samples per output tar (matches reproject_fix)
BUF_CAP = int(os.environ.get("RESHARD_BUF_CAP", str(2 << 30)))
KNOWN_DIRS = ["/media/jubooz/Data_1", "/media/jubooz/Data_2/Shards",
              "/media/jubooz/EXTERNAL_3", "/media/jubooz/DISK_1/shards"]
V2_UNITS = ["v2run-apple", "v2run-google", "v2run-mapillary_pano"]

_MISSING = object()      # sequential pass reached EOF; member is not in the tar
_CORRUPT = object()      # member unreadable, or the archive died before reaching it
_UNAVAILABLE = object()  # tar unopenable right now (drive gone) -> wait, no attempts bump


def _assert_out_root():
    rp = os.path.realpath(OUT_ROOT)
    if "/graph_pipeline/outputs" in rp:
        raise SystemExit(f"OUT_ROOT {rp} resolves under graph_pipeline/outputs -- refusing (D12).")


# ---------------------------------------------------------------- drives / IO contention
def _is_rotational(path):
    """True if `path` lives on a spinning disk. Conservative: unknown -> True (assume a spindle)."""
    try:
        src = subprocess.run(["findmnt", "-n", "-o", "SOURCE", "--target", path],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dev = os.path.basename(src)
        if not dev:
            return True
        for cand in (dev, dev.rstrip("0123456789"), dev.split("p")[0]):
            p = f"/sys/block/{cand}/queue/rotational"
            if os.path.exists(p):
                with open(p) as f:
                    return f.read().strip() == "1"
    except Exception:
        pass
    return True


def resolve_drives(spec):
    """--drives -> list of existing shard dirs. Aliases: ssd | usb | all. exfat mounts are
    CASE-INSENSITIVE (Data_2/Shards and Data_2/shards are the SAME dir) — dedup by realpath, or the
    plan double-counts every tar on that drive."""
    known = [d for d in KNOWN_DIRS if os.path.isdir(d)]
    if spec in ("all", "ssd", "usb"):
        if spec == "all":
            dirs = known
        else:
            want_rot = (spec == "usb")
            dirs = [d for d in known if _is_rotational(d) == want_rot]
    else:
        dirs = []
        for d in [x.strip() for x in spec.split(",") if x.strip()]:
            if not os.path.isdir(d):
                raise SystemExit(f"--drives: {d!r} is not a directory (is the drive mounted?)")
            dirs.append(d)
    seen, out = set(), []
    for d in dirs:
        rp = os.path.realpath(d)
        if rp in seen:
            continue
        seen.add(rp)
        out.append(d)
    if not out:
        raise SystemExit(f"--drives {spec!r} resolved to no existing directory.")
    return out


def active_v2_units():
    out = []
    for u in V2_UNITS:
        try:
            r = subprocess.run(["systemctl", "--user", "is-active", f"{u}.service"],
                               capture_output=True, text=True, timeout=10)
            if r.stdout.strip() == "active":
                out.append(u)
        except Exception:
            pass
    return out


def assert_io_safe(dirs, force):
    """The apple lane is streaming the same USB spindles. Refuse to interleave a second sequential
    reader on a ROTATIONAL drive while a v2run-* unit is live (that is the 29x seek-thrash)."""
    rot = [d for d in dirs if _is_rotational(d)]
    units = active_v2_units()
    if rot and units and not force:
        raise SystemExit(
            f"[io] REFUSING: {units} active while the allow-list includes rotational drive(s) "
            f"{rot}.\n"
            f"      Two sequential readers on one spindle = the 29x seek thrash the apple lane "
            f"was fixed for.\n"
            f"      Run `--drives ssd` now (NVMe only, ~39.8% of seq, apple reaches it last), or "
            f"wait for v2run-apple to finish and then `--drives all`.\n"
            f"      --force-io-contention overrides (you must mean it).")
    if rot and units and force:
        print(f"[io] WARNING: --force-io-contention with {units} active on {rot} — expect heavy "
              f"seek contention.", flush=True)


def drive_rank(dirs):
    """Priority for choosing among duplicate copies + for read order: SSDs first, then the given
    order. Keeps work off the spindles when the SSD already holds the bytes."""
    return {d: (1 if _is_rotational(d) else 0, i) for i, d in enumerate(dirs)}


# ---------------------------------------------------------------- plan
def tar_index(dirs):
    """basename -> chosen path. A basename present on several mounts resolves to the highest
    priority (fastest) one."""
    rank = drive_rank(dirs)
    idx = {}
    for d in dirs:
        for t in glob.glob(f"{d}/dataset-*.tar"):
            b = os.path.basename(t)
            if b not in idx or rank[d] < rank[os.path.dirname(idx[b])]:
                idx[b] = t
    return idx


def gate_samples(ident, lut, fisheye="exclude", null="exclude"):
    """Apply the camera gate to one row-per-identity frame. Returns (kept, excluded, counts).

    `ident` must carry a `pano_id` column. Adds camera_type/make/model/camera_class to BOTH the kept
    and excluded frames — meta.json carries them under EVERY policy (they are an s11b nuisance
    column + a registered G1-G5 covariate regardless of what we exclude).

    Policy:
      fisheye=exclude (default) -> camera_class == non_perspective is dropped
      fisheye=badge             -> kept, meta gains is_fisheye + camera_type
      null=exclude    (default) -> camera_class == unverified is dropped
      null=keep                 -> kept, meta records camera_type=None + camera_verified=False
    """
    cam = pd.DataFrame([sample_camera(p, lut) for p in ident.pano_id.astype(str)],
                       index=ident.index)
    out = ident.copy()
    for c in ("camera_type", "make", "model", "reason"):
        out[c] = cam[c]
    out["camera_class"] = cam["cls"]
    drop_np = (out.camera_class == CLS_NON_PERSPECTIVE) & (fisheye == "exclude")
    drop_un = (out.camera_class == CLS_UNVERIFIED) & (null == "exclude")
    dropped = drop_np | drop_un
    counts = {
        "gate_perspective": int((out.camera_class == CLS_PERSPECTIVE).sum()),
        "gate_non_perspective": int((out.camera_class == CLS_NON_PERSPECTIVE).sum()),
        "gate_unverified": int((out.camera_class == CLS_UNVERIFIED).sum()),
        "gate_excluded_non_perspective": int(drop_np.sum()),
        "gate_excluded_unverified": int(drop_un.sum()),
        "gate_excluded_total": int(dropped.sum()),
    }
    return out[~dropped].copy(), out[dropped].copy(), counts


def cross_pano_dup_index(panos):
    """physical Mapillary image id -> how many emitted frames reference it.

    seq pano_id is '{img1_id}_{img2_id}', so img1's physical image is partA and img2's is partB
    (verified: all 494,270 seq pano_ids split into two numeric live ids). The pairing slides, so one
    physical image can be referenced by up to 13 frames under distinct pano_ids. This is the exact
    key — no perceptual hash, no pixel comparison.

    `panos` MUST be the full gated identity universe from the manifest, NOT this run's --drives
    subset: the count rides into meta.json, so it has to be identical whether the lane runs
    `--drives ssd` today or `--drives all` tomorrow.
    """
    c = Counter()
    for p in panos:
        a, b = split_pano(p)
        if a is not None:
            c[a] += 1
            c[b] += 1
    return c


def build_plan(dirs, emit="dedup", done=None, lut=None, fisheye="exclude", null="exclude"):
    """Authoritative seq selection from the canonical manifest (NEVER guessed from key names),
    gated on Graph-API camera_type (see gate_samples / the CAMERA GATE section of the docstring).

    Returns (groups, stats, excluded) where groups = [(tar_basename, tar_path, [sample, ...])]
    ordered by (drive priority, tar name), each sample = dict(pano_id, suffix, sample_key, lat, lon,
    is_ugc, capture_date, camera_type, make, model, camera_class, members). Identities are deduped
    to one physical copy (emit='dedup'). `excluded` is the gate's audit log (one row per excluded
    identity, with the reason) — written to status/excluded_camera.parquet by the run.

    Copy preference, in order:
      (0) a copy in an ALREADY-DONE source tar — this makes widening --drives IDEMPOTENT. Without
          it, `--drives ssd` today then `--drives all` tomorrow would re-pick a duplicate's copy on
          a newly-allowed faster drive, re-read that tar and emit the identity a second time.
      (1) the fastest allowed drive (SSD before spindle) — keeps work off the USB disks.
      (2) sorted tar name, then sample_key — fully deterministic.
    """
    done = done or {}
    cols = ["source", "embedding_file", "sample_key", "image_type", "pano_id", "suffix",
            "lat", "lon", "is_ugc", "capture_date"]
    m = pd.read_parquet(MANIFEST, columns=cols)
    seq = m[m.source == SOURCE].copy()                       # (1) authoritative: source column
    stats = {"manifest_rows_total": int(len(m)), "seq_rows": int(len(seq))}
    seq["tar"] = seq.embedding_file.str.replace(".pt", ".tar", regex=False)

    idx = tar_index(dirs)
    rank = drive_rank(dirs)
    seq["path"] = seq.tar.map(idx)
    visible = seq[seq.path.notna()].copy()
    stats["seq_rows_visible"] = int(len(visible))
    stats["seq_tars_needed"] = int(seq.tar.nunique())
    stats["seq_tars_visible"] = int(visible.tar.nunique())

    # one row per (identity, physical copy)
    copies = visible.drop_duplicates(["pano_id", "suffix", "tar"]).copy()
    copies["_done"] = copies.tar.map(lambda t: 0 if VARIANT in done.get(t, set()) else 1)
    copies["_rot"] = copies.path.map(lambda p: rank.get(os.path.dirname(p), (9, 9))[0])
    copies["_ord"] = copies.path.map(lambda p: rank.get(os.path.dirname(p), (9, 9))[1])
    copies = copies.sort_values(["pano_id", "suffix", "_done", "_rot", "_ord", "tar", "sample_key"])
    if emit == "dedup":
        chosen = copies.drop_duplicates(["pano_id", "suffix"])   # done > fastest > deterministic
    else:
        chosen = copies                                          # literal v1 row-count reproduction
    stats["identities_total"] = int(visible.drop_duplicates(["pano_id", "suffix"]).shape[0])
    stats["identities_pre_gate"] = int(len(chosen))

    # ---- CAMERA GATE (2026-07-15). Applied post-dedup: camera is a property of pano_id, so every
    # physical copy of an identity shares it — gating the chosen copy is equivalent and cheaper.
    # Identities are gated BEFORE any tar is opened: an excluded frame is never read, never copied,
    # never written. A tar whose samples are ALL excluded is simply never queued.
    lut = {} if lut is None else lut
    cov = float(chosen.pano_id.astype(str).map(
        lambda p: all(i in lut for i in split_pano(p) if i is not None)).mean()) if len(chosen) else 1.0
    stats["camera_lookup_coverage_pct"] = round(cov * 100, 3)
    chosen, excluded, gc = gate_samples(chosen, lut, fisheye=fisheye, null=null)
    stats.update(gc)
    stats["samples_chosen"] = int(len(chosen))
    stats["images_out"] = int(len(chosen) * 2)

    # identities with no copy on an allowed+visible drive: early-skip (no record, no done) —
    # same semantics as the apple lane's `waiting`.
    all_ident = seq.drop_duplicates(["pano_id", "suffix"]).shape[0]
    stats["identities_unreachable"] = int(all_ident - stats["identities_total"])

    # ---- CROSS-PANO EXACT DUPLICATES (see the docstring section). Counted over the FULL gated
    # manifest universe — NOT `chosen` — so dup_group_size is identical under --drives ssd and
    # --drives all. Recorded per frame; NOT excluded here (sample-level exclusion is lossy and the
    # canonical copy can only be picked once the emitted set is known — that is the bridge's job).
    universe = seq.drop_duplicates(["pano_id", "suffix"])
    if lut:
        universe, _u_excl, _ = gate_samples(universe, lut, fisheye=fisheye, null=null)
    dup = cross_pano_dup_index(universe.pano_id.astype(str))
    n_frames = sum(dup.values())
    stats["dup_frames_total"] = int(n_frames)
    stats["dup_physical_images"] = int(len(dup))
    stats["dup_redundant_frames"] = int(n_frames - len(dup))
    stats["dup_ids_multi_referenced"] = int(sum(1 for v in dup.values() if v > 1))
    stats["dup_redundant_pct"] = round(100.0 * (n_frames - len(dup)) / max(n_frames, 1), 3)

    groups = defaultdict(list)
    for r in chosen.itertuples(index=False):
        mid1, mid2 = split_pano(str(r.pano_id))
        groups[r.tar].append({
            "pano_id": str(r.pano_id), "suffix": str(r.suffix), "sample_key": str(r.sample_key),
            "lat": float(r.lat), "lon": float(r.lon),
            "is_ugc": (bool(r.is_ugc) if pd.notna(r.is_ugc) else None),
            "capture_date": (str(r.capture_date) if pd.notna(r.capture_date) else None),
            "camera_type": (None if pd.isna(r.camera_type) else str(r.camera_type)),
            "make": (None if pd.isna(r.make) else str(r.make)),
            "model": (None if pd.isna(r.model) else str(r.model)),
            "camera_class": str(r.camera_class),
            "mapillary_image_id_img1": mid1, "mapillary_image_id_img2": mid2,
            "dup_group_size_img1": int(dup.get(mid1, 1)) if mid1 else None,
            "dup_group_size_img2": int(dup.get(mid2, 1)) if mid2 else None,
            "members": [f"{r.sample_key}.img1.jpg", f"{r.sample_key}.img2.jpg"],
        })
    ordered = []
    for tn in sorted(groups, key=lambda t: (rank.get(os.path.dirname(idx[t]), (9, 9)), t)):
        ordered.append((tn, idx[tn], sorted(groups[tn], key=lambda s: s["sample_key"])))
    return ordered, stats, excluded


# ---------------------------------------------------------------- meta
def build_meta(sample, source_tar):
    """One sample's meta.json — SAME identity contract as reproject_fix.build_meta, with the seq
    generation pinned (crop_version=0 / fov=native) and the verbatim-copy provenance recorded.
    image_uid is imported from reproject_fix; the hash string is never re-implemented here.

    CAMERA FIELDS ARE UNCONDITIONAL (2026-07-15). camera_type/make/model ride on EVERY emitted
    frame under EVERY policy — they are needed as an s11b nuisance column and a registered G1-G5
    covariate whether or not we exclude anything. `camera_verified` is the load-bearing one: it says
    whether the provider DECLARED this camera rectilinear. Under --fisheye badge, `is_fisheye`
    marks the frames that would have been excluded, so a badged corpus is still filterable
    downstream by a single boolean.

    NOTE `clean_native` no longer means "assumed clean" — it means "no crop logic was applied".
    Geometry is now reported by camera_verified/camera_type, NOT inferred from the word "native":
    a GoPro HERO7 shoots a native FISHEYE frame. That conflation is what amendment 6 caught.
    """
    pid, sfx = sample["pano_id"], sample["suffix"]
    cls = sample.get("camera_class", CLS_UNVERIFIED)
    return {
        "pano_id": pid, "provider": SOURCE, "suffix": sfx,
        "crop_version": CROP_VERSION, "resolve": "native_verbatim",
        "license": LICENSE.get(SOURCE, "unknown"),
        "is_ugc": sample["is_ugc"], "capture_date": sample["capture_date"],
        "lat": sample["lat"], "lon": sample["lon"],
        "fov_variant": VARIANT, "fov_deg": None,
        "clean_native": True, "reprojection": "none",
        # --- camera gate (Graph API ground truth; a declaration about the camera MODEL, not a
        #     measurement of the delivered pixels — see the CAMERA GATE docstring section)
        "camera_type": sample.get("camera_type"),
        "camera_make": sample.get("make"),
        "camera_model": sample.get("model"),
        "camera_class": cls,
        "camera_verified": bool(cls == CLS_PERSPECTIVE),
        "is_fisheye": bool(cls == CLS_NON_PERSPECTIVE),
        "camera_source": "mapillary_graph_api",
        # --- cross-pano exact-duplicate key (see the CROSS-PANO EXACT DUPLICATES docstring
        #     section). The pairing slides, so image_uid (keyed on pano_id) does NOT collapse the
        #     10.44% of frames that are the SAME physical Mapillary image under another pano_id.
        #     This is the exact physical key — partA of pano_id for img1, partB for img2 — and the
        #     v2 manifest bridge MUST dedup rows on it (min image_uid per group) or the corpus
        #     carries duplicate points that inflate density/chaining/n_eff (O12).
        #     dup_group_size == 1 means unique; > 1 means N frames share these exact pixels.
        "mapillary_image_id_img1": sample.get("mapillary_image_id_img1"),
        "mapillary_image_id_img2": sample.get("mapillary_image_id_img2"),
        "dup_group_size_img1": sample.get("dup_group_size_img1"),
        "dup_group_size_img2": sample.get("dup_group_size_img2"),
        "source_tar": source_tar, "source_sample_key": sample["sample_key"],
        "image_uid_img1": image_uid(SOURCE, pid, sfx, "img1", VARIANT, crop_version=CROP_VERSION),
        "image_uid_img2": image_uid(SOURCE, pid, sfx, "img2", VARIANT, crop_version=CROP_VERSION),
    }


def qc_and_digest(data, do_qc, do_sha1):
    """Sanity flags + digest of the COPIED bytes. Decodes a DCT-scaled 64x64 thumbnail (draft mode)
    for the flags — read-only; the emitted bytes are never touched."""
    flags, sha, size = [], None, None
    if do_qc:
        try:
            im = Image.open(io.BytesIO(data))
            size = list(im.size)
            im.draft("L", (64, 64))
            flags = crop_qc_flags(np.asarray(im.convert("L")))
        except Exception:
            flags = ["undecodable"]
    if do_sha1:
        sha = hashlib.sha1(data).hexdigest()
    return flags, sha, size


# ---------------------------------------------------------------- ledger (per source tar)
class TarLedger:
    """Owns done_tars.txt (append-only), status/status-*.parquet and status/attempts.json.
    Invariants (mirrors reproject_fix.SourceLedger): errors NEVER enter done; a source tar enters
    done only once every one of its samples is in a FINALIZED output shard or permanently dropped;
    status rows are written BEFORE the done line."""

    def __init__(self, out_root=None, max_attempts=3):
        root = out_root or OUT_ROOT
        self.dir = f"{root}/{SOURCE}"
        os.makedirs(f"{self.dir}/status", exist_ok=True)
        self.done_path = f"{self.dir}/done_tars.txt"
        self.attempts_path = f"{self.dir}/status/attempts.json"
        self.attempts = {}
        if os.path.exists(self.attempts_path):
            try:
                with open(self.attempts_path) as f:
                    self.attempts = json.load(f)
            except Exception:
                self.attempts = {}
        self.max_attempts = max_attempts
        self.pending = {}                 # tar -> {"need": n, "seen": n, "records": [...]}
        self.buf, self.done_buf = [], []
        ex = glob.glob(f"{self.dir}/status/status-*.parquet")
        self.chunk = 1 + max([int(os.path.basename(p).split("-")[1].split(".")[0]) for p in ex],
                             default=-1)
        self._err_since_save = 0

    def expect(self, tar, n):
        self.pending[tar] = {"need": n, "seen": 0, "records": []}

    def _bump(self, tar, n, records=()):
        p = self.pending.get(tar)
        if p is None:
            return
        p["seen"] += n
        p["records"].extend(records)
        if p["seen"] >= p["need"]:
            self.buf.extend(p["records"])
            self.done_buf.append(tar)
            self.attempts.pop(tar, None)
            del self.pending[tar]
            self._write()

    def samples_flushed(self, counts, records_by_tar):
        """Called by the writer AFTER an output shard is finalized on disk."""
        for tar, n in counts.items():
            self._bump(tar, n, records_by_tar.get(tar, []))

    def record_drop(self, tar, record):
        """A sample that can never be copied (missing/corrupt member): status row now, counts
        toward the tar's completion immediately."""
        self._bump(tar, 1, [record])

    def record_error(self, tar, why=None):
        """Transient tar-level failure: bump attempts, NO done entry -> retried next run.
        Permanent once attempts >= max_attempts. Returns 'transient' | 'permanent'."""
        n = self.attempts.get(tar, 0) + 1
        self.attempts[tar] = n
        self._err_since_save += 1
        if self._err_since_save >= 25:
            self._save_attempts()
        if n >= self.max_attempts:
            rec = {"source_tar": tar, "source": SOURCE, "resolve": "dropped_error_permanent",
                   "attempts": n}
            if why:
                rec["last_error"] = str(why)[:200]
            self.pending.pop(tar, None)
            self.buf.append(rec)
            self.done_buf.append(tar)
            self.attempts.pop(tar, None)
            self._write()
            return "permanent"
        self.pending.pop(tar, None)
        return "transient"

    def _write(self):
        if not self.done_buf and not self.buf:
            return
        if self.buf:
            pd.DataFrame(self.buf).to_parquet(f"{self.dir}/status/status-{self.chunk:06d}.parquet")
            self.chunk += 1
            self.buf = []
        if self.done_buf:                                  # done line LAST
            with open(self.done_path, "a") as f:
                for tar in self.done_buf:
                    f.write(f"{tar}|{VARIANT}\n")
                f.flush()
                os.fsync(f.fileno())
            self.done_buf = []

    def _save_attempts(self):
        tmp = self.attempts_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.attempts, f)
        os.replace(tmp, self.attempts_path)
        self._err_since_save = 0

    def close(self):
        self._write()
        self._save_attempts()


def policy_guard(policy, out_root=None, force=False):
    """Pin the gate policy to the LANE, and refuse to change it mid-corpus.

    WHY THIS IS NOT OPTIONAL: resume granularity is the source tar. Run `--fisheye exclude` today
    and `--fisheye badge` tomorrow and the tars finished today stay done — their fisheye samples are
    never revisited — while tomorrow's tars emit theirs. The result is a corpus that is PARTIALLY
    gated with no record of where, which is worse than either policy honestly applied. So the first
    run writes gate_policy.json and every later run must match it (or --force-policy-change, which
    you must mean: the lane then needs a wipe or a documented split).
    """
    root = out_root or OUT_ROOT
    p = f"{root}/{SOURCE}/gate_policy.json"
    if os.path.exists(p):
        with open(p) as f:
            prev = json.load(f)
        diff = {k: (prev.get(k), policy.get(k)) for k in set(prev) | set(policy)
                if k not in ("written_at",) and prev.get(k) != policy.get(k)}
        if diff and not force:
            raise SystemExit(
                f"[gate] REFUSING: this lane was started under a DIFFERENT gate policy.\n"
                f"       {p}\n"
                f"       changed: {diff}\n"
                f"       Resume granularity is the source tar, so mixing policies silently yields a\n"
                f"       PARTIALLY-gated corpus (done tars keep the old policy forever).\n"
                f"       Either re-run with the recorded policy, or wipe the lane and start over.\n"
                f"       --force-policy-change overrides (the lane then needs a documented split).")
        if diff:
            print(f"[gate] WARNING: --force-policy-change: {diff} — this lane is now MIXED-POLICY.",
                  flush=True)
            return
        return
    os.makedirs(f"{root}/{SOURCE}", exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump({**policy, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)
    os.replace(tmp, p)
    print(f"[gate] policy pinned -> {p}: {policy}", flush=True)


def write_exclusion_log(excluded, policy, out_root=None):
    """The gate's audit trail: one row per identity the gate removed, with its reason. A removed
    frame is a COMPOSITION CHANGE, so it is recorded in the lane (not merely printed) and the count
    must be reported alongside the v2 seq row count."""
    if excluded is None or not len(excluded):
        return None
    root = out_root or OUT_ROOT
    d = f"{root}/{SOURCE}/status"
    os.makedirs(d, exist_ok=True)
    p = f"{d}/excluded_camera.parquet"
    cols = [c for c in ("pano_id", "suffix", "sample_key", "tar", "camera_type", "make", "model",
                        "camera_class", "reason") if c in excluded.columns]
    out = excluded[cols].copy()
    out["policy_fisheye"] = policy["fisheye"]
    out["policy_null"] = policy["null"]
    out.to_parquet(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    return p


def write_dup_log(groups, out_root=None):
    """The cross-pano duplicate audit trail: one row per emitted frame that shares its physical
    Mapillary image with another frame. This is what makes the ~10% duplication a REPORTED
    composition fact instead of a silent one, and it is the bridge's dedup input.

    One row per FRAME (not per group) so the bridge can join it straight onto the v2 manifest by
    (sample_key, image_type) and collapse on mapillary_image_id.
    """
    root = out_root or OUT_ROOT
    d = f"{root}/{SOURCE}/status"
    os.makedirs(d, exist_ok=True)
    p = f"{d}/cross_pano_dups.parquet"
    rows = []
    for tn, _tp, samples in groups:
        for s in samples:
            for tag in ("img1", "img2"):
                n = s.get(f"dup_group_size_{tag}")
                if n and n > 1:
                    rows.append({
                        "mapillary_image_id": s.get(f"mapillary_image_id_{tag}"),
                        "pano_id": s["pano_id"], "suffix": s["suffix"],
                        "sample_key": s["sample_key"], "image_type": tag,
                        "source_tar": tn, "dup_group_size": int(n),
                        "image_uid": image_uid(SOURCE, s["pano_id"], s["suffix"], tag, VARIANT,
                                               crop_version=CROP_VERSION),
                    })
    if not rows:
        return None, 0
    out = pd.DataFrame(rows)
    out.to_parquet(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    return p, len(out)


def load_done(out_root=None):
    """tar basename -> set of variants finalized. Line format '<tar>|native'."""
    root = out_root or OUT_ROOT
    p = f"{root}/{SOURCE}/done_tars.txt"
    done = defaultdict(set)
    if not os.path.exists(p):
        return done
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tar, _, v = line.partition("|")
            done[tar].add(v or VARIANT)
    return done


# ---------------------------------------------------------------- output writer (crash-safe)
class ShardWriter:
    """Tar writer for the mapillary_sequence/native lane. Members are written in
    (img1, img2, meta) order per sample and consecutively — WebDataset requires a sample's members
    to be adjacent. NOT concurrency-safe: single caller only."""

    def __init__(self, ledger, out_root=None, shard_size=SHARD_SIZE, shard_start=0):
        # out_root overrides ONLY the output tar dir (not the ledger, which the caller keeps at
        # OUT_ROOT so a USB run still skips the SSD-done source tars). shard_start floors the shard
        # index so a run staged into an EMPTY dir does not restart at 000000 and collide, after
        # undistort, with tars already released into native/ (2026-07-16, USB-seq staging).
        root = out_root or OUT_ROOT
        self.dir = f"{root}/{SOURCE}/{VARIANT}"
        os.makedirs(self.dir, exist_ok=True)
        self.ledger, self.shard_size, self.shard_start = ledger, shard_size, shard_start
        self._discard_orphan_parts()
        self.shard_idx = self._resume_shard_idx()
        self.count, self.tf, self._fobj = 0, None, None
        self.owed = Counter()
        self.records = defaultdict(list)
        self.qc_imgs = self.qc_flagged = self.written = 0

    def _resume_shard_idx(self):
        ex = sorted(glob.glob(f"{self.dir}/corrected-{SOURCE}-*.tar"))
        nxt = (int(os.path.basename(ex[-1]).split("-")[-1].split(".")[0]) + 1) if ex else 0
        return max(nxt, self.shard_start)

    def _discard_orphan_parts(self):
        for p in glob.glob(f"{self.dir}/corrected-{SOURCE}-*.tar.part"):
            try:
                os.remove(p)                                # never finalized -> never done
                print(f"[resume] discarded orphan {os.path.basename(p)}", flush=True)
            except OSError:
                pass


    def _open(self):
        self._path = f"{self.dir}/corrected-{SOURCE}-{self.shard_idx:06d}.tar.part"
        self._fobj = open(self._path, "wb")
        self.tf = tarfile.open(fileobj=self._fobj, mode="w")

    def add_sample(self, tar, sample_key, img1, img2, meta, record):
        """img1/img2: the VERBATIM source JPEG bytes. They are written unmodified."""
        if self.tf is None:
            self._open()
        for tag, data in (("img1", img1), ("img2", img2)):
            ti = tarfile.TarInfo(f"{sample_key}.{tag}.jpg")
            ti.size = len(data)
            self.tf.addfile(ti, io.BytesIO(data))           # <-- byte-for-byte, no re-encode
        mb = json.dumps(meta).encode()
        ti = tarfile.TarInfo(f"{sample_key}.meta.json")
        ti.size = len(mb)
        self.tf.addfile(ti, io.BytesIO(mb))
        self.owed[tar] += 1
        self.records[tar].append(record)
        self.written += 1
        self.count += 1
        if self.count >= self.shard_size:
            self.flush()

    def flush(self):
        if self.tf is None:
            return
        self.tf.close()                                     # tar terminator (ext fileobj stays open)
        self._fobj.flush()
        os.fsync(self._fobj.fileno())                       # durability BEFORE finalize
        self._fobj.close()
        os.rename(self._path, self._path[:-5])
        dfd = os.open(self.dir, os.O_DIRECTORY)             # persist the rename itself
        os.fsync(dfd)
        os.close(dfd)
        self.tf = self._fobj = None
        self.shard_idx += 1
        self.count = 0
        owed, recs = self.owed, self.records
        self.owed, self.records = Counter(), defaultdict(list)
        self.ledger.samples_flushed(owed, recs)             # status THEN done
    def close(self):
        self.flush()

    def qc_report(self):
        rate = (self.qc_flagged / self.qc_imgs) if self.qc_imgs else 0.0
        print(f"[{SOURCE}/{VARIANT}] wrote {self.written} samples; qc {self.qc_flagged}/"
              f"{self.qc_imgs} crops flagged ({rate:.3%})", flush=True)


# ---------------------------------------------------------------- sequential collector
def collect_group(tar_path, samples, process_ready, buf_cap=None):
    """Satisfy one source tar's member reads with ONE sequential pass (copied from
    reproject_fix._apple_collect_group; see that docstring for the memory-bound rationale).

    samples: [sample_dict] in processing order, each with 'members'. The tar is streamed
    front-to-back with incremental next(); wanted members are extracted at encounter (never a
    getmember() header rescan) and the scan early-exits once every wanted member is seen. Each
    sample is processed EXACTLY once via process_ready(sample, lookup) where
    lookup(name) -> bytes | _MISSING | _CORRUPT | _UNAVAILABLE.

    Returns True if process_ready asked to stop (--limit), else False.
    """
    if buf_cap is None:
        buf_cap = BUF_CAP
    want = Counter()
    for s in samples:
        for nm in s["members"]:
            want[nm] += 1
    buf, state, processed = {}, {"bytes": 0, "stop": False}, set()

    def _lookup(nm):
        return buf.get(nm, _CORRUPT)

    def _drain(final):
        for i, s in enumerate(samples):
            if state["stop"]:
                return
            if i in processed:
                continue
            if not final and not all(nm in buf for nm in s["members"]):
                continue
            if process_ready(s, _lookup) is False:
                state["stop"] = True
                return
            processed.add(i)
            for nm in s["members"]:
                want[nm] -= 1
                if want[nm] == 0:
                    v = buf.pop(nm, None)
                    if isinstance(v, (bytes, bytearray)):
                        state["bytes"] -= len(v)

    remaining = set(want)
    try:
        tf = tarfile.open(tar_path)
    except Exception:                                       # drive gone since the index scan
        for nm in remaining:
            buf[nm] = _UNAVAILABLE
        _drain(final=True)
        return state["stop"]
    aborted = False
    try:
        it = iter(tf)                                       # header-by-header, file order
        while remaining and not state["stop"]:
            try:
                m = next(it)
            except StopIteration:
                break
            except Exception:                               # truncated/corrupt archive mid-stream
                aborted = True
                break
            nm = m.name
            if nm not in remaining:
                continue                                    # google/apple/bing members: skipped
            remaining.discard(nm)
            try:
                f = tf.extractfile(m)
                data = f.read() if f is not None else None
            except Exception:
                data = None
            if data is None:
                buf[nm] = _CORRUPT
            else:
                buf[nm] = data
                state["bytes"] += len(data)
            if state["bytes"] > buf_cap:
                _drain(final=False)
    finally:
        try:
            tf.close()
        except Exception:
            pass
    for nm in remaining:                                    # never reached in the stream
        buf[nm] = _CORRUPT if aborted else _MISSING
    _drain(final=True)
    return state["stop"]


# ---------------------------------------------------------------- run
def run(groups, args, ledger, writer):
    t0 = time.time()
    tot = {"ok": 0, "drop": 0, "tars": 0}
    stop = {"v": False}

    for tn, tpath, samples in groups:
        if stop["v"]:
            break
        ledger.expect(tn, len(samples))

        def process_ready(s, lookup, _tn=tn, _tp=tpath):
            if args.limit and tot["ok"] >= args.limit:
                return False
            m1, m2 = (lookup(nm) for nm in s["members"])
            bad = None
            for v in (m1, m2):
                if v is _UNAVAILABLE:
                    bad = "tar_unavailable"
                elif v is _MISSING and bad is None:
                    bad = "member_missing"
                elif not isinstance(v, (bytes, bytearray)) and bad is None:
                    bad = "member_corrupt"
            if bad == "tar_unavailable":
                return None                                 # leave un-done: wait for the drive
            if bad:
                ledger.record_drop(_tn, {"source_tar": _tn, "source": SOURCE,
                                         "pano_id": s["pano_id"], "sample_key": s["sample_key"],
                                         "resolve": f"dropped_{bad}"})
                tot["drop"] += 1
                return None
            meta = build_meta(s, _tn)
            rec = {"source_tar": _tn, "source": SOURCE, "pano_id": s["pano_id"],
                   "sample_key": s["sample_key"], "resolve": "native_verbatim",
                   "image_uid_img1": meta["image_uid_img1"],
                   "image_uid_img2": meta["image_uid_img2"],
                   "bytes": len(m1) + len(m2)}
            qc = {}
            for tag, data in (("img1", m1), ("img2", m2)):
                flags, sha, size = qc_and_digest(data, args.qc, args.sha1)
                writer.qc_imgs += 1
                if flags:
                    writer.qc_flagged += 1
                    qc[tag] = flags
                if sha:
                    meta[f"source_sha1_{tag}"] = sha
                if size:
                    meta[f"source_size_{tag}"] = size
            if qc:
                meta["qc_flags"] = qc
                rec["qc_fail"] = 1
            writer.add_sample(_tn, s["sample_key"], m1, m2, meta, rec)
            tot["ok"] += 1
            return None

        try:
            if collect_group(tpath, samples, process_ready, args.buf_cap):
                stop["v"] = True
        except Exception as e:
            print(f"[warn] {tn}: {e}", flush=True)
            ledger.record_error(tn, e)
            continue
        tot["tars"] += 1
        if tot["tars"] % 25 == 0:
            el = time.time() - t0
            print(f"[{SOURCE}] {tot['tars']} tars, {tot['ok']} samples "
                  f"({tot['ok'] * 2} images), {tot['drop']} dropped, {el / 60:.1f} min "
                  f"({tot['ok'] / max(el, 1e-9):.1f} samp/s)", flush=True)

    writer.close()                                          # finalize the tail shard -> tars done
    ledger.close()
    print(f"[{SOURCE}] DONE: {tot['tars']} tars, {tot['ok']} samples ({tot['ok'] * 2} images), "
          f"{tot['drop']} dropped in {(time.time() - t0) / 60:.1f} min", flush=True)
    writer.qc_report()
    return tot


# ---------------------------------------------------------------- selftest
def _selftest_image_uid():
    """The image_uid hash string must NEVER drift from reproject_fix (identity is the only v2 join
    key). Pinned digests, computed from the reproject_fix implementation on 2026-07-15."""
    got = image_uid(SOURCE, "PANO", "seq", "img1", VARIANT, crop_version=0)
    assert got == "297f089d6c1000ec4112d452af8fa8930d84061c", f"image_uid DRIFTED: {got}"
    assert image_uid("mapillary_sequence", "PANO", "seq", "img1", "native") != got, \
        "crop_version must participate in image_uid"
    print("  [ok] image_uid pinned + crop_version participates")


def _mk_jpeg(seed, size=(64, 48)):
    rnd = np.random.RandomState(seed)
    im = Image.fromarray(rnd.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=93)
    return b.getvalue()


def selftest():
    """Offline multi-tar fixture: seq-only selection, the CAMERA GATE (both policies), VERBATIM
    bytes, ONE sequential pass per tar, meta/image_uid correctness, dedup, resume. Touches NO real
    tar, NO real output root, and NO API."""
    import tempfile, shutil
    global MANIFEST, OUT_ROOT, KNOWN_DIRS
    tmp = tempfile.mkdtemp(prefix="reshard_selftest_")
    ok = True
    try:
        print("[selftest] fixture:", tmp)
        _selftest_image_uid()

        shards = f"{tmp}/shards"          # stands in for a spindle
        shards2 = f"{tmp}/shards2"        # stands in for the second drive
        os.makedirs(shards)
        os.makedirs(shards2)
        rows, truth = [], {}

        def add_row(tar, source, pano, key, itype, lat, lon):
            rows.append({"source": source, "embedding_file": tar.replace(".tar", ".pt"),
                         "sample_key": key, "image_type": itype, "pano_id": pano, "suffix": "seq",
                         "lat": lat, "lon": lon, "is_ugc": True, "capture_date": "2021-06-01"})

        # 3 tars. seq identities (pano_id = '{img1_id}_{img2_id}', as in the real manifest):
        #   A 11_12  perspective  -- in tar0 AND tar2 (duplicate identity)
        #   B 21_22  FISHEYE      -- tar0   -> excluded by default, badged under --fisheye badge
        #   C 31_32  null         -- tar1   -> excluded by default, kept under --null keep
        #   D 41_42  perspective  -- tar1   -> keeps tar1 in the plan under the default policy
        #   E 51_52  half-ABSENT from the lookup -> unverified (tests the id-missing path)
        # Plus google/apple/bing noise that must NEVER be copied.
        plan = {
            "dataset-unified-000000.tar": [("mapillary_sequence", "11_12", "unified_11_12_seq"),
                                           ("google", "G1", "unified_G1_0_180"),
                                           ("mapillary_sequence", "21_22", "unified_21_22_seq"),
                                           ("apple", "P1", "unified_P1_face0_face2")],
            "dataset-unified-000001.tar": [("bing", "X1", "unified_X1_0_180"),
                                           ("mapillary_sequence", "31_32", "fill_31_32_seq"),
                                           ("mapillary_sequence", "41_42", "unified_41_42_seq"),
                                           ("mapillary_sequence", "51_52", "unified_51_52_seq")],
            "dataset-unified-000002.tar": [("mapillary_sequence", "11_12", "fill_11_12_seq")],
        }
        # tar2 lives on the SECOND drive (it holds only the duplicate copy of identity A)
        home = {"dataset-unified-000000.tar": shards, "dataset-unified-000001.tar": shards,
                "dataset-unified-000002.tar": shards2}
        sd = 0
        for tn, items in plan.items():
            with tarfile.open(f"{home[tn]}/{tn}", "w") as tf:
                for source, pano, key in items:
                    for itype in ("img1", "img2"):
                        sd += 1
                        data = _mk_jpeg(sd)
                        if source == "mapillary_sequence":
                            truth.setdefault((pano, itype), {})[tn] = data
                        ti = tarfile.TarInfo(f"{key}.{itype}.jpg")
                        ti.size = len(data)
                        tf.addfile(ti, io.BytesIO(data))
                    for source2, pano2, key2 in [(source, pano, key)]:
                        mb = json.dumps({"pano_id": pano2}).encode()
                        ti = tarfile.TarInfo(f"{key2}.meta.json")
                        ti.size = len(mb)
                        tf.addfile(ti, io.BytesIO(mb))
                    if source == "mapillary_sequence":
                        add_row(tn, source, pano, key, "img1", 46.5, 7.5)
                        add_row(tn, source, pano, key, "img2", 46.5, 7.5)
                    else:
                        add_row(tn, source, pano, key, "img1", 46.5, 7.5)

        MANIFEST = f"{tmp}/manifest.parquet"
        pd.DataFrame(rows).to_parquet(MANIFEST)
        OUT_ROOT = f"{tmp}/out"
        KNOWN_DIRS = [shards, shards2]

        # ---- fixture camera lookup (id 52 deliberately ABSENT -> identity E is unverified)
        lk = f"{tmp}/lookup.parquet"
        pd.DataFrame([
            {"image_id": "11", "camera_type": "perspective", "make": "samsung", "model": "SM-G981U1"},
            {"image_id": "12", "camera_type": "perspective", "make": "samsung", "model": "SM-G981U1"},
            {"image_id": "21", "camera_type": "fisheye", "make": "GoPro", "model": "HERO7 Black"},
            {"image_id": "22", "camera_type": "fisheye", "make": "GoPro", "model": "HERO7 Black"},
            {"image_id": "31", "camera_type": None, "make": None, "model": None},
            {"image_id": "32", "camera_type": None, "make": None, "model": None},
            {"image_id": "41", "camera_type": "perspective", "make": "GoPro", "model": "HERO9 Black"},
            {"image_id": "42", "camera_type": "perspective", "make": "GoPro", "model": "HERO9 Black"},
            {"image_id": "51", "camera_type": "perspective", "make": "GoPro", "model": "HERO9 Black"},
        ]).to_parquet(lk)
        lut = load_lookup(lk)
        assert len(lut) == 9, lut

        # count tar opens -> proves ONE sequential pass per source tar
        opens = Counter()
        real_open = tarfile.open

        def counting_open(name=None, *a, **k):
            if isinstance(name, str) and name.startswith(tmp) and "/out/" not in name:
                opens[os.path.basename(name)] += 1
            return real_open(name, *a, **k)
        tarfile.open = counting_open

        args = argparse.Namespace(limit=0, buf_cap=1 << 20, qc=True, sha1=True)
        groups, stats, excl = build_plan([shards], emit="dedup", done=load_done(OUT_ROOT), lut=lut,
                                         fisheye="exclude", null="exclude")
        assert stats["seq_rows"] == 12, stats            # 6 physical seq samples (A twice) x img1/img2
        assert stats["seq_rows_visible"] == 10, stats    # tar2 (A's dup copy) is on the other drive
        assert stats["identities_total"] == 5, stats             # A, B, C, D, E
        assert stats["identities_pre_gate"] == 5, stats          # A deduped across tar0/tar2
        # ---- THE GATE
        assert stats["gate_perspective"] == 2, stats             # A, D
        assert stats["gate_non_perspective"] == 1, stats         # B (fisheye)
        assert stats["gate_unverified"] == 2, stats              # C (null) + E (id absent)
        assert stats["gate_excluded_total"] == 3, stats
        assert stats["gate_excluded_non_perspective"] == 1, stats
        assert stats["gate_excluded_unverified"] == 2, stats
        assert stats["samples_chosen"] == 2, stats               # only A, D survive
        assert stats["images_out"] == 4, stats
        assert stats["camera_lookup_coverage_pct"] == 80.0, stats   # 4/5 identities fully resolved
        print("  [ok] plan+gate: 5 identities -> 2 kept (fisheye + null + unresolved excluded)")

        # ---- the exclusion log carries a REASON per excluded identity
        assert len(excl) == 3, excl
        by_pano = {r.pano_id: r for r in excl.itertuples()}
        assert by_pano["21_22"].camera_class == CLS_NON_PERSPECTIVE
        assert by_pano["21_22"].reason == "camera_type_fisheye", by_pano["21_22"].reason
        assert by_pano["21_22"].model == "HERO7 Black"
        assert by_pano["31_32"].camera_class == CLS_UNVERIFIED
        assert by_pano["51_52"].camera_class == CLS_UNVERIFIED    # half the pair unresolvable
        assert "null_or_unresolved" in by_pano["31_32"].reason
        p = write_exclusion_log(excl, {"fisheye": "exclude", "null": "exclude"}, OUT_ROOT)
        lg = pd.read_parquet(p)
        assert len(lg) == 3 and set(lg.policy_fisheye) == {"exclude"}, lg
        print(f"  [ok] exclusion log: 3 rows with reasons -> {os.path.basename(p)}")

        led = TarLedger(OUT_ROOT)
        wr = ShardWriter(led, OUT_ROOT, shard_size=1)            # force a mid-run shard rollover
        tot = run(groups, args, led, wr)
        assert tot["ok"] == 2 and tot["drop"] == 0, tot
        tarfile.open = real_open

        for tn, n in opens.items():
            assert n == 1, f"{tn} opened {n}x — NOT one sequential pass"
        assert set(opens) <= set(plan), opens
        print(f"  [ok] one sequential pass per source tar ({dict(opens)})")

        # ---- verify output
        outs = sorted(glob.glob(f"{OUT_ROOT}/{SOURCE}/{VARIANT}/corrected-{SOURCE}-*.tar"))
        assert not glob.glob(f"{OUT_ROOT}/{SOURCE}/{VARIANT}/*.part"), "a .part survived"
        got = {}
        for p in outs:
            with tarfile.open(p) as tf:
                names = tf.getnames()
                for nm in names:
                    stem, _, ext = nm.partition(".")
                    if ext == "meta.json":
                        got[stem] = json.loads(tf.extractfile(nm).read())
                    else:
                        got.setdefault(stem + "|" + ext, tf.extractfile(nm).read())
        stems = sorted(k for k in got if "|" not in k)
        assert len(stems) == 2, stems
        assert not any(s.startswith(("unified_G", "unified_P", "unified_X")) for s in stems), stems
        # the gated-out identities must be ABSENT FROM THE TARS, not merely flagged
        assert not any("21_22" in s or "31_32" in s or "51_52" in s for s in stems), \
            f"a gated identity reached the v2 tar: {stems}"
        print(f"  [ok] seq-only in output, gated identities ABSENT from the tar: {stems}")

        # VERBATIM byte equality against the source tar member
        for stem in stems:
            meta = got[stem]
            pano = meta["pano_id"]
            for itype in ("img1", "img2"):
                out_b = got[f"{stem}|{itype}.jpg"]
                src_b = truth[(pano, itype)][meta["source_tar"]]
                assert out_b == src_b, f"{stem}.{itype}: bytes differ — RE-ENCODED!"
                assert meta[f"source_sha1_{itype}"] == hashlib.sha1(src_b).hexdigest()
        print("  [ok] VERBATIM byte copy (input jpg bytes == output jpg bytes) + sha1 matches")

        for stem in stems:
            meta = got[stem]
            assert meta["crop_version"] == 0 and meta["clean_native"] is True
            assert meta["fov_variant"] == "native" and meta["reprojection"] == "none"
            assert meta["provider"] == SOURCE and meta["license"] == "CC-BY-SA-4.0"
            assert meta["lat"] == 46.5 and meta["is_ugc"] is True
            for itype in ("img1", "img2"):
                exp = image_uid(SOURCE, meta["pano_id"], "seq", itype, "native", crop_version=0)
                assert meta[f"image_uid_{itype}"] == exp, stem
        print("  [ok] meta identity contract + image_uid correct (crop_version=0, fov=native)")

        # ---- meta carries the camera provenance on EVERY emitted frame
        for stem in stems:
            meta = got[stem]
            assert meta["camera_type"] == "perspective", meta
            assert meta["camera_class"] == CLS_PERSPECTIVE and meta["camera_verified"] is True
            assert meta["is_fisheye"] is False and meta["camera_source"] == "mapillary_graph_api"
            assert meta["camera_make"] in ("samsung", "GoPro"), meta
            assert meta["camera_model"] in ("SM-G981U1", "HERO9 Black"), meta
        print("  [ok] meta carries camera_type/make/model + camera_verified on every frame")

        uids = [got[s][f"image_uid_{t}"] for s in stems for t in ("img1", "img2")]
        assert len(uids) == len(set(uids)) == 4, uids
        print("  [ok] dedup: identity A emitted once despite living in 2 tars; 4 unique image_uids")

        # ---- CROSS-PANO EXACT DUPLICATES: the physical key must ride on every frame.
        # cross_pano_dup_index counts frames per physical image id, incl. the >2 multiplicity and
        # the same-slot repeat the earlier note missed.
        c = cross_pano_dup_index(["11_12", "12_13", "13_14", "21_12"])
        assert c["12"] == 3, c        # img2 of 11_12, img1 of 12_13, img2 of 21_12
        assert c["13"] == 2 and c["11"] == 1 and c["14"] == 1, c
        assert cross_pano_dup_index(["7_8", "7_9"])["7"] == 2, "same-slot repeat not counted"
        assert cross_pano_dup_index(["bad", "1_2"]) == Counter({"1": 1, "2": 1}), \
            "unparseable pano_id must not poison the dup index"
        print("  [ok] cross_pano_dup_index: exact key, multiplicity >2 and same-slot repeats "
              "counted, malformed ids ignored")

        # every emitted meta carries the exact physical id + its group size
        for stem in stems:
            meta = got[stem]
            a, b = split_pano(meta["pano_id"])
            assert meta["mapillary_image_id_img1"] == a, meta
            assert meta["mapillary_image_id_img2"] == b, meta
            assert meta["dup_group_size_img1"] == 1 and meta["dup_group_size_img2"] == 1, meta
        print("  [ok] meta carries mapillary_image_id_img1/_img2 (the exact physical key) "
              "+ dup_group_size")

        # ---- the dup log + a REAL sliding-pair fixture with teeth. Identities S1=61_62 and
        # S2=62_63 share physical image 62: two distinct image_uids, ONE physical image.
        dup_rows = []
        for pano, key in (("61_62", "unified_61_62_seq"), ("62_63", "unified_62_63_seq")):
            for it in ("img1", "img2"):
                dup_rows.append({"source": SOURCE, "embedding_file": "dataset-unified-000009.pt",
                                 "sample_key": key, "image_type": it, "pano_id": pano,
                                 "suffix": "seq", "lat": 46.5, "lon": 7.5, "is_ugc": True,
                                 "capture_date": "2021-06-01"})
        shards3 = f"{tmp}/shards3"
        os.makedirs(shards3)
        with tarfile.open(f"{shards3}/dataset-unified-000009.tar", "w") as tf:
            for pano, key in (("61_62", "unified_61_62_seq"), ("62_63", "unified_62_63_seq")):
                for it in ("img1", "img2"):
                    sd += 1
                    d0 = _mk_jpeg(sd)
                    ti = tarfile.TarInfo(f"{key}.{it}.jpg"); ti.size = len(d0)
                    tf.addfile(ti, io.BytesIO(d0))
                mb = json.dumps({"pano_id": pano}).encode()
                ti = tarfile.TarInfo(f"{key}.meta.json"); ti.size = len(mb)
                tf.addfile(ti, io.BytesIO(mb))
        MANIFEST = f"{tmp}/manifest_dup.parquet"
        pd.DataFrame(dup_rows).to_parquet(MANIFEST)
        lkd = f"{tmp}/lookup_dup.parquet"
        pd.DataFrame([{"image_id": i, "camera_type": "perspective", "make": "GoPro",
                       "model": "HERO9 Black"} for i in ("61", "62", "63")]).to_parquet(lkd)
        lutd = load_lookup(lkd)
        OUT_ROOT = f"{tmp}/out_dup"
        gd, sd_, _ = build_plan([shards3], emit="dedup", done=load_done(OUT_ROOT), lut=lutd)
        assert sd_["dup_frames_total"] == 4 and sd_["dup_physical_images"] == 3, sd_
        assert sd_["dup_redundant_frames"] == 1, sd_          # image 62 counted twice
        assert sd_["dup_ids_multi_referenced"] == 1, sd_
        assert abs(sd_["dup_redundant_pct"] - 25.0) < 1e-6, sd_
        ledd = TarLedger(OUT_ROOT)
        wrd = ShardWriter(ledd, OUT_ROOT, shard_size=100)
        assert run(gd, args, ledd, wrd)["ok"] == 2
        dlp, dln = write_dup_log(gd, OUT_ROOT)
        dlog = pd.read_parquet(dlp)
        assert dln == 2 and len(dlog) == 2, dlog        # both frames that ARE image 62
        assert set(dlog.mapillary_image_id) == {"62"}, dlog
        assert set(dlog.image_type) == {"img1", "img2"}, dlog
        assert dlog.image_uid.nunique() == 2, "the two dup frames must have DISTINCT image_uids"
        assert set(dlog.dup_group_size) == {2}, dlog
        # the emitted metas must let the bridge collapse them with a groupby, losslessly
        gm = {}
        for p in sorted(glob.glob(f"{OUT_ROOT}/{SOURCE}/{VARIANT}/corrected-{SOURCE}-*.tar")):
            with tarfile.open(p) as tf:
                for nm in tf.getnames():
                    stem, _, ext = nm.partition(".")
                    if ext == "meta.json":
                        gm[stem] = json.loads(tf.extractfile(nm).read())
        frames = [(m[f"mapillary_image_id_{t}"], m[f"image_uid_{t}"], m[f"dup_group_size_{t}"])
                  for m in gm.values() for t in ("img1", "img2")]
        assert len(frames) == 4 and len({f[1] for f in frames}) == 4, frames
        assert len({f[0] for f in frames}) == 3, frames      # 4 uids -> 3 physical images
        assert sum(1 for f in frames if f[2] > 1) == 2, frames
        print("  [ok] cross-pano dups: 4 image_uids -> 3 physical images; both copies of the "
              "shared frame logged; a groupby on mapillary_image_id collapses them exactly")
        # BOTH samples stay whole: exclusion would have destroyed unique images 61 and 63
        assert len(gm) == 2, gm
        print("  [ok] cross-pano dups: neither sample excluded — the unique halves (61, 63) "
              "survive; dedup is the bridge's row-level job")

        # ---- dup_group_size must be DRIVE-INDEPENDENT: it rides into meta.json, so the number a
        # frame gets under `--drives ssd` today must equal the one it would get under `--drives all`
        # tomorrow. Teeth: move 62_63 onto a drive this run cannot see. `chosen` then holds only
        # 61_62, but the count for physical image 62 must STILL be 2 (it is computed over the full
        # gated manifest universe). Counting over `chosen` instead yields 1 and this fails.
        shards4 = f"{tmp}/shards4"
        os.makedirs(shards4)
        with tarfile.open(f"{shards4}/dataset-unified-000010.tar", "w") as tf:
            for it in ("img1", "img2"):
                sd += 1
                d0 = _mk_jpeg(sd)
                ti = tarfile.TarInfo(f"unified_62_63_seq.{it}.jpg"); ti.size = len(d0)
                tf.addfile(ti, io.BytesIO(d0))
        split_rows = [dict(r) for r in dup_rows]
        for r in split_rows:                       # 62_63 now lives only on the unseen drive
            if r["pano_id"] == "62_63":
                r["embedding_file"] = "dataset-unified-000010.pt"
        MANIFEST = f"{tmp}/manifest_dup_split.parquet"
        pd.DataFrame(split_rows).to_parquet(MANIFEST)
        OUT_ROOT = f"{tmp}/out_dup_split"
        gs, ss, _ = build_plan([shards3], emit="dedup", done=load_done(OUT_ROOT), lut=lutd)
        assert ss["identities_pre_gate"] == 1, ss          # only 61_62 is reachable this run
        assert ss["identities_unreachable"] == 1, ss
        assert ss["dup_frames_total"] == 4 and ss["dup_redundant_frames"] == 1, ss
        s61 = gs[0][2][0]
        assert s61["pano_id"] == "61_62", s61
        assert s61["dup_group_size_img2"] == 2, \
            f"dup_group_size is drive-dependent: got {s61['dup_group_size_img2']}, expected 2"
        assert s61["dup_group_size_img1"] == 1, s61
        print("  [ok] dup_group_size is drive-independent: image 62 still reads 2 when its other "
              "referencing pano is on an unmounted drive")

        # ---- the dup log must be written from the FULL plan, not the run's remaining tars.
        # write_dup_log os.replace()s the file, so a resume (every tar already done -> groups == [])
        # must NOT be able to shrink it to zero. Teeth: write_dup_log(done_filtered_groups) here
        # produces an empty log and silently destroys the audit trail.
        MANIFEST = f"{tmp}/manifest_dup.parquet"
        OUT_ROOT = f"{tmp}/out_dup"
        full_groups, _, _ = build_plan([shards3], emit="dedup", done={}, lut=lutd)
        resume_groups = [g for g in full_groups
                         if VARIANT not in load_done(OUT_ROOT).get(g[0], set())]
        assert resume_groups == [], "fixture lost its teeth: tar9 should already be done"
        p2, n2 = write_dup_log(full_groups, OUT_ROOT)
        assert n2 == 2 and len(pd.read_parquet(p2)) == 2, (n2, p2)
        print("  [ok] dup log is built from the full plan: a resume with 0 remaining tars "
              "re-writes all 2 rows instead of truncating the audit trail")
        MANIFEST = f"{tmp}/manifest.parquet"
        OUT_ROOT = f"{tmp}/out"

        done = load_done(OUT_ROOT)
        assert set(done) == {"dataset-unified-000000.tar", "dataset-unified-000001.tar"}, done
        print(f"  [ok] done ledger: {len(done)} source tars marked done "
              f"(tar1 stays queued for D even though C+E are gated out)")

        # ---- resume: a second run over the SAME drive must copy nothing and open nothing
        opens.clear()
        tarfile.open = counting_open
        groups2, _, _ = build_plan([shards], emit="dedup", done=load_done(OUT_ROOT), lut=lut)
        groups2 = [g for g in groups2 if VARIANT not in load_done(OUT_ROOT).get(g[0], set())]
        assert groups2 == [], f"resume re-queued {[g[0] for g in groups2]}"
        tarfile.open = real_open
        assert not opens, opens
        n_after = len(glob.glob(f"{OUT_ROOT}/{SOURCE}/{VARIANT}/corrected-{SOURCE}-*.tar"))
        assert n_after == len(outs), "resume wrote new shards"
        print("  [ok] resume: all source tars done, nothing re-read, no new shards")

        # ---- widening --drives (the documented `ssd` now -> `all` later workflow) is IDEMPOTENT.
        # Identity A also lives in tar2 on the newly-allowed drive, and that drive is listed FIRST
        # so it OUTRANKS the drive A was copied from -- the exact case that re-picks a duplicate's
        # copy. Planning must prefer A's already-done copy in tar0 and never re-read tar2.
        # (Teeth: with done={} this same call queues tar2 and re-emits A. Verified 2026-07-15.)
        nodone, _, _ = build_plan([shards2, shards], emit="dedup", done={}, lut=lut)
        assert "dataset-unified-000002.tar" in [g[0] for g in nodone], \
            "fixture lost its teeth: the newly-allowed drive no longer outranks the original"
        groups3, st3, _ = build_plan([shards2, shards], emit="dedup", done=load_done(OUT_ROOT),
                                     lut=lut)
        assert st3["identities_total"] == 5, st3
        queued = [g[0] for g in groups3 if VARIANT not in load_done(OUT_ROOT).get(g[0], set())]
        assert queued == [], f"widening --drives re-queued {queued} (would duplicate identity A)"
        print("  [ok] widening --drives ssd -> all is idempotent: tar2 outranks yet is NOT re-read")

        st = sorted(glob.glob(f"{OUT_ROOT}/{SOURCE}/status/status-*.parquet"))
        sdf = pd.concat([pd.read_parquet(p) for p in st])
        assert len(sdf) == 2 and set(sdf.resolve) == {"native_verbatim"}, sdf
        print(f"  [ok] status parquet: {len(sdf)} rows across {len(st)} chunk(s)")

        # ---- policy guard: the lane pins its gate policy and refuses to change it mid-corpus
        policy_guard({"fisheye": "exclude", "null": "exclude"}, OUT_ROOT)   # first write
        policy_guard({"fisheye": "exclude", "null": "exclude"}, OUT_ROOT)   # same -> no-op
        try:
            policy_guard({"fisheye": "badge", "null": "exclude"}, OUT_ROOT)
            ok = False
            print("  [FAIL] policy_guard allowed a silent mid-lane policy change")
        except SystemExit:
            print("  [ok] policy guard: mid-lane policy change REFUSED (no mixed-policy corpus)")
        policy_guard({"fisheye": "badge", "null": "exclude"}, OUT_ROOT, force=True)   # explicit
        print("  [ok] policy guard: --force-policy-change overrides with a loud warning")

        # ================= POLICY 2: --fisheye badge --null keep (fresh lane) =================
        OUT_ROOT = f"{tmp}/out_badge"
        gb, sb, eb = build_plan([shards], emit="dedup", done=load_done(OUT_ROOT), lut=lut,
                                fisheye="badge", null="keep")
        assert sb["samples_chosen"] == 5 and len(eb) == 0, (sb, eb)      # nothing excluded
        ledb = TarLedger(OUT_ROOT)
        wrb = ShardWriter(ledb, OUT_ROOT, shard_size=100)
        totb = run(gb, args, ledb, wrb)
        assert totb["ok"] == 5, totb
        gotb = {}
        for p in sorted(glob.glob(f"{OUT_ROOT}/{SOURCE}/{VARIANT}/corrected-{SOURCE}-*.tar")):
            with tarfile.open(p) as tf:
                for nm in tf.getnames():
                    stem, _, ext = nm.partition(".")
                    if ext == "meta.json":
                        gotb[stem] = json.loads(tf.extractfile(nm).read())
        assert len(gotb) == 5, sorted(gotb)
        bym = {m["pano_id"]: m for m in gotb.values()}
        assert bym["21_22"]["is_fisheye"] is True and bym["21_22"]["camera_type"] == "fisheye"
        assert bym["21_22"]["camera_verified"] is False
        assert bym["21_22"]["camera_model"] == "HERO7 Black"
        assert bym["11_12"]["is_fisheye"] is False and bym["11_12"]["camera_verified"] is True
        assert bym["31_32"]["camera_type"] is None            # null kept, honestly labelled
        assert bym["31_32"]["camera_verified"] is False and bym["31_32"]["is_fisheye"] is False
        assert bym["51_52"]["camera_verified"] is False       # unresolved kept under --null keep
        print("  [ok] badge policy: all 5 written; fisheye badged is_fisheye=true; "
              "null/unresolved kept with camera_verified=false")

        # every frame in a badged corpus stays filterable downstream by ONE boolean
        assert sum(1 for m in gotb.values() if not m["camera_verified"]) == 3, gotb
        print("  [ok] badge policy: a badged corpus is filterable by camera_verified alone")
    except AssertionError as e:
        ok = False
        print(f"  [FAIL] {e}")
    finally:
        try:
            tarfile.open = real_open
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)
    print("[selftest] " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Byte-copy the clean mapillary_sequence crops out of the v1 dataset-*.tar "
                    "shards into v2-acceptable corrected-mapillary_sequence-*.tar shards (D6).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="RUN ORDER: --drives all only AFTER v2run-apple finishes. While it runs, use "
               "--drives ssd (NVMe only; apple reads that mount last).")
    ap.add_argument("--drives", help="REQUIRED: shard dirs to read. Aliases: ssd | usb | all, "
                                     "or a comma-separated list of mount dirs.")
    ap.add_argument("--emit", choices=["dedup", "all"], default="dedup",
                    help="dedup (default): one copy per distinct image_uid (988,540 images). "
                         "all: every v1 manifest row incl. byte-identical duplicates (1,531,942) "
                         "— ~10 GPU-hours of redundant embedding.")
    ap.add_argument("--limit", type=int, default=0, help="stop after N samples (head of list).")
    ap.add_argument("--pilot", type=int, default=0, help="seeded random sample of N source tars.")
    ap.add_argument("--pilot-seed", type=int, default=0)
    ap.add_argument("--buf-cap", type=int, default=BUF_CAP, help=f"in-memory byte cap per tar pass (default {BUF_CAP}).")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE, help="samples per output tar.")
    ap.add_argument("--out-dir", default=None,
                    help="OUTPUT root for the tars (default OUT_ROOT). The done-ledger stays at "
                         "OUT_ROOT regardless, so a USB run still skips SSD-done source tars. Used to "
                         "STAGE USB-only identities away from native/ until they are undistorted.")
    ap.add_argument("--shard-start", type=int, default=0,
                    help="floor for the output shard index; keeps a staged run from restarting at "
                         "000000 and colliding, after undistort, with tars already in native/.")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--no-qc", dest="qc", action="store_false", help="skip the 64x64 draft-decode QC flags.")
    ap.add_argument("--no-sha1", dest="sha1", action="store_false", help="skip the source-byte sha1 digest.")
    ap.add_argument("--plan-only", action="store_true", help="print the plan and exit; touch nothing.")
    ap.add_argument("--force-io-contention", action="store_true",
                    help="override the refusal to read a spinning drive while v2run-* is active.")
    ap.add_argument("--selftest", action="store_true", help="offline fixture test; no real tars.")
    g = ap.add_argument_group("camera gate (2026-07-15 — amendment 6; run seq_camera_lookup.py first)")
    g.add_argument("--fisheye", choices=["exclude", "badge"], default="exclude",
                   help="exclude (DEFAULT): frames whose Graph-API camera_type is not verified "
                        "`perspective` never enter the v2 tars; each is logged with a reason to "
                        "status/excluded_camera.parquet. badge: written, but meta.json carries "
                        "camera_type + is_fisheye=true. Under BOTH, every meta.json gains "
                        "camera_type/make/model. Est. exclude cost: ~4.99%% fisheye + 0.01%% brown.")
    g.add_argument("--null", choices=["exclude", "keep"], default="exclude",
                   help="treatment of the ~2.23%% of frames whose camera_type is null/unresolved. "
                        "exclude (DEFAULT): an UNKNOWN camera cannot be certified clean, so it is "
                        "not verified-perspective and does not enter labelled clean_native. "
                        "keep: written with camera_verified=false (the audit found the null "
                        "stratum benign-LOOKING — same creators/resolutions as perspective — but "
                        "nothing measured it).")
    g.add_argument("--camera-lookup", default=CAMERA_LOOKUP,
                   help=f"camera_type lookup parquet (default {CAMERA_LOOKUP}). MISSING = hard "
                        f"error: build it with `seq_camera_lookup.py --run` (~2.4 h, resumable).")
    g.add_argument("--min-lookup-coverage", type=float, default=99.5,
                   help="refuse to run if the lookup resolves less than this %% of planned "
                        "identities (default 99.5). Guards against gating on a half-built lookup, "
                        "which under --null exclude would silently drop the unresolved remainder.")
    g.add_argument("--force-policy-change", action="store_true",
                   help="override the refusal to change gate policy mid-lane (yields a "
                        "MIXED-POLICY corpus — see policy_guard).")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.drives:
        ap.error("--drives is required (ssd | usb | all | comma-separated dirs). "
                 "Touching a drive is an operator decision — see RUN ORDER in --help.")

    _assert_out_root()
    dirs = resolve_drives(args.drives)
    print(f"[drives] {len(dirs)} dir(s): " +
          ", ".join(f"{d} ({'HDD' if _is_rotational(d) else 'SSD'})" for d in dirs), flush=True)
    if not args.plan_only:
        assert_io_safe(dirs, args.force_io_contention)

    policy = {"fisheye": args.fisheye, "null": args.null, "gate": "mapillary_graph_api.camera_type"}
    lut = load_lookup(args.camera_lookup, required=True)     # missing -> hard error, never open
    print(f"[gate] policy: fisheye={args.fisheye} null={args.null}; lookup {len(lut):,} ids", flush=True)

    done = load_done()
    groups, stats, excluded = build_plan(dirs, emit=args.emit, done=done, lut=lut,
                                         fisheye=args.fisheye, null=args.null)
    for k, v in stats.items():
        print(f"[plan] {k:30s} {v:,}")

    cov = stats["camera_lookup_coverage_pct"]
    if cov < args.min_lookup_coverage:
        msg = (f"the camera lookup resolves only {cov:.3f}% of the planned identities "
               f"(< --min-lookup-coverage {args.min_lookup_coverage}).\n"
               f"       Gating on a half-built lookup silently drops the unresolved remainder as "
               f"'unverified' ({stats['gate_unverified']:,} identities here) — a wrong composition "
               f"cut that looks like a clean one.\n"
               f"       Finish it:  python scripts/archive_ingestion/seq_camera_lookup.py --run")
        if args.plan_only:                      # planning writes nothing: warn, don't block
            print(f"[gate] WARNING: {msg}", flush=True)
        else:
            raise SystemExit(f"[gate] REFUSING: {msg}")
    print(f"[gate] EXCLUDED {stats['gate_excluded_total']:,} of {stats['identities_pre_gate']:,} "
          f"identities ({stats['gate_excluded_total'] / max(stats['identities_pre_gate'], 1):.3%}): "
          f"{stats['gate_excluded_non_perspective']:,} non-perspective + "
          f"{stats['gate_excluded_unverified']:,} unverified")
    print(f"[gate] v2 seq COMPOSITION: {stats['samples_chosen']:,} samples -> "
          f"{stats['images_out']:,} rows (v1 manifest had 1,531,942 rows / "
          f"{stats['identities_total']:,} identities) — REPORT THIS NUMBER.")
    print(f"[dups] CROSS-PANO EXACT DUPLICATES: {stats['dup_redundant_frames']:,} of "
          f"{stats['dup_frames_total']:,} gated frames ({stats['dup_redundant_pct']:.2f}%) are the "
          f"SAME physical Mapillary image under another pano_id\n"
          f"       ({stats['dup_physical_images']:,} distinct physical images; "
          f"{stats['dup_ids_multi_referenced']:,} referenced by >1 frame).\n"
          f"       image_uid does NOT collapse these (it is keyed on pano_id). Every meta.json "
          f"carries mapillary_image_id_img1/_img2 + dup_group_size_*.\n"
          f"       *** THE v2 MANIFEST BRIDGE MUST DEDUP ROWS ON mapillary_image_id *** (min "
          f"image_uid per group), or v2 seq ships "
          f"{stats['dup_redundant_frames']:,} duplicate points\n"
          f"       ({stats['dup_redundant_pct']:.2f}% of seq) and O12/n_eff is wrong. Not excluded "
          f"here: sample-level exclusion would delete the unique other half — see the docstring.\n"
          f"       (This % is over the GATED universe, so it rises toward the ungated 10.44% as "
          f"the camera lookup completes and fewer identities are excluded.)")
    if stats["identities_unreachable"]:
        print(f"[plan] WARNING: {stats['identities_unreachable']:,} seq identities have NO copy on "
              f"the allowed drives — not processed, not marked done (mount them / widen --drives).",
              flush=True)

    plan_groups = groups                 # the FULL plan, before done/pilot filtering
    groups = [g for g in groups if VARIANT not in done.get(g[0], set())]
    print(f"[plan] {len(groups):,} source tars to read ({len(done):,} already done)")
    if args.pilot:
        groups = random.Random(args.pilot_seed).sample(groups, min(args.pilot, len(groups)))
        print(f"[plan] pilot: {len(groups)} tars (seed {args.pilot_seed})")
    if args.plan_only:
        for tn, tp, s in groups[:10]:
            print(f"  {tn}  {len(s):5d} samples  {os.path.dirname(tp)}")
        print(f"  ... {len(groups)} tars total; "
              f"{sum(len(s) for _, _, s in groups):,} samples -> "
              f"{sum(len(s) for _, _, s in groups) * 2:,} images")
        return 0

    policy_guard(policy, force=args.force_policy_change)     # pin/verify BEFORE anything is written
    p = write_exclusion_log(excluded, policy)
    if p:
        print(f"[gate] exclusion log ({len(excluded):,} rows) -> {p}", flush=True)
    # From the FULL plan, never the done/pilot-filtered subset: write_dup_log os.replace()s the
    # artifact, so writing this run's remaining tars would shrink the log on every resume (and a
    # --pilot run would truncate it to a handful of tars).
    dp, dn = write_dup_log(plan_groups)
    if dp:
        print(f"[dups] cross-pano duplicate log ({dn:,} frames over the full "
              f"{len(plan_groups):,}-tar plan) -> {dp}", flush=True)

    ledger = TarLedger(max_attempts=args.max_attempts)     # ledger stays at OUT_ROOT (skip SSD-done)
    writer = ShardWriter(ledger, out_root=args.out_dir, shard_size=args.shard_size,
                         shard_start=args.shard_start)
    run(groups, args, ledger, writer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
