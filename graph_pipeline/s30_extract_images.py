#!/usr/bin/env python
"""s30_extract_images — extract the caption-campaign JPEGs from the corrected
tars, using the PROVEN resolution convention (embedding_file -> tar basename
1:1; member stem = sample_key + image_type; NEVER the image_id row index —
the 2026-06-08 wrong-images incident). One open per tar, parallel over tars,
checkpointed (existing files skipped), missing members reported loudly.
Output: v2_data/caption_campaign/images/<image_uid>.jpg + images_manifest.parquet.
A 200-frame re-embed identity check gates the caption lanes (separate stage)."""
import glob
import io
import json
import os
import sys
import tarfile
from multiprocessing import Pool

import pandas as pd

R = "/home/jubooz/landscape_signatures"
# 2026-09-06: store-aware (targeted passes live in their own store; the
# stratified campaign files are never edited). CAPTION_STORE / CAPTION_SAMPLE
# default to the stratified campaign.
STORE = os.environ.get("CAPTION_STORE", f"{R}/v2_data/caption_campaign")
SAMPLE = os.environ.get("CAPTION_SAMPLE",
                        f"{R}/graph_pipeline/outputs_v2_7b/variety_field/native4096/caption_sample.parquet")
OUT = f"{STORE}/images"
# ORDER IS A CONTRACT (2026-09-01): first root wins on basename. The canonical
# expansion tars are the Data_1 native_corrected copies (~808 MB/shard); the
# v2_data/corrected_crops/mapillary_expansion copies (~463 MB) are NOT canonical
# and resolved wrong rows in the corpus-wide screener (9% "failures", voided).
TAR_ROOTS = [
    "/media/jubooz/Data_1/v2_expansion_corrected/native_corrected",
    f"{R}/v2_data/corrected_crops",
    f"{R}/v2_data/expansion_crops",
    "/media/jubooz/DISK_1/landscape_signatures_v2_offload/corrected_crops",
    "/media/jubooz/DISK_2/v2_offload/corrected_crops",
]


def log(m):
    print(f"[s30x] {m}", flush=True)


def tar_basename(embedding_file):
    b = os.path.basename(embedding_file)
    if "__" in b:
        b = b.split("__", 1)[1]
    return b[:-3] + ".tar" if b.endswith(".pt") else b


def extract_one(args):
    """STRICT resolution (2026-08-14, after the identity gate caught 5/200
    wrong-variant frames): ONLY the exact member `{stem}.{image_type}.jpg` is
    accepted, and existing files are OVERWRITTEN (first-match fallbacks may
    have polluted them). Rows whose exact member is absent are returned as
    unresolved — a separate flagged fallback pass may handle them."""
    tar_path, wants = args
    done, missing = [], []
    want_map = {}
    for uid, stem, ityp in wants:
        want_map.setdefault(f"{stem}.{ityp}.jpg", []).append(uid)
    try:
        with tarfile.open(tar_path) as tf:
            for mem in tf:
                uids = want_map.get(mem.name)
                if not uids:
                    continue
                data = tf.extractfile(mem).read()
                for uid in uids:
                    with open(os.path.join(OUT, f"{uid}.jpg"), "wb") as f:
                        f.write(data)
                    done.append(uid)
    except Exception as e:
        return [], [(u, f"tar error: {e}") for u, _, _ in wants]
    got = set(done)
    for uid, stem, _ in wants:
        if uid not in got:
            missing.append((uid, f"exact member {stem} not in {os.path.basename(tar_path)}"))
    return done, missing


def main():
    os.makedirs(OUT, exist_ok=True)
    S = pd.read_parquet(SAMPLE)
    todo = S  # strict re-extract: nothing on disk is trusted (overwrite all)
    log(f"{len(S)} sampled; STRICT re-extract of all (existing files overwritten)")
    # 2026-09-04 (audit F16): the tar is the one the row's EMBEDDINGS came from,
    # resolved through corpus_tars (canonical index; identity verified at open
    # time) — the first-wins glob that read sibling pixels is gone for good.
    from corpus_tars import resolve, verify_identity
    log("tar resolution: corpus_tars canonical index")
    jobs = {}
    no_tar = []
    for r in todo.itertuples():
        tb = tar_basename(r.embedding_file)
        try:
            tp = resolve(r.embedding_file)[0]
            verify_identity(tp)
        except (KeyError, RuntimeError, TypeError) as e:      # TypeError: the canonical index carries a non-string (NaN) path for a tar not on disk (2026-09-12)
            no_tar.append((str(r.image_uid), f"tar {tb} unresolved: {e}"))
            continue
        jobs.setdefault(tp, []).append((str(r.image_uid), str(r.sample_key),
                                        str(r.image_type)))
    log(f"{len(jobs)} tars to open; {len(no_tar)} rows with no tar")
    done_n, missing = 0, list(no_tar)
    with Pool(8) as p:
        for i, (done, miss) in enumerate(p.imap_unordered(
                extract_one, list(jobs.items()))):
            done_n += len(done)
            missing.extend(miss)
            if (i + 1) % 100 == 0:
                log(f"  {i+1}/{len(jobs)} tars, {done_n} images")
    n_disk = len([f for f in os.listdir(OUT) if f.endswith(".jpg")])
    M = S.copy()
    M["image_path"] = [os.path.join(OUT, f"{u}.jpg") for u in M.image_uid.astype(str)]
    M["extracted"] = [os.path.exists(p) for p in M.image_path]
    M.to_parquet(f"{STORE}/images_manifest.parquet",
                 index=False)
    rep = {"sampled": int(len(S)), "on_disk": int(n_disk),
           "extracted_this_run": int(done_n), "missing": len(missing),
           "missing_examples": missing[:20]}
    with open(f"{STORE}/extract_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    log(f"REPORT: on_disk {n_disk}/{len(S)}  missing {len(missing)}")
    if missing:
        log(f"  first misses: {missing[:5]}")


if __name__ == "__main__":
    main()
