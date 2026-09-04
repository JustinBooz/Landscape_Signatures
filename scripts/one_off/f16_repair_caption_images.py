"""F16 repair (route (a), user 2026-09-04): make the caption-campaign JPEGs the CORPUS pixels.

The 08-13/14 s30 extraction read secondary tar roots for the two Mapillary sources
(first-wins glob; audit F16), so v2_data/caption_campaign/images/<uid>.jpg is a sibling
image version for ~40 % of those frames. This script, for every caption frame of the
affected sources, resolves the tar its EMBEDDINGS were computed from (corpus_tars, never
a glob), extracts the exact member bytes, compares them with the on-disk JPEG, and where
they differ moves the old file to images_VOID_F16/ and writes the canonical bytes in its
place. The bridge and every later consumer keep reading images/<uid>.jpg unchanged —
the DATA is repaired, the pinned instrument is not touched.
Writes: outputs_v2_7b/f16_caption_image_audit.parquet (per uid: source, tar status,
bytes_equal, mean_abs_diff, replaced) + f16_caption_image_audit.json (per-source summary).
CPU only. Idempotent (a uid already equal to its canonical member is a no-op).
Usage: python f16_repair_caption_images.py [--sources a,b] [--limit N] [--dry-run]
"""
import argparse
import io
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{R}/graph_pipeline")
from corpus_tars import resolve            # noqa: E402

IMG = f"{R}/v2_data/caption_campaign/images"
VOID = f"{R}/v2_data/caption_campaign/images_VOID_F16"
CACHE = f"{R}/v2_data/caption_campaign/caption_terms_cache.parquet"
MAN = f"{R}/graph_pipeline/outputs_v2_7b/manifest.parquet"
OUT = f"{R}/graph_pipeline/outputs_v2_7b/f16_caption_image_audit"
LOG = f"{R}/v2_data/logs/f16_repair.log"


def log(m):
    line = f"[f16 {time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def _mean_abs_diff(a_bytes, b_bytes):
    try:
        a = np.asarray(Image.open(io.BytesIO(a_bytes)).convert("L"), dtype=np.int16)
        b = np.asarray(Image.open(io.BytesIO(b_bytes)).convert("L"), dtype=np.int16)
        if a.shape != b.shape:
            return float("nan"), "shape"
        return float(np.abs(a - b).mean()), "ok"
    except Exception as e:  # noqa: BLE001
        return float("nan"), f"decode:{type(e).__name__}"


def work(args):
    tar_path, status, members, dry = args
    rows = []
    try:
        with tarfile.open(tar_path) as tf:
            for mem in tf:
                if mem.name not in members:
                    continue
                for uid in members[mem.name]:
                    new = tf.extractfile(mem).read()
                    fp = os.path.join(IMG, f"{uid}.jpg")
                    old = open(fp, "rb").read() if os.path.exists(fp) else None
                    rec = dict(image_uid=uid, tar_status=status, tar_path=tar_path,
                               had_disk_image=old is not None, bytes_equal=(old == new),
                               mean_abs_diff=0.0 if old == new else float("nan"),
                               note="", replaced=False)
                    if old is not None and old != new:
                        rec["mean_abs_diff"], rec["note"] = _mean_abs_diff(old, new)
                    if old != new and not dry:
                        if old is not None:
                            os.makedirs(VOID, exist_ok=True)
                            shutil.move(fp, os.path.join(VOID, f"{uid}.jpg"))
                        with open(fp, "wb") as f:
                            f.write(new)
                        rec["replaced"] = True
                    rows.append(rec)
    except Exception as e:  # noqa: BLE001
        rows.append(dict(image_uid=None, tar_status=status, tar_path=tar_path, had_disk_image=None,
                         bytes_equal=None, mean_abs_diff=float("nan"), note=f"tar_error:{e}", replaced=False))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="mapillary_expansion,mapillary_sequence")
    ap.add_argument("--limit", type=int, default=0, help="only the first N uids (smoke)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    srcs = a.sources.split(",")
    uids = set(pd.read_parquet(CACHE, columns=["image_uid"]).image_uid.unique())
    man = pd.read_parquet(MAN, columns=["image_uid", "source", "embedding_file", "sample_key", "image_type"])
    man = man[man.image_uid.isin(uids) & man.source.isin(srcs)].copy()
    if a.limit:
        man = man.head(a.limit)
    log(f"{len(man):,} caption frames in {srcs} ({'DRY RUN' if a.dry_run else 'REPAIR'})")
    by_tar, n_unres = {}, 0
    for r in man.itertuples():
        try:
            tp, st = resolve(r.embedding_file)
        except KeyError:
            n_unres += 1
            continue
        by_tar.setdefault((tp, st), {}).setdefault(f"{r.sample_key}.{r.image_type}.jpg", []).append(str(r.image_uid))
    log(f"{len(by_tar):,} tars to read; {n_unres} frames unresolved (recorded)")
    src_of = dict(zip(man.image_uid.astype(str), man.source))
    rows, done = [], 0
    with ThreadPoolExecutor(a.workers) as pool:
        for out in pool.map(work, [(tp, st, mem, a.dry_run) for (tp, st), mem in by_tar.items()]):
            rows.extend(out); done += 1
            if done % 100 == 0:
                log(f"  {done}/{len(by_tar)} tars, {len(rows):,} frames")
    df = pd.DataFrame(rows)
    df["source"] = df.image_uid.map(src_of)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_parquet(OUT + ".parquet", index=False)
    ok = df[df.image_uid.notna()]
    summ = {}
    for s, g in ok.groupby("source"):
        diff = g[g.bytes_equal == False]  # noqa: E712
        summ[s] = dict(n=int(len(g)), n_bytes_differ=int(len(diff)), frac_differ=round(len(diff) / max(len(g), 1), 4),
                       mean_abs_diff_median=float(diff.mean_abs_diff.median()) if len(diff) else 0.0,
                       mean_abs_diff_p90=float(diff.mean_abs_diff.quantile(0.9)) if len(diff) else 0.0,
                       n_replaced=int(g.replaced.sum()), n_no_disk_image=int((g.had_disk_image == False).sum()),  # noqa: E712
                       tar_status=g.tar_status.value_counts().to_dict())
    summ["_meta"] = dict(dry_run=a.dry_run, n_unresolved=n_unres, n_tar_errors=int(df.image_uid.isna().sum()),
                         void_dir=VOID, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    json.dump(summ, open(OUT + ".json", "w"), indent=1)
    log(f"DONE: {json.dumps({k: (v['n'], v['frac_differ'], v['n_replaced']) for k, v in summ.items() if k != '_meta'})}")


if __name__ == "__main__":
    main()
