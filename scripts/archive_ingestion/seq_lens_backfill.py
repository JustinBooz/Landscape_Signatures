#!/usr/bin/env python
"""
seq_lens_backfill.py — fetch OpenSfM camera_parameters [focal,k1,k2] + sequence + captured_at for
every mapillary image id in the mapillary_sequence corrected tars, and RESOLVE the per-id lens_status
(estimated / imputed / unestimated) via per-sequence nearest-in-time imputation.

WHY: mapillary_sequence is M1 (gate-scoring) and ~38% barrel-distorted; every frame carries a per-image
camera model we never fetched. reshard used camera_type only. This builds the parquet the undistort
step consumes. `sequence` (NOT `sequence_id` — that field 500s, verified 2026-07-16) groups frames for
imputation.

OUTPUT: v2_data/corrected_crops/mapillary_sequence/seq_lens_params.parquet
  columns: image_id, camera_type, focal, k1, k2, sequence, captured_at, make, model,
           lens_status, focal_used, k1_used, k2_used, imputed_from
Resumable (checkpoints the raw fetch every N batches); the resolve step is deterministic and re-runs
from the full raw table.

RATE: shares the Mapillary Graph 2 rps budget with the LIVE expansion scrape. Default --rps 1.0 and
batch 300; watch expansion for 429s. ~342k held-tar ids = ~1,150 requests ~= 19 min at 1 rps.
"""
import argparse
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import undistort_lens as U

REPO = "/home/jubooz/landscape_signatures"
SEQ_DIR = f"{REPO}/v2_data/corrected_crops/mapillary_sequence"
OUT = f"{SEQ_DIR}/seq_lens_params.parquet"
RAW = f"{SEQ_DIR}/seq_lens_params_raw.parquet"
FIELDS = "id,camera_type,camera_parameters,make,model,sequence,captured_at"


def _token():
    for ln in open(f"{REPO}/.env"):
        if ln.startswith("MAPILLARY_TOKEN="):
            return ln.split("=", 1)[1].strip()
    raise SystemExit("MAPILLARY_TOKEN not in .env")


def collect_ids(dirs):
    import tarfile
    ids = set()
    for d in dirs:
        for t in sorted(glob.glob(f"{d}/*.tar")):
            with tarfile.open(t) as tf:
                for mn in [m for m in tf.getnames() if m.endswith(".meta.json")]:
                    m = json.loads(tf.extractfile(mn).read())
                    for k in ("mapillary_image_id_img1", "mapillary_image_id_img2"):
                        if m.get(k):
                            ids.add(str(m[k]))
    return sorted(ids)


def _get(params, tok, timeout=60, tries=4):
    url = "https://graph.mapillary.com/images?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Authorization": f"OAuth {tok}"})
    last = "?"
    for a in range(tries):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=timeout).read()).get("data", []), None
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 400:
                return [], last                     # poisoned batch: caller isolates
            time.sleep(2 ** a)                       # 429/5xx: back off and retry
        except Exception as e:                                             # noqa: BLE001
            last = type(e).__name__
            time.sleep(2 ** a)
    return None, last


def _resolve_batch(chunk, tok):
    """Fetch a chunk; on HTTP 400 (a single deleted/invalid id poisons the whole batch) BINARY-SPLIT
    to isolate the poison in O(log n) requests instead of O(n) per-id GETs. Deleted ids just don't
    come back (absent from the returned data). Returns (list_of_rows, n_requests)."""
    data, err = _get({"image_ids": ",".join(chunk), "fields": FIELDS}, tok)
    if err is None:
        return data, 1
    if err != "HTTP 400" or len(chunk) == 1:
        return ([] if err == "HTTP 400" else None), 1     # single dead id -> gone; transient -> None
    mid = len(chunk) // 2
    left, nl = _resolve_batch(chunk[:mid], tok)
    right, nr = _resolve_batch(chunk[mid:], tok)
    if left is None or right is None:
        return None, 1 + nl + nr                           # a transient inside a split -> requeue all
    return left + right, 1 + nl + nr


def fetch(ids, tok, rps, batch, workers=12, ckpt_every=8000):
    """Concurrent fetch. The work is latency-bound (each request ~0.5-1s, CPU idle waiting) and a
    small deleted-id fraction forces ~most batches to binary-split, amplifying request count — so
    SERIAL at any rps is ~30 ids/s. `workers` concurrent batch-resolvers hide the latency; a shared
    429 backoff (all workers pause on rate-limit) keeps us polite. `rps` here is the ceiling of a
    token bucket the workers draw from."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    have = {}
    if os.path.exists(RAW):
        old = pd.read_parquet(RAW)
        have = {str(r.image_id): r._asdict() for r in old.itertuples(index=False)}
        print(f"  [resume] {len(have):,} ids already fetched")
    todo = [i for i in ids if i not in have]
    print(f"  {len(todo):,} ids to fetch (batch {batch}, {workers} workers, <= {rps} rps)")
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    rows = list(have.values())
    lock = threading.Lock()
    tb = {"tokens": rps, "t": time.monotonic(), "pause_until": 0.0}

    def acquire():
        while True:
            with lock:
                now = time.monotonic()
                if now < tb["pause_until"]:
                    wait = tb["pause_until"] - now
                else:
                    tb["tokens"] = min(rps, tb["tokens"] + (now - tb["t"]) * rps)
                    tb["t"] = now
                    if tb["tokens"] >= 1.0:
                        tb["tokens"] -= 1.0
                        return
                    wait = (1.0 - tb["tokens"]) / rps
            time.sleep(min(wait, 0.5))

    def get(params):                                 # rate-gated single request with 429 backoff
        acquire()
        d, e = _get(params, tok, tries=1)
        if e and (e.startswith("HTTP 429") or e.startswith("HTTP 5")):
            with lock:
                tb["pause_until"] = time.monotonic() + 5.0    # everyone eases off for 5s
        return d, e

    def resolve_chunk(chunk):
        d, e = get({"image_ids": ",".join(chunk), "fields": FIELDS})
        if e is None:
            return d
        if e != "HTTP 400" or len(chunk) == 1:
            return [] if e == "HTTP 400" else None
        mid = len(chunk) // 2
        left = resolve_chunk(chunk[:mid]); right = resolve_chunk(chunk[mid:])
        return None if (left is None or right is None) else left + right

    done_ids = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(resolve_chunk, c): c for c in chunks}
        since_ckpt = 0
        for fut in as_completed(futs):
            chunk = futs[fut]
            data = fut.result()
            if data is None:
                continue                              # transient: id stays unfetched, retried next run
            got = {str(d["id"]): d for d in data if "id" in d}
            with lock:
                for iid in chunk:
                    d = got.get(iid, {})
                    cp = d.get("camera_parameters") or [None, None, None]
                    rows.append({"image_id": iid, "camera_type": d.get("camera_type"),
                                 "focal": cp[0], "k1": cp[1], "k2": cp[2],
                                 "sequence": d.get("sequence"), "captured_at": d.get("captured_at"),
                                 "make": d.get("make"), "model": d.get("model")})
                done_ids += len(chunk); since_ckpt += len(chunk)
                if since_ckpt >= ckpt_every:
                    pd.DataFrame(rows).drop_duplicates("image_id", keep="last").to_parquet(RAW)
                    since_ckpt = 0
                    print(f"  [ckpt] {len(rows):,}/{len(ids):,} @ {time.strftime('%H:%M:%S')}",
                          flush=True)
    df = pd.DataFrame(rows).drop_duplicates("image_id", keep="last")
    df.to_parquet(RAW)
    return df


def resolve(df):
    """Per-sequence classify + nearest-in-time imputation -> lens_status + used coeffs."""
    df = df.copy()
    for c in ("focal", "k1", "k2", "captured_at"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = []
    # classify every row from its OWN params first
    recs = {}
    for r in df.itertuples(index=False):
        params = None if (r.focal is None or np.isnan(r.focal)) else [r.focal, r.k1, r.k2]
        st, f, k1, k2 = U.classify_lens(r.camera_type, params)
        recs[str(r.image_id)] = {"id": str(r.image_id), "captured_at": (0 if pd.isna(r.captured_at)
                                 else int(r.captured_at)), "status": st, "focal": f, "k1": k1, "k2": k2,
                                 "sequence": r.sequence}
    # impute within each sequence
    from collections import defaultdict
    by_seq = defaultdict(list)
    for rec in recs.values():
        by_seq[rec["sequence"]].append(rec)
    for seq, frames in by_seq.items():
        U.impute_from_siblings(frames)               # 'default' -> 'imputed' or 'unestimated'
    for r in df.itertuples(index=False):
        rec = recs[str(r.image_id)]
        st = rec["status"]
        # estimated/imputed carry usable coeffs; unestimated/excluded -> identity
        use = st in ("estimated", "imputed")
        out.append({"image_id": str(r.image_id), "camera_type": r.camera_type,
                    "focal": r.focal, "k1": r.k1, "k2": r.k2, "sequence": r.sequence,
                    "captured_at": r.captured_at, "make": r.make, "model": r.model,
                    "lens_status": st,
                    "focal_used": rec["focal"] if use else None,
                    "k1_used": rec["k1"] if use else 0.0,
                    "k2_used": rec["k2"] if use else 0.0,
                    "imputed_from": rec.get("imputed_from")})
    res = pd.DataFrame(out)
    res.to_parquet(OUT)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rps", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dirs", nargs="+", default=[f"{SEQ_DIR}/_hold_native",
                                                  f"{SEQ_DIR}/_hold_native_usb"])
    ap.add_argument("--resolve-only", action="store_true")
    a = ap.parse_args()
    if a.resolve_only:
        df = pd.read_parquet(RAW)
    else:
        tok = _token()
        dirs = [d for d in a.dirs if os.path.isdir(d)]
        print(f"[seq-backfill] dirs: {dirs}")
        ids = collect_ids(dirs)
        print(f"[seq-backfill] {len(ids):,} distinct mapillary ids")
        df = fetch(ids, tok, a.rps, a.batch, workers=a.workers)
    res = resolve(df)
    vc = res.lens_status.value_counts().to_dict()
    print(f"[seq-backfill] resolved {len(res):,} ids -> lens_status {vc}")
    barr = int(((res.k1.astype(float).abs() > 0.05) & res.lens_status.isin(["estimated", "imputed"])).sum())
    print(f"[seq-backfill] correctable with visible barrel (|k1|>0.05): {barr:,} "
          f"({100*barr/max(len(res),1):.1f}%)")
    print(f"[seq-backfill] wrote {OUT}")


if __name__ == "__main__":
    main()
