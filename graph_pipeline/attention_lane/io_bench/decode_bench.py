#!/usr/bin/env python
"""Single-read data path, CPU side, part 1: tar read + JPEG decode + 518 centre crop (read-only; CPU only; no model).

Measures, on ONE real corpus shard, the stream's own code paths (imported, not reimplemented):
  scripts/archive_ingestion/extract_vitl_patch_stream.py  _decode (:305-324), iter_tar_members (:327-341),
  decoded_batches (:344-366), load_cls_shard (:167-172), resolve_tar (:145-164), member_name (:130-131).

Subcommands
  shard <stem>   1. cold sequential tar scan (the stream's streaming tarfile read): MB/s, members/s, wanted count;
                    the first N_KEEP wanted members' bytes are kept in memory for 2-3.
                 2. one decode worker, pinned to one core, 1 thread: ms per image, split into JPEG decode (open +
                    convert RGB), resize (bicubic, shortest edge -> 518) and crop + array; image sizes seen.
                 3. pool scaling: k = 1, 2, 4, 6, 8 decode processes (the stream's mp fork Pool + imap_unordered,
                    chunksize 4) over the kept bytes, children pinned to the bench cores: aggregate images/s.
                 4. end-to-end: decoded_batches(tar, wanted, batch 32, workers 6) over the whole shard (now in the page
                    cache, so this is the decode-side ceiling of the stream's feeder, not a disk figure).
  feeder <stem>  the stream's feeder at 2 / 4 / 8 decode processes (page cache warm), with the parent's CPU share.
  peek           image-size side sample: the first 40 wanted members of the median shard of every source group
                 (a few MB per tar), each decoded once by one pinned worker (ms per image). Labelled a side sample.

Every figure goes to io_bench/decode_bench_<cmd>.json; the machine's load average and the bench cores are recorded.
Run (CPU only, nice 10, <= 8 cores):
  CUDA_VISIBLE_DEVICES= nice -n 10 <dinotxt python> decode_bench.py shard <stem> --cores 16-23
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
R = "/home/jubooz/landscape_signatures"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "scripts", "archive_ingestion"))
import extract_vitl_patch_stream as X                                  # noqa: E402  (the stream's own code)

N_KEEP = 1200
CROP = X.CROP


def parse_cores(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def loadavg():
    return [round(x, 2) for x in os.getloadavg()]


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


def q(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": round(float(v.mean()), 3), "p10": round(float(np.quantile(v, .1)), 3),
            "median": round(float(np.median(v)), 3), "p90": round(float(np.quantile(v, .9)), 3),
            "max": round(float(v.max()), 3)}


def timed_decode(b):
    """_decode's exact steps with a clock between them (same calls, same order, same result)."""
    from PIL import Image
    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(b)).convert("RGB")
    t1 = time.perf_counter()
    w, h = img.size
    resized = (w, h) != (CROP, CROP)
    if resized:
        sc = CROP / min(w, h)
        img = img.resize((max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)), Image.BICUBIC)
    t2 = time.perf_counter()
    if resized:
        w2, h2 = img.size
        dx, dy = (w2 - CROP) // 2, (h2 - CROP) // 2
        img = img.crop((dx, dy, dx + CROP, dy + CROP))
    a = np.ascontiguousarray(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1))
    t3 = time.perf_counter()
    return a, (w, h), (t1 - t0, t2 - t1, t3 - t2)


_CORES = []


def _pin_child(cores):
    try:
        k = mp.current_process()._identity[0] - 1 if mp.current_process()._identity else 0
        os.sched_setaffinity(0, {cores[k % len(cores)]})
    except Exception:
        pass


def cmd_shard(a):
    cores = parse_cores(a.cores)
    os.sched_setaffinity(0, {cores[0]})
    stem = a.stem
    keys, types = X.load_cls_shard(stem)
    tar_path = X.resolve_tar(stem)
    assert tar_path, stem
    wanted = {X.member_name(k, t): i for i, (k, t) in enumerate(zip(keys, types))}
    res = {"stem": stem, "tar_path": tar_path, "tar_realpath": os.path.realpath(tar_path),
           "tar_bytes": os.path.getsize(tar_path), "rows": len(keys), "cores": cores, "loadavg_start": loadavg()}
    print(json.dumps(res), flush=True)

    # 1. cold sequential scan (the stream's streaming read), keeping the first N_KEEP wanted members
    import tarfile
    kept, n_members, n_wanted, nbytes_wanted = [], 0, 0, 0
    t0 = time.perf_counter()
    with tarfile.open(tar_path, "r|") as tf:
        for m in tf:
            n_members += 1
            row = wanted.get(m.name)
            if row is None or not m.isfile():
                continue
            b = tf.extractfile(m).read()
            n_wanted += 1
            nbytes_wanted += len(b)
            if len(kept) < N_KEEP:
                kept.append(b)
    dt = time.perf_counter() - t0
    res["scan"] = {"seconds": round(dt, 2), "MB_per_s": round(res["tar_bytes"] / dt / 1e6, 1),
                   "members": n_members, "wanted_found": n_wanted, "wanted_listed": len(wanted),
                   "wanted_jpeg_MB": round(nbytes_wanted / 1e6, 1),
                   "wanted_jpeg_kB_mean": round(nbytes_wanted / max(n_wanted, 1) / 1e3, 1),
                   "wanted_per_s_if_scan_only": round(n_wanted / dt, 1),
                   "note": "first read of the tar in this session; the page cache may already hold part of it "
                           "(no root to drop caches), so this is an upper bound on a truly cold read"}
    print(json.dumps(res["scan"]), flush=True)

    # 2. one pinned worker, 1 thread, step split
    t_dec, t_res, t_crop, sizes = [], [], [], []
    for b in kept[:5]:
        timed_decode(b)                                                  # warm-up
    t0 = time.perf_counter()
    for b in kept:
        arr, wh, (d1, d2, d3) = timed_decode(b)
        t_dec.append(d1 * 1e3); t_res.append(d2 * 1e3); t_crop.append(d3 * 1e3); sizes.append(wh)
    tot = time.perf_counter() - t0
    # identity with the stream's _decode on a few (the split must not change the result)
    for b in kept[:20]:
        assert np.array_equal(timed_decode(b)[0], X._decode((0, b))[1])
    px = np.array([w * h for w, h in sizes], float)
    res["one_worker"] = {"core": cores[0], "images": len(kept), "images_per_s": round(len(kept) / tot, 1),
                         "ms_per_image": q(np.array(t_dec) + np.array(t_res) + np.array(t_crop)),
                         "ms_decode_jpeg": q(t_dec), "ms_resize_bicubic": q(t_res), "ms_crop_array": q(t_crop),
                         "megapixels": q(px / 1e6),
                         "size_counts_top": sorted(((f"{w}x{h}", int(c)) for (w, h), c in
                                                    zip(*np.unique(np.array(sizes), axis=0, return_counts=True))),
                                                   key=lambda t: -t[1])[:8],
                         "share_already_518": round(float(np.mean([s == (CROP, CROP) for s in sizes])), 4),
                         "identity_with_stream_decode": "20/20 byte-identical"}
    print(json.dumps(res["one_worker"]), flush=True)

    # 3. pool scaling over the kept bytes (the stream's pool type)
    items = [(i, b) for i, b in enumerate(kept)]
    scal = []
    for k in [1, 2, 4, 6, 8]:
        if k > len(cores):
            break
        with mp.get_context("fork").Pool(k, initializer=_pin_child, initargs=(cores,)) as pool:
            list(pool.imap_unordered(X._decode, items[:8 * k], chunksize=4))       # warm the children
            t0 = time.perf_counter()
            n = sum(1 for _ in pool.imap_unordered(X._decode, items, chunksize=4))
            dt = time.perf_counter() - t0
        scal.append({"workers": k, "images_per_s": round(n / dt, 1), "per_worker": round(n / dt / k, 1)})
        print(json.dumps(scal[-1]), flush=True)
    res["pool_scaling"] = scal

    # 4. the stream's feeder end to end (whole shard, page cache warm), 6 workers, batch 32
    os.sched_setaffinity(0, set(cores))
    t0 = time.perf_counter()
    n = nb = 0
    first = None
    for rows, x in X.decoded_batches(tar_path, wanted, 32, 6):
        if rows == "failed":
            res_failed = len(x)
            continue
        n += len(rows); nb += 1
        if first is None:
            first = time.perf_counter() - t0
    dt = time.perf_counter() - t0
    res["feeder_end_to_end"] = {"workers": 6, "batch": 32, "images": n, "failed": res_failed, "batches": nb,
                                "seconds": round(dt, 2), "images_per_s": round(n / dt, 1),
                                "first_batch_s": round(first or 0, 2),
                                "note": "decode processes may run on any of the bench cores (parent affinity inherited)"}
    print(json.dumps(res["feeder_end_to_end"]), flush=True)
    res["loadavg_end"] = loadavg()
    res["max_rss_GB_parent"] = rss_gb()
    res["max_rss_GB_children"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 3)
    json.dump(res, open(os.path.join(HERE, "decode_bench_shard.json"), "w"), indent=1)
    return 0


def cmd_peek(a):
    import tarfile
    import pandas as pd
    cores = parse_cores(a.cores)
    os.sched_setaffinity(0, {cores[0]})
    d = pd.read_csv(os.path.join(HERE, "corpus_inventory_shards.csv"))
    out = {"cores": cores[:1], "loadavg_start": loadavg(), "groups": {},
           "note": "SIDE SAMPLE: first 40 wanted members of each group's median shard; not the one-shard measurement"}
    for g, x in d[d.n_done > 0].groupby("source_group"):
        x = x.sort_values("rows")
        stem = x.iloc[len(x) // 2].stem
        keys, types = X.load_cls_shard(stem)
        wanted = {X.member_name(k, t) for k, t in zip(keys, types)}
        tp = X.resolve_tar(stem)
        bs = []
        with tarfile.open(tp, "r|") as tf:
            for m in tf:
                if m.name in wanted and m.isfile():
                    bs.append(tf.extractfile(m).read())
                    if len(bs) == 40:
                        break
        for b in bs[:3]:
            timed_decode(b)
        ms, sz = [], []
        for b in bs:
            _, wh, t = timed_decode(b)
            ms.append(sum(t) * 1e3); sz.append(wh)
        out["groups"][g] = {"stem": stem, "n": len(bs), "jpeg_kB_mean": round(float(np.mean([len(b) for b in bs])) / 1e3, 1),
                            "ms_per_image": q(ms), "images_per_s_one_worker": round(1e3 / float(np.mean(ms)), 1),
                            "megapixels_median": round(float(np.median([w * h for w, h in sz])) / 1e6, 3),
                            "sizes_top": sorted(((f"{w}x{h}", int(c)) for (w, h), c in
                                                 zip(*np.unique(np.array(sz), axis=0, return_counts=True))),
                                                key=lambda t: -t[1])[:3]}
        print(g, json.dumps(out["groups"][g]), flush=True)
    out["loadavg_end"] = loadavg()
    json.dump(out, open(os.path.join(HERE, "decode_bench_peek.json"), "w"), indent=1)
    return 0


def cmd_feeder(a):
    """The stream's feeder (decoded_batches) at several worker counts on the same shard (page cache warm after
    `shard`), with the parent's own CPU time, to show where its ceiling sits."""
    cores = parse_cores(a.cores)
    os.sched_setaffinity(0, set(cores))
    keys, types = X.load_cls_shard(a.stem)
    tar_path = X.resolve_tar(a.stem)
    wanted = {X.member_name(k, t): i for i, (k, t) in enumerate(zip(keys, types))}
    import tarfile
    t0 = time.perf_counter()
    nb = 0
    with tarfile.open(tar_path, "r|") as tf:
        for m in tf:
            if m.name in wanted and m.isfile():
                nb += len(tf.extractfile(m).read())
    warm = time.perf_counter() - t0
    out = {"stem": a.stem, "cores": cores, "loadavg_start": loadavg(),
           "warm_scan": {"seconds": round(warm, 2), "MB_per_s": round(os.path.getsize(tar_path) / warm / 1e6, 1)},
           "runs": []}
    print(json.dumps(out["warm_scan"]), flush=True)
    for k in [int(v) for v in a.workers.split(",")]:
        c0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        n = 0
        for rows, x in X.decoded_batches(tar_path, wanted, 32, k):
            if rows != "failed":
                n += len(rows)
        dt = time.perf_counter() - t0
        c1 = resource.getrusage(resource.RUSAGE_SELF)
        r = {"workers": k, "images": n, "seconds": round(dt, 2), "images_per_s": round(n / dt, 1),
             "parent_cpu_share": round(((c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime)) / dt, 2)}
        out["runs"].append(r)
        print(json.dumps(r), flush=True)
    out["loadavg_end"] = loadavg()
    json.dump(out, open(os.path.join(HERE, "decode_bench_feeder.json"), "w"), indent=1)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shard"); p.add_argument("stem"); p.add_argument("--cores", default="16-23")
    p.set_defaults(fn=cmd_shard)
    p = sub.add_parser("peek"); p.add_argument("--cores", default="16-23"); p.set_defaults(fn=cmd_peek)
    p = sub.add_parser("feeder"); p.add_argument("stem"); p.add_argument("--cores", default="16-23")
    p.add_argument("--workers", default="2,4,8"); p.set_defaults(fn=cmd_feeder)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
