#!/usr/bin/env python
"""
phash.py — streaming 64-bit perceptual-hash pass over the v2 crop tars (WSF_READINESS M3.1).

Produces the pHash sidecar the G6 scene-dedup selector consumes (D5: "one frame per 10 m cell
per pano, via image_uid + perceptual hash"). `reshard_sequence_v2.py` explicitly declined to
compute hashes at reshard time; this is the retrofit streaming pass (~13.8M jpgs, CPU-parallel,
resumable).

Recipe (PINNED — a hash sidecar is only comparable to itself, so never change silently):
    decode jpg → grayscale ("L") → resize 32×32 (LANCZOS) → float64 → 2-D DCT-II (ortho)
    → keep the top-left 8×8 low-frequency block → median over the 63 AC coefficients
    (DC [0,0] EXCLUDED from the median, classic pHash — DC would skew it) → 64 bits
    (bit i*8+j = lowfreq[i,j] > median, row-major, bit 0 = MSB of the uint64).
Identical bytes → identical hash; mild noise/recompression → small Hamming distance; the
selector buckets on EXACT hash equality only (Hamming-radius grouping would need a
pre-registered radius — not registered, not implemented).

Parallelism/resume: one tar per worker process (ProcessPoolExecutor); each finished tar writes
`<out>/parts/<parent>__<basename>.parquet` atomically and is skipped on re-run. A tar whose
part exists but whose stat changed is recomputed (stale-part guard). `--consolidate` merges all
parts into `<out>/phash_sidecar.parquet` keyed by image_uid (uniqueness asserted, hard fail).

The sidecar is GENERATION-scoped, not backbone-scoped (all three v2 variants embed the same
tars), so its home is the hub dir: graph_pipeline/outputs_v2_7b/dedup/phash/.

CLI:
    python -m v2_dedup.phash --tar-dir DIR [--tar-dir DIR ...] --out-dir OUT \
        [--workers 8] [--consolidate] [--selftest]

Columns: image_uid | phash (uint64) | sample_key | image_type | source_tar_key
"""

import argparse
import glob
import io
import json
import os
import sys
import tarfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "outputs_v2_7b", "dedup", "phash")
SIDECAR_NAME = "phash_sidecar.parquet"
HASH_SIZE = 8
IMG_SIZE = 32


def _fail(msg):
    raise RuntimeError(f"[phash] {msg}")


def _log(msg):
    print(f"[phash] {msg}", flush=True)


# ---------------------------------------------------------------------------
# The hash itself
# ---------------------------------------------------------------------------
def phash64(img):
    """64-bit pHash of a PIL image (recipe pinned in the module docstring)."""
    from scipy.fft import dctn
    a = np.asarray(img.convert("L").resize((IMG_SIZE, IMG_SIZE),
                                           resample=1),          # 1 = Image.LANCZOS
                   dtype=np.float64)
    low = dctn(a, norm="ortho")[:HASH_SIZE, :HASH_SIZE]
    med = np.median(low.ravel()[1:])                             # DC excluded from median
    bits = (low > med).ravel()
    v = np.uint64(0)
    for b in bits:
        v = np.uint64(v << np.uint64(1)) | np.uint64(bool(b))
    return v


def phash64_bytes(jpeg_bytes):
    from PIL import Image
    return phash64(Image.open(io.BytesIO(jpeg_bytes)))


def hamming64(a, b):
    return int(bin(int(a) ^ int(b)).count("1"))


# ---------------------------------------------------------------------------
# Tar enumeration (extractor v2_shard_key convention, review C7)
# ---------------------------------------------------------------------------
def v2_shard_key(path):
    rp = os.path.realpath(path)
    return f"{os.path.basename(os.path.dirname(rp))}__{os.path.basename(rp)}"


def enumerate_tar_map(tar_dirs):
    by_realpath = {}
    for d in tar_dirs:
        if not os.path.isdir(d):
            _fail(f"--tar-dir {d!r} is not a directory")
        for p in sorted(glob.glob(os.path.join(d, "*.tar"))):
            by_realpath.setdefault(os.path.realpath(p), p)
    offenders = sorted(os.path.basename(rp) for rp in by_realpath
                       if os.path.basename(rp).startswith("dataset-"))
    if offenders:
        _fail(f"{len(offenders)} v1 'dataset-*' tar(s) in the allow-list "
              f"(e.g. {offenders[:3]}) — the phash pass covers v2 tars only.")
    tar_map = {}
    for rp in sorted(by_realpath):
        key = v2_shard_key(rp)
        if key in tar_map:
            _fail(f"shard-key collision {key!r}: {tar_map[key]!r} vs {by_realpath[rp]!r}")
        tar_map[key] = by_realpath[rp]
    if not tar_map:
        _fail("0 tars found — a run that finds no input is a misconfiguration, "
              "not a success.")
    return tar_map


# ---------------------------------------------------------------------------
# Per-tar worker (runs in a subprocess)
# ---------------------------------------------------------------------------
def _uid_for(meta, image_type, tar_key, key):
    if image_type == "img":
        uid = meta.get("image_uid")
    else:
        uid = meta.get(f"image_uid_{image_type}")
    if not uid:
        _fail(f"{tar_key}/{key}: meta.json carries no image_uid for {image_type!r}")
    return uid


def hash_one_tar(tar_key, tar_path, out_dir):
    """Hash every jpg member of one tar; write the part parquet atomically.
    Returns (tar_key, n_rows). Any structural problem raises (never a silent skip)."""
    metas, jpgs = {}, []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            n = m.name
            if n.endswith(".meta.json"):
                f = tf.extractfile(m)
                metas[n[:-10]] = json.loads(f.read().decode())
            elif n.endswith(".jpg"):
                stem = n[:-4]                                   # <key>.<image_type>
                key, _, image_type = stem.rpartition(".")
                if image_type not in ("img1", "img2", "img"):
                    _fail(f"{tar_key}: unrecognized jpg member {n!r} "
                          f"(expected <key>.img1/.img2/.img)")
                f = tf.extractfile(m)
                jpgs.append((key, image_type, phash64_bytes(f.read())))
    if not jpgs:
        _fail(f"{tar_key}: no jpg members")
    rows = {"image_uid": [], "phash": [], "sample_key": [], "image_type": []}
    for key, image_type, h in jpgs:
        meta = metas.get(key)
        if meta is None:
            _fail(f"{tar_key}/{key}: jpg member without meta.json — identity payload "
                  f"unavailable")
        rows["image_uid"].append(_uid_for(meta, image_type, tar_key, key))
        rows["phash"].append(h)
        rows["sample_key"].append(key)
        rows["image_type"].append(image_type)
    df = pd.DataFrame(rows)
    df["phash"] = df["phash"].astype(np.uint64)
    df["source_tar_key"] = tar_key
    st = os.stat(tar_path)
    part = part_path(out_dir, tar_key)
    df.to_parquet(part + ".tmp", index=False)
    os.replace(part + ".tmp", part)
    with open(part + ".stat", "w") as f:
        json.dump({"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                   "n_rows": int(len(df))}, f)
    return tar_key, len(df)


def part_path(out_dir, tar_key):
    return os.path.join(out_dir, "parts", tar_key.replace(".tar", "") + ".parquet")


def _part_is_fresh(out_dir, tar_key, tar_path):
    part = part_path(out_dir, tar_key)
    stat = part + ".stat"
    if not (os.path.exists(part) and os.path.exists(stat)):
        return False
    try:
        with open(stat) as f:
            rec = json.load(f)
    except Exception:                                            # noqa: BLE001
        return False
    st = os.stat(tar_path)
    return rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------
def run_pass(tar_dirs, out_dir, workers=8):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    tar_map = enumerate_tar_map(tar_dirs)
    os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
    todo = [(k, p) for k, p in sorted(tar_map.items())
            if not _part_is_fresh(out_dir, k, p)]
    _log(f"{len(tar_map)} tar(s); {len(tar_map) - len(todo)} fresh part(s) skipped; "
         f"{len(todo)} to hash (workers={workers})")
    if not todo:
        return 0
    t0 = time.time()
    n_done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(hash_one_tar, k, p, out_dir): k for k, p in todo}
        for fut in as_completed(futs):
            tar_key, n = fut.result()                            # raises loudly on failure
            n_done += 1
            if n_done % 25 == 0 or n_done == len(todo):
                _log(f"  {n_done}/{len(todo)} tars ({time.time() - t0:.0f}s; "
                     f"last: {tar_key} → {n} rows)")
    return 0


def consolidate(out_dir):
    parts = sorted(glob.glob(os.path.join(out_dir, "parts", "*.parquet")))
    if not parts:
        _fail(f"no part files under {out_dir}/parts — run the hashing pass first.")
    _log(f"consolidating {len(parts)} part file(s) ...")
    df = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
    dup = df["image_uid"].duplicated()
    if dup.any():
        ex = df.loc[dup, "image_uid"].head(3).tolist()
        _fail(f"image_uid NOT unique across parts: {int(dup.sum())} duplicate row(s) "
              f"(e.g. {ex}) — overlapping tar dirs or a re-emitted crop; fix the "
              f"allow-list before consolidating.")
    out = os.path.join(out_dir, SIDECAR_NAME)
    df = df.sort_values("image_uid").reset_index(drop=True)
    df.to_parquet(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    _log(f"wrote {out} ({len(df):,} rows)")
    return out


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest():
    import tempfile
    from PIL import Image

    def jpg_bytes(seed, noise=0.0):
        rng = np.random.default_rng(seed)
        a = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
        # smooth so pHash has real low-frequency structure
        a = np.repeat(np.repeat(a[::8, ::8], 8, axis=0), 8, axis=1)
        if noise:
            a = np.clip(a.astype(np.int16)
                        + rng.integers(-int(noise * 255), int(noise * 255) + 1,
                                       a.shape), 0, 255).astype(np.uint8)
        b = io.BytesIO()
        Image.fromarray(a).save(b, format="JPEG", quality=92)
        return b.getvalue()

    # --- hash properties ---
    base = jpg_bytes(0)
    assert phash64_bytes(base) == phash64_bytes(base), "not deterministic"
    h0 = phash64_bytes(jpg_bytes(0))
    h0n = phash64_bytes(jpg_bytes(0, noise=0.02))
    h1 = phash64_bytes(jpg_bytes(1))
    d_near, d_far = hamming64(h0, h0n), hamming64(h0, h1)
    assert d_near <= 10, f"noised twin too far: {d_near}"
    assert d_far >= 16, f"different image too close: {d_far}"
    assert isinstance(h0, np.uint64)
    print(f"[selftest] hash properties PASS (near={d_near}, far={d_far})")

    # --- streaming pass + resume + consolidation over fixture tars ---
    def write_tar(path, samples):
        with tarfile.open(path, "w") as tf:
            for key, members, meta in samples:
                for mname, data in members:
                    ti = tarfile.TarInfo(mname)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                mb = json.dumps(meta).encode()
                ti = tarfile.TarInfo(f"{key}.meta.json")
                ti.size = len(mb)
                tf.addfile(ti, io.BytesIO(mb))

    with tempfile.TemporaryDirectory(prefix="phash_selftest_") as root:
        d1 = os.path.join(root, "fov90")
        d2 = os.path.join(root, "native")
        out = os.path.join(root, "out")
        os.makedirs(d1)
        os.makedirs(d2)
        # pair tar: 2 samples = 4 jpgs (img2 of sample 1 is a byte-copy of img1 of
        # sample 0 → exact hash match, the selector's bucket case)
        shared = jpg_bytes(7)
        pair = [("k0", [("k0.img1.jpg", shared), ("k0.img2.jpg", jpg_bytes(8))],
                 {"image_uid_img1": "uidA1", "image_uid_img2": "uidA2"}),
                ("k1", [("k1.img1.jpg", shared), ("k1.img2.jpg", jpg_bytes(9))],
                 {"image_uid_img1": "uidB1", "image_uid_img2": "uidB2"})]
        write_tar(os.path.join(d1, "corrected-google-000000.tar"), pair)
        single = [("e0", [("e0.img.jpg", jpg_bytes(10))], {"image_uid": "uidC"}),
                  ("e1", [("e1.img.jpg", jpg_bytes(11))], {"image_uid": "uidD"})]
        write_tar(os.path.join(d2, "expansion-mapillary_expansion-000000.tar"), single)

        run_pass([d1, d2], out, workers=2)
        sidecar = consolidate(out)
        df = pd.read_parquet(sidecar)
        assert len(df) == 6 and df["image_uid"].is_unique
        assert df["phash"].dtype == np.uint64
        byuid = dict(zip(df["image_uid"], df["phash"]))
        assert byuid["uidA1"] == byuid["uidB1"], "byte-identical jpgs must hash equal"
        assert byuid["uidA1"] != byuid["uidC"]
        print("[selftest] streaming pass + consolidation PASS")

        # resume: second pass hashes nothing (all parts fresh)
        parts_mtime = {p: os.stat(p).st_mtime_ns
                       for p in glob.glob(os.path.join(out, "parts", "*.parquet"))}
        run_pass([d1, d2], out, workers=2)
        assert all(os.stat(p).st_mtime_ns == m for p, m in parts_mtime.items()), \
            "resume re-hashed fresh parts"
        print("[selftest] resume PASS")

        # stale-part guard: touching a tar forces a re-hash
        tp = os.path.join(d1, "corrected-google-000000.tar")
        os.utime(tp, ns=(time.time_ns(), time.time_ns()))
        run_pass([d1, d2], out, workers=2)
        pp = part_path(out, "fov90__corrected-google-000000.tar")
        assert os.stat(pp).st_mtime_ns != parts_mtime[pp], "stale part not re-hashed"
        print("[selftest] stale-part guard PASS")

        # negatives
        def expect_fail(desc, fn):
            try:
                fn()
            except RuntimeError as e:
                print(f"[selftest] negative '{desc}' correctly raised: "
                      f"{str(e).splitlines()[0][:90]}")
                return
            raise AssertionError(f"negative '{desc}' did NOT raise")

        # duplicate image_uid across tars
        write_tar(os.path.join(d2, "expansion-mapillary_expansion-000001.tar"),
                  [("e9", [("e9.img.jpg", jpg_bytes(12))], {"image_uid": "uidC"})])
        run_pass([d1, d2], out, workers=2)
        expect_fail("duplicate uid at consolidation", lambda: consolidate(out))
        os.remove(os.path.join(d2, "expansion-mapillary_expansion-000001.tar"))
        # missing meta
        write_tar(os.path.join(d2, "expansion-mapillary_expansion-000002.tar"),
                  [("e8", [("e8.img.jpg", jpg_bytes(13))], {"image_uid": "uidE"})])
        # rewrite it without the meta member
        p = os.path.join(d2, "expansion-mapillary_expansion-000002.tar")
        with tarfile.open(p, "w") as tf:
            data = jpg_bytes(13)
            ti = tarfile.TarInfo("e8.img.jpg")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        expect_fail("jpg without meta", lambda: hash_one_tar(
            "native__expansion-mapillary_expansion-000002.tar", p, out))
        # dataset-* refusal
        open(os.path.join(d1, "dataset-unified-000.tar"), "wb").close()
        expect_fail("dataset-* tar refused", lambda: enumerate_tar_map([d1]))

        print("[selftest] ALL PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="streaming 64-bit pHash sidecar over v2 crop tars "
                    "(WSF_READINESS M3.1; G6/D5 dedup input)")
    ap.add_argument("--tar-dir", action="append", dest="tar_dirs", metavar="DIR",
                    help="allow-listed tar directory (repeatable, non-recursive)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT,
                    help=f"sidecar/part output dir (default {DEFAULT_OUT})")
    ap.add_argument("--workers", type=int, default=8,
                    help="hashing processes (default 8; keep ≤ cores/2 on a busy box)")
    ap.add_argument("--consolidate", action="store_true",
                    help="merge the per-tar parts into phash_sidecar.parquet "
                         "(run after the hashing pass drains)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if not args.tar_dirs and not args.consolidate:
        ap.error("--tar-dir is required (or --consolidate over existing parts, "
                 "or --selftest)")
    if args.tar_dirs:
        run_pass(args.tar_dirs, args.out_dir, workers=args.workers)
    if args.consolidate:
        consolidate(args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
