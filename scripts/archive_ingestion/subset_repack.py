#!/usr/bin/env python
"""subset_repack.py — repack registered core-subset rows from pool tars into core tars.

The registered core-subset id lists (v2_data/{flickr,commons}/core_subset_ids_final.parquet)
select ~595k of the downloaded Flickr/Commons pool photos into the CORE dataset. Extraction
is tar-granular, so the subset rows — scattered across the fetchers' pool tars — must be
repacked into dedicated core tars:

  flickr  pool  v2_data/corrected_crops/flickr/native/corrected-flickr-NNNNNN.tar
          core  v2_data/corrected_crops/flickr_core/native/corrected-flickrcore-NNNNNN.tar
  commons pool  v2_data/corrected_crops/commons/native/corrected-commons-NNNNNN.tar
          core  v2_data/corrected_crops/commons_core/native/corrected-commonscore-NNNNNN.tar

Members are copied VERBATIM byte-for-byte (both <key>.img.jpg and <key>.meta.json) — no
re-encoding, no meta rewriting: provider stays flickr/commons and the meta's image_uid is
already correct. The core tar basenames parse through build_corrected_manifest.
source_dataset_of as "corrected-flickrcore" / "corrected-commonscore" (verified by
--selftest against the REAL function), so s01-side source detection distinguishes the core
lane with zero special-casing; the fetchers' one documented integration edit
(CROP_VERSION_EXPECTED["flickr"/"commons"] = {0, 3}) covers these tars too, since the meta
payloads are the fetchers' own bytes.

Downloads are still in progress, so the repack is INCREMENTAL: each run scans the pool
tars not yet fully processed, copies subset members into rolling output tars (SHARD_SIZE
members, .part + atomic rename), and is idempotent/resumable; later runs pick up newly
downloaded pool tars until the subset is fully covered. Only FINALIZED pool .tar files are
read — never a fetcher's in-flight .part.

Ledger-on-close discipline (the 2026-07-30 flickr_fetch_pack lesson, extended):
  * State lives in <out_dir>/repack_state/: done_pool_tars.txt + packed_ids.txt.
  * Pool tars are processed SEQUENTIALLY; a pool tar is ledgered into done_pool_tars.txt
    only AFTER the output tar holding its members is FINALIZED (the current output tar is
    closed before the pending batch of pool-tar names is ledgered; a pool tar contributing
    nothing to an open shard is ledgered immediately). Packed keys are ledgered into
    packed_ids.txt only at shard finalize — never per-add.
  * On resume, unledgered pool tars are re-scanned and the copier skips sample_keys already
    in finalized output tars (packed_ids.txt, self-healed from output-tar listings: the last
    finalized tar is re-listed each start to close the rename-vs-ledger crash window, and a
    missing packed_ids.txt is fully rebuilt from all output-tar listings).
  * An orphaned output .part from a kill is overwritten on resume (same idx); its members
    were never ledgered, so they are re-copied exactly once.

Completion report per run: subset size, packed so far, still-missing (subset ids not yet
seen in any pool tar — not yet downloaded, or dropped by fetch QC), pool tars
scanned/total. Final line is "REPACK_COMPLETE" (missing == 0) or
"REPACK_PARTIAL n_missing=N" — both exit 0; partial is normal mid-download.

Usage:
  python subset_repack.py --selftest        # OFFLINE: synthetic tars in a temp dir
  python subset_repack.py --lane flickr     # incremental repack, flickr lane
  python subset_repack.py --lane commons
  python subset_repack.py --lane both
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "scripts", "archive_ingestion"))

SHARD_SIZE = int(os.environ.get("SUBSET_REPACK_SHARD_SIZE", "2000"))   # members (=keys) per tar
STATE_DIRNAME = "repack_state"

LANES = {
    "flickr": {
        "subset_parquet": f"{REPO}/v2_data/flickr/core_subset_ids_final.parquet",
        "pool_dir": f"{REPO}/v2_data/corrected_crops/flickr/native",
        "pool_prefix": "corrected-flickr",
        "out_dir": f"{REPO}/v2_data/corrected_crops/flickr_core/native",
        "out_prefix": "corrected-flickrcore",
    },
    "commons": {
        "subset_parquet": f"{REPO}/v2_data/commons/core_subset_ids_final.parquet",
        "pool_dir": f"{REPO}/v2_data/corrected_crops/commons/native",
        "pool_prefix": "corrected-commons",
        "out_dir": f"{REPO}/v2_data/corrected_crops/commons_core/native",
        "out_prefix": "corrected-commonscore",
    },
}


def verdict(n_missing):
    return "REPACK_COMPLETE" if n_missing == 0 else "REPACK_PARTIAL n_missing=%d" % n_missing


def finalized_tars(dir_, prefix):
    """Sorted absolute paths of FINALIZED <prefix>-NNNNNN.tar files (never .part)."""
    if not os.path.isdir(dir_):
        return []
    rx = re.compile(re.escape(prefix) + r"-\d+\.tar$")
    return sorted(os.path.join(dir_, f) for f in os.listdir(dir_) if rx.fullmatch(f))


def keys_in_tar(path):
    """Set of sample_keys (member-name stems) present in a tar."""
    keys = set()
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            if m.name.endswith(".img.jpg"):
                keys.add(m.name[: -len(".img.jpg")])
            elif m.name.endswith(".meta.json"):
                keys.add(m.name[: -len(".meta.json")])
    return keys


def load_subset_ids(parquet_path):
    import pandas as pd
    s = pd.read_parquet(parquet_path, columns=["photo_id"])["photo_id"]
    s = s.dropna()                     # astype(str) would preserve NaN as "nan" (repo lesson)
    return set(s.astype(str))


def _append_lines(path, lines):
    with open(path, "a") as f:
        for ln in lines:
            f.write(ln + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_lines(path):
    if not os.path.exists(path):
        return set()
    return set(ln.strip() for ln in open(path) if ln.strip())


class RepackWriter:
    """Crash-safe rolling tar writer: <prefix>-NNNNNN.tar via .part + atomic rename
    (mirrors flickr/commons_fetch_pack.ShardWriter). Ledger-on-close discipline
    (2026-07-30 lesson): packed keys AND the pool tars feeding the open shard are
    ledgered ONLY at shard finalize — per-add ledgering loses the in-flight .part's
    members on any kill/restart. An orphaned .part is safely overwritten on resume
    (same idx)."""

    def __init__(self, out_dir, prefix, packed_ledger, pool_ledger, shard_size=SHARD_SIZE):
        self.out_dir = out_dir
        self.prefix = prefix
        self.packed_ledger = packed_ledger
        self.pool_ledger = pool_ledger
        self.shard_size = shard_size
        self.pending_keys = []
        self.pending_pools = []
        os.makedirs(out_dir, exist_ok=True)
        existing = finalized_tars(out_dir, prefix)
        self.idx = (max(int(os.path.basename(f).split("-")[-1].split(".")[0]) for f in existing) + 1
                    if existing else 0)
        self.tf = None
        self.n_in_shard = 0
        self.n_keys_written = 0
        self.n_tars_written = 0

    def _open(self):
        self.part = os.path.join(self.out_dir, "%s-%06d.tar.part" % (self.prefix, self.idx))
        self.final = self.part[:-5]
        self.tf = tarfile.open(self.part, "w")

    def add(self, key, members):
        """members = [(TarInfo, bytes), ...] — copied verbatim from the pool tar."""
        if self.tf is None:
            self._open()
        for ti, data in members:
            self.tf.addfile(ti, io.BytesIO(data))
        self.pending_keys.append(key)
        self.n_in_shard += 1
        if self.n_in_shard >= self.shard_size:
            self.close()

    def pool_done(self, basename):
        """A pool tar is fully scanned. Ledgered immediately iff no shard is open
        (none of its members are in flight); else queued until the shard finalizes."""
        if self.tf is None:
            _append_lines(self.pool_ledger, [basename])
        else:
            self.pending_pools.append(basename)

    def close(self):
        if self.tf is not None:
            self.tf.close()
            os.replace(self.part, self.final)          # finalize FIRST ...
            _append_lines(self.packed_ledger, self.pending_keys)   # ... then ledger keys
            self.n_keys_written += len(self.pending_keys)
            self.pending_keys = []
            self.tf = None
            self.n_in_shard = 0
            self.n_tars_written += 1
            self.idx += 1
        if self.pending_pools:                          # ... then the pool tars it covered
            _append_lines(self.pool_ledger, self.pending_pools)
            self.pending_pools = []


def load_packed(packed_ledger, out_dir, prefix, tag):
    """packed_ids set with self-heal: the ledger is written AFTER the tar rename, so a
    crash in that window leaves the LAST finalized tar unledgered — re-list it each start.
    A missing ledger (with output tars present) is fully rebuilt from tar listings."""
    tars = finalized_tars(out_dir, prefix)
    if os.path.exists(packed_ledger):
        packed = _read_lines(packed_ledger)
        if tars:
            heal = keys_in_tar(tars[-1]) - packed
            if heal:
                print("[%s] self-heal: %d keys in %s were unledgered (crash window) — ledgering"
                      % (tag, len(heal), os.path.basename(tars[-1])), flush=True)
                _append_lines(packed_ledger, sorted(heal))
                packed |= heal
        return packed
    packed = set()
    if tars:
        print("[%s] packed_ids.txt missing — rebuilding from %d output tar listing(s)"
              % (tag, len(tars)), flush=True)
        for t in tars:
            packed |= keys_in_tar(t)
        _append_lines(packed_ledger, sorted(packed))
    return packed


def scan_pool_tar(path, wanted, packed):
    """[(key, [(TarInfo, bytes), (TarInfo, bytes)]), ...] for subset keys in this tar that
    are not yet packed. Both members (.img.jpg + .meta.json) are required; bytes verbatim."""
    picked = []
    with tarfile.open(path) as tf:
        by_key = {}
        for m in tf.getmembers():
            if m.name.endswith(".img.jpg"):
                key, slot = m.name[: -len(".img.jpg")], 0
            elif m.name.endswith(".meta.json"):
                key, slot = m.name[: -len(".meta.json")], 1
            else:
                continue
            if key not in wanted or key in packed:
                continue
            by_key.setdefault(key, [None, None])[slot] = m
        for key, pair in sorted(by_key.items()):
            if pair[0] is None or pair[1] is None:
                print("[warn] %s: key %s missing its %s member — skipped (may complete in "
                      "a later pool tar)" % (os.path.basename(path), key,
                                             ".img.jpg" if pair[0] is None else ".meta.json"),
                      flush=True)
                continue
            members = []
            for m in pair:
                data = tf.extractfile(m).read()
                ti = tarfile.TarInfo(m.name)
                ti.size = len(data)
                ti.mtime = m.mtime
                ti.mode = m.mode
                members.append((ti, data))
            picked.append((key, members))
    return picked


def run_lane(name, cfg, shard_size=SHARD_SIZE):
    if not os.path.exists(cfg["subset_parquet"]):
        sys.exit("[%s] no subset id list at %s" % (name, cfg["subset_parquet"]))
    subset = load_subset_ids(cfg["subset_parquet"])

    state_dir = os.path.join(cfg["out_dir"], STATE_DIRNAME)
    os.makedirs(state_dir, exist_ok=True)
    packed_ledger = os.path.join(state_dir, "packed_ids.txt")
    pool_ledger = os.path.join(state_dir, "done_pool_tars.txt")

    packed = load_packed(packed_ledger, cfg["out_dir"], cfg["out_prefix"], name)
    done_pool = _read_lines(pool_ledger)
    pool = finalized_tars(cfg["pool_dir"], cfg["pool_prefix"])
    if not pool:
        print("[%s] warn: no finalized pool tars under %s yet" % (name, cfg["pool_dir"]),
              flush=True)
    todo = [p for p in pool if os.path.basename(p) not in done_pool]
    print("[%s] subset=%d already_packed=%d pool_tars=%d (%d scanned, %d to scan)"
          % (name, len(subset), len(packed & subset), len(pool),
             len(pool) - len(todo), len(todo)), flush=True)

    writer = RepackWriter(cfg["out_dir"], cfg["out_prefix"], packed_ledger, pool_ledger,
                          shard_size=shard_size)
    n_skipped = 0
    for i, pt in enumerate(todo, 1):
        try:
            picked = scan_pool_tar(pt, subset, packed)
        except (tarfile.TarError, OSError) as e:
            print("[%s] warn: unreadable pool tar %s (%s) — left unledgered, will retry "
                  "next run" % (name, os.path.basename(pt), e), flush=True)
            n_skipped += 1
            continue
        for key, members in picked:
            writer.add(key, members)
            packed.add(key)
        writer.pool_done(os.path.basename(pt))
        if i % 100 == 0 or i == len(todo):
            print("[%s] scanned %d/%d pool tars, copied %d keys so far"
                  % (name, i, len(todo), writer.n_keys_written + len(writer.pending_keys)),
                  flush=True)
    writer.close()   # finalize the (possibly small) tail shard, then ledger its pool batch

    scanned = len(_read_lines(pool_ledger) & {os.path.basename(p) for p in pool})
    missing = len(subset - packed)
    stats = {"subset": len(subset), "packed": len(packed & subset), "missing": missing,
             "scanned": scanned, "total_pool": len(pool), "skipped": n_skipped,
             "copied_this_run": writer.n_keys_written,
             "tars_this_run": writer.n_tars_written}
    print("[%s] run: copied %d keys into %d new output tar(s)%s"
          % (name, stats["copied_this_run"], stats["tars_this_run"],
             " (%d unreadable pool tars skipped)" % n_skipped if n_skipped else ""),
          flush=True)
    print("[%s] subset=%d packed=%d missing=%d pool_tars_scanned=%d/%d"
          % (name, stats["subset"], stats["packed"], stats["missing"],
             stats["scanned"], stats["total_pool"]), flush=True)
    print("[%s] %s" % (name, verdict(missing)), flush=True)
    return stats


# --------------------------------------------------------------------------- selftest
def _st_make_pool_tar(path, keys, originals, wrong_bytes=False):
    """Synthetic pool tar with <key>.img.jpg + <key>.meta.json; records originals."""
    with tarfile.open(path, "w") as tf:
        for k in keys:
            img = b"WRONG-" + k.encode() if wrong_bytes else \
                b"JPEG-" + k.encode() + b"-" + os.urandom(24)
            meta = json.dumps({"provider": "flickr", "pano_id": k,
                               "image_uid": "uid-" + k}).encode()
            for name, data in ((k + ".img.jpg", img), (k + ".meta.json", meta)):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                ti.mtime = 1722500000
                tf.addfile(ti, io.BytesIO(data))
                if not wrong_bytes:
                    originals[name] = data


def _st_output_members(out_dir, prefix):
    """{member_name: bytes} across all finalized output tars; asserts NO duplicate names."""
    members = {}
    for t in finalized_tars(out_dir, prefix):
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                assert m.name not in members, "DUPLICATE member across output tars: %s" % m.name
                members[m.name] = tf.extractfile(m).read()
    return members


def selftest():
    """OFFLINE: synthetic pool tars + subset list in a temp dir. Proves: correct member
    selection byte-identical, idempotent re-run, incremental pickup, crash-safety
    (.part overwrite, no double-ledger), self-heal rebuild, missing-count arithmetic."""
    import shutil
    import tempfile
    import pandas as pd
    import build_corrected_manifest as B

    # output tar basenames must parse through the REAL stem rules
    assert B.source_dataset_of("native__corrected-flickrcore-000000") == "corrected-flickrcore"
    assert B.source_dataset_of("native__corrected-commonscore-000012") == "corrected-commonscore"

    root = tempfile.mkdtemp(prefix="subset_repack_st_")
    pool_dir = os.path.join(root, "pool")
    out_dir = os.path.join(root, "core")
    os.makedirs(pool_dir)
    cfg = {"subset_parquet": os.path.join(root, "subset.parquet"),
           "pool_dir": pool_dir, "pool_prefix": "corrected-flickr",
           "out_dir": out_dir, "out_prefix": "corrected-flickrcore"}
    subset = ["p1", "p3", "p4", "p5", "p6", "ny1", "ny2", "extra1"]
    pd.DataFrame({"photo_id": subset}).to_parquet(cfg["subset_parquet"])
    originals = {}
    _st_make_pool_tar(os.path.join(pool_dir, "corrected-flickr-000000.tar"),
                      ["p0", "p1", "p2", "p3"], originals)
    _st_make_pool_tar(os.path.join(pool_dir, "corrected-flickr-000001.tar"),
                      ["p4", "p5", "p6", "p7"], originals)
    # a fetcher's in-flight .part must be ignored
    open(os.path.join(pool_dir, "corrected-flickr-000099.tar.part"), "wb").write(b"junk")

    # -- run 1: selection + byte-identity + rolling shards + missing arithmetic --------
    st = run_lane("flickr-st", cfg, shard_size=3)
    assert (st["subset"], st["packed"], st["missing"]) == (8, 5, 3), st
    assert (st["scanned"], st["total_pool"]) == (2, 2), st
    assert verdict(st["missing"]) == "REPACK_PARTIAL n_missing=3"
    mem = _st_output_members(out_dir, cfg["out_prefix"])
    want = {"p1", "p3", "p4", "p5", "p6"}
    assert {n.split(".")[0] for n in mem} == want, sorted(mem)
    assert len(mem) == 10                                   # img + meta per key
    for n, b in mem.items():
        assert b == originals[n], "NOT byte-identical: %s" % n
    assert st["tars_this_run"] == 2                          # shard_size=3 -> 3 + 2 keys
    n_tars_after_run1 = len(finalized_tars(out_dir, cfg["out_prefix"]))

    # -- run 2: idempotent (no dupes, no new tars, same members) ----------------------
    st2 = run_lane("flickr-st", cfg, shard_size=3)
    assert (st2["packed"], st2["missing"], st2["copied_this_run"], st2["tars_this_run"]) \
        == (5, 3, 0, 0), st2
    mem2 = _st_output_members(out_dir, cfg["out_prefix"])    # asserts no duplicate names
    assert mem2 == mem
    assert len(finalized_tars(out_dir, cfg["out_prefix"])) == n_tars_after_run1

    # -- run 3: incremental pickup of a newly downloaded pool tar ---------------------
    _st_make_pool_tar(os.path.join(pool_dir, "corrected-flickr-000002.tar"),
                      ["ny1", "q0"], originals)              # q0 is not in the subset
    st3 = run_lane("flickr-st", cfg, shard_size=3)
    assert (st3["packed"], st3["missing"], st3["scanned"], st3["total_pool"]) == (6, 2, 3, 3), st3
    mem3 = _st_output_members(out_dir, cfg["out_prefix"])
    assert {n.split(".")[0] for n in mem3} == want | {"ny1"}
    assert mem3["ny1.img.jpg"] == originals["ny1.img.jpg"]

    # -- run 4: crash-safety — orphaned .part is overwritten, no double-ledger --------
    _st_make_pool_tar(os.path.join(pool_dir, "corrected-flickr-000003.tar"),
                      ["extra1", "ny2"], originals)
    # simulate a kill mid-shard: a .part at the writer's next idx holding extra1 with
    # WRONG bytes, and NOTHING ledgered (neither extra1 nor pool tar 3)
    next_idx = max(int(os.path.basename(f).split("-")[-1].split(".")[0])
                   for f in finalized_tars(out_dir, cfg["out_prefix"])) + 1
    orphan = os.path.join(out_dir, "corrected-flickrcore-%06d.tar.part" % next_idx)
    _st_make_pool_tar(orphan, ["extra1"], {}, wrong_bytes=True)
    st4 = run_lane("flickr-st", cfg, shard_size=3)
    assert (st4["packed"], st4["missing"]) == (8, 0), st4
    assert verdict(st4["missing"]) == "REPACK_COMPLETE"
    assert not any(f.endswith(".part") for f in os.listdir(out_dir)), "orphan .part survived"
    mem4 = _st_output_members(out_dir, cfg["out_prefix"])    # asserts extra1 appears ONCE
    assert mem4["extra1.img.jpg"] == originals["extra1.img.jpg"], \
        "orphan .part bytes leaked into a finalized tar"
    assert mem4["ny2.img.jpg"] == originals["ny2.img.jpg"]
    packed_lines = [ln.strip() for ln in
                    open(os.path.join(out_dir, STATE_DIRNAME, "packed_ids.txt")) if ln.strip()]
    assert packed_lines.count("extra1") == 1, "extra1 double-ledgered"
    assert len(packed_lines) == len(set(packed_lines)) == 8, packed_lines

    # -- run 5: self-heal — packed_ids.txt rebuilt from output tar listings -----------
    os.remove(os.path.join(out_dir, STATE_DIRNAME, "packed_ids.txt"))
    # also force one pool tar to re-scan: rebuilt packed set must prevent re-copying
    pool_ledger = os.path.join(out_dir, STATE_DIRNAME, "done_pool_tars.txt")
    kept = [ln for ln in open(pool_ledger).read().splitlines()
            if ln.strip() and ln.strip() != "corrected-flickr-000003.tar"]
    open(pool_ledger, "w").write("\n".join(kept) + "\n")
    st5 = run_lane("flickr-st", cfg, shard_size=3)
    assert (st5["packed"], st5["missing"], st5["copied_this_run"]) == (8, 0, 0), st5
    assert _st_output_members(out_dir, cfg["out_prefix"]) == mem4   # unchanged, no dupes

    # -- commons lane config wiring (prefixes/basenames) ------------------------------
    c_pool = os.path.join(root, "cpool")
    c_out = os.path.join(root, "ccore")
    os.makedirs(c_pool)
    c_cfg = {"subset_parquet": os.path.join(root, "csubset.parquet"),
             "pool_dir": c_pool, "pool_prefix": "corrected-commons",
             "out_dir": c_out, "out_prefix": "corrected-commonscore"}
    pd.DataFrame({"photo_id": ["11", "22", "miss"]}).to_parquet(c_cfg["subset_parquet"])
    c_orig = {}
    _st_make_pool_tar(os.path.join(c_pool, "corrected-commons-000000.tar"),
                      ["11", "22", "33"], c_orig)
    stc = run_lane("commons-st", c_cfg, shard_size=2000)
    assert (stc["subset"], stc["packed"], stc["missing"]) == (3, 2, 1), stc
    ctars = finalized_tars(c_out, "corrected-commonscore")
    assert [os.path.basename(t) for t in ctars] == ["corrected-commonscore-000000.tar"]
    cmem = _st_output_members(c_out, "corrected-commonscore")
    assert cmem["11.img.jpg"] == c_orig["11.img.jpg"] and "33.img.jpg" not in cmem

    shutil.rmtree(root)
    print("SELFTEST PASS: selection byte-identical; idempotent re-run (no dupes); "
          "incremental pool-tar pickup; crash-safe .part overwrite without double-ledger; "
          "packed_ids self-heal from tar listings; missing-count arithmetic; "
          "stems parse via the REAL source_dataset_of (corrected-flickrcore / "
          "corrected-commonscore)")


def main():
    ap = argparse.ArgumentParser(description="Incremental core-subset repack (pool -> core tars)")
    ap.add_argument("--lane", choices=["flickr", "commons", "both"],
                    help="which lane(s) to repack")
    ap.add_argument("--selftest", action="store_true",
                    help="synthetic tars in a temp dir; never touches campaign data")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.lane:
        ap.error("--lane is required (flickr|commons|both)")
    lanes = ["flickr", "commons"] if a.lane == "both" else [a.lane]
    total_missing = 0
    for ln in lanes:
        total_missing += run_lane(ln, LANES[ln])["missing"]
    print(verdict(total_missing), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
