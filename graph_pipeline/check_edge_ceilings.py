"""
WSF phase-0 preflight: int32 edge-count ceilings for the kNN-graph walkers
==========================================================================
Launch blocker #2 (v2/PIPELINE_AUDIT.md): s09_gpu_mst, s07i and s07n all
rebuild symmetric distance graphs directly from the s04 kNN arrays, and each
has int32-bounded edge machinery. This preflight rules PASS/WARN/FAIL per
(consumer, k) for a given corpus size N — BEFORE any array is allocated —
using the same shape arithmetic as the consumers' own in-code guards. Pure
integer math + one parquet-footer read; O(1) at any N.

Per-consumer int32-bounded quantities (enumerated from source, 2026-07-31;
all are SHAPE upper bounds — actual edge counts, with self/invalid neighbors
dropped and mutual pairs merged, are <= these):

s09_gpu_mst.py (ALSO the s07i GPU primary path — subprocess at
s07i_persistent_homology.py:110):
  Q1  directed kNN edgelist rows           n*k   <= 2^31-1
      cuGraph edge machinery + the cudf src/dst/weight column lengths
      (libcudf size_type is int32). In-code HARD REFUSAL, s09_gpu_mst.py:70.
  Q2  symmetrized undirected worst case    2*n*k <= 2^31-1
      cuGraph's internal symmetrization; over the ceiling the failure mode is
      SILENT GARBAGE — in-code WARNING only (s09_gpu_mst.py:81), mitigated by
      the n-1 MST edge-count assert (:181) tripping the CPU-Kruskal fallback.
  Q3  CPU-Kruskal fallback CSR nnz (deduped undirected pairs) <= n*k < 2^31
      scipy.sparse.csgraph minimum_spanning_tree is int32-indexed
      (s09_gpu_mst.py:224); covered by Q1's bound.
  Q4  int32 vertex ids (rows/cols/src/dst): n <= 2^31-1 — never binding.

s07i_persistent_homology.py:
  GPU primary — delegates to s09_gpu_mst --min-samples 0: Q1..Q4 above.
  Q5  CPU fallback (S07I_CPU=1 / GPU absent): upper-triangle CSR nnz
      (unique pairs) <= n*k < 2^31 for int32-indexed csgraph
      connected_components + minimum_spanning_tree (gate `Mu.nnz >= 2**31`,
      s07i_persistent_homology.py:219). The full symmetric CSR (nnz <= 2*n*k)
      lives in scipy.sparse, which auto-upcasts indices to int64 — RAM-bound,
      not int32-bound. Same hard bound as Q1, so s07i's verdict == s09's.

s07n_geodesics.py:
  Q6  symmetric CSR worst-case edges       2*n*k < 2^31
      upfront shape-only HARD REFUSAL (s07n_geodesics.py:395-400); subsumes
      the post-build M.nnz check, the explicit int32 indptr/indices casts
      (:413-414) and the int32-indexed csgraph Dijkstra (:490-493).
      NOTE the production path caps k_use = min(k, 100) (_best_k_in_dir,
      s07n_geodesics.py:373): a k=200 s04 file is prefix-sliced to 100
      columns, so the STAGE's effective ceiling is the k=100 one; the raw
      k=200 bound applies only when _graph_from_knn_dist is fed k=200
      directly (the battery path).

Maximum admissible N (clean PASS | runnable-with-WARN):
                          k=50                       k=100                      k=200
  s09_gpu_mst / s07i      21,474,836 | 42,949,672    10,737,418 | 21,474,836    5,368,709 | 10,737,418
  s07n_geodesics          21,474,836                 10,737,418                 5,368,709

Usage (WSF phase-0; scope --k/--consumers to the leg's planned combos — the
exit code covers every requested combo):
  python check_edge_ceilings.py --manifest <manifest.parquet>
  python check_edge_ceilings.py --n 21000000
  python check_edge_ceilings.py --n 21000000 --consumers s07n_geodesics --k 50
  python check_edge_ceilings.py --selftest
Exit: 0 = no FAIL (WARN allowed unless --strict); 1 = any FAIL (or any WARN
under --strict, or selftest failure); 2 = usage / stale-source-model error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

INT32_MAX = 2 ** 31 - 1   # np.iinfo(np.int32).max — cuGraph/cudf/csgraph index ceiling
EDGE_CEILING = 2 ** 31    # the `>=` gates (s07n INT32_EDGE_CEILING, s07i Mu.nnz)
K_GRID = (50, 100, 200)   # config.KNN_K_VALUES — mirrored so --selftest stays config-free
S07N_K_USE_CAP = 100      # s07n _best_k_in_dir prefix-slices k>100 files to 100 columns

CONSUMERS = ("s09_gpu_mst", "s07i_persistent_homology", "s07n_geodesics")

# The exact in-code guard lines whose arithmetic this preflight mirrors. An
# absent anchor means a consumer's guard changed and the bounds here may be
# stale — refuse rather than certify against the wrong model.
SOURCE_ANCHORS = {
    "s09_gpu_mst.py": (
        "if n * k > np.iinfo(np.int32).max:",      # Q1 directed-edge hard refusal
        "if 2 * n * k > np.iinfo(np.int32).max:",  # Q2 symmetrized worst-case warning
    ),
    "s07i_persistent_homology.py": (
        "if Mu.nnz >= 2**31:",                     # Q5 CPU-fallback triu nnz gate
    ),
    "s07n_geodesics.py": (
        "INT32_EDGE_CEILING = 2 ** 31",
        "if ub >= INT32_EDGE_CEILING:",            # Q6 upfront shape-only refusal
    ),
}


def check_source_anchors():
    """Refuse if any mirrored guard line vanished from its consumer."""
    stale = []
    for fname, anchors in SOURCE_ANCHORS.items():
        path = os.path.join(BASE_DIR, fname)
        if not os.path.exists(path):
            stale.append(f"{fname}: file missing")
            continue
        with open(path) as f:
            src = f.read()
        for a in anchors:
            if a not in src:
                stale.append(f"{fname}: guard line not found: {a!r}")
    if stale:
        sys.exit("[preflight] STALE MODEL — consumer guards changed; re-audit "
                 "the bounds in check_edge_ceilings.py before trusting it:\n  "
                 + "\n  ".join(stale))


def verdict(consumer, n, k):
    """PASS/WARN/FAIL exactly as the consumer's own guards rule at (n, k).

    Shape upper bounds: actual edge counts are <= n*k / 2*n*k, so PASS is
    sufficient and FAIL mirrors an in-code refusal on the same arithmetic.
    """
    nk, nk2 = n * k, 2 * n * k
    if consumer in ("s09_gpu_mst", "s07i_persistent_homology"):
        if nk > INT32_MAX:        # Q1/Q5 hard refusal (s09:70 / s07i:219)
            return "FAIL"
        if nk2 > INT32_MAX:       # Q2 silent-garbage zone (s09:81, warn-only)
            return "WARN"
        return "PASS"
    if consumer == "s07n_geodesics":
        # Q6 upfront hard refusal (s07n:395) — no WARN tier.
        return "FAIL" if nk2 >= EDGE_CEILING else "PASS"
    raise ValueError(f"unknown consumer {consumer!r}")


def bounds(consumer, k):
    """(max_n_clean, max_n_runnable): largest N that PASSes cleanly, and the
    largest N the consumer will run at all (WARN zone included)."""
    if consumer == "s07n_geodesics":
        m = (EDGE_CEILING - 1) // (2 * k)          # 2*n*k must stay < 2^31
        return m, m
    return INT32_MAX // (2 * k), INT32_MAX // k    # 2*n*k / n*k <= 2^31-1


def _note(consumer, n, k, v):
    if consumer == "s07n_geodesics" and k > S07N_K_USE_CAP:
        return (f"stage caps k_use={S07N_K_USE_CAP} (s07n:373) -> effective "
                f"verdict {verdict(consumer, n, S07N_K_USE_CAP)}; raw k={k} "
                f"bound applies to direct _graph_from_knn_dist calls only")
    if v == "WARN":
        return ("runnable: GPU result guarded only by the n-1 MST assert "
                "(s09:181); CPU-Kruskal fallback stays int32-sound (nnz<=n*k)")
    return ""


def build_report(n, ks, consumers):
    rows = []
    for consumer in consumers:
        for k in ks:
            v = verdict(consumer, n, k)
            clean, run = bounds(consumer, k)
            rows.append({
                "consumer": consumer, "k": k, "verdict": v,
                "n_times_k": n * k, "two_n_k": 2 * n * k,
                "max_n_clean": clean, "max_n_runnable": run,
                "headroom_clean": clean - n, "headroom_runnable": run - n,
                "note": _note(consumer, n, k, v),
            })
    return rows


def print_report(n, rows, source):
    print(f"[preflight] int32 edge ceilings — N = {n:,} ({source})")
    print(f"[preflight] int32 ceiling = {INT32_MAX:,} (2^31-1); bounds are "
          f"shape upper bounds (n*k directed, 2*n*k symmetrized worst case)")
    hdr = (f"{'consumer':<26}{'k':>5}  {'verdict':<8}{'n*k':>16}{'2*n*k':>16}"
           f"{'maxN_clean':>13}{'maxN_run':>13}{'headroom_clean':>16}{'headroom_run':>14}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['consumer']:<26}{r['k']:>5}  {r['verdict']:<8}"
              f"{r['n_times_k']:>16,}{r['two_n_k']:>16,}"
              f"{r['max_n_clean']:>13,}{r['max_n_runnable']:>13,}"
              f"{r['headroom_clean']:>+16,}{r['headroom_runnable']:>+14,}")
        if r["note"]:
            print(f"{'':<26}       note: {r['note']}")
    n_fail = sum(r["verdict"] == "FAIL" for r in rows)
    n_warn = sum(r["verdict"] == "WARN" for r in rows)
    print(f"[preflight] {len(rows)} combos: "
          f"{len(rows) - n_fail - n_warn} PASS, {n_warn} WARN, {n_fail} FAIL")


def read_manifest_n(path):
    """Row count from the parquet FOOTER only — no column reads, O(1) at 21M."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("[preflight] pyarrow is required to read --manifest "
                 "(use --n to pass the row count directly)")
    if not os.path.exists(path):
        sys.exit(f"[preflight] manifest not found: {path}")
    n = int(pq.ParquetFile(path).metadata.num_rows)
    if n <= 0:
        sys.exit(f"[preflight] manifest reports {n} rows — refusing")
    return n


# ---------------------------------------------------------------------------
# selftest — synthetic boundary battery (no config, no outputs, CPU-trivial)
# ---------------------------------------------------------------------------
def selftest():
    checks = []

    def ck(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        print(f"[selftest] {'PASS' if ok else 'FAIL'}  {name}"
              f"{('  (' + detail + ')') if detail and not ok else ''}")

    # 1) boundary behavior at max_n_clean / max_n_runnable and one row past each,
    #    cross-checked against the guards' literal predicates (independent of
    #    the floor-division in bounds()).
    for consumer in CONSUMERS:
        warn_tier = consumer != "s07n_geodesics"
        for k in K_GRID:
            clean, run = bounds(consumer, k)
            over_clean = "WARN" if warn_tier else "FAIL"
            ck(f"{consumer} k={k} N={clean:,} clean boundary",
               verdict(consumer, clean, k) == "PASS")
            ck(f"{consumer} k={k} N={clean + 1:,} past clean -> {over_clean}",
               verdict(consumer, clean + 1, k) == over_clean)
            ck(f"{consumer} k={k} N={run:,} runnable boundary",
               verdict(consumer, run, k) != "FAIL")
            ck(f"{consumer} k={k} N={run + 1:,} past runnable -> FAIL",
               verdict(consumer, run + 1, k) == "FAIL")
            if warn_tier:
                # literal guard predicates (s09:70 / s09:81 / s07i:219)
                ck(f"{consumer} k={k} literal predicates",
                   2 * clean * k <= INT32_MAX < 2 * (clean + 1) * k
                   and run * k <= INT32_MAX < (run + 1) * k)
            else:
                # literal guard predicate (s07n:395-396, `>=` gate)
                ck(f"{consumer} k={k} literal predicate",
                   2 * clean * k < EDGE_CEILING <= 2 * (clean + 1) * k)

    # 2) pinned bound values — the audit's quoted ceilings (launch blocker #2:
    #    s09/s07i runnable N<=21,474,836 @k100; s07n ~2% headroom @k50 at 21M).
    known = {
        ("s09_gpu_mst", 50): (21_474_836, 42_949_672),
        ("s09_gpu_mst", 100): (10_737_418, 21_474_836),
        ("s09_gpu_mst", 200): (5_368_709, 10_737_418),
        ("s07n_geodesics", 50): (21_474_836, 21_474_836),
        ("s07n_geodesics", 100): (10_737_418, 10_737_418),
        ("s07n_geodesics", 200): (5_368_709, 5_368_709),
    }
    for (consumer, k), exp in known.items():
        ck(f"pinned bounds {consumer} k={k} = {exp[0]:,}|{exp[1]:,}",
           bounds(consumer, k) == exp,
           f"got {bounds(consumer, k)}")
    ck("s07i bounds == s09 bounds (same hard gate, s07i:219 vs s09:70)",
       all(bounds("s07i_persistent_homology", k) == bounds("s09_gpu_mst", k)
           for k in K_GRID))

    # 3) audit scenarios: v2 scale (~21M) and the v1 corpus (7,215,142).
    ck("v2 21M: s09@k100 WARN (within ~2% of the hard ceiling)",
       verdict("s09_gpu_mst", 21_000_000, 100) == "WARN")
    ck("v2 21M: s09@k200 FAIL", verdict("s09_gpu_mst", 21_000_000, 200) == "FAIL")
    ck("v2 21M: s07n@k50 PASS (~2% headroom)",
       verdict("s07n_geodesics", 21_000_000, 50) == "PASS")
    ck("v2 21M: s07n@k100 FAIL (4.2B >= 2^31)",
       verdict("s07n_geodesics", 21_000_000, 100) == "FAIL")
    ck("v2 22M: s07n@k50 FAIL (the audit's 22M-overflows case)",
       verdict("s07n_geodesics", 22_000_000, 50) == "FAIL")
    ck("v1 7.2M: all consumers PASS at k=100",
       all(verdict(c, 7_215_142, 100) == "PASS" for c in CONSUMERS))
    ck("v1 7.2M: k=200 is the proven WARN/FAIL regime (s09 WARN, s07n FAIL)",
       verdict("s09_gpu_mst", 7_215_142, 200) == "WARN"
       and verdict("s07n_geodesics", 7_215_142, 200) == "FAIL")

    # 4) the guard anchors still exist in the consumer sources.
    try:
        check_source_anchors()
        ck("source anchors present in all three consumers", True)
    except SystemExit as e:
        ck("source anchors present in all three consumers", False, str(e))

    # 5) manifest row-count path (footer-only read) on a tiny synthetic parquet.
    try:
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "manifest.parquet")
            pq.write_table(pa.table({"global_index": list(range(7))}), p)
            ck("manifest footer row count == 7", read_manifest_n(p) == 7)
    except ImportError as e:
        ck("manifest footer row count == 7", False, f"pyarrow missing: {e}")

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    print(f"[selftest] {len(checks) - n_fail}/{len(checks)} checks passed")
    if n_fail:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description="WSF phase-0 preflight: int32 edge ceilings for "
                    "s09_gpu_mst / s07i / s07n")
    ap.add_argument("--n", type=int, default=None,
                    help="corpus row count (overrides --manifest)")
    ap.add_argument("--manifest", default=None,
                    help="manifest parquet; row count read from the footer "
                         "(default: config.manifest_path() for the active variant)")
    ap.add_argument("--k", type=int, nargs="+", default=list(K_GRID),
                    help=f"k values to check (default {list(K_GRID)})")
    ap.add_argument("--consumers", nargs="+", default=list(CONSUMERS),
                    choices=list(CONSUMERS), help="consumers to check")
    ap.add_argument("--json", default=None, help="write the report rows as JSON")
    ap.add_argument("--strict", action="store_true",
                    help="exit nonzero on WARN as well as FAIL")
    ap.add_argument("--skip-source-check", action="store_true",
                    help="skip the consumer-guard anchor verification")
    ap.add_argument("--selftest", action="store_true",
                    help="synthetic boundary battery; touches no real artifacts")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    if any(k <= 0 for k in a.k):
        sys.exit("[preflight] --k values must be positive")
    if not a.skip_source_check:
        check_source_anchors()

    if a.n is not None:
        if a.n <= 0:
            sys.exit(f"[preflight] --n {a.n} is not a valid corpus size")
        n, source = a.n, "--n"
    else:
        mpath = a.manifest
        if mpath is None:
            import config  # deferred: --n/--selftest must not require outputs
            mpath = config.manifest_path()
        n, source = read_manifest_n(mpath), mpath

    rows = build_report(n, a.k, a.consumers)
    print_report(n, rows, source)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"n": int(n), "source": source, "int32_max": INT32_MAX,
                       "rows": rows}, f, indent=2)
        print(f"[preflight] wrote {a.json}")
    if any(r["verdict"] == "FAIL" for r in rows):
        sys.exit(1)
    if a.strict and any(r["verdict"] == "WARN" for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
