#!/usr/bin/env python
"""
build_cross_variant_rowmap_v2.py — the v2 cross-variant alignment map (WSF_READINESS B5 / M2).

v1's `build_cross_variant_rowmap.py` is v1-hardcoded (hub = vith16plus, which has no v2
counterpart) and solved a problem v2 no longer has: v1 extractors wrote rows of the same shard
in DIFFERENT orders with no per-row key, so alignment needed structural permutation hypotheses
validated by coordinate equality. Every v2 manifest row carries `image_uid` (the ONLY v2 join
key, PROGRAM_SPEC §5), so the v2 map is an EXACT key join — no hypotheses, no `confident=False`
tier. The v1 map (`outputs/cross_variant_alignment.parquet`) is FORBIDDEN on v2 rows.

Hub = 7b_v2 (the gate-scoring backbone). For every 7b_v2 manifest row, the same image_uid is
looked up in the aim_v2 and vjepa2_v2 manifests. A uid missing from ANY peer is a REAL
extraction gap (D6: v2 re-extracts everything in one campaign over the same tar sets) and is a
HARD FAIL — never a silent drop, never a positional fallback (the exact pre-F8 failure class:
in v2 all three manifests have the same N, so a positional join would "work" scrambled).

OUTPUT  graph_pipeline/outputs_v2_7b/cross_variant_alignment.parquet
    image_uid            | the join key (unique)
    image_id_7b_v2       | image_id_aim_v2 | image_id_vjepa2_v2
    global_index_7b_v2   | global_index_aim_v2 | global_index_vjepa2_v2   (int64 row indices —
                           consumers translate label/embedding arrays positionally per variant)
    confident            | always True (confident-by-construction; kept so v1-map consumers
                           that filter on `confident` keep working unchanged)
plus cross_variant_alignment_v2_report.json (coverage stats).

Consumers pick it up via env CROSS_VARIANT_ALIGNMENT=<parquet> (s07e/s07l/s22 convention).
NOTE on tags: 7b_v2 and aim_v2 SHARE the tag string "native4096" — any table built over this
map must disambiguate by VARIANT ("7b_v2/native4096" vs "aim_v2/native4096"), never by tag.

Guards (all raise):
  * only *_v2 variants; the three manifests must exist;
  * each manifest dir must carry V2_ALIGNMENT_ATTESTED.marker (written by
    build_corrected_manifest --write-marker) — --skip-marker-check is the explicit escape;
  * image_uid must be unique within every manifest;
  * any uid asymmetry between hub and a peer → hard fail listing counts + examples.

Usage:
    conda run -n baukultur_vpr python scripts/one_off/build_cross_variant_rowmap_v2.py
    # non-default manifest locations:
    python build_cross_variant_rowmap_v2.py --outputs-root graph_pipeline
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
GRAPH_DIR = os.path.join(REPO, "graph_pipeline")
MARKER_NAME = "V2_ALIGNMENT_ATTESTED.marker"

HUB = "7b_v2"
PEERS = ("aim_v2", "vjepa2_v2")
# VERIFY-2 (d)1: the read side MUST be milestone-scoped or the orchestrator's
# M2/M3 invocation silently builds the rowmap over the M1 (unsuffixed) manifests
# — a same-N full-coverage positional scramble. The suffix comes from
# V2_MILESTONE exactly as graph_pipeline.config computes it (M1 == unsuffixed).
_MILESTONE = os.environ.get("V2_MILESTONE", "").strip()
if _MILESTONE and _MILESTONE not in ("M1", "M2", "M3"):
    raise RuntimeError(f"[rowmap_v2] V2_MILESTONE={_MILESTONE!r} invalid (M1|M2|M3)")
_MS_SUFFIX = "" if _MILESTONE in ("", "M1") else f"_{_MILESTONE}"
V2_OUT_SUBDIRS = {"7b_v2": f"outputs_v2_7b{_MS_SUFFIX}",
                  "aim_v2": f"outputs_v2_aim{_MS_SUFFIX}",
                  "vjepa2_v2": f"outputs_v2_vjepa2{_MS_SUFFIX}"}


def _fail(msg):
    raise RuntimeError(f"[rowmap_v2] {msg}")


def _log(msg):
    print(f"[rowmap_v2] {msg}", flush=True)


def load_keys(variant, out_dir, skip_marker_check=False):
    """(image_uid, image_id, global_index) for one variant, with the v2 guards."""
    manifest = os.path.join(out_dir, "manifest.parquet")
    if not os.path.exists(manifest):
        _fail(f"{variant}: manifest {manifest} does not exist — run "
              f"build_corrected_manifest.py first.")
    marker = os.path.join(out_dir, MARKER_NAME)
    if not os.path.exists(marker):
        if not skip_marker_check:
            _fail(f"{variant}: {marker} missing — the manifest is not attested "
                  f"(build_corrected_manifest --write-marker). Pass --skip-marker-check "
                  f"only for development.")
        _log(f"WARNING {variant}: proceeding without {MARKER_NAME} (--skip-marker-check)")
    df = pd.read_parquet(manifest, columns=["image_uid", "image_id", "global_index"])
    n = len(df)
    if not np.array_equal(df["global_index"].to_numpy(), np.arange(n, dtype=np.int64)):
        _fail(f"{variant}: global_index != arange(N) — manifest row order corrupted")
    if df["image_uid"].duplicated().any():
        ndup = int(df["image_uid"].duplicated().sum())
        _fail(f"{variant}: image_uid NOT unique ({ndup} duplicate rows) — the manifest "
              f"audit should have caught this; do not build a rowmap over it.")
    _log(f"{variant}: {n:,} rows ({manifest})")
    return df


def build(outputs_root, out_path=None, skip_marker_check=False, report_path=None):
    t0 = time.time()
    dirs = {v: os.path.join(outputs_root, V2_OUT_SUBDIRS[v]) for v in (HUB,) + PEERS}
    hub = load_keys(HUB, dirs[HUB], skip_marker_check)
    rowmap = hub.rename(columns={"image_id": f"image_id_{HUB}",
                                 "global_index": f"global_index_{HUB}"})
    report = {"hub": HUB, "n_hub_rows": int(len(hub)), "peers": {}}

    for peer in PEERS:
        pk = load_keys(peer, dirs[peer], skip_marker_check)
        pk = pk.rename(columns={"image_id": f"image_id_{peer}",
                                "global_index": f"global_index_{peer}"})
        merged = rowmap.merge(pk, on="image_uid", how="outer", indicator=True,
                              validate="one_to_one")
        only_hub = merged["_merge"] == "left_only"
        only_peer = merged["_merge"] == "right_only"
        if only_hub.any() or only_peer.any():
            ex_h = merged.loc[only_hub, "image_uid"].head(3).tolist()
            ex_p = merged.loc[only_peer, "image_uid"].head(3).tolist()
            _fail(f"image_uid asymmetry between {HUB} and {peer}: "
                  f"{int(only_hub.sum()):,} uid(s) only in {HUB} (e.g. {ex_h}), "
                  f"{int(only_peer.sum()):,} only in {peer} (e.g. {ex_p}). A uid missing "
                  f"from a peer is a REAL extraction gap (D6: one campaign over the same "
                  f"tar sets) — fix the extraction, never drop rows silently.")
        rowmap = merged.drop(columns=["_merge"])
        report["peers"][peer] = {"n_rows": int(len(pk)), "n_joined": int(len(rowmap)),
                                 "coverage": 1.0}
        _log(f"{peer}: joined {len(rowmap):,}/{len(pk):,} rows (coverage 100%)")

    for c in [f"global_index_{v}" for v in (HUB,) + PEERS]:
        rowmap[c] = rowmap[c].astype(np.int64)
    rowmap["confident"] = True                       # by construction (exact key join)
    rowmap = rowmap.sort_values(f"global_index_{HUB}").reset_index(drop=True)
    cols = (["image_uid"]
            + [f"image_id_{v}" for v in (HUB,) + PEERS]
            + [f"global_index_{v}" for v in (HUB,) + PEERS]
            + ["confident"])
    rowmap = rowmap[cols]

    out_path = out_path or os.path.join(dirs[HUB], "cross_variant_alignment.parquet")
    report_path = report_path or os.path.join(dirs[HUB],
                                              "cross_variant_alignment_v2_report.json")
    report.update({
        "built": time.strftime("%F %T"),
        "n_rows": int(len(rowmap)),
        "pct_confident": 100.0,
        "join": "exact image_uid inner join (confident-by-construction; hard-fail on any "
                "uid missing from a peer)",
        "forbidden": "the v1 map outputs/cross_variant_alignment.parquet must never be "
                     "applied to *_v2 rows",
        "tag_note": "7b_v2 and aim_v2 share the tag string native4096 — disambiguate by "
                    "VARIANT in every cross-backbone table, never by tag; AIM readings are "
                    "one-directional (falsifier only, PREREG amendment #4)",
        "elapsed_s": round(time.time() - t0, 1),
        "output": out_path,
    })
    # VERIFY-2 (a)1: stamp PROVENANCE into the parquet itself (milestone + per-variant
    # N + source manifest dirs) so consumers (s07e) can refuse a wrong-milestone or
    # wrong-N map instead of silently scrambling positional translations.
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pandas(rowmap, preserve_index=False)
    prov = {b"rowmap_milestone": (_MILESTONE or "M1").encode(),
            b"rowmap_n_rows": str(len(rowmap)).encode(),
            b"rowmap_hub": HUB.encode(),
            b"rowmap_source_dirs": json.dumps(
                {v: os.path.join(outputs_root, V2_OUT_SUBDIRS[v])
                 for v in (HUB,) + PEERS}).encode()}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **prov})
    pq.write_table(table, out_path + ".tmp")
    os.replace(out_path + ".tmp", out_path)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    _log(f"wrote {out_path} ({len(rowmap):,} rows)")
    _log(f"coverage: hub={report['n_hub_rows']:,}; "
         + "; ".join(f"{p}={r['n_rows']:,} (joined {r['n_joined']:,})"
                     for p, r in report["peers"].items()))
    print(json.dumps(report, indent=2))
    return rowmap, report


# ---------------------------------------------------------------------------
# Selftest — tiny fixture manifests (positive + asymmetry negative)
# ---------------------------------------------------------------------------
def _selftest():
    import tempfile

    def write_variant(root, variant, uids, with_marker=True):
        d = os.path.join(root, V2_OUT_SUBDIRS[variant])
        os.makedirs(d, exist_ok=True)
        pd.DataFrame({
            "image_uid": uids,
            "image_id": [f"{variant}_shard_{i:06d}" for i in range(len(uids))],
            "global_index": np.arange(len(uids), dtype=np.int64),
        }).to_parquet(os.path.join(d, "manifest.parquet"), index=False)
        marker = os.path.join(d, MARKER_NAME)
        if with_marker:
            with open(marker, "w") as f:
                json.dump({"schema": "v2_alignment_attestation/v1",
                           "variant": variant, "n_rows": len(uids)}, f)
        elif os.path.exists(marker):
            os.remove(marker)
        return d

    with tempfile.TemporaryDirectory(prefix="rowmap_v2_selftest_") as root:
        rng = np.random.default_rng(0)
        uids = [f"uid{i:04d}" for i in range(50)]
        write_variant(root, "7b_v2", uids)
        # peers carry the SAME uid set in a DIFFERENT row order (the realistic case)
        write_variant(root, "aim_v2", list(rng.permutation(uids)))
        write_variant(root, "vjepa2_v2", list(rng.permutation(uids)))

        rowmap, report = build(root)
        assert len(rowmap) == 50 and rowmap["confident"].all()
        assert rowmap["image_uid"].is_unique
        # int64 indices, and the permutation is correctly inverted: every uid's peer
        # global_index points at the peer manifest row holding that uid
        aim = pd.read_parquet(os.path.join(root, V2_OUT_SUBDIRS["aim_v2"],
                                           "manifest.parquet"))
        lookup = dict(zip(aim["image_uid"], aim["global_index"]))
        assert rowmap["global_index_aim_v2"].dtype == np.int64
        assert all(lookup[u] == g for u, g in
                   zip(rowmap["image_uid"], rowmap["global_index_aim_v2"]))
        # hub order preserved
        assert (rowmap["global_index_7b_v2"].to_numpy() == np.arange(50)).all()
        print("[selftest] positive battery PASS")

        # ---- negatives ----
        def expect_fail(desc, fn):
            try:
                fn()
            except RuntimeError as e:
                print(f"[selftest] negative '{desc}' correctly raised: "
                      f"{str(e).splitlines()[0][:100]}")
                return
            raise AssertionError(f"negative test '{desc}' did NOT raise")

        # (1) missing uid in a peer (extraction gap)
        write_variant(root, "aim_v2", list(rng.permutation(uids[:-1])))
        expect_fail("uid missing from peer", lambda: build(root))
        # (2) extra uid in a peer
        write_variant(root, "aim_v2", list(rng.permutation(uids + ["uid9999"])))
        expect_fail("extra uid in peer", lambda: build(root))
        write_variant(root, "aim_v2", list(rng.permutation(uids)))
        # (3) duplicate uid
        write_variant(root, "vjepa2_v2", uids[:1] + uids[:-1])
        expect_fail("duplicate uid", lambda: build(root))
        write_variant(root, "vjepa2_v2", list(rng.permutation(uids)))
        # (4) missing attestation marker
        write_variant(root, "vjepa2_v2", list(rng.permutation(uids)), with_marker=False)
        expect_fail("missing attestation marker", lambda: build(root))
        build(root, skip_marker_check=True)          # explicit escape hatch works
        print("[selftest] ALL PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="v2 cross-variant rowmap: exact image_uid join, hub=7b_v2 "
                    "(WSF_READINESS B5/M2)")
    ap.add_argument("--outputs-root", default=GRAPH_DIR,
                    help="dir containing outputs_v2_7b / outputs_v2_aim / outputs_v2_vjepa2 "
                         f"(default {GRAPH_DIR})")
    ap.add_argument("--out", default=None,
                    help="override the output parquet path (default "
                         "<root>/outputs_v2_7b/cross_variant_alignment.parquet)")
    ap.add_argument("--skip-marker-check", action="store_true",
                    help="proceed without V2_ALIGNMENT_ATTESTED.marker (development only)")
    ap.add_argument("--force", action="store_true", help="rebuild over an existing map")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    out_path = args.out or os.path.join(args.outputs_root, V2_OUT_SUBDIRS[HUB],
                                        "cross_variant_alignment.parquet")
    if os.path.exists(out_path) and not args.force:
        print(f"[rowmap_v2] {out_path} exists — pass --force to rebuild.")
        return 0
    build(args.outputs_root, out_path=out_path,
          skip_marker_check=args.skip_marker_check)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
