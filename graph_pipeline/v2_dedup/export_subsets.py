#!/usr/bin/env python
"""
export_subsets.py — materialize a rowset as an s02-contract dataset (WSF_READINESS M3.3).

Generalizes _run_seqprobe_s07g.sh's battery-certified SYNTH_OUT injection: a sorted row-index
set (the selector's population .npy, or any --indices file) is copied out of a v2 variant's
normalized mmap into an ISOLATED dataset dir carrying the full s02 data contract, so the REAL
steps run on it unmodified via the synthetic-variant route:

    export LANDSCAPE_VARIANT=synthetic SYNTH_OUT=outputs_synthetic/<name> \
           SYNTH_DIM=<D> REDUCTION_TAG=native<D>
    python s04_faiss_knn.py                     # kNN (GPU; k grid incl. 200 for s07i)
    python s07i_persistent_homology.py          # full-data H0
    REFERENCE_ONLY=1 python s05_graph.py && REFERENCE_ONLY=1 python s06_leiden.py
    python s07g_clusterability.py --gap-nulls 12 --gap-null manifold \
           --gap-readout modes --gap-ensemble-verdict     # CERTIFIED flags, never defaults

Written artifacts (per dataset dir):
    embeddings_normed.mmap            float16 [n, D], rows copied chunk-wise from the parent
    embeddings_normed_shape.json      {"shape": [n, D], "dtype": "float16", "complete": true}
    manifest.parquet                  the parent manifest rows for the subset, in subset order;
                                      global_index REWRITTEN to arange(n) (the s02 positional
                                      contract inside the dataset); the parent row index is
                                      preserved as `source_global_index`
    subset_global_index.npy           provenance: parent global_index per subset row
    subset_meta.json                  variant, parent paths + stat fingerprints, population
                                      name, counts, the injection env line

Guards (raise): only *_v2 parent variants; parent V2_ALIGNMENT_ATTESTED.marker required
(--skip-marker-check for development); parent manifest N == mmap shape N; indices sorted,
unique, within [0, N); the dataset dir must NOT be (or live inside) any canonical outputs*
dir — the default root is graph_pipeline/outputs_synthetic/, matching the certified route;
an existing non-empty dataset dir is refused without --force (stale kNN/label artifacts from
a previous n would otherwise be resumed into — the synthetic_validation lesson).

NOTE (M10): no deduped-G6 number is quotable before the battery re-certification adds the
dedup-variant dataset; this exporter only prepares the runs.

CLI:
    python -m v2_dedup.export_subsets --variant 7b_v2 \
        --indices outputs_v2_7b/dedup/population_m1_pooled_dev_deduped.npy \
        --name g6_m1_pooled_dev_deduped
    # or resolve a selector population by name:
    python -m v2_dedup.export_subsets --variant 7b_v2 \
        --population m1_pooled --deduped --partition dev
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd

GRAPH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKER_NAME = "V2_ALIGNMENT_ATTESTED.marker"
DEFAULT_ROOT = os.path.join(GRAPH_DIR, "outputs_synthetic")
# canonical dirs a dataset must never be written into (v1 registered + v2 live)
PROTECTED_DIRS = ("outputs", "outputs_vith16plus", "outputs_vjepa2",
                  "outputs_v2_7b", "outputs_v2_aim", "outputs_v2_vjepa2")
COPY_CHUNK = 50_000


def _fail(msg):
    raise RuntimeError(f"[export_subsets] {msg}")


def _log(msg):
    print(f"[export_subsets] {msg}", flush=True)


def _stat_fp(path):
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def check_dataset_dir(dset):
    rp = os.path.realpath(dset)
    for sub in PROTECTED_DIRS:
        p = os.path.realpath(os.path.join(GRAPH_DIR, sub))
        if rp == p or rp.startswith(p + os.sep):
            _fail(f"REFUSED dataset dir {dset!r}: inside the canonical dir {p!r} — "
                  f"subset datasets must be ISOLATED (default root {DEFAULT_ROOT}).")
    return rp


def export(src_dir, indices, dset, name, variant, expected_dim=None,
           population_meta=None, skip_marker_check=False, force=False):
    t0 = time.time()
    check_dataset_dir(dset)

    marker = os.path.join(src_dir, MARKER_NAME)
    if not os.path.exists(marker) and not skip_marker_check:
        _fail(f"{marker} missing — the parent manifest is not attested; pass "
              f"--skip-marker-check only for development.")

    man_path = os.path.join(src_dir, "manifest.parquet")
    mmap_path = os.path.join(src_dir, "embeddings_normed.mmap")
    shape_path = os.path.join(src_dir, "embeddings_normed_shape.json")
    for p in (man_path, mmap_path, shape_path):
        if not os.path.exists(p):
            _fail(f"parent artifact missing: {p}")
    with open(shape_path) as f:
        meta = json.load(f)
    N, D = (int(x) for x in meta["shape"])
    if meta.get("dtype", "float16") != "float16":
        _fail(f"parent mmap dtype {meta.get('dtype')!r} != float16 (s02 contract)")
    if expected_dim is not None and D != expected_dim:
        _fail(f"parent mmap dim {D} != variant embedding_dim {expected_dim}")

    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        _fail("indices must be a non-empty 1-D int array")
    if not np.array_equal(indices, np.unique(indices)):
        _fail("indices must be sorted and unique")
    if indices[0] < 0 or indices[-1] >= N:
        _fail(f"indices out of range [0, {N}) (min={indices[0]}, max={indices[-1]})")

    man = pd.read_parquet(man_path)
    if len(man) != N:
        _fail(f"parent manifest rows ({len(man):,}) != mmap N ({N:,}) — positional "
              f"contract broken; re-attest the parent before exporting.")

    if os.path.isdir(dset) and os.listdir(dset):
        if not force:
            _fail(f"dataset dir {dset} exists and is non-empty — the steps are "
                  f"checkpoint-driven, so stale kNN/label artifacts from a previous n "
                  f"would be silently resumed into. Pass --force to wipe and rebuild.")
        import shutil
        shutil.rmtree(dset)
        _log(f"--force: wiped {dset}")
    os.makedirs(dset, exist_ok=True)

    n = len(indices)
    _log(f"exporting {n:,}/{N:,} rows × {D}-D → {dset}")
    src = np.memmap(mmap_path, dtype=np.float16, mode="r", shape=(N, D))
    out = np.memmap(os.path.join(dset, "embeddings_normed.mmap"), dtype=np.float16,
                    mode="w+", shape=(n, D))
    for i in range(0, n, COPY_CHUNK):
        out[i:i + COPY_CHUNK] = src[indices[i:i + COPY_CHUNK]]
    out.flush()
    del out, src

    with open(os.path.join(dset, "embeddings_normed_shape.json"), "w") as f:
        json.dump({"shape": [int(n), int(D)], "dtype": "float16", "complete": True}, f)

    sub = man.iloc[indices].reset_index(drop=True)
    sub["source_global_index"] = indices
    sub["global_index"] = np.arange(n, dtype=np.int64)   # positional contract INSIDE the dataset
    sub.to_parquet(os.path.join(dset, "manifest.parquet"), index=False)
    np.save(os.path.join(dset, "subset_global_index.npy"), indices)

    rel = os.path.relpath(dset, GRAPH_DIR)
    env_line = (f"LANDSCAPE_VARIANT=synthetic SYNTH_OUT={rel} SYNTH_DIM={D} "
                f"REDUCTION_TAG=native{D}")
    smeta = {
        "schema": "v2_subset_dataset/v1",
        "name": name,
        "variant": variant,
        "tag": f"native{D}",
        "n_rows": int(n),
        "dim": int(D),
        "parent_manifest": _stat_fp(man_path),
        "parent_mmap": _stat_fp(mmap_path),
        "population": population_meta,
        "injection_env": env_line,
        "note": ("run the CERTIFIED s07g invocation only: --gap-nulls 12 --gap-null "
                 "manifold --gap-readout modes --gap-ensemble-verdict (argparse defaults "
                 "are the retired descriptor); s07g's V2 gap needs the ref Leiden labels "
                 "(s05+s06 REFERENCE_ONLY=1 first). AIM populations are one-directional "
                 "(falsifier only)."),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(dset, "subset_meta.json"), "w") as f:
        json.dump(smeta, f, indent=2)
    _log(f"done ({time.time() - t0:.0f}s). Run the steps under:\n  export {env_line}")
    return smeta


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest():
    import tempfile
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory(prefix="export_subsets_selftest_") as root:
        src_dir = os.path.join(root, "outputs_v2_fake")
        os.makedirs(src_dir)
        N, D = 200, 16
        X = rng.standard_normal((N, D)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        mm = np.memmap(os.path.join(src_dir, "embeddings_normed.mmap"),
                       dtype=np.float16, mode="w+", shape=(N, D))
        mm[:] = X.astype(np.float16)
        mm.flush()
        del mm
        with open(os.path.join(src_dir, "embeddings_normed_shape.json"), "w") as f:
            json.dump({"shape": [N, D], "dtype": "float16", "complete": True}, f)
        pd.DataFrame({
            "image_id": [f"shard_{i:06d}" for i in range(N)],
            "global_index": np.arange(N, dtype=np.int64),
            "image_uid": [f"uid{i:04d}" for i in range(N)],
            "source": ["google"] * N,
            "lv95_easting": rng.uniform(2.5e6, 2.6e6, N),
            "lv95_northing": rng.uniform(1.1e6, 1.2e6, N),
        }).to_parquet(os.path.join(src_dir, "manifest.parquet"), index=False)
        with open(os.path.join(src_dir, MARKER_NAME), "w") as f:
            json.dump({"schema": "v2_alignment_attestation/v1"}, f)

        idx = np.sort(rng.choice(N, size=57, replace=False)).astype(np.int64)
        dset = os.path.join(root, "outputs_synthetic", "g6_test")
        meta = export(src_dir, idx, dset, "g6_test", "selftest_v2", expected_dim=D)

        # bytes: every subset row equals its parent row exactly
        sub_mm = np.memmap(os.path.join(dset, "embeddings_normed.mmap"),
                           dtype=np.float16, mode="r", shape=(57, D))
        parent = np.memmap(os.path.join(src_dir, "embeddings_normed.mmap"),
                           dtype=np.float16, mode="r", shape=(N, D))
        assert np.array_equal(np.asarray(sub_mm), np.asarray(parent[idx]))
        # manifest contract
        sman = pd.read_parquet(os.path.join(dset, "manifest.parquet"))
        assert (sman["global_index"].to_numpy() == np.arange(57)).all()
        assert (sman["source_global_index"].to_numpy() == idx).all()
        assert (sman["image_uid"].to_numpy()
                == np.array([f"uid{i:04d}" for i in idx])).all()
        shape = json.load(open(os.path.join(dset, "embeddings_normed_shape.json")))
        assert shape == {"shape": [57, D], "dtype": "float16", "complete": True}
        assert np.array_equal(np.load(os.path.join(dset, "subset_global_index.npy")), idx)
        assert f"SYNTH_DIM={D}" in meta["injection_env"]
        print("[selftest] export contract PASS")

        # negatives
        def expect_fail(desc, fn):
            try:
                fn()
            except RuntimeError as e:
                print(f"[selftest] negative '{desc}' correctly raised: "
                      f"{str(e).splitlines()[0][:90]}")
                return
            raise AssertionError(f"negative '{desc}' did NOT raise")

        expect_fail("existing non-empty dataset dir", lambda: export(
            src_dir, idx, dset, "g6_test", "selftest_v2", expected_dim=D))
        export(src_dir, idx, dset, "g6_test", "selftest_v2", expected_dim=D,
               force=True)                                  # --force works
        expect_fail("out-of-range indices", lambda: export(
            src_dir, np.array([0, N], dtype=np.int64),
            os.path.join(root, "outputs_synthetic", "x1"), "x1", "selftest_v2"))
        expect_fail("unsorted indices", lambda: export(
            src_dir, np.array([5, 3], dtype=np.int64),
            os.path.join(root, "outputs_synthetic", "x2"), "x2", "selftest_v2"))
        expect_fail("dim mismatch", lambda: export(
            src_dir, idx, os.path.join(root, "outputs_synthetic", "x3"), "x3",
            "selftest_v2", expected_dim=D + 1))
        expect_fail("dataset inside a canonical dir", lambda: export(
            src_dir, idx, os.path.join(GRAPH_DIR, "outputs", "nope"), "nope",
            "selftest_v2"))
        os.remove(os.path.join(src_dir, MARKER_NAME))
        expect_fail("missing attestation marker", lambda: export(
            src_dir, idx, os.path.join(root, "outputs_synthetic", "x4"), "x4",
            "selftest_v2"))
        export(src_dir, idx, os.path.join(root, "outputs_synthetic", "x5"), "x5",
               "selftest_v2", skip_marker_check=True)       # escape hatch works

        print("[selftest] ALL PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="materialize a rowset as an s02-contract dataset for the certified "
                    "SYNTH_OUT injection route (WSF_READINESS M3.3)")
    ap.add_argument("--variant", default=None,
                    help="parent v2 variant (sets LANDSCAPE_VARIANT; resolves dirs via "
                         "graph_pipeline.config)")
    ap.add_argument("--src-dir", default=None,
                    help="explicit parent dir (manifest + mmap + shape json); overrides "
                         "--variant path resolution")
    ap.add_argument("--indices", default=None,
                    help="row-index .npy (sorted unique int64 global_index)")
    ap.add_argument("--population", default=None,
                    help="selector population name — resolves "
                         "<src>/dedup/population_<name>_<partition>_<full|deduped>.npy")
    ap.add_argument("--deduped", action="store_true",
                    help="with --population: use the deduped rowset (default: full)")
    ap.add_argument("--partition", choices=("dev", "all"), default="dev",
                    help="with --population: which partition's rowset (default dev)")
    ap.add_argument("--name", default=None,
                    help="dataset name (default derived from the population/indices file)")
    ap.add_argument("--out-root", default=DEFAULT_ROOT,
                    help=f"isolated dataset root (default {DEFAULT_ROOT} — the certified "
                         f"injection root)")
    ap.add_argument("--force", action="store_true",
                    help="wipe + rebuild an existing dataset dir")
    ap.add_argument("--skip-marker-check", action="store_true",
                    help="proceed without V2_ALIGNMENT_ATTESTED.marker (development only)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    expected_dim = None
    if args.src_dir:
        src_dir = args.src_dir
        variant = args.variant or "explicit"
    elif args.variant:
        if not args.variant.endswith("_v2"):
            _fail(f"variant {args.variant!r} is not a v2 variant")
        env_v = os.environ.get("LANDSCAPE_VARIANT")
        if env_v and env_v != args.variant:
            _fail(f"LANDSCAPE_VARIANT={env_v!r} conflicts with --variant {args.variant!r}")
        os.environ["LANDSCAPE_VARIANT"] = args.variant
        sys.path.insert(0, GRAPH_DIR)
        import config                                    # noqa: E402
        src_dir = config.OUTPUT_DIR
        expected_dim = config.EMBEDDING_DIM
        variant = args.variant
    else:
        ap.error("pass --variant or --src-dir (or --selftest)")

    population_meta = None
    if args.indices:
        idx_path = args.indices
        default_name = os.path.basename(idx_path).replace(".npy", "")
    elif args.population:
        kind = "deduped" if args.deduped else "full"
        idx_path = os.path.join(src_dir, "dedup",
                                f"population_{args.population}_{args.partition}_{kind}.npy")
        default_name = f"g6_{variant}_{args.population}_{args.partition}_{kind}"
        population_meta = {"population": args.population, "partition": args.partition,
                           "kind": kind, "indices_file": idx_path}
    else:
        ap.error("pass --indices or --population")
    if not os.path.exists(idx_path):
        _fail(f"indices file {idx_path} does not exist (run v2_dedup/selector.py first)")

    name = args.name or default_name
    dset = os.path.join(args.out_root, name)
    export(src_dir, np.load(idx_path), dset, name, variant,
           expected_dim=expected_dim, population_meta=population_meta,
           skip_marker_check=args.skip_marker_check, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
