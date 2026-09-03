"""
Step 07i: Persistent Homology (H0)  — full-data topology, NO subsample  (standalone)
=====================================================================================
Reframes the partition question topologically: instead of "what is the partition",
H0 persistence asks "at what distance scales does the data separate into connected
components, and how long do those components persist before merging." The H0
barcode is a PARAMETER-FREE, MULTI-SCALAR account — close to custom-built for the
dissertation's claim that landscape structure exists at multiple scalar levels:
long-persistence components are robust partitions; short-lived ones are noise; if
components merge continuously instead of persisting, the space is more continuum
than archipelago.

FULL 7.2M, NO SUBSAMPLE (the toy pdist path in rigor.h0_persistence is NOT used).
Single-linkage death times = minimum-spanning-tree edge weights, and the MST of the
**kNN distance graph** (k=100 by default — the same proven-VRAM profile as the s09
GPU MST; --k overrides) gives the exact H0 barcode of that metric graph over EVERY
point. The MST runs ON THE GPU (cuGraph via s09_gpu_mst.py --min-samples 0 = raw
single-linkage), falling back to scipy on the int32-safe UPPER TRIANGLE — scipy
csgraph crashed at 2.34B symmetric edges on 2026-06-03 ("Out of bounds on buffer
access": its internals are int32, ceiling 2^31). Disconnected components are
infinitely-persistent features; the GPU stage BRIDGES them (as s09 does) with a
high-distance edge so they become the longest finite bars (the top-of-hierarchy
merges), and the raw (pre-bridge) component count is reported from its sidecar.

Caveat (documented, not hidden): single-linkage / MST is density-sensitive (it can
chain through dense regions), so this is a topological COMPLEMENT to — not a
replacement for — HDBSCAN's density-corrected view (s09) and the s07g clusterability
verdict. Read together.

NOT in run_pipeline.STEPS; run after s04 (needs the k=200 kNN graph):
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python -m s07i_persistent_homology
Output: persistent_homology_{tag}.json (+ .md).
"""

from __future__ import annotations

import os
import shutil
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
# Reuse the exact full-data kNN-graph construction + component bridging from s09.
from s09_hdbscan_aux import _knn_distance_graph, _bridge_components, _best_available_k


def _knn_input_fingerprint(tag, k):
    """Stat fingerprint of the s04 kNN inputs (B3/D16 checkpoint rule) — the
    neighbors + distances arrays this step's MST/verdict derives from."""
    paths = [config.knn_neighbors_path_tag(tag, k),
             config.knn_distances_path_tag(tag, k)]
    paths = [p for p in paths if os.path.exists(p)]
    return config.pt_set_fingerprint(paths) if paths else None


def _read_inputs_sidecar(artifact_path):
    p = artifact_path + ".inputs.json"
    if not os.path.exists(p):
        return ""
    with open(p) as f:
        return (json.load(f) or {}).get("input_fingerprint", "")


def _write_inputs_sidecar(artifact_path, input_fp):
    with open(artifact_path + ".inputs.json", "w") as f:
        json.dump({"input_fingerprint": input_fp,
                   "inputs": "s04 kNN neighbors + distances",
                   "rule": "B3/D16: stat fingerprint verified on cache reuse"},
                  f, indent=2)


def _gpu_single_linkage_mst(tag, k, retries=1):
    """GPU single-linkage MST of the raw kNN distance graph via the s09 cuGraph stage.

    --min-samples 0 makes the mutual-reachability correction a no-op (core distance
    ≈ the 0th-neighbor distance ≈ 0), so the MST edge weights ARE the raw
    single-linkage death times. The GPU path is int64-safe — it cannot hit scipy
    csgraph's int32 2^31-edge overflow (the 2026-06-03 crash: connected_components
    "Out of bounds on buffer access" at 2.34B edges). The cuGraph stage bridges
    disconnected components internally (high-weight edges → the longest finite bars,
    same convention as before) and writes a sidecar meta with the PRE-bridge raw
    component count. One retry absorbs transient RAFT/contention failures.

    Returns (mst_arr, n_components_raw, n) — mst_arr is the full (n-1, 3) [src, dst,
    weight] edge array (the caller strips the bridge edges before the H0 verdict and
    reconstructs raw-component sizes from the non-bridge forest) — or None if the GPU
    is unavailable.
    """
    import subprocess
    mst_path = os.path.join(config.OUTPUT_DIR, f"hdbscan_mst_{tag}_k{k}_ms0.npy")
    meta_path = mst_path + ".meta.json"
    input_fp = _knn_input_fingerprint(tag, k)
    fresh_build = False
    for attempt in range(retries + 1):
        if os.path.exists(mst_path) and os.path.exists(meta_path):
            if not fresh_build and input_fp is not None:
                # B3: the cached MST is bare-existence keyed by (tag, k) — the
                # M-ladder swaps embeddings at the SAME filenames, so verify the
                # s04 inputs' stat fingerprint before reusing (legacy caches
                # without a sidecar warn-and-proceed; mismatch raises).
                config.check_input_fingerprint(
                    _read_inputs_sidecar(mst_path), input_fp,
                    f"s07i cached GPU MST {os.path.basename(mst_path)}",
                    rebuild_hint=f"rm {mst_path} {meta_path}")
            break
        # absolute conda path: systemd units don't carry the interactive PATH
        conda_bin = os.environ.get("CONDA_EXE") or shutil.which("conda") \
            or "/home/jubooz/anaconda3/bin/conda"
        cmd = [conda_bin, "run", "--no-capture-output", "-n", "rapids_umap", "python",
               os.path.join(config.BASE_DIR, "s09_gpu_mst.py"),
               "--tag", tag, "--k", str(k), "--min-samples", "0", "--out", mst_path]
        print(f"[s07i] GPU single-linkage MST attempt {attempt + 1}/{retries + 1} "
              f"(cuGraph, rapids_umap)...", flush=True)
        r = subprocess.run(cmd)
        if r.returncode == 0 and os.path.exists(mst_path):
            fresh_build = True
            break
        print(f"[s07i] GPU MST attempt {attempt + 1} failed (rc={r.returncode}).", flush=True)
    if not (os.path.exists(mst_path) and os.path.exists(meta_path)):
        return None
    if fresh_build and input_fp is not None:
        _write_inputs_sidecar(mst_path, input_fp)
    arr = np.load(mst_path)
    with open(meta_path) as f:
        meta = json.load(f)
    return np.asarray(arr, dtype=np.float64), int(meta["n_components_raw"]), int(meta["n"])


# Max possible cosine/Euclidean distance between two L2-normed vectors is 2.0; any MST
# edge above it is an artificial inter-component BRIDGE (s09 adds them at ~10x the max
# real distance so the MST spans all points). They are real H0 deaths of NOTHING — the
# top-of-hierarchy merges of disconnected near-duplicate specks — and dominate the
# largest persistence gap, so they MUST be removed before the continuum/archipelago
# verdict (audit F1, 2026-06-04: the bridged gap_ratio was reading the bridge weight,
# not data structure).
COSINE_MAX_DIST = 2.0


def _strip_bridges(mst_arr, n_components_raw):
    """Split the MST into its REAL barcode and the artificial bridge edges.

    s09 bridges the kNN graph's ``n_components_raw`` disconnected pieces with exactly
    ``n_components_raw - 1`` high-weight edges so the MST spans all points. On L2-normed
    embeddings those are the largest ``n_components_raw - 1`` weights and the only ones
    that can exceed ``COSINE_MAX_DIST`` — we drop them by COUNT (robust to the precise
    bridge weight) and sanity-check that they are indeed all > 2.0.

    Returns (real_weights_sorted, bridge_weights_sorted, real_src, real_dst), where
    (real_src, real_dst) are the NON-bridge edges — the forest of the raw components,
    from which the caller reconstructs per-component sizes.
    """
    w = mst_arr[:, 2]
    order = np.argsort(w, kind="stable")           # ascending
    n_bridge = max(int(n_components_raw) - 1, 0)
    bridge_pos = order[len(order) - n_bridge:] if n_bridge > 0 else order[:0]
    real_pos = order[:len(order) - n_bridge] if n_bridge > 0 else order
    real_w = np.sort(w[real_pos])
    bridge_w = np.sort(w[bridge_pos])
    src = mst_arr[real_pos, 0].astype(np.int64)
    dst = mst_arr[real_pos, 1].astype(np.int64)
    return real_w, bridge_w, src, dst


def _component_sizes(src, dst, n):
    """Raw connected-component sizes from the NON-bridge MST forest (descending).

    The MST minus its ``n_components_raw - 1`` bridges is a forest whose trees ARE the
    kNN graph's raw connected components, so their node counts are the component sizes.
    ~7.2M nodes / ~7.2M edges is well under scipy csgraph's int32 (2^31) ceiling.
    Returns (n_components, sizes_descending).
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    data = np.ones(src.size, dtype=np.int8)
    G = sp.coo_matrix((data, (src, dst)), shape=(int(n), int(n))).tocsr()
    ncc, labels = connected_components(G, directed=False)
    sizes = np.bincount(labels, minlength=ncc)
    return int(ncc), np.sort(sizes)[::-1]


def run(tag=None, k=None, out_suffix=""):
    tag = tag or config.active_reduction_tag()
    print(f"[s07i] full-data H0 persistence for '{tag}' (variant={config.VARIANT})")

    if k is None:
        # k=100 by default: same proven-VRAM profile as the s09 GPU MST. The k=200
        # edgelist (~1.44B directed rows, ~23GB before cuGraph internals) is the
        # genuine 32GB-card oversubscription/wedge risk under managed memory — the
        # exact failure mode of the 2026-06-03 native4096 Leiden wedge. The H0
        # death-time distribution is stable in k; override with --k to force denser.
        best = _best_available_k(tag)
        k = min(100, best) if best is not None else None
    if k is None:
        print(f"[s07i] no s04 kNN graph for tag '{tag}' — run step 4. Aborting.")
        return None

    t0 = time.time()

    # ---- primary: GPU MST (fast, int64-safe, uses the idle GPU) ----
    gpu = None if os.environ.get("S07I_CPU", "").lower() in ("1", "true", "yes") \
        else _gpu_single_linkage_mst(tag, k)
    if gpu is not None:
        mst_arr, n_components_raw, n = gpu
        print(f"[s07i] graph: {n:,} nodes, k={k}, raw connected components="
              f"{n_components_raw:,} (GPU MST)")
    else:
        # ---- fallback: CPU scipy on the UPPER TRIANGLE ----
        # scipy.sparse.csgraph is int32-indexed: at nnz > 2^31 (the symmetric k=200
        # graph hit 2.34B) connected_components/minimum_spanning_tree overflow and
        # crash ("Out of bounds on buffer access") — the 2026-06-03 failure. The
        # upper triangle halves nnz below the ceiling and is sufficient for both
        # (CC with directed=False, MST is symmetric by definition).
        import scipy.sparse as sp
        from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

        # PERSISTENCE (added 2026-08-10 after a 13 h CPU MST was lost to an OOM
        # kill and had to start from zero): the GPU path has always cached its MST
        # to disk; the CPU path computed and discarded it. It now writes the SAME
        # cache (identical filename + fingerprint sidecar), so a completed CPU MST
        # is computed at most once, ever. scipy's minimum_spanning_tree is a single
        # atomic C call and cannot be checkpointed INTERNALLY — an interruption
        # mid-MST is still lost — but it is never recomputed once it has finished.
        cpu_mst_path = os.path.join(config.OUTPUT_DIR,
                                    f"hdbscan_mst_{tag}_k{k}_ms0.npy")
        cpu_meta_path = cpu_mst_path + ".meta.json"
        cpu_fp = _knn_input_fingerprint(tag, k)
        if os.path.exists(cpu_mst_path) and os.path.exists(cpu_meta_path):
            if cpu_fp is not None:
                config.check_input_fingerprint(
                    _read_inputs_sidecar(cpu_mst_path), cpu_fp,
                    f"s07i cached CPU MST {os.path.basename(cpu_mst_path)}",
                    rebuild_hint=f"rm {cpu_mst_path} {cpu_meta_path}")
            with open(cpu_meta_path) as f:
                _m = json.load(f)
            print(f"[s07i] [CHECKPOINT] reusing cached CPU MST {cpu_mst_path}")
            mst_arr = np.asarray(np.load(cpu_mst_path), dtype=np.float64)
            n_components_raw, n = int(_m["n_components_raw"]), int(_m["n"])
        else:
            M, n = _knn_distance_graph(tag, k)
            Mu = sp.triu(M, k=1, format="csr")
            if Mu.nnz >= 2**31:
                raise RuntimeError(
                    f"[s07i] upper-triangle graph still has {Mu.nnz:,} edges (>= 2^31): "
                    f"scipy csgraph would overflow int32. Use the GPU path or a smaller k.")
            n_components_raw, _ = connected_components(Mu, directed=False)
            print(f"[s07i] graph: {n:,} nodes, k={k}, raw connected components="
                  f"{n_components_raw:,} (CPU upper-triangle)")
            del Mu

            # Bridge disconnected pieces so their inter-component merges are the longest
            # finite bars (otherwise they are infinite-persistence features absent from
            # the MST forest). Identical convention to s09's HDBSCAN graph.
            M = _bridge_components(M)
            M = sp.triu(M, k=1, format="csr")     # int32-safe for the MST as well
            print("[s07i] computing minimum spanning tree (single-linkage death times)...")
            mst = minimum_spanning_tree(M).tocoo()
            mst_arr = np.column_stack([mst.row, mst.col, mst.data]).astype(np.float64)
            del M, mst
            # persist immediately — this is the expensive artifact (13 h at k=100)
            np.save(cpu_mst_path, mst_arr)
            with open(cpu_meta_path, "w") as f:
                json.dump({"n_components_raw": int(n_components_raw), "n": int(n),
                           "source": "cpu_scipy_upper_triangle", "k": int(k),
                           "tag": tag}, f)
            if cpu_fp is not None:
                _write_inputs_sidecar(cpu_mst_path, cpu_fp)
            print(f"[s07i] [CHECKPOINT] saved CPU MST -> {cpu_mst_path}")

    # ---- strip the artificial bridge edges (audit F1) -----------------------
    # The largest n_components_raw-1 weights are s09's inter-component bridges (~10x
    # the max real distance). On L2-normed vectors no real edge exceeds 2.0, so they
    # carry NO data structure — leaving them in makes h0_verdict's "largest gap" the
    # jump from the last real death (~1.3) to the first bridge (~13.7), spuriously
    # reading "archipelago." The verdict below is computed on the REAL barcode only.
    deaths, bridge_weights, real_src, real_dst = _strip_bridges(mst_arr, n_components_raw)
    n_bridge = int(bridge_weights.size)
    bridge_min = float(bridge_weights.min()) if n_bridge else float("nan")
    real_max = float(deaths.max()) if deaths.size else float("nan")
    if n_bridge and bridge_min <= COSINE_MAX_DIST:
        print(f"[s07i] WARNING: dropped {n_bridge} bridge(s) with min weight "
              f"{bridge_min:.3f} <= {COSINE_MAX_DIST} — expected bridges to exceed the "
              f"cosine max; verify n_components_raw.")
    print(f"[s07i] stripped {n_bridge} bridge edge(s) (min weight {bridge_min:.3f}); "
          f"real barcode max death {real_max:.3f}")

    # raw component SIZES from the non-bridge forest — so "k components" is not misread
    # as "k clusters" (it is almost always 1 giant component + a handful of tiny
    # near-duplicate specks). del the bulky edge arrays once consumed.
    ncc_check, comp_sizes = _component_sizes(real_src, real_dst, n)
    del mst_arr, real_src, real_dst
    largest = int(comp_sizes[0]) if comp_sizes.size else int(n)
    n_specks = int(np.sum(comp_sizes < 100))
    top_sizes = [int(s) for s in comp_sizes[:10]]
    print(f"[s07i] component sizes: largest={largest:,} "
          f"({100.0*largest/max(n,1):.4f}% of points); "
          f"{n_specks:,} components < 100 points; top10={top_sizes}")

    # verdict on the REAL barcode (bridges removed)
    verdict = rigor.h0_verdict(deaths)
    raw_verdict = rigor.h0_verdict(rigor.h0_barcode_from_mst(
        np.concatenate([deaths, bridge_weights])))
    # Twin-stripped convention (geometry audit A3, 2026-08-05). Zero-weight deaths are
    # exact-duplicate merges; they depress median(deaths) and hence inflate
    # gap_ratio = max_gap/median. s07k_sensitivity:194 already filters w > 0 before
    # calling the SAME rigor.h0_verdict — so the primary instrument and its own
    # robustness check computed different statistics, and, because v2 changes the
    # corpus's duplicate composition BY CONSTRUCTION, v1<->v2 gap_ratio under the
    # unfiltered convention are not comparable. The two conventions are two different
    # POPULATION claims, not a bias pair: unfiltered = image-level barcode,
    # twin-stripped = scene-level barcode (mirrors s07j's prefix-masked vs
    # dedup-collapsed duality). Both are computed and reported; which one is THE
    # v2 estimand is registered by the M4 estimand decision, not silently here.
    deaths_ts = deaths[deaths > 0]
    n_twin_edges = int(deaths.size - deaths_ts.size)
    verdict_ts = rigor.h0_verdict(deaths_ts) if deaths_ts.size else {
        "gap_ratio": float("nan"), "n_persistent": 0}
    print(f"[s07i] twin-stripped barcode: {n_twin_edges:,} zero-weight (exact-twin) "
          f"deaths removed; gap_ratio image-level={verdict['gap_ratio']:.3f} vs "
          f"scene-level={verdict_ts['gap_ratio']:.3f}")

    # Rule v2 (2026-06-05, battery-validated): a graph that SEPARATES into multiple
    # substantial raw components IS the archipelago case — true blobs disconnect the
    # kNN graph, and the bridge-stripped gap_ratio then only describes the merging
    # WITHIN components, so it must not be read alone. (The real data is one 99.993%
    # giant + tiny specks -> continuum; synthetic 12-blob data is 12 equal pieces.)
    largest_frac = float(largest / max(n, 1))
    components_archipelago = largest_frac < 0.95
    is_archipelago = verdict["gap_ratio"] > 1.0 or components_archipelago
    if components_archipelago:
        verdict_text = ("archipelago-leaning (the kNN graph itself separates into "
                        f"multiple substantial components — largest holds only "
                        f"{largest_frac:.1%} of points; the component structure is "
                        "the mode evidence, and the real-barcode gap_ratio describes "
                        "only within-component merging)")
    elif verdict["gap_ratio"] > 1.0:
        verdict_text = ("archipelago-leaning (a large relative persistence gap in the "
                        "REAL barcode ⇒ distinct lumps survive to a much larger scale "
                        "before merging)")
    else:
        verdict_text = ("continuum-leaning (real-barcode components merge ~continuously ⇒ "
                        "the space is more gradient than discrete clusters; the raw "
                        "connected components are 1 giant piece + tiny near-duplicate specks)")
    report = {
        "tag": tag, "variant": config.VARIANT, "knn_k": int(k),
        "n_points": int(n),
        "raw_connected_components": int(n_components_raw),
        "n_bridge_edges_removed": n_bridge,
        "bridge_weight_min": bridge_min,
        "largest_component_size": largest,
        "largest_component_fraction": float(largest / max(n, 1)),
        "n_components_under_100pts": n_specks,
        "component_sizes_top10": top_sizes,
        "n_death_times": int(deaths.size),
        # all H0 metrics below are on the REAL barcode (bridges removed):
        "n_persistent_topological_clusters": int(verdict["n_persistent"]),
        "gap_ratio_lumpiness": float(verdict["gap_ratio"]),
        "gap_ratio_lumpiness_twin_stripped": float(verdict_ts["gap_ratio"]),
        "n_zero_weight_twin_deaths": n_twin_edges,
        "convention_note": ("unfiltered = image-level barcode; twin_stripped = scene-level "
                            "(matches s07k w>0). v1<->v2 comparisons MUST use twin_stripped "
                            "(duplicate composition differs by construction). Audit A3 2026-08-05."),
        "merge_scale_at_gap": float(verdict["merge_scale"]),
        "max_persistence_gap": float(verdict.get("max_gap", float("nan"))),
        "median_death": float(np.median(deaths)) if deaths.size else float("nan"),
        "real_barcode_max_death": real_max,
        # kept for transparency: the (invalid) bridged value that F1 flagged
        "gap_ratio_lumpiness_with_bridges": float(raw_verdict["gap_ratio"]),
        "verdict": verdict_text,
        "verdict_rule": ("v2 2026-06-05: archipelago if real-barcode gap_ratio > 1 OR "
                         "the largest raw component holds < 95% of points "
                         "(component structure counts as mode evidence)"),
        "caveat": ("single-linkage/MST is density-sensitive; read together with the "
                   "HDBSCAN density view (s09) and s07g clusterability, not alone. "
                   "gap_ratio is computed AFTER removing s09's inter-component bridges."),
        "runtime_min": (time.time() - t0) / 60.0,
    }

    out = config.persistent_homology_path(tag)
    if out_suffix:
        # k-profile / audit arms write BESIDE the canonical artifact, never over it
        base, ext = os.path.splitext(out)
        out = f"{base}{out_suffix}{ext}"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    md = [
        f"# H0 persistence — full-data topology ({tag}, variant {config.VARIANT})", "",
        f"- computed on **all {n:,} points** via the k={k} kNN-graph MST (no subsample)",
        f"- raw connected components: **{n_components_raw:,}** "
        f"(largest {largest:,} = {100.0*largest/max(n,1):.4f}% of points; "
        f"{n_specks:,} are tiny specks < 100 pts) — these are near-duplicate islands, "
        f"**not** landscape clusters",
        f"- top-10 component sizes: {top_sizes}",
        f"- artificial inter-component bridges removed before the verdict: "
        f"**{n_bridge}** (min weight {bridge_min:.3f}; real-barcode max death {real_max:.3f})",
        f"- topological cluster count (persist past the largest **real** gap): "
        f"**{verdict['n_persistent']}**",
        f"- real-barcode lumpiness (max gap / median death): **{verdict['gap_ratio']:.3f}** "
        f"(WITH bridges it was {raw_verdict['gap_ratio']:.2f} — the bridge weight, an artifact)",
        f"- merge scale at the gap: {verdict['merge_scale']:.4f}", "",
        f"**Verdict: {report['verdict']}**", "",
        f"> {report['caveat']}",
    ]
    with open(out.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[s07i] n_persistent={verdict['n_persistent']} | "
          f"real gap_ratio={verdict['gap_ratio']:.3f} "
          f"(with-bridges {raw_verdict['gap_ratio']:.2f}) | components(raw)={n_components_raw:,} "
          f"(largest {100.0*largest/max(n,1):.4f}%)")
    print(f"[s07i] {report['verdict']}")
    print(f"[s07i] wrote {out}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="reduction tag (default: active, e.g. native4096)")
    ap.add_argument("--k", type=int, default=None, help="kNN graph k (default: densest available, e.g. 200)")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for the report artifacts (e.g. '_k25'); empty = canonical name")
    args = ap.parse_args()
    run(tag=args.tag, k=args.k, out_suffix=args.out_suffix)
