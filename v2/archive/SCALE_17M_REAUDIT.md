> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# SCALE RE-AUDIT — corpus growth 13.8M → ~17M (2026-07-17)

The WSF_READINESS audit and the WP2/WP3 fixes computed all scale margins at N=13.8M.
The corpus then grew to **~16.97M rows** (the `mapillary_pano_ch` lane added +3.5M).
This doc consolidates the 17M re-audit of every scale-sensitive step.

**Provenance note:** the orchestrator's per-auditor results JSON was not delivered to the
consolidation step (template interpolation failure). This doc is reconstructed from the
auditors' **applied fixes on disk** — every touched file carries dated (2026-07-17) inline
scale annotations with the pre/post numbers quoted below — plus the WSF_READINESS 13.8M
baselines. All numbers below are traceable to those in-code annotations.

Hardware envelope: 125 GB RAM · 32 GB VRAM (RTX 5090) · 24 cores.
Constants: k ∈ {50,100,200}; native4096 fp16 embeddings (17M × 4096 × 2 B ≈ 139 GB mmap,
disk-resident, mmap'd — not a RAM item); int32 ceiling 2.147e9.

## Margin table

| Step | 13.8M margin | 17M margin | Verdict | Fix applied |
|---|---|---|---|---|
| **s05 graph build** (k=200 `mutual_snn_jaccard`, worst case) | pre-fix ~119–123 GB peak was computed AT 13.8M scale assumptions; post-fix peak **~68 GB** (≈57 GB headroom) | slot count ~6.8B → int64 slot indices alone ~54 GB; pre-fix double build **119–123 GB (over the box)**; post-fix peak **~83 GB** (≈42 GB headroom before OS + concurrent jobs) | **OK (post-fix), run lean** | In-place nnz realloc shrink of slot buffers + the mutual_snn_jaccard union structure built mask-only with `int32_indices=True` (never a scipy CSR; column ids < N fit int32). `--selftest` parity vs legacy passes. |
| **s06 GPU Leiden** (cuGraph, k=200 post-prune) | already above the 900M-edge budget | Jaccard≥0.08-pruned graph ~**1.32B edges → 37–47 GB device peak vs 32 GB VRAM** (negative margin; rmm managed-memory oversubscription = the documented worker-wedge mode) | **FIXED (guarded)** | Two-stage VRAM guard, GPU path only: (1) above `GPU_LEIDEN_MAX_EDGES=900M` escalate the prune floor to `GPU_PRUNE_JACCARD_ESCALATED=0.12` (logged + recorded in `.meta.json` as `prune_jaccard_escalated`/`vram_guard`); (2) if still over budget, graceful fallback to the CPU igraph path (`_run_multi_leiden_cpu`, factored out verbatim). Calibrated so no v1-scale graph (max 580M edges) ever triggers — v1 GPU behavior byte-identical. |
| **s05/s06 prune-threshold consistency** (WSF B-item) | k=100 upper-tri ~1.11B crosses the 800M threshold while k=50 does not → reference clustering silently pruned, k axis confounded | worse: k=100 ~**1.36B**; k=50 also approaches the threshold | **FIXED (registered)** | `PRUNE_ALWAYS = VARIANT.endswith("_v2")` — uniform Jaccard≥0.08 prune on every v2 graph (pre-registered); v1 keeps legacy default. Whichever rule ran is logged per run. |
| **s09 GPU MST** (HDBSCAN mutual-reachability, k=100) | directed 1.38B < int32 (0.77B margin); symmetrized worst-case 2.76B **> int32** | directed **1.70B** < int32 (0.45B margin); symmetrized worst-case **3.39B > int32**; both ~2× beyond the proven 0.72B envelope | **TIGHT** (see residuals) | (a) refuse-loudly guard: `n*k > int32` raises (k=200 impossible — 3.39B directed); (b) symmetrized-overflow WARNING + hard **n−1 MST edge-count assert** (cuGraph's int32 failure mode is silent garbage) tripping the CPU-Kruskal fallback; (c) directed-edge arrays built **chunked** into pre-counted buffers (old whole-array path held ~60 GB of transients at 13.8M); (d) lean CPU fallback: int32 u/v + sequential post-sort reindex with `del` — peak ~99 GB@13.8M/~122 GB@17M (over box) → **~55/~68 GB**. |
| **s07i H0 MST** (k=200 pinned impossible) | 2.76B directed > int32 → pinned `--k 100` (WSF) | 3.39B directed > int32 → **k=100 remains the pinned maximum feasible scale**; k=100 inherits the s09 symmetrized-int32 caveat | **OK at k=100 (pinned)** | Pin unchanged; protected by the same s09_gpu_mst guards (it spawns the same MST machinery). |
| **Interrogation curvature (B11)** | scipy route ~100 GB at 13.8M k=200 (already marginal) | scipy A+A.T (~36 B/edge) + forman triu-COO intermediates (~60 B/edge) ≈ **122–200 GB at 16.97M × k=200 (over the box)**; streamed path ~16 B/directed edge ≈ **~55 GB** (70 GB headroom) | **FIXED** | Streamed union-edge path (no scipy graph materialization), auto-selected above `CURVATURE_LEAN_MIN_EDGES=600M` directed edges; env-overridable. |
| **s04 FAISS kNN** | mini-batched by design | mini-batched; embeddings are a disk mmap (139 GB fp16), not RAM-resident; no int32-sensitive structures at 17M | **OK (no change)** | none needed |

## Changed files (one-line rationale each)

- `graph_pipeline/config.py` — adds the GPU-Leiden VRAM guard knobs (`GPU_LEIDEN_MAX_EDGES=900M`, `GPU_PRUNE_JACCARD_ESCALATED=0.12`, env-overridable) and `PRUNE_ALWAYS` for `*_v2` variants; calibrated so v1 behavior is byte-identical.
- `graph_pipeline/leiden_parallel.py` — implements the two-stage VRAM guard (escalated prune → CPU fallback), factors the CPU igraph path into `_run_multi_leiden_cpu` (verbatim), and records guard provenance in each run's `.meta.json`.
- `graph_pipeline/s05_graph.py` — in-place nnz shrink + int32 mask-only union structure cut the k=200 `mutual_snn_jaccard` double-build peak from ~119–123 GB to ~83 GB at N≈17M; `--selftest` parity with the legacy scipy construction.
- `graph_pipeline/s09_gpu_mst.py` — int32 refuse-loudly guard + symmetrized-overflow warning + n−1 edge assert, chunked edge-array build, and a peak-RAM-disciplined CPU-Kruskal fallback (~122 → ~68 GB at 17M).
- `graph_pipeline/interrogation/curvature.py` — streamed union-edge path (≈16 B/directed edge) replaces the scipy materialization that would need ~122–200 GB at 17M × k=200.

## Residual TIGHT items + monitoring

1. **s09/s07i symmetrized edge count > int32 at k=100** (3.39B at 17M; ~2× beyond the proven
   0.72B-directed envelope). The directed input passes the guard, but cuGraph's internal
   symmetrization is the exposure and its failure mode is *silent garbage*.
   **Monitor:** the n−1 MST edge-count assert must pass on every ms tier; if it trips, the
   CPU-Kruskal fallback runs (~68 GB host, hours-scale) — budget for it and treat a tripped
   assert as expected behavior, not an incident. Run s09 as the ONLY GPU job (WSF standing rule).
2. **s05 post-fix peak ~83 GB at 17M × k=200** — fits, but only ~42 GB of headroom before OS +
   any concurrent lane. **Monitor:** `free -g` before launching; no concurrent heavy-RAM jobs
   during the k=200 build; oomd `ManagedOOMPreference=avoid` on the unit.
3. **GPU Leiden escalated prune (Jaccard 0.12) is a registered deviation** when it fires.
   **Monitor:** grep run `.meta.json` for `vram_guard`/`prune_jaccard_escalated` and report it
   alongside any k=200 clustering; if the CPU fallback engages instead, expect days-scale
   runtime at ~1.3B edges and verify host RAM headroom first.
4. **s07i stays pinned at `--k 100`** for all v2 scales — k=200 H0 is arithmetically impossible
   (int32); document as max feasible scale in any write-up, unchanged from WSF_READINESS.

## Verification (2026-07-17, CPU-only)

- `python -m py_compile` over all five touched files (+ `s06_leiden.py`): **OK**.
- `conda run -n baukultur_vpr pytest graph_pipeline/tests/ -q` (CPU, `CUDA_VISIBLE_DEVICES=""`,
  BLAS threads capped): **55 passed, 0 failed** (24 s).
- `s05_graph.py --selftest` (synthetic kNN, all four graph types, incl. the mixed-dtype
  int32-union/int64-mask masked kernel): **PASSED** — streamed builders match the legacy
  scipy construction.

## CAMPAIGN_STATUS note

`v2/CAMPAIGN_STATUS.md` carries no WS-F scale one-liner (no "13.8M" mention) as of this
re-audit, so no status-line update was needed; this doc is the scale record.
