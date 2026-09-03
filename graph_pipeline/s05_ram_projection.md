# s05 peak-RSS projection at frozen v2 N (audit launch blocker #3)

2026-07-31. Resolves `v2/PIPELINE_AUDIT.md` launch blocker #3 ("s05 peak-RAM re-derivation
at frozen N") by deriving the exact peak-RSS formula per graph type from the allocations in
`s05_graph.py` (post-B4 streaming builder, post-2026-07-17 int32/in-place-shrink fixes) and
projecting it over N ∈ {19M, 20M, 21M, 21.5M} × k ∈ {50, 100, 200}. The `symmetric` type is
excluded per the audit's grid demotion (its peak formula is identical to `mutual`'s — see §6).
Analysis only; no code changed. All sizes are decimal GB (the box's 125 GiB ≈ 134 GB decimal;
the 110 GB safe ceiling is treated as decimal, consistent with the audit's ~103/119–123 GB
figures — if the ceiling is GiB, every margin below widens by ~7%).

**Headline: no cell exceeds 110 GB.** Worst tabulated cell (unplanned `mutual` k=200 at
21.5M) is 106.0 GB; worst *planned* cell (`snn_jaccard` k=200 at 21.5M) is 86.6 GB central /
105.6 GB under the r→0 worst-case bound. Dropping `symmetric` removes a build *slot*, not the
~100 GB formula — `mutual` shares it — but `mutual` is only built at k=100 (52.9–54.1 GB).

---

## 1. Model constants

- **k_eff = k − 1.** The sharded s04 path (`s04_faiss_knn.py:449–470`) saves `best_idx[:, :k]`
  with the self-hit retained at rank 0; s05 filters `j == i` at build time. Verified from v1
  `graph_stats.csv`: F = E_union + E_mutual = 714,299,244 at N=7,215,142, k=100 → F/N = 99.01.
- **F = N·k_eff** valid directed edges; **S = 2F** over-allocated slots (forward ++ reverse,
  `s05_graph.py:322–324`) — the dominant allocation.
- **b = slot-index dtype** (`s05_graph.py:325–329`): int32 (4 B) iff S ≤ 2³¹−1, else int64 (8 B).
  At k=50 (S = 98N) all four N stay int32; the cliff is **N = 21,913,098** (98N > 2³¹−1 doubles
  the S term). If v2 s04 ever strips self-hits (F = Nk), the cliff moves to 21,474,836 — the
  same number as launch blocker #2's 2·N·k < 2³¹ edge ceiling, but a distinct constraint:
  s05 itself upcasts to int64 and keeps working; only the projection numbers change.
  At k=100 (S = 198N) and k=200 (S = 398N), all four N are int64.
- **r = kNN reciprocity** (fraction of directed edges whose reverse exists). Stored nnz:
  union = (2−r)·F, mutual = r·F (identities: E_u + E_m = F, r = 2·E_m/F). v1 empirical:
  0.377 (7b k=100), 0.388 (7b k=50), 0.371 (7b k=200), 0.362 (vith16plus k=100). Central
  projection uses **r = 0.37**; the bound uses **r = 0** (nnz_u = S, the absolute worst case).
  Sensitivity: ±0.05 in r moves the snn_jaccard k=200 peak by ∓2.5 GB at 21M.
- **ε(k) = 2.0 GB + 12.25·CHUNK_ROWS·k bytes** — Python/numba/scipy runtime baseline plus the
  bounded per-chunk pass-2a temporaries (`CHUNK_ROWS = 250_000`, `s05_graph.py:75`):
  ε = 2.15 / 2.31 / 2.61 GB at k = 50 / 100 / 200. The numba sort-dedup per-thread workspace
  (seg/wseg/argsort copies, `s05_graph.py:230–244`) is threads × ~20 B × max row slots —
  ≤ ~0.5 GB even for 10⁶-in-degree hub rows; treated as inside ε's slack. Overall model
  uncertainty ±5% (validated in §5).

Not in the anon peak, but real memory pressure: the **mmapped s04 input files** re-read three
times per build (12·N·k bytes of page cache — ~50 GB at k=200, N=21M; ~25 GB at k=100).
These pages are reclaimable and evict under pressure, but they count in cgroup
`memory.current`, so the *observed* free-RAM dip exceeds the anon peak until reclaim kicks in.

## 2. Peak-RSS formulas (bytes; max over stages)

Stage accounting from `_build_undirected_structure` (`s05_graph.py:287–403`) and
`_construct_graph` (`s05_graph.py:406–463`). Small-array terms: fwd + rev + slot_indptr
(24N, passes 1–2a), + cursor (32N, pass 2b), slot_indptr + new_counts (16N, pass 3).
The in-place `resize` shrink (`s05_graph.py:398–399`) is an mremap — no old+new co-residency.

| Graph type | Peak formula | Peak stage |
|---|---|---|
| `mutual` | **S·(b+4) + 32N + ε** | passes 2a/2b: full slot indices + float32 weights over-allocated (weights are S-sized even though only r·F survive) |
| `snn_jaccard` | **max( S·b + 32N, nnz_u·(b+4) + 16N ) + ε** | with b=8 and r≈0.37 the *post-shrink* phase wins (shrunk int64 indices + freshly allocated float32 `out_data`, `s05_graph.py:424`); with r→0 the bound is S·(b+4)+16N |
| `mutual_snn_jaccard` | **max( 4S + 32N, 4·nnz_u + S·b + 40N, 4·nnz_u + (b+4)·nnz_m + 16N ) + ε** | stage-2: mutual build (S·b slots) with the int32 union mask (4·nnz_u, `int32_indices=True`, `s05_graph.py:438–440`) co-resident |
| `symmetric` (dropped) | S·(b+4) + 32N + ε | identical to `mutual` — union vs intersection changes survivors, not slots |

Post-CSR transients are strictly smaller: when S > 2³¹−1 but the final nnz fits int32
(true for `mutual`/`mutual_snn_jaccard` at k=100/200: nnz_m = r·F ≈ 36.6N–73.6N), scipy's
constructor downcast-copies the indices (old 8·nnz + new 4·nnz co-resident ≈ 9–19 GB) —
far below the build peak. `snn_jaccard`'s nnz_u stays > 2³¹ at k=100/200 (no copy) and is
already int32 at k=50. `eliminate_zeros` is skipped in every v2 cell (all nnz ≥ 500M,
`s05_graph.py:458–462`); stats + uncompressed save add no allocation beyond the resident CSR
(streamed writes, degrees/percentiles ≈ 16N).

## 3. Projected peaks (decimal GB), central r = 0.37

Bold = in the WSF v2 build plan (`_run_wsf_v2.sh:463–474`: k=100 all types; k=50 and k=200
snn_jaccard only). Worst-case r=0 bound in parentheses where it differs (mutual is
r-independent). **No cell exceeds 110 GB** — none marked. Cells whose *bound* lands within
5% of the ceiling (≥105 GB) are flagged `~`.

### mutual (intersection + weights) — planned at k=100 only

| N | k=50 (int32) | k=100 (int64) | k=200 (int64) |
|---|---|---|---|
| 19.0M | 17.7 | **48.1** | 94.0 |
| 20.0M | 18.5 | **50.5** | 98.8 |
| 21.0M | 19.3 | **52.9** | 103.6 |
| 21.5M | 19.7 | **54.1** | 106.0 ~ |

### snn_jaccard (union structure + Jaccard) — planned at all three k (the reference graph)

| N | k=50 (int32) | k=100 (int64) | k=200 (int64) |
|---|---|---|---|
| 19.0M | **14.6** (17.4) | **39.4** (47.8) | **76.9** (93.7) |
| 20.0M | **15.3** (18.2) | **41.4** (50.1) | **80.8** (98.5) |
| 21.0M | **15.9** (19.0) | **43.3** (52.5) | **84.7** (103.2) |
| 21.5M | **16.2** (19.4) | **44.3** (53.7) | **86.6** (105.6 ~) |

### mutual_snn_jaccard (masked Jaccard, int32 union mask) — planned at k=100 only, and only if the M1 scoreboard consumes it (audit §4.3)

| N | k=50 (int32) | k=100 (int64) | k=200 (int64) |
|---|---|---|---|
| 19.0M | 16.4 (17.8) | **45.4** (48.2) | 88.5 (94.1) |
| 20.0M | 17.2 (18.6) | **47.7** (50.6) | 93.0 (98.9) |
| 21.0M | 17.9 (19.5) | **50.0** (53.0) | 97.6 (103.7) |
| 21.5M | 18.3 (19.9) | **51.1** (54.3) | 99.8 (106.2 ~) |

**Headroom (largest frozen N that keeps a lane ≤ 110 GB):** snn_jaccard k=200 holds to
N ≈ 27.5M central / **22.4M under the r→0 bound**; every k=100 lane holds to N ≈ 44.7M+.
Plug the frozen post-gate N into §2 to close the blocker numerically; the k=50 lane
additionally flips int32→int64 at N = 21,913,098 (still ≤ 40 GB either way).

## 4. Recommended serialization / streaming settings per cell

s05 has **no internal env knobs** for RAM; its existing controls are the `--k` /
`--graph-types` CLI (one graph per build, `del` + `gc` between types inside one invocation,
`s05_graph.py:775–824`) and, at the driver level, `WSF_MIN_FREE_GB` (quiet-box floor before
graph phases, default 90 — `_run_wsf_v2.sh:84`) plus `REFERENCE_ONLY`/`LEAN_COMPARISON`
(restrict to the reference graph only). Swap is 0 on this box — an overshoot is an oomd kill,
not a slowdown — so floors must cover the peak, not approximate it.

**Green cells (every k=50 and k=100 cell; ≤ 54.3 GB even at bound):** existing settings
suffice. Keep the driver's single-invocation k=100 all-types build (peaks are sequential,
never stacked) and the default `WSF_MIN_FREE_GB=90`. Never run two variants' s05 concurrently
(same-N peaks would stack; the driver's `quiet_box` already enforces this — keep it).

**k=200 snn_jaccard (planned; 76.9–86.6 central, 93.7–105.6 bound):** existing knobs cover
the central estimate but not the bound plus page-cache pressure. Set the k=200 step's floor to
`WSF_MIN_FREE_GB=105` (≥ bound + 5% model slack at 21.5M — effectively "whole box quiet") and
serialize it against everything heavy, as the driver already does for s05 phases. If the
frozen N exceeds ~21.5M or measured v2 reciprocity drops below ~0.30, adopt code change (b).

**k=200 mutual / mutual_snn_jaccard (unplanned; 103.6–106.2 at bound):** do not add these to
the grid at frozen N without code change (a)/(b) — they are the only cells within 5% of the
ceiling. If the M1 scoreboard drops `mutual_snn_jaccard` at k=100 too, that removes the last
double-build cell entirely.

Named code changes (recommendations only — none required at the tabulated N):

- **(a) `S05_MUTUAL_TWO_PASS=1`** — build the intersection *structure* weightless first
  (peak S·b + 32N), then fill weights for the surviving nnz_m = r·F slots in a second
  chunked stream over the mmapped distances. Drops the 4S weight over-allocation:
  −17 GB at k=100, −34 GB at k=200. Turns `mutual` k=200 at 21.5M from 106.0 into ~72 GB.
- **(b) `S05_DATA_MEMMAP=1`** — allocate `snn_jaccard`'s `out_data` (and the masked kernel's)
  as an on-disk `np.memmap` in the outputs dir instead of anon RAM. Removes 4·nnz_u
  (27–34 GB at k=200) from the post-shrink peak, making the build phase (S·b + 32N ≈ 69 GB
  at 21.5M) the max even under r→0. The cheapest insurance if the frozen N drifts upward.
- **(c) projected-peak guard** — at `run()` start, evaluate the §2 formula for the requested
  (N, k, type) and refuse (fail-loud) if it exceeds `S05_MAX_PEAK_GB` (default 110), logging
  the number. Converts a silent oomd kill into an actionable refusal, and re-derives the
  blocker automatically at whatever N actually freezes.

`CHUNK_ROWS` needs no change: the chunk temporaries are ε-level (≤ ~2 GB at k=200) and
halving it saves < 1 GB.

## 5. Verification evidence

1. **Historical anchors (int64 branch, full scale, from the module docstring +
   `v2/PIPELINE_AUDIT.md`):** the §2 formulas reproduce all three documented measurements —
   mutual/symmetric build at N=16.97M, k=200: model 84.2 GB vs documented "~83 GB";
   mutual_snn_jaccard double build post-fix, same N/k: model (r→0) 84.3 GB vs "under ~85 GB";
   union+weights at 21M, k=200: model 103.6 GB vs the audit's "~103 GB". All within 1.5%.
2. **Empirical harness (int32 branch, CPU-only, baukultur_vpr python):** isolated
   subprocesses ran `_construct_graph` on synthetic random kNN arrays (N=3M, k=50, r≈0 —
   the bound branch), measuring the VmHWM delta beyond a post-numba-compile,
   post-input-allocation baseline:
   `mutual` measured 2.80 GB vs predicted 2.65 (ratio 1.06); `snn_jaccard` 2.49 vs 2.60
   (0.96); `mutual_snn_jaccard` 2.84 vs 2.67 (1.06). Model accurate to ±6%.
   (Harness note: distances must be generated float32-native — a `uniform().astype()`
   float64 temporary inflates the baseline watermark and silently deflates the delta.)
3. **Reciprocity and self-hit constants:** derived from committed v1 `graph_stats.csv`
   (both backbones, three k values) via E_u + E_m = F; F/N = 99.01 at k=100 confirms
   k_eff = k−1.
