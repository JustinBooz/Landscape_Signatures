# Atom screen-fixedness within actual capture sequences

Registered 2026-09-23 before production. Instrument: `scripts/one_off/atom_screen_fixedness.py`
(driver `scripts/one_off/_run_atom_screen_fixedness_20260923.sh`). Output:
`graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/screen_fixedness/`.
The frozen rules below are also written verbatim into `protocol.json` before any real
computation; a run whose inputs or code differ from the recorded identities is refused.

## What is measured

For every one of the 32,768 converged ViT-L region atoms (dictionary
`lattice8_vitl_m32768_k64_s0_conv`, untruncated 64-region codes), how stable the atom's
*position on the screen* is between two consecutive photographs of the same actual Mapillary
capture sequence. Per frame and atom the instrument records the peak region (argmax of the
positive coefficient over the valid regions of the 8×8 row-major grid, lowest index on ties),
the exact 64-bit mask of firing regions and the maximum coefficient. A region is valid when the
frame is patch-decode valid and its stored token norm is finite and strictly positive; only
coefficients > 0 count as firing. Population: the 7,562,449 native Mapillary rows
(`mapillary_sequence` + `mapillary_expansion`), read from the 1,423 Mapillary code shards.

Per atom and stratum, over the pairs in which the atom fires in both frames:
`same_peak_rate` (peak regions identical), `within1_rate` (Chebyshev distance ≤ 1 on the
8×8 grid, which includes the identical case), `mean_cosine` (binary cosine of the two firing
masks, popcount(a&b)/sqrt(popcount(a)·popcount(b))) and `mean_jaccard` (popcount(a&b)/popcount(a|b));
plus `n_pairs_both` and `n_pairs_one_only` (fires in exactly one of the two frames).

## Pair rules

1. One row per physical image: the lowest `global_index` per `physical_id_u64`, decided on
   the full native table before any validity filter.
2. Frame validity: `sequence_valid`, `captured_at_valid` and `patch_decode_valid` all true.
3. Frames sorted by (`sequence_id`, `captured_at_ms`, `global_index`); a candidate pair is two
   consecutive kept frames of the same `sequence_id`.
4. The pair is kept when the LV95 distance between the two camera positions is ≥ 3 m. A
   dropped pair does not merge its frames with the next one.
5. Tags: source class (`src_sequence` both frames `mapillary_sequence`, `src_expansion` both
   `mapillary_expansion`, `src_mixed` otherwise); distance tercile (`dist_t1..t3`, edges are the
   empirical terciles of the kept pairs' distances, recorded in `summary.json`); heading-change
   class from `heading_normalized_deg` when `heading_valid` on both frames, circular
   difference: `head_lt10` (< 10°), `head_10_30` (10° ≤ Δ < 30°), `head_ge30` (≥ 30°),
   `head_unknown` otherwise.

Strata: `all`, the three source classes, the four heading classes, the three distance
terciles (11 accumulator sets; every pair enters `all` and exactly one class per tagging).

## Nulls

* **Shuffled-pair null.** Frames are bucketed by a fixed hash of `sequence_id` (blake2b,
  256 buckets), so a sequence never straddles buckets. For each real pair (i, j) the first frame
  i is re-paired with a frame j′ from the same bucket that has the same source as i, belongs to
  a different sequence, and appears in at least one real pair of that bucket; j′ is chosen by a
  fixed SplitMix64 hash of (i, j) with seed 20260923, uniformly among the eligible frames.
  The null pair inherits the real pair's strata, so real and null accumulators of a stratum
  count the same first frames; pairs with no eligible partner in their bucket are counted
  as unavailable and skipped for the null only.
* **Analytic null.** From the Mapillary-only peak histogram over the kept frames
  (32,768 × 64, also per source): P(same) = Σ_r p_r², P(within1) = Σ_r p_r Σ_{s ∈ N(r)} p_s
  with N(r) the Chebyshev-1 neighbourhood including r. The per-source histogram serves the
  pure-source strata; the pooled histogram serves all other strata.

## What this does NOT establish

* A high real rate is *either* camera-fixed screen content (hood, mount, dashboard, lens
  dirt, watermark) *or* persistent scenery: consecutive frames are typically ~1 s / ~12 m
  apart, so scene content that persists over that step also raises real over null. The
  instrument measures screen-position persistence, not the cause.
* The `head_ge30` stratum (the camera turned by ≥ 30° between the two frames) is the sharper
  test: scenery moves across the screen under a turn while camera-fixed content does not.
  It is smaller and its pairs are not a random sample of sequences.
* Real vs null differences are descriptive rates over the atom's firing pairs; no p-values,
  no threshold, no gate. Nothing here names an atom or decides its landscape status.
* The null re-pairs within a hash bucket of sequences, not across the whole corpus; the
  analytic null assumes independent peaks and ignores mask structure.
* Duplicate physical images are collapsed but sequences remain provider identifiers, not
  validated equipment identities; the 3 m rule removes stationary re-captures only.

## Battery (self-contained synthetic, `battery` subcommand)

Dense small oracle against the numba kernels (peak, tie, bits, sorted merge, binary cosine,
Jaccard, within-1 on the real 8×8 grid including edges and corners, one-only, popcount);
planted per-sequence camera-fixed atom (real = 1, null ≈ analytic < 1), planted globally
fixed atom (real = null = analytic = 1), planted world atom whose peak follows an
independent per-frame place (real ≈ null ≈ analytic), dead and one-frame-only atoms;
shard-partition invariance (1 vs 3 shards: identical real, null and histogram
accumulators); bucket-count invariance (256 vs 5 buckets: identical real accumulators,
histogram and pair counts; the null pool is bucket-local by design); the pair filter on a
toy frames table (dedup, validity, distance, sorting ties, source mixing, heading wrap and
unknown); stale-input, stale-receipt, stale-certificate and corrupt-product refusal.
The certificate carries the code sha; production stages refuse without a current one.
