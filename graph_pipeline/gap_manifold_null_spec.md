# Spec: Manifold-Null Gap Statistic — multimodality, not concentration

**Status: V2.5 (mode-persistence readout) CERTIFIED at FULL scale 2026-06-07
16:18 — `GAP_BATTERY_CERTIFIED.marker` written.** Certification rows (n=150k):
continuum quiet (gap −0.0001); humps FIRE (gap 0.0023 > s_k 0.0005, z≈4.6,
**n_modes = 2.0 exactly** = 3 humps − root); 50× unimodal ramp quiet (−0.0002,
n_modes 0.0); blobs context ~0 as registered; full suite 21 PASS / 0 FAIL.
The verdict flag (`--gap-ensemble-verdict`, V2 rule) is now legitimate; the
`gap-verdict-refresh` lane runs all backbones once BACKBONE_PARITY_DONE lands. The v1
dispersion readout failed certification 2026-06-07 and is retained as a
descriptor-only side path (`--gap-readout dispersion` →
`_manifoldnull_dispersion` report); its postmortem and the five dated
amendments (v2–v2.5) are recorded below — including the v2.5 discovery that
the v1 "flat" arm was algebraically vacuous, which supersedes the original
v1 power-failure diagnosis. Code: `rigor.induced_knn_subgraph` +
`rigor.superlevel_mode_persistence` + `rigor.paired_gap_statistic`;
`s07g --gap-null manifold --gap-readout modes` (paired path; `--gap-nulls` =
B) + `gap_ensemble` V2 rule + `--gap-ensemble-verdict` activation flag;
battery `humpedcontinuum` + `rampcontinuum` datasets + three REQUIRED checks.

**Certification result (full-scale battery, 2026-06-07 14:38):**
- `continuum1d` quiet: **PASS** (gap=−0.0021, s_k=0.0161) — the 2026-06-05
  concentration flaw is genuinely fixed; the regression holds.
- `blobs12` fire: **FAIL** (gap=+0.0170, s_k=0.1261) — diagnosis: separated
  lumps are SUPPORT structure, not density-on-shared-support structure. A
  resampling null built from the data's own points preserves inter-blob voids,
  so flat ≈ rand and the paired diff is noise (huge s_k, near-zero mean). The
  certification target was mis-specified for this instrument's semantics —
  disconnected-blob detection belongs to H0/HDBSCAN (both nail blobs12).
- `humpedcontinuum` fire: **FAIL** (gap=+0.0078, s_k=0.0231, z≈0.34) — the
  TRUE target case: direction correct, power crushed by the ambient-noise
  floor. In D=64 with σ=0.05 the within-dispersion W is dominated by the
  isotropic off-manifold variance (identical in both arms by construction);
  the on-manifold density-allocation term the instrument should read is a
  small perturbation on that constant. Validity intact, power insufficient.
- Testbed itself validated: humps stay connected (largest component 100%),
  H0 stays continuum (gap_ratio=0.012); sphere/vmf fire on all three datasets
  (concentration measurement, as documented).

**Consequence (per the pre-registered rule):** `GAP_BATTERY_CERTIFIED.marker`
not written; the verdict-refresh lane stays parked (it auto-fires only if a
revised instrument is re-certified); s07g verdicts everywhere remain at the
post-2026-06-05 status quo (gap excluded from archipelago evidence). A v2
would need ambient-noise suppression (e.g. dispersion measured in a local
tangent/manifold coordinate, or a centroid-allocation statistic instead of W)
plus a re-registered certification — decision pending. Constants and rules
below remain the pre-registered record; post-run amendments must be dated +
justified here.

## Context — what the battery established (2026-06-05)
`s07g`'s gap statistic compares the reference-Leiden within-dispersion against
structureless nulls k-means'd at the same K (`_gap_statistic_full`). Two nulls
exist: `sphere` (uniform; ANY concentration beats it) and `vmf` (single fitted
vMF; matches first-order concentration). The synthetic battery showed **both fire
on a true continuum**: k-means profitably segments a filament, so any
anisotropic / curved / manifold-supported *unimodal* distribution beats an
isotropic blob of matched spread. Anisotropy and manifold-ness masquerade as
multimodality because the null carries neither. Verdict consequence: the gap is
currently a concentration descriptor, excluded from archipelago evidence — the
centroid paradigm has no clusterability vote.

## The fix — a null that matches everything except multimodality
No parametric family matches concentration + anisotropy + intrinsic dimension +
curvature on a ~13-D curved manifold. The data-driven null does:
**uniform-on-manifold** — the data's own points as support, with only the density
variation destroyed. Because the null draws ARE data points, manifold shape,
anisotropy, and curvature are preserved *exactly*; what differs is density
structure. Then a positive gap means k-means exploits **density lumps on the
manifold** beyond what its geometry alone provides — multimodality in precisely
the "modes within a gradient" sense. Division of labor with the rest of the
battery: `s07i` H0 asks *is the manifold disconnected*; the manifold-null gap
asks *is the density on the connected manifold multimodal*. Complementary, not
redundant.

## Mechanics (paired, size-matched resampling — replaces synthesis for this null)
1. **Twin mask.** Drop exact-coordinate duplicates first (s07j dedup convention,
   cheap variant) — near-duplicate spikes are degenerate density atoms.
2. **Sample split (anti-double-dipping).** Seeded 50/50 split: density is
   estimated on half **A**; all draws come from half **B**.
3. **Density proxy.** Per-row `r_k` = distance to the k=`REF_K` neighbor from the
   existing s04 `distances_k100_{tag}.npy` (no new kNN). Rank-based from here on —
   no intrinsic-dimension exponent enters (avoids p̂ ∝ r^(−ID) variance).
4. **Paired draws** (b = 1..B), both of size `n_draw` from half B:
   - `rand_b`: plain uniform thinning — **density-preserving**;
   - `flat_b`: stratified equalization over 20 density-rank bins (equal quota per
     bin) — **density-destroyed**, support untouched.
   Report achieved flatness (post-thin density-rank histogram) as a diagnostic.
5. **Clustering, symmetric on both sides.** Streamed `MiniBatchKMeans`
   (`n_clusters=K` = reference Leiden K, `n_init=1`, `batch_size=10000`, fit pass
   + deterministic assignment pass — the existing protocol) on `rand_b` and
   `flat_b` alike. NOTE this differs from the sphere/vmf path (Leiden-partition
   W_obs vs k-means null): the paired design must not mix partitioning
   algorithms across arms.
6. **Statistic.** `gap_manifold = mean_b[log W(flat_b)] − mean_b[log W(rand_b)]`,
   `s_k` from the B paired log-differences (`sd × sqrt(1 + 1/B)`).
   Positive ⇒ flattening *destroys* exploitable lumps ⇒ density multimodality.
7. **Scale honesty.** The density proxy is the k=100 neighborhood scale — modes
   narrower than that blur. s07k varies k ∈ {50, 200} as the sensitivity axis.

## Pre-registered constants
`B = 12` paired draws; `n_draw = min(2_000_000, |B-half|)`; density bins = 20;
split = 50/50 at `seed = config.RANDOM_STATE`; density proxy k = `REF_K`;
k-means protocol unchanged from `_gap_statistic_full`. CPU-only, niced;
comparable cost to the existing `--gap-nulls 3` full-N runs.

## Pre-registered verdict rule (the ensemble)
The gap counts as **archipelago evidence** in s07g's net verdict iff it clears
`s_k` under **all three** nulls — sphere (sanity), fitted-vMF (concentration
controlled), uniform-on-manifold (geometry controlled). Anything less remains a
descriptor. `s07k`'s verdict-stability matrix gains the gap-null axis
(sphere / vmf / manifold × k ∈ {50, 200}).

## Battery certification (REQUIRED before verdicts change)
New + regression cases in `synthetic_validation.py` (same `DATASETS` registry):
- `blobs12` — must fire under ALL THREE nulls (true lumps survive every control).
- `continuum1d` — fires under sphere+vmf (known, the documented flaw) and **must
  NOT fire under the manifold null** — the current failure becomes the
  regression test.
- `humpedcontinuum` (NEW) — same harmonic-curve embedding as `gen_continuum`, but
  arc-length parameter t drawn from a 3-mode mixture instead of uniform: a
  *connected* filament with three density humps. **Must fire under the manifold
  null while s07i H0 stays "continuum"** — the discriminating case proving the
  instrument reads multimodality, not concentration and not connectivity.
- Sample-split size distortion quantified on `idim6`/`idim14` (flat known-ID:
  gap_manifold ≈ 0 expected; its spread calibrates the s_k floor).

## Implementation map (when green-lit)
- `rigor.py`: `density_rank_thinning(idx_density_rank, n_bins, quota, rng)` +
  a paired-gap wrapper reusing `gap_statistic`.
- `s07g_clusterability.py`: `null_model="manifold"` branch in
  `_gap_statistic_full` (resampled-paired path; sphere/vmf untouched —
  byte-identical legacy behavior), `--gap-null manifold`, ensemble bookkeeping in
  the report (`gap_sphere`, `gap_vmf`, `gap_manifold`, `gap_ensemble_pass`).
- `synthetic_validation.py`: `humpedcontinuum` gen + the three checks above.
- After certification: re-run s07g (+ s07k matrix) on all three backbones —
  CPU, post-parity-lane; update verdict language in the living docs. The
  prediction worth writing down now: on this data the ensemble likely yields
  *gap_manifold modestly positive* (modes within a gradient) with H0 continuum —
  which would be the first instrument to *quantify* the modes, not just assert
  them.

## What this spec does NOT do
No change to sphere/vmf behavior or any existing verdict until certification
passes; no claim that prior gap numbers were wrong (they measured concentration,
as documented); no GPU dependency; no subsampled *verdicts* — the draws are
full-data-derived resamples under a pre-registered design, not token subsamples.

---

# V2 (registered 2026-06-07, post-v1-certification-failure): mode-persistence readout

## Why the v1 readout cannot work (from the certification postmortem)
1. **Ambient-noise dilution (humps FAIL):** within-dispersion W in D-dim ambient
   space is dominated by the isotropic off-manifold variance term — identical in
   both arms by construction. The on-manifold density-allocation signal is a
   small perturbation on a large shared constant; log-ratio z ≈ 0.3 at 50×
   density contrast. Not a tuning problem — a readout problem.
2. **Support-invisibility (blobs FAIL — a logical necessity, not a defect):** any
   null resampled from the data's own points preserves inter-lump voids. Support-
   separated structure is *structurally invisible* to every support-preserving
   null. Jurisdiction is therefore split: H0/HDBSCAN own support modes
   (disconnection / density cliffs); the gap family owns **density modes on the
   connected manifold**. The v1 ensemble rule ("fires under all three nulls")
   demanded the impossible and is RETIRED.
3. **A third confound v1 never reached:** any dispersion- or mass-based readout
   fires on *density variation* per se — including a monotone density ramp,
   which is not multimodality. v2 must certify against a ramp.

## The v2 statistic: density-mode persistence on the kNN graph (ToMATo-style H0
## of the superlevel filtration)
Multimodality of a density field is a topological property — the only readout
that distinguishes *modes* from *ramps* by construction.
- **Arms (unchanged paired design):** twin-mask → 50/50 split → B paired draws
  of size n_draw from half B: `rand_b` (plain thinning, density preserved) vs
  `flat_b` (20-bin density-rank-stratified equalization, density destroyed,
  support untouched). Bin edges from half A; density proxy r_k from the existing
  s04 `distances_k100` (unchanged).
- **Per-arm density (no new kNN):** neighbor-retention count — for each sampled
  node, the number of its full-graph k=100 neighbors that are also in the
  sample. Under plain thinning E[count] ∝ local density; under flattening
  counts ≈ uniform. O(edges) via a membership LUT; assignment-based, hence
  robust to ambient noise (the v1 killer never enters).
- **Filtration:** rank-normalize counts within each arm (seeded tie-shuffle);
  symmetrized induced kNN adjacency; activate nodes in decreasing density-rank
  order, union-find with already-active neighbors; a merge kills the
  lower-birth root → finite persistence = birth − merge (in rank-mass units,
  scale-free). Component roots are immortal and EXCLUDED (cross-component
  structure is H0's jurisdiction — blobs stay neutral by design).
- **Statistic:** Π = Σ finite mode persistences.
  `gap_v2 = mean_b[Π(rand_b) − Π(flat_b)]`, `s_k` from the B paired diffs
  (same `rigor.paired_gap_statistic`). Positive ⇒ the manifold carries density
  modes beyond its geometry + sampling noise. Also reported: per-draw count of
  rand-arm modes with persistence > the 95th pct of the flat-arm persistence
  pool (`n_modes_p95`, the interpretive mode count) and the top rand-arm
  persistences (mode saliency; mode roots are real images = candidate signature
  cores).
- **Verdict role (replaces the retired all-three rule):** the gap family
  contributes archipelago evidence iff `gap_v2 > s_k` (under
  `--gap-ensemble-verdict`, still OFF until certification). sphere/vmf remain
  concentration descriptors permanently — never evidence. Positive-only at the
  k=100 density scale, as before.

## Pre-registered v2 constants
B = 12 paired draws; n_draw = min(2_000_000, |half B|); 20 density-rank bins;
split seed = config.RANDOM_STATE; retention-count density at k = REF_K;
rank-mass-normalized persistence; Π excludes component roots; mode-count
threshold = flat-pool 95th percentile. CPU-only, niced.

**v2.1 amendment (2026-06-07, PRE-certification, smoke-diagnostic-driven):**
the smoke run (n=12k, plumbing-clean) showed raw retention counts are
binomially noisy — the filtration of the noisy field emits ~45 tiny spurious
modes in BOTH arms (true: 3) and Σp drowns the real signal (gap −0.06 vs
s_k 0.35, arms statistically identical). Two standard, parameter-light
remedies, fixed before the certification run: (1) the density field is
smoothed on the induced graph by **2 neighbor-averaging passes** (ToMATo-
standard); (2) Π is the **persistence energy Σp²** — spurious modes contribute
quadratically-negligibly, deep modes dominate. No tunable thresholds added.

**v2.2 amendment (2026-06-07, pre-certification):** the rank transform of the
field is REMOVED — it re-inflates noise exactly where density is near-tied
(smoke: the ramp's sparse tail mapped tiny count noise onto huge rank spans;
humps z=0.55 vs ramp z=0.63 — no discrimination). Mode count is reported
against the flat-pool MAX (strongest spurious mode the null ever produced),
p95 kept as secondary.

**v2.3 amendment (2026-06-07, pre-certification — the decisive fix):** the
retention-COUNT density proxy was conceptually wrong: kNN lists adapt their
radius, so every node keeps E[count] = q·k under uniform thinning — the count
measures the SAMPLING RATE, not density (v2.2 smoke: n_modes ≈ 0.08 in BOTH
arms; the v2 arms were effectively inverted, the flat arm carrying inverse-
density structure). The per-arm density field is now GEOMETRIC: d_m = distance
to the **m=5-th retained neighbor** (read from the stored s04 distances;
lists ascend, masked partition — still no new kNN, still assignment-cheap).
Under plain thinning d_m mirrors the true density profile; under flattening
the sample density is uniform by construction. field = −d_m, then v2.1
smoothing + Σp². Rows with <m retained neighbors take their furthest retained
distance (max-distance fallback 2.0). m=5 pre-registered.

**v2.4 amendment (2026-06-07, pre-certification):** `n_draw = min(2_000_000,
|half B| // 3)` — the thinning must THIN. With n_draw = |pool| (the original
formula at smoke scale) the flat quota fills every bin and rand draws the
whole pool: BOTH ARMS ARE THE SAME SET, zero contrast — all earlier smoke
readings (v2–v2.3) were degenerate-arm noise, not instrument evidence. Rate
1/3: dense bins are down-sampled hard (flattening bites), sparse bins largely
kept; the rand arm at the same rate preserves the density profile. Applies to
the manifold-null draw design globally (both readouts).

**v2.5 amendment (2026-06-07, pre-certification — THE FLATTENING ITSELF WAS
VACUOUS):** direct smoke diagnostic (per-arm mode-persistence spectra) showed
the "flat" arm carries the humps at full depth (rand top-2 persistences
0.071/0.069 vs flat 0.069/0.067 — the rand-arm INSTRUMENT reads the 3 humps
perfectly; the null arm never destroyed them). Root cause: the registered
"density-rank-stratified equal-quota" draw uses QUANTILE bin edges =
equal-mass bins, and an equal quota per equal-mass bin IS uniform thinning —
algebraically a no-op. This held in v1 as well: no prior flat arm ever
flattened (the v1 "power failure" diagnosis is superseded — its null was
vacuous, so v1 measured draw noise). TRUE flattening (registered): draw
weight ∝ 1/p̂(x) ∝ r_k(x)^d̂ with d̂ = Levina-Bickel intrinsic dimension
(the project's gated ID estimator; MacKay-corrected) measured on ≤100k rows
of half A; log-weights clipped at their 99th percentile (sparse-outlier
guard); drawn exactly without replacement via Gumbel top-k.
`rigor.density_rank_thinning` is retained only as the historical v1 record.
The original "no intrinsic-dimension exponent" rationale is explicitly
withdrawn: rank stratification cannot flatten (shown above), and d̂ enters
only the NULL's sampling weights — mis-estimation weakens the flattening
(conservative direction), it cannot manufacture modes in the rand arm.

## v2 certification (REQUIRED before the verdict flag means anything)
- `continuum1d` — gap_v2 must stay QUIET (concentration-flaw regression).
- `humpedcontinuum` — gap_v2 must FIRE (the discriminating target).
- `rampcontinuum` (NEW dataset: same harmonic-curve embedding, monotone
  density via t = u^2.5, connected, NO interior mode) — gap_v2 must stay
  QUIET (kills the variation-vs-multimodality confound).
- `blobs12` — context INFO row only: support modes are invisible to a
  support-preserving null by logical necessity; H0-disconnect + HDBSCAN rows
  (already PASS) own that case. Not a pass/fail target for this instrument.
- v1 dispersion-readout checks are superseded: its two failed REQUIRED rows
  are removed; its continuum-quiet row is retained as INFO (descriptor-only
  path remains in code).
