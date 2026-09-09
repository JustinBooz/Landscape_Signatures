# Recurring environmental features beyond linear axes — consolidated design note

**Status: REGISTERED 2026-09-05 ~22:30 — user: "you have my permission to go ahead with the research agents' recommendations" (DECISIONS §5). The proposed answers in §5 are adopted as written. Amendments land as dated edits BEFORE first real-data use of the stage they touch. Running code: `graph_pipeline/s39_regional_atoms.py` (S0, battery-gated).**
Ordered by the user ("Yes, do it. And fan out some research agents to devise the best approaches to
what I'm asking for") after the challenge to "no hidden regional directions". The pipeline/atlas session
folds the approved parts into a dated pre-registration amendment. Four research briefs (web literature,
every claim sourced) sit in `v2/research_briefs/2026-09-05_{A,B,C,D}_*.md`; this note is their synthesis
against the instruments that already exist in the repo.

## 0. The question and what is already settled

User: "If not axes how else might recurring environmental features be described in the embedding space
and how can we recover all of the detailed information that the DINO embeddings contain and correlate
them with linguistic concepts?"

Settled (RESULTS §3b, plain page 4d6de78): the frame-level embedding holds **no further LINEAR,
cross-model-stable directions specific to the tested joint zones** (s34, matched n, three backbones). That
test says nothing about features that are sparse (an atom that fires in 2 % of frames), conjunctive (a
combination of atoms), region-shaped (a bounded neighbourhood of the manifold rather than a direction),
or patch-level (an element occupying part of a frame). Those are the four places the missing information
can live, and each has a prompt-free way to reach language. Rules that bind every line below: no prompts
and no invented names (labels = measured terms verbatim); characterize, never gate; full data; no N×N
matrices; backbones are a comparison axis; Leiden/zones are conventions, not truths.

## 1. Answer in one paragraph

Represent recurring environmental features as **(i) sparse atoms and their families and motifs**
(the certified SAE dictionaries, plus co-activation structure — brief A), **(ii) local-geometry fields
and neighbourhoods** (local intrinsic dimension, tangent bases, mixture membership, diffusion
neighbourhoods — brief B), and **(iii) patch-level elements** (region-token atoms and their within-frame
composition — brief C, the Element Atlas substrate). Measure **completeness** directly (what the
dictionaries fail to explain, tested with the measured vocabulary — brief A §3). Bind features to
language without prompts through three routes: **term contrast on Ø captions** (channel A, already the
FALCON design), **decomposition/naming over the measured vocabulary in the text-aligned DINO.txt space**
(SpLiCE-style, valid for ViT-L/region atoms only), and **axis-free neighbourhood agreement between image
space and caption-term space per place** (mutual-kNN, localized CKA, IdCor — brief B §2). Test "feature X
is characteristic of place P" with the **community-ecology indicator statistics** on place cells, not
frames (IndVal.g with specificity A and fidelity B, group-equalised phi, species combinations for
conjunctions — brief D), under spatial-block nulls — reported as effect sizes with intervals and maps,
never as pass/fail.

## 2. What each brief adds (facts the design rests on)

**A — sparse features are not canonical units.** Latents split and absorb as m grows; ~30 % seed
overlap at 131k latents; ~half of the SAE error vector is linearly predictable from the input ("dark
matter"); some features are irreducibly multi-dimensional (co-activation clusters, polytopes, feature
manifolds). Consequences here: (1) a per-atom **seed-stability badge** (seeds 0/1/2 exist) — a seed-
unstable atom is not a finding; (2) a **completeness audit** with the measured vocabulary: linear probes
per term on x, on the codes, and on the residual x − x̂ — a term still decodable from the residual is a
feature the dictionary lacks (prompt-free, all inputs exist: 55,971 Ø-caption frames × 11,571 terms);
(3) **naming hygiene**: decoder-direction naming is valid only where the decoder lives in the text-aligned
space (ViT-L / region atoms), never for 7B/AIM/V-JEPA2 CLS atoms (those get term contrast only); channel B
today ranks terms by raw cosine of the activation-weighted mean region token (`s37_region_terms.py`) with
no modality-gap centering and no hub-corrected null — the same hub-corrected null that Amendment 3 gives
channel C should apply, plus SpLiCE centering (image-cone mean, vocabulary mean); (4) AIM and V-JEPA2
dictionaries are mostly dead (97.3 % / 87.7 %), so cross-model atom claims rest on ~0.9k–4.4k live atoms.

**B — regions need local geometry, not global directions.** Image data is a union of manifolds with
non-constant intrinsic dimension; the 20–50 % local fit of the global frame is what that predicts. Local
ID fields (TwoNN/Gride as a function of scale), multiscale-SVD tangent bases, mixtures of PPCA (data-driven
membership instead of administrative zones), contrastive PCA per cell, vMF mixtures / prototypes / NMF atoms
as conjunction descriptors, landmark diffusion for fold-respecting neighbourhoods at 10^7 points. Hubness
is explicit (k-occurrence skew, local scaling, CSLS/QB-Norm for cross-space retrieval). Axis-free
image–text comparison: mutual-kNN alignment (absolute cross-modal values are small, ~0.16 — compare
relatively), localized CKA (needs n ≫ d; seeds must span semantics), IdCor (three TwoNN calls + a
permutation null). Prompt-free naming: Discover-then-Name and SpLiCE with the vocabulary fixed to the
measured term list; c-TF-IDF per region/atom; Label-free CBM is non-compliant (generated concepts).

**C — patch-level elements: mine them as frequent AND place-discriminative token clusters, on full data.**
DINO patch features segment and co-segment parts without training (attention maps, patch PCA, k-means
of patch descriptors; DINOv3's Gram anchoring keeps dense maps clean); per-image graph cuts (deep spectral,
TokenCut/MaskCut) localise instances; methods that assume "background = largest component" (LOST/FOUND) are
wrong here, where sky, road and meadow ARE elements. Leopart's recipe — over-cluster parts, then merge by
community detection on a cluster co-occurrence network — is the template for within-frame composition.
The classic definition of a geographic visual element (Doersch et al., "What makes Paris look like
Paris") is a patch cluster that is both **frequent** and **geo-discriminative**, validated on held-out
data; Lee et al. add elements whose appearance varies **smoothly** with place — the continuum framing.
dino.txt patch alignment is a ranking ceiling, not a labeller (ViT-L zero-shot mIoU ≈ 20–37 on standard
benchmarks vs 35 for a linear probe), so region·term scores rank terms and never label regions; naming by
nearest word over a 20k vocabulary gives duplicates and misses — publish full rankings over the 11,571
measured terms, never an argmax. Patch SAEs (PatchSAE on CLIP, SAeV on DINOv2 at 100M patch activations)
give spatially specific atoms whose patch activations are soft masks, but most latents are dense and ~30 %
recur across seeds (TopK worst) — pool cross-seed features and keep a density panel. Proposed baseline that
every atom must beat: **region words** — spherical k-means (K ∈ {1k, 4k, 16k}) fitted on the 12.8M fit rows
and assigned in one streamed pass over all 1.06 B int8 rows (I/O-bound, minutes on the 4090), then per word:
frequency, cell-position R², 5-km lift under the torus null, channel-B ranking of the centroid, K×K
co-occurrence → PMI → community detection, LDA over word bags for objects-and-their-location. Localisation:
instances = connected firing-cell components (extent, aspect), fine masks only on exemplars (TokenCut on
the 33×33 fp16 sidecars). Geography per element: mass per 1-km cell, Gini, Moran's I / Getis–Ord and a
Kulldorff scan under the torus null, rarefaction for element richness across unequal frame density.
Pitfalls: stuff dominance (keep and contrast, never drop), register/norm outliers (~2 % tokens at 10× norm
without registers — run a norm-outlier panel), quantisation (fit fp16, assign on dequantised int8, report
agreement), hubness at 1024-d, support floors (describe, never test), position characterised never centred,
and resolution (a region ≈ 65 px, thin elements blur — fine-lattice sensitivity on the sidecars).

**D — the unit of replication is the place cell, and the statistic already exists.** Frames are
pseudoreplicates; at n = 16.6M the theoretical null is wrong (empirical-null diagnostic). Aggregating to
1-km cells (500 m urban) gives a site × species matrix, so IndVal decomposes into **specificity
A = P(place | atom)** and **fidelity B = P(atom | place)** with bootstrap CIs and a group-size-equalised
form (IndVal.g); group-equalised phi handles unequal groups; **site-group combinations** let an atom
characterise a union of zones (the statistic for a continuum); **species combinations** give {X,Y}-in-P
its own A/B; TITAN gives altitude change-points instead of arbitrary bands. Nulls: torus shift (in the
toolkit) + Moran spectral randomisation for irregular cells, permutation within exchangeability blocks
(season × camera × road type), effective n reported beside n, sample-coverage (not count) equalisation for
uneven effort, negative-control features (camera/season atoms must show no place enrichment), BY-FDR under
dependence. Co-occurrence: probabilistic (Veech, analytic, scales), curveball C-score, FWER-controlled
itemsets (LAMP / Westfall–Young light), FACS conditioning itemsets on a covariate, validated bipartite /
hypergraph motifs.

## 3. Proposed stages (cheapest rigorous first; each is a dated amendment, battery before real data)

| # | Stage | Instrument (existing → new) | Inputs (exist) | Outputs | Cost | Owner |
|---|-------|-----------------------------|----------------|---------|------|-------|
| S0 | **Regional atom test (ordered 21:45)** recast on place cells — RUNNING 2026-09-05 22:27 (`s39_regional_atoms.py`, battery PASS 8/8; amendment 22:25: lattice level = Gi* hot spots, not block classes) | ea02 torus null + GPD + BH q 0.01 + floor (exists) → add IndVal.g A/B with bootstrap CI and equalised phi per atom × unit; units = 53 joint zones, cantons, biogeoregions, altitude bands (TITAN change-points reported beside fixed bands), 1-km and 5-km lattice | per-frame SAE codes (encode pass, ~5 GB for the 9.5M selector rows), zone/cell tables | per-unit table: zone-specific (< 20 % presence rule as s34), shared-but-enriched, A/B/IndVal.g/lift/NPMI with CIs, n_eff, coverage, negative-control panel; maps | encode pass ≈ hours GPU; stats CPU hours | pipeline/atlas lane |
| S1 | **Completeness audit of the 7B dictionary** | probes per measured term on x / codes / residual; dark-matter ridge; seed overlap 0/1/2; random-dictionary control at equal k | 200k eval rows, caption frames × 11,571 terms, three seeds | per-term residual-decodability table; per-atom stability badge; explained-variance ladder | hours (CPU/GPU-light) | pipeline/atlas lane |
| S2 | **Naming hygiene** | channel B: SpLiCE centering + the Amendment-3 hub-corrected null; nearest-term naming restricted to ViT-L/region atoms; information-scope badge (local vs global) per region atom; monosemanticity computed in the DINO.txt space | text matrices (`text_full_matrix`, `text_patch_matrix`), region SAE codes (s36) | corrected channel-B tables; triangulation A–B–C as Amendment 3 | hours | patch lane |
| S3 | **Co-activation → families and motifs** | streamed 32,768² co-firing over the selector rows (O(N·k²), never N×N) → PMI/Jaccard graph → spectral clusters → cluster-restricted PCA + irreducibility indices; meta-SAE on the decoder; per-unit itemsets (Veech pairs → curveball C-score → indicspecies combinations → FACS with season × camera) | S0 codes | atom families, multi-dimensional candidates, per-unit motifs with A/B and FWER-controlled significance | GPU hours + CPU hours | pipeline/atlas lane |
| S4 | **Local-geometry field + cross-modal agreement map** | FAISS-GPU kNN (k = 32, checkpointed, GPU-0 watchdog) → Gride local ID per cell / landmark ball, multiscale-SVD tangent dim, MPPCA (K ≈ 100) on a 2M stratified sample then full assignment; per 5-km cell mutual-kNN overlap (CSLS-corrected), localized CKA, IdCor between each backbone's frame space and the caption-term space; hubness (k-occurrence skew) reported per cell | raw embeddings (three backbones), captions, term embeddings | per-backbone local-ID / tangent / membership maps; cross-modal agreement field; block-permutation nulls across cells | ~1 GPU-day per backbone for kNN; rest hours | geometry lane (after the patch lane frees the cards) |
| S5 | **Patch-level element mining** | region-word baseline (spherical k-means K ∈ {1k, 4k, 16k}, fit rows → one streamed assignment pass over 1.06 B int8 rows) beside the registered region SAE (+ density panel, cross-seed pooling, atom↔word crosswalk); instances = connected firing-cell components; K×K co-occurrence → PMI → community detection for composition; per-element geography (1-km mass, Gini, Moran/Getis–Ord, Kulldorff scan, rarefaction) under the torus null; terms as registration 3 plus bare-term vs 80-template sensitivity and hub-term correction; Talk2DINO-style bridge into the 7B patch space optional | ViT-L 8×8 region tokens (int8 stream + fp16 sidecars), region SAE codes (s36), `text_patch_matrix` | element inventory with localisation, within-frame composition, geography, verbatim term rankings (never an argmax) | assignment pass ≈ minutes GPU I/O-bound; stats CPU hours; TokenCut on exemplars only | patch lane → Element Atlas |
| S6 | Later | shared-dictionary SAE across the three backbones (USAE/SPARC), a matching-pursuit or archetypal fit as a second architecture; landmark diffusion neighbourhoods (ROSELAND, 20k landmarks) re-running S4's agreement map on diffusion neighbours | — | second-architecture cross-check | ≈ 3× one SAE fit; CPU hours | FUTURE_WORK until S0–S3 report |

Batteries (marker-gated, as every registered instrument): S0 — a planted regional atom is recovered
with A and B near 1 and a planted global atom is not flagged; a hub atom (fires everywhere) gets no
credit; the negative-control panel (capture atoms) shows zero place enrichment. S1 — a planted missing
feature is decodable from the residual and not from the codes. S2 — a planted term direction is the top
term; a planted hub term gets |z| < 3. S3 — a planted two-atom conjunction is recovered as a motif in
its planted unit only. S4 — a planted low-dimensional pocket and a planted cross-modal-agreement cell
are recovered under the block null.

## Amendment 1 (2026-09-07 11:15 — Gaussian-kernel multi-scale reading; user ruling ~01:00 via the pipeline session; BEFORE any real-data use)

**Object.** Where an atom concentrates as a function of spatial scale — the discovery reading the 1-km cells and the class
family cannot give (a class is a fixed polygon; a cell is one scale).

**Instrument (`graph_pipeline/s39f_multiscale_reading.py`; CPU; runs on the 7B arm first, on the ViT-L arm when it re-runs on the
`_e20` codes).** Input = the capture-residualized 1-km cell field of every powered atom (`fields/field_mean_resid.npy`, observed
cells only) on the frame lattice with occupancy mask O. For bandwidth σ ∈ {1, 2, 5} km (Gaussian kernel, truncated at 3σ) the
smoothed field is the Nadaraya–Watson estimate F_σ = (G_σ ∗ (F·O)) / (G_σ ∗ O), masked where the kernel occupancy weight is
below 0.5 of one cell. Per atom × σ: (a) **peak z** = max over cells of (F_σ − mean_σ)/sd_σ with mean/sd over observed cells at that
scale; (b) **concentration** = share of the positive smoothed mass in the top 1 % of cells; (c) the peak location (cell → E/N) and
the **hot area** = cells with standardized F_σ ≥ 3 in the peak's connected component. Characteristic scale = the σ with the largest
peak z (reported with all three values — larger σ average more, so the profile, not the argmax, is the finding).

**Null (corrected 11:30, before any run — a cyclic shift of one field against the fixed lattice leaves a peak statistic
unchanged, so the torus shift has no power here; the torus null stays where it belongs, in the class family).** Per atom × σ a
**block permutation** of the atom's cell values among observed cells: the lattice is tiled into blocks of side 2σ (2, 4 and 10 km
for σ = 1, 2, 5), the blocks' contents are permuted among block positions (within-block structure kept, between-block structure
broken — the spatially-aware null of brief D §2 / brief B §4), and peak z and concentration are recomputed on the permuted field;
K = 200 draws (seed 20260902), empirical p with the floor 1/(K+1) resolved by the same POT-GPD tail as ea04, one BH family per
scale over the powered atoms, q = 0.01 — a badge, never a filter. Consequence stated with the result: a significant peak at σ
means concentration beyond the 2σ block scale; the profile across σ is the reading. Alongside, each statistic's percentile among
all powered atoms at that scale is reported (an empirical reference, not a null).

**Corrections made during the build, BEFORE any real-data run (2026-09-07 11:00–11:07).** (a) The characteristic scale is the
argmax over σ of the scale-normalized Laplacian response σ²·(−∇²F_σ), averaged over the peak's hot component — the peak z alone
rises monotonically with σ and cannot identify a blob's own width; (b) the response is computed on the hole-filled
Nadaraya–Watson field (the raw field's zeros at unobserved cells dominate the Laplacian at small σ); (c) the permutation blocks are
σ/2 (min 1 cell) and carry their occupancy holes with them, so a blob of width σ is split through its core under the null and the
draws keep the observed lattice's hole structure.

**Null INADEQUACY found on real data (2026-09-09 07:45) — the significance layer of this amendment is VOID; the descriptive layer stands.**
Two facts, both from the battery extended with the failure modes the real fields showed: (a) **peak z has no power** under a
value-preserving permutation — the maximum of a smoothed field is set by the marginal tail of the cell values, which the permutation
keeps, so the null reproduces the observed statistic (real data: p median 0.42 / 0.45 / 0.57 at σ = 1 / 2 / 5 km; 0, 1 and 2 atoms of
13,564 significant); (b) **concentration over-rejects on smooth fields** — a σ/2 block permutation destroys the autocorrelation that a
smooth field legitimately has, so 22.5 % of smooth autocorrelated null atoms are flagged (battery arm 0.775 against the 0.95 bar) and
only 78 % of planted blobs are caught. The marker is therefore **FAIL / withdrawn** and the run step refuses; the p/q columns are
deleted from `atom_scale_profile.parquet` (no stale results). The fix, registered for the next attempt: a null that preserves the
field's own smoothness — Moran spectral randomisation (Wagner & Dray 2015, brief D §2) or variogram-matched Gaussian surrogates —
with the statistic taken as concentration RELATIVE to a matched-smoothness reference. Until then the multi-scale reading is
characterization only: characteristic scale, peak z, concentration, hot area and peak location as effect sizes with percentiles.

**Battery (marker-gated) — the peak-recovery arms PASS 2026-09-07 11:07 (5/5: characteristic scale 0.80, peak location 1.00, nulls not significant
at 5 km 1.00, global atoms never significant 1.00, planted blobs significant at their own scale 1.00).** Synthetic lattice with
planted Gaussian blobs of σ_true ∈ {1, 2, 5} km at known centres, low-amplitude
smooth null fields (the existing generator's nulls) and a global atom: (1) characteristic scale = σ_true for ≥ 80 % of planted
atoms; (2) peak within 2 σ_true of the planted centre for ≥ 90 %; (3) null atoms (smooth low-amplitude fields, no planted blob) with
q > 0.01 at σ = 5 km for ≥ 95 %; (4) the global atom never significant at any scale; (5) planted blobs significant at their own
scale for ≥ 90 %. Marker `outputs_synthetic/regional_atoms_battery/MULTISCALE_BATTERY_CERTIFIED.marker`, sha-pinned.

**Outputs.** `multiscale/atom_scale_profile.parquet` (atom × σ: peak_z, p, q, concentration, peak_cell, peak_E, peak_N, hot_area_cells),
`multiscale/atom_scale_summary.parquet` (atom: characteristic σ, profile, n significant scales), per-σ peak-location maps of the
zone-specific atoms, `multiscale_meta.json` (RAM peak, seconds). RAM peak ≈ 6 GB (the 1.8 GB residual field slice + 256-atom grid
chunks of 81 MB × the shift loop); gate 16 G; runtime ≈ 2 h on the 7B arm at K = 200.

## Amendment 2 (2026-09-09 00:15 — the consensus-atom reading; user ruling 2026-09-06 §5, relayed; BEFORE first real-data use)

The ViT-L region dictionary's atoms are not all reproducible across fits, so the regional test is read TWICE: over all powered
atoms and over the reproducible subsets the patch lane certifies in the scored config's `atoms.parquet` — `seed_stable` (the
certified permutation matcher, 717 atoms, a strict subset of the next), `consensus_mutual_best` (mutual-best co-firing partners
across all three seeds, 1,586) and `consensus_transitive` (also transitively consistent, 1,184). `s39g_consensus_reading.py`
re-reads nothing and re-tests nothing: the statistic, the null and the effect floor stay the registered ones. What changes is the
BH FAMILY — it is recomputed within each subset and stated per table, because the all-atom q is conservative for a subset while
the subset's own family is what "the test on this set" means. Published side by side: `consensus/membership_<set>.parquet`,
`consensus/atom_layer_class_<set>.parquet` (the presence rule unchanged) and `consensus/consensus_comparison.{parquet,md}` — per
set × layer the pairs, members and the presence-rule counts, so the reading is "does regional structure concentrate in the
reproducible atoms?" answered as a comparison, never as a filter. Interpretive weight sits with the consensus atoms (35.5 % of
them carry a T1 link to a 7B scene atom vs 5.8 % of all atoms; 137 nuisance suspects and 13 layout atoms among them).

## 4. Reporting (never gating)

Per feature × unit: A, B, IndVal.g with CI, log2 lift, NPMI, n_eff, coverage, seed-stability badge,
capture badge, negative-control status, verbatim terms per channel with the channel and z, and maps
(log relative-risk surfaces, Gi* with FDR). Thresholds (q, floors, the 20 %/80 % presence rule) are
display cut-offs; disagreement between backbones, channels, or units is a finding and is printed as such.

## 5. Registered answers (proposed 22:00, approved ~22:30)

1. Unit set for S0 (proposed: 53 joint zones + cantons + biogeoregions + altitude bands + 1-km/5-km cells).
2. Vocabulary for S1/S2 decomposition (proposed: the measured 11,571-term list, both channels, as
   registration 3 already fixes; nothing added from outside the corpus).
3. Which stages are registered now (proposed: S0–S3 now, S5 as an amendment to registrations 2/3 of the
   patch chain, S4 when the cards free up, S6 to FUTURE_WORK).
4. Whether the ecology statistics (A/B/IndVal.g, equalised phi, combinations) replace or sit beside the
   registered lift + torus null in ea02 (proposed: beside — one BH family, both effect sizes printed).
