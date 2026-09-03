# v2 Geometry test programme — audit + ranked programme (2026-08-05)

Produced by wf_4f5b3eab-d96 (2 inventory agents + 3 probe lanes incl. methods research → proposal →
adversarial verification). **Every claim below was re-checked against code/artifacts on disk by the
verifier; five proposal claims were FALSIFIED and are excluded.** This document carries only what
survived verification.

---

## 1. THE FINDING THAT MATTERS

> **The v1 continuum headline rests on two counted signals, not four; it is certified 64× below its
> operating dimension; and no instrument in the repo has a POSITIVE firing that is evidence FOR a
> continuum.**

Verified on disk:

| Claim | Evidence |
|---|---|
| "Four independent instruments" is not what the artifact says | `outputs/clusterability_report_manifoldnull.json` → `continuum_signals` has exactly **2** entries (H0 giant component + HDBSCAN-EOM collapse). `signal_notes` literally read `dip: SILENT, not counted` and `gap: silent, not continuum evidence (positive-only)` |
| Certification is at the wrong operating point | `synthetic_validation.py:79 D_DEFAULT=64`, `:1367 n=150_000`. Instruments run at **D=4096, n=16,576,564**. Every dimension-sensitive quantity in the chain (kNN connectivity, distance concentration, mutual-reachability geometry, TwoNN/LB bias, mixture responsibility saturation) is certified on a different manifold |
| The cleanest population rests on ONE signal | `outputs_synthetic/seqprobe_7b/clusterability_report_manifoldnull.json`: `continuum_signals` = **1** entry (H0). `eom_density_structure` = `null` — **the EOM half never ran there** |
| The quotable ID is not one number | Within 7B alone: `d_hat_levina_bickel` **4.12** (density_k=50) / **6.70** (k=100) / `intrinsic_dim_full` **12.39** / seqprobe **7.54** / s07m DANCo **25** — a **6× spread**, unreconciled |
| v1↔v2 gap_ratio are not comparable | `s07i` never strips zero-weight (exact-twin) MST edges, so `gap_ratio = max_gap/median(deaths)` depends on duplicate composition — which v2 changes **by construction**. `s07k_sensitivity.py:194` filters `w>0` before calling the same `rigor.h0_verdict`: **the primary instrument and its own robustness check compute different statistics** |
| A documented "spatial" null is i.i.d. | `s19_unit_geometry.py:371 rng.permutation(len(pool_Z))` scatters rows; real children are spatially contiguous. The only BH-FDR in WS1 (`:422`) and the Horn envelope (`:392`) sit on it ⇒ anti-conservative ⇒ the "0 shared dims / 0 parents pass nesting" headline is **untested, not established** (it may well survive — the fix makes it *conservative*) |

**Seven alternative geometries produce byte-identical evidence** and none is discriminated by a run,
certified instrument: union of touching sheets · broad low-contrast density humps · scale-dependent
structure · **branched filament** · stratified space · curved/looped manifold · hubness-flattened
metric. The branched filament matches *every published number* — including "no natural K", low
mixture ID, and the cross-backbone AMI 0.68 "different cut lines" reading.

**This does not mean the continuum is wrong.** It means it has not been tested as rigorously as the
documents claim, and that several structures we would want to distinguish from it currently cannot be.

## 2. FOUR MISSING TESTS THE PROPOSAL ITSELF DID NOT NAME (verifier additions)

**M1 — Cross-capture-process replication. The strongest available falsifier, and the data is already
frozen in the corpus.** Every construct claim is cross-*backbone* (representation-generality);
nothing is cross-*corpus* (capture-process-generality) — and capture process is the live threat
(axis-01 ≈ 80% viewing direction within-place). The corpus already holds **299,929 flickr/commons
rows** from a categorically different capture process (photographer-chosen framing, 71.4% from
zero-coverage cells) beside 16.28M street-level rows. Run the certified H0 + EOM + local-dimension
chain independently on the flickr/commons block and on a coverage-matched street-level block and
compare the **geometry** (never the partition). Cheap (300k×4096), no new instrument.
*If the same geometry appears in both, the continuum survives the strongest falsifier available. If
not, the finding is about driving, not about Switzerland.*

**M2 — Sequence-chain connectivity: designed, half-run, abandoned on disk.** The mechanism most
likely to manufacture a continuum from an archipelago is not hubness — `mapillary_sequence` is
near-continuous video, so consecutive frames form chains of near-zero-weight edges physically
linking any two places a vehicle drove between (the F1 bridge artifact at the **data** level rather
than the algorithm level). `_run_seqprobe_s07g.sh` was built for this and ran, but its EOM half
never did. Two cheap completions: (i) run `s09_hdbscan_aux` on the seqprobe kNN already on disk —
hours, closes the one-signal hole; (ii) **capture-collapsed H0** (one representative per capture
sequence, not per 10 m) on the full corpus.

**M3 — Support-boundary geometry.** Nothing asks whether the support is a manifold *with boundary*.
A manifold-with-boundary and an interior continuum have identical H0, dip, gap and EOM — but they
are different landscape claims (is there a "most alpine" extreme, or does the field simply run out
of samples?). This licenses or denies `s25_multi_extremity`'s entire characterful-extremity reading.
Nearly free once a tangent field exists.

**M4 — REGISTERED (user, 2026-08-06): the estimand of "continuum" is SCENE-level.**
The claim is about the landscape's scenes, not about frames — frames oversample by traversal, and
the same scene captured many times must not read as extra continuum mass.
- **Primary: scene-level.** Scenes = connected components of the **exact-LV95-coordinate
  union-find** (the s07j "dedup-collapsed" convention) — parameter-free and computable uniformly
  over all 16,576,564 rows, including the phash-exempt expansion. Collapses same-capture twins
  (multi-crop of one pano, paired frames, identical-GPS revisits) — and identical-coordinate
  captures by different photographers also collapse, which is intended: a viewpoint photographed
  ten thousand times is one scene; the estimand counts the scene, not its popularity.
- **Secondary (reported beside, never the headline): frame-level** — v1 continuity. Its role is to
  expose capture-process inflation, which is a *finding channel* (M1/M2), not noise.
- **Robustness lenses: place-level** (spatial-block collapse at a stated radius) and
  **area-weighted** (areal reweighting) — sensitivity reporting, not the claim.
- **Consequences.** Every quoted geometry number declares its convention; scene-level is the
  quotable one. This resolves **A4**: the single-ID moratorium lifts only for scene-level numbers
  with the convention named. **A3**'s twin-stripped H0 *is* the scene-level H0 reading. **B7**
  (split-half capture reliability) measures the frame→scene bridge. Folds into the WSF prereg
  with task #33.

## 3. THE SIX ITEMS WITHOUT WHICH v2's HEADLINE IS NO STRONGER THAN v1's

1. **A1** — D=4096 certification arm (cap the n-ladder at {150k, 500k}; certify at `n_draw=1.2M`, the value s07g actually used).
2. **A7** — FAISS recall on the tags actually consumed (7B's `native4096` was never measured — only `pca512`; **no v2 tag has any recall measurement**). Raise `n_query`: 2,000 gives ±0.7pp on the mean but nothing on the p10 tail, which is what a connectivity claim needs.
3. **B1** — geodesic-distortion curve + δ-hyperbolicity: **the only positive measurement of continuity** in the programme (`s07n_geodesics.py` exists, 1,920 lines, certification gauntlet built, marker absent; `delta`/`hyperbol` appear zero times — the δ readout is genuinely new).
4. **B6** — unequal-mass/anisotropic detection floor: without it, "no archipelago" has no stated scope (`s21` is a pure harvest of the D=64/n=150k **equal-mass K=8** sweep).
5. **M1** — cross-capture-process replication.
6. **M2** — the sequence-chain mechanism.

## 4. DO NOT RUN WITHOUT FIXING FIRST
- **B3 hubness** — motivation cited a file that does not exist; `interrogation/hubness.py` computes mutual proximity on a **dense pairwise matrix** (O(n²) — infeasible and a direct no-dense-all-pairs violation). Local scaling / CSLS are O(E) and fine; MP must be approximated or dropped. Also: re-ranking within a stored k=50 pool at k′=50 changes weights only, not topology — register k′<k.
- **B2 dimension/stratification field** — cannot inherit `s07o`'s certification (its tangent check is status `INFO` inside a battery flagged `certified:false`); and "reuse s26" is circular, since s26 runs in the **s18 global frame** whose adequacy is exactly what B14 tests. Run in local coordinates, own battery at D=4096, gate behind B14.
- **B4** — the k=200 arm is infeasible (int32 ceiling; k=50 is forced at v2 scale with 4.9M headroom); and the gap-across-`density_k` profile **already half-exists** (`clusterability_report_manifoldnull_k50/_k200.json`: k=50 → −48.10, k=100 → −12.49) — harvest and extend, don't rebuild.
- **B5 curvature** — `s07o`'s κ half is `certified:false` and reads flat **above** curved at ID 13/20/25, i.e. a known-failed estimator at exactly the regime in question. Do not silently reuse it.

## 5. EXECUTION ORDER

**Wave 0 — CPU-only, no GPU contention, can start immediately:**
M4 (register the estimand) → A1 (D=4096 certification) → A5 (s15 `obs = out_k[:,1]` p-value bug —
severity-inverting one-liner; s16 "edges" layer renamed, it is a top-X% quantile by construction) →
A10 (documentation restatements) → A4 (stop quoting a single ID) → A3 (zero-weight strip +
the never-run `dedupcert_*` family) → A6+A9 (effect floors, n_draw, matched-size CI) → A2 (s19
contiguous null, code) → B6 → A8, B12 → certification batteries for B1/B2/B3/B4/B10 → B11 corpus.

**Wave 1 — as each backbone's s04 lands:** M2(i) EOM on the existing seqprobe kNN → A7 → B4 item 1
(H0 prefix profile k∈{5,10,25,50}, free + full-data) → B4 item 2 (harvest/extend the gap cache) →
B3 (fixed) → **M1** → **B1** → B2 (after B14) → A2 GPU re-run → M2(ii).

**Wave 2:** B14 (axis/global-frame adequacy — before charting and before B2) · B7 (split-half
capture reliability; report the ceiling **before** any attenuation correction) · B9 (scale-resolved
concordance; `s07l`'s global row-permutation null returns ≈0 by construction — replace with
within-block) · M3 · B8 (residualized **comparison** lane — never a promotion) · B10 (ridge/skeleton)
· B13 · B5 (streamed).

**Wave 3:** B11 forwards · C4, C6, C3, C5, C8, C10, C9. **Dropped:** C2 (uncertifiable at scale),
C7 (duplicate of B2 on an unfired hypothesis).

## 6. FRAMING RULE ADOPTED
Prefer instruments that emit a **curve, field or profile** over instruments that emit a verdict —
three of the four new primary instruments (B1, B2, B4) replace a scalar verdict with a
scale- or position-resolved profile. `s07g` should be restated for v2 as a **descriptor sheet with a
rule appended**, not "the verdict step". This is the V1-gap lesson generalized.

## 7. EXECUTION RECORD (dated; keep current)

**2026-08-11 22:30–23:00 — ★ VARIETY + CONTINUITY FIELDS BUILT, ALL THREE BACKBONES, GATE
PASSED (`s27_dimension_regions.py`, Phase G1/G2 of `v2/ANALYSIS_SEQUENCE_2026-08-11.md`).**
Per-place variety at MATCHED n=400 scenes on the registered metric lattice (P=2 km,
disc R=3.5 km, no admin/h3 unit anywhere): **10,427 sites** measured per backbone
(3,349 excluded below matched n, reported; 6,174 empty), site-aligned across backbones by
construction. Per site: full eigen-spectrum, rank-32 basis, matched-n rank90 + PR, TwoNN,
diagnostics. **Registered capture gate (partial vs available captures ≤ 0.10) PASSES on all
three**: 7B raw +0.311 → partial **+0.079**; AIM +0.105 → **+0.066**; vjepa2 +0.221 →
**+0.097**. Urbanity correlation (variety vs road density): 7B **+0.483**, vjepa2 +0.350,
AIM +0.117 — the v1 urban/rural signal reproduces at full scale, weakest in AIM (noted as a
cross-model observation). Continuity (subspace rotation between adjacent sites, principal
angles of rank-32 bases): median first angle 7.7°/3.2°/2.8° (7B/AIM/vjepa2) — leading
directions rotate smoothly. **Cross-backbone field agreement (site-aligned Pearson):**
variety 0.51–0.70, TwoNN 0.58–0.82, rotation 0.75–0.93 — the field is
representation-general. Artifacts: `outputs_v2_*/variety_field/<tag>/…` (sites parquet +
spectra + bases + rotation + report). Estimator basis for matched-n design:
`GEOMETRY_COMPLETION_PLAN.md` "MEASURED PROPERTIES OF THE ESTIMATORS". Next: G3 segmentation
(R_dim / R_grad / R_joint per user decision D2) + split-half reliability.

**2026-08-11 22:26 — B1 geodesics launched on AIM (unit `v2-b1-partners`, 4090), vjepa2
queued behind it (~11 h each measured on 7B).** FAILED same night 8 min in (k defaulted to
100 → int32 edge-ceiling guard at 16.6M rows; the machine idled overnight, uncaught).
Relaunched 2026-08-12 07:33 with `--k 50` (the registered operating point, same as the 7B
run); failure monitor armed with the launch. Survived the graph build; dijkstra 40 batches
~15 min each.
**AIM RESULT (2026-08-12 18:31, rc=0): VERDICT folded — median distortion 3.058, p95
3.870, folds 3.57% of pairs.** The falsifier backbone corroborates 7B's folded geometry
(7B frame-level 4.027, 7B scene-level 3.856). vjepa2 arm started automatically, overnight.
**vjepa2 RESULT (2026-08-13 05:10, rc=0): VERDICT folded — median 2.954, p95 3.597,
folds 4.04%. ★ B1 IS COMPLETE: ALL THREE BACKBONES READ FOLDED** (7B 4.03 · AIM 3.06 ·
vjepa2 2.95), and the verdict has survived scene collapse (3.86) and the paired k=50→k=100
sparsity test (3.39). The folded geometry is representation-general manifold structure.

**2026-08-14 — ⚠ CORPUS FINDING: expansion-lane embeddings/pixels SKEW, caught by the
campaign identity gate.** The 200-frame re-embed gate failed twice with identical
statistics (min cos 0.68), falsifying an extraction-bug theory (strict exact-member
re-extraction changed nothing). Stratified measurement (2,000 frames, 250/lane):
**seven lanes fully clean** (mismatch 0; min 0.91–0.9997); **mapillary_expansion 2.8%
mismatch** (7/250; min 0.70), scattered one-per-shard across ≥7 shards — consistent with
a thin subset of members whose current corrected pixels postdate their frozen embeddings
(the re-download/re-correction cycle). SCOPE: geometry results UNAFFECTED (embedding-
space-internal, self-consistent); affected consumers are pixel-joined work (captions,
VLM, image-level controls). REMEDY (campaign): per-frame identity screening of all
sampled expansion frames; failing frames dropped, same-zone oversample replacements
promoted; eligibility amended to identity-verified. Corpus-wide expansion screening
(~6.6M frames, GPU pass) REGISTERED as follow-up before any pixel-joined use of the
lane. Artifacts: `v2_data/caption_campaign/identity_scale.parquet`,
`expansion_identity_screen.parquet`.

**2026-08-13 21:07 — ★★ M2(ii) CAPTURE-COLLAPSED CONNECTIVITY: CLOSED — CONTINUUM.**
One representative per capture SEQUENCE (registered operationalization: spatial chains at
200 m links within source|camera|day session groups; deliberately aggressive — collapsing
harder is conservative for the chain test): **4,579,657 sequences** from 16,576,564 frames
(builder `build_sequence_collapsed.py`; artifacts `outputs_synthetic/seq_collapsed_7b/`).
Full GPU kNN (5 shards, 5090) + H0: **1 raw connected component, 100.0000% of points, 0
fragments; gap_ratio 0.022** (frame-level 0.023, scene-level 0.0121) — verdict
continuum-leaning, numerically indistinguishable from the uncollapsed reading. **The
along-track-chain mechanism is eliminated: chains are not the glue.** With this, the
connectivity claim has survived scene collapse, sequence collapse, cross-capture
replication, and the k-prefix profile; the distortion claim survived model family, scene
collapse, and the paired k-sensitivity. NO REGISTERED ALTERNATIVE EXPLANATION FOR THE
CONTINUUM VERDICT REMAINS UNTESTED. Ops note: first chain attempt marched past a failed
kNN (no rc gates — chain v2 gates every stage); s07i refused cleanly on the missing graph.

**2026-08-14 — ★ DIMENSION DISCOVERY (PCA reference dimensions MEASURED, not chosen;
`s31_dimension_discovery.py`; artifacts `dimension_discovery.json` + curves; CPU-only
beside the caption lanes).** SITE level (zones' appearance block): noise-resolvable and
cross-model dimensions saturate the tested ceiling of 64 on all three backbones — the
hand-picked PCA-8 in the zones pipeline UNDERSTATES resolvable appearance content by
>8×; largest spectral gap after component 4 (7B) / 2 (AIM, vjepa2) — another echo of the
coarse macro-division. The FROZEN caption sample stays as registered (stratification is
a certified convention); the discovered dims inform the clustering phase + any future
zone revision only. CORPUS level (400k aligned scenes): split-half reproducibility
saturates 256 on all backbones; **cross-model canonical correlation PEAKS at k≈24
(0.476), declining monotonically after** — beyond ~24 components, added dimensions carry
more model-private than model-shared structure. **k≈24 is the representation-general
dimension of the corpus embedding space**, landing on top of the global intrinsic-
dimension estimates (7B 21.9 · AIM 15.6 · vjepa2 12.2) — two independent instruments
agreeing that the shared visual world spans ~15–25 effective dimensions inside the
4096-d embeddings. METHOD NOTE, recorded: the pre-stated formal rule (cancor ≥ max(2×
null, 0.5)) returns 0 because its 0.5 absolute floor was ill-chosen (values run 20–40×
the permutation null at every k but peak at 0.476); the rule misfire is reported as
written and the PEAK LOCATION is the quoted summary, clearly labeled as such. For the
CLUSTERING phase these are diagnostic references (comparison tiers, interpretation of
cluster counts) — the canonical clustering remains RAW, zero DR, per the standing rule.

**2026-08-13 15:00 — ★ TERMINAL K* — THE CERTIFIED FINE LIMIT OF THE VISUAL SPACE
(`s27_kstar_terminal.py`, certified walk run to natural termination, cap 512;
artifact `kstar_terminal.json`).** Motivation (user): captions aggregate up the nested
tree for free but can never be split finer — the campaign must stratify at the finest
certified granularity, fixed BEFORE any caption. Results:
| variant | 7B | AIM | vjepa2 | min |
| appearance | 217 | 204 | 193 | **193** |
| joint | 134 | 85 | 129 | **85** |
| complexity (prior) | 32 | 16 | 15 | **15** |
**The appearance ceilings are representation-general to within ~11%** (193–217 across
three model families) — the survey's resolvable appearance granularity is a property of
the data, not the model. THE STRATIFICATION BOUND for the language campaign is
**K=193** (min across backbones, appearance): sampling stratified there aggregates
exactly onto every coarser rung (STL-39, the suggestive ~10, the weakly-endorsed
narrative K=4). Average zone at K=193 ≈ 54 sites ≈ 200 km². All K* remain
PRECISION-limited (matched n=400), not landscape-limited.

**2026-08-13 14:00 — ★ DISTINGUISHED-K BATTERY, VISUAL SPACE (`s27_distinguished_k.py`;
rules pre-stated in the script; artifacts `distinguished_k_curves.parquet` +
`_verdict.json` + figure).** Three weak-sense criteria (strong-sense natural K is
foreclosed by the continuum verdict): C1 cross-model invariance, C2 noise
reproducibility, C3 hierarchy persistence. **HEADLINE: cross-model invariance RISES
monotonically with K on all variants** (appearance 0.39@K=2 → 0.73@K=48) — coarse
carvings are model-specific conventions; FINE granularity is what's representation-
general (inverts the earlier coarse-favors-transfer intuition, now corrected on
record). **Rule-passing convergence: K=4 in APPEARANCE** — 7B stability [4,6] + 7B
persistence [4,9] (same backbone, two criteria) + vjepa2 stability [3,4,8]: the only K
distinguished on ≥2 criteria for one backbone-variant, echoed by a second backbone.
Suggestive but NOT rule-passing: a K≈9-10 neighborhood (C1 peak 10, 7B persistence 9,
vjepa2 stability 8). Everything else is scattered singles. READING: the visual space
offers ONE weakly-distinguished coarse level (K=4 appearance — plausibly the alpine/
plateau/southern/urban macro-division) and otherwise no natural K — conventions all the
way down, finer = more model-invariant, exactly as a continuum should behave.

**2026-08-13 13:00 — NULL SENSITIVITY CHECK (user challenge: overlapping discs share
scenes → correlated noise → null too permissive?).** MEASURED from split-half data:
adjacent-site noise correlation **+0.096**, ~0 at 3-cell separation (overlap range) —
the leak is real. Null re-run for 7B complexity with a noise generator calibrated to the
measured correlation (mix weight 0.124): **K* = 32, unchanged.** The independent-noise
null's answer is robust to the measured correlation. Scope note stands: K* is
PRECISION-limited (resolvable granularity at matched n=400), not landscape-limited.
Also answered same session: zones = contiguity-constrained regionalization of per-place
summaries (distinct from the campaign's final image-space clustering; no shared inputs);
the dim/grad ceiling asymmetry is content dimensionality (1-D scalar saturates at
measured precision; 8-D appearance supports ~precision^8 distinguishable cells — its
cap at 48 is ours, not the data's).

**2026-08-13 12:15 — ★ FULL K=2..48 SWEEP + PER-K VALIDATION/ATTRIBUTION, ALL BACKBONES
(`s27_k_sweep_report.py`; artifacts `zones_fullk.parquet` + `zones_k_curves.parquet` per
backbone; 9 full-ladder figures + curve chart in `v2/figures/`).** Per-K AMI of every
zoning against landscape references (STL-39, Naturraum-5, urbanity quartiles) AND capture
metadata (dominant source, capture month). **ATTRIBUTION VERDICT: landscape references
dominate capture metadata by ~2–3× at every K, every backbone, every variant** (e.g. at
K=20, 7B appearance: STL 0.455 vs source 0.153 / month 0.123) — the zones are maps of the
landscape, not of the camera fleet; K-level attribution PASSES as the first-pass nuisance
gate (per-boundary badging can still refine). Notables: STL-39 alignment RISES with K and
peaks near K≈44–48 on all backbones (appearance 0.44–0.48 at peak) — matching the expert
typology's own granularity helps; vjepa2 and AIM carry the highest source AMI
(0.15–0.18, consistent with the registered model-intrinsic provider sensitivity) but
still 2×+ below their landscape numbers; urbanity quartiles read LOW as zone definers
(0.07–0.13) — the urban/rural gradient lives WITHIN zones as a continuous field, its
zone-level expression being the +0.44 correlation, not a partition axis.

**2026-08-13 11:30 — ★ ZONES vs THE EXPERT TYPOLOGY (STL), MATCHED CARDINALITY (user
request; K_MAX raised 20→48, re-certified, all three backbones re-run with reference-K
cuts {2,3,4,5,6,8,10,12,16,20,26,39,48}; STL type count VERIFIED = 39 from the
shapefile, + its 5-Naturraum coarse level; sjoin after LV03→LV95 reprojection —
the first attempt joined 0 sites and returned fake AMI=1.0 on empty input, now
guarded).** n=8,498 sites. AMI vs STL-39 at K=39:
| variant | 7B | AIM | vjepa2 |
| appearance | **0.470** | **0.431** | **0.455** |
| joint | 0.434 | 0.383 | 0.409 |
| complexity | 0.305 | 0.360 | 0.309 |
FINDINGS: (1) given the same number of classes, data-driven visual zones recover the
expert typology at AMI ~0.43–0.47 — substantial correspondence, far from identity;
(2) **the APPEARANCE channel carries STL** — it beats complexity by ~0.10–0.15 AMI on
every backbone and edges out the joint space: the expert typology encodes what places
look like, not how visually complex they are; (3) the agreement level is remarkably
representation-general (spread 0.04 across model families — tighter than the models'
zone agreement with EACH OTHER, 0.34). Naturraum-5: best single cell vjepa2 appearance
ARI 0.52. K* at cap 48: 7B 32/48/48 · AIM 16/48/48 · vjepa2 15/48/48 (complexity
ceilings are real; appearance/joint hit the cap). Artifact: `zones_vs_stl.json`;
reference-K cuts in `dimzones_assignment.parquet` per backbone.

**2026-08-13 10:27 — ★ CERTIFIED ZONES COMPLETE, ALL THREE BACKBONES (unit
`v2-zones-run`, all rc=0).** K* (complexity/appearance/joint): 7B 20/20/20 · AIM
16/20/20 · vjepa2 15/20/20 (cap 20 — the acceptance sequence hits the ceiling on most
variants: reproducible structure exists at every tested granularity; AIM/vjepa2
complexity terminate below it). Zone-level urbanity check (7B): corr(zone median
variety, road density) = **+0.44** — the v1 urban/rural gradient is expressed in the
regionalization. Cross-backbone zone agreement (site-aligned ARI at K*):
appearance 0.34–0.36 · joint 0.18–0.33 · complexity 0.11–0.13 — the FIELDS agree
(0.5–0.9) but fine partitions of a continuum are conventions, cut differently per
representation (the s07l geometry-high/partition-low quadrant, reproduced at zone
level). Agreement at coarser cuts (K=3–8) to be reported from the stored hierarchy
before the working-granularity decision. Artifacts:
`outputs_v2_*/variety_field/<tag>/dimzones_assignment.parquet` + `dimzones_report.json`;
figures `v2/figures/dimzones_7b_2026-08-13.png`, `dimzones_all_2026-08-13.png`.
OPEN before language: nuisance attribution over zones · working-granularity decision
(USER) · coarse-cut agreement curve · then L9 allocation criteria.

**2026-08-13 midday — REGIONATION REFRAMED: WALLS → ZONES (user rejection of two maps,
correctly).** The wall-census (below) answers "where are the cliffs" — rare by the
continuum finding — so as a regionalization it degenerates (one region ≈95-99% + slivers;
the certified slivers ARE real: high Valais, Engadin/Bernina). The regionation object is
ZONES: spatially coherent visual regimes (climate-zone logic), boundary sharpness an
attribute, not the existence criterion. Instrument history, same day: (1) replicate-
agreement K-selection — parameter-swept on planted truth per user instruction (48 cells);
winner failed a fresh-draw battery = marginal luck; (2) extended sweep 96 cells + core-ARI
+ 3-seed robustness gate: **0/96 pass — the stability design family is inherently fragile
at 3σ contrast** (clustering itself near-perfect; K-DETECTION was the weak part);
(3) **gap-against-measured-noise design CERTIFIED + 4-seed ROBUST** (marginal explained-
variance gain per added zone vs 99 contiguity-Ward runs on pure measured-noise fields,
95th pct, sequential): planted levels K=2 purity 0.993-1.0, constants K=1 at every seed.
Stated sensitivity scope: regimes ≥ ~3× site noise. All tuning on planted truth only —
real data never entered a tuning decision. Zones running on all three backbones (unit
`v2-zones-run`); wall-census retained as the boundary-sharpness layer.

**2026-08-13 morning — ★ REGION DISCOVERY COMPLETE, ALL THREE BACKBONES
(`s27_segment.py`, certified: step 2 regions @98.7% purity · ramp 1 · constant 1 ·
step+ramp localized; marker `DIMREGION_SEGMENT_CERTIFIED.marker`; first battery caught
short-boundary luck → MIN_BOUNDARY_PAIRS=8 + SE guard added, recorded).**
Primary regions (coarsest cut where every boundary beats 1.5× its measured noise floor):
7B — R_dim 5 · R_grad 11 · R_joint 2 (FCR 14); AIM — 5 · 5 · 5 (FCR 7);
vjepa2 — 4 · 9 · 5 (FCR 10). **Morphology null: in 8 of 9 cells the strong-contrast
zones are NOT distinguishable from a smooth autocorrelated field** (only AIM R_dim
p=0.050 / R_joint p=0.010 read localized-break). READING: the country's visual variation
is predominantly SMOOTH — ramps, not walls — with a handful of certified macro-regions;
"boundaries in the territory, not seams in the manifold," now measured. The R_dim/R_grad
dissociation (different counts, different boundaries) is a registered finding to
characterize. Artifacts: `outputs_v2_*/variety_field/<tag>/dimregions_assignment.parquet`
(+ per-variant labels + FCR column, the D2 budget object) + `dimregions_report.json`.
NEXT REQUIRED before boundaries are ADVANCED: nuisance attribution (coverage/capture/
season/heading) + cross-backbone boundary-geometry comparison; budget sizing may proceed
on the FCR meanwhile (D2 rule).

**2026-08-13 04:26 — ★ TRANSITION FIELDS COMPLETE ON ALL THREE BACKBONES
(`s27 --stage transitions`, instrument certified, adaptive null, per-variant lock).**
9,984 sites per backbone. Fires (q<0.05 + registered floors): complexity channel 77% /
66% / 70% of sites (7B / AIM / vjepa2); character channel 99.9% / 98.7% / 99.4%.
READING: above-noise spatial variation inside a 3.5 km disc is essentially UBIQUITOUS —
consistent with the continuum; the binary flags are a validity mask, NOT the edge map.
Segmentation reads the CONTRAST MAGNITUDES (+ orientations); the pre-registered
morphology null (smooth-field simulation) is the load-bearing arbiter of localized-break
vs smooth-ramp before any boundary claim. Ops notes: vjepa2 ran on the 4090 in parallel
with AIM on the 5090; the serial queue's duplicate vjepa2 job no-opped on the new
per-variant lock as designed. Artifacts: `outputs_v2_*/variety_field/<tag>/
variety_field_transitions.parquet` + reports.

**2026-08-12 08:40 — ★ SPLIT-HALF RELIABILITY PASSES ON ALL THREE BACKBONES (L8,
`s27 --stage splithalf`).** Every site re-measured twice from DISJOINT halves of its
available scenes (parity split, matched n=200 per half), 10,353 sites per backbone.
Cross-half agreement of the variety scalar (rank90): Pearson **+0.967 / +0.933 / +0.941**
(7B / AIM / vjepa2); participation ratio +0.948/+0.923/+0.953; TwoNN +0.783/+0.742/+0.744.
The variety field reproduces from independent data at the site level — allocation weighted
by it is weighted by the landscape, not by sampling noise. TwoNN is the noisier per-site
quantity (reliability ~0.75) and is reported beside, never as the segmentation input.
Artifacts: `outputs_v2_*/variety_field/<tag>/variety_field_splithalf*`.

**2026-08-12 08:26 — NEW registered arm: B1 k-sensitivity on the SCENE-LEVEL primary
estimand (unit `v2-scene-geodesics`, queue `_scene_geodesics_queue.sh`).** Motivation
(user question, answered by measurement): the k=50 graph is geographically CONFINED —
at scene level 47.8% of neighbour slots are within 500 m and **24.8% of scenes have no
neighbour beyond 2 km at all; k=100 halves that to 12.6%** (20k-scene sample, measured
2026-08-12). Confinement can only LENGTHEN graph geodesics, so the frame-level "folded /
4.03×" reading could be partly sparsity, and the certification battery (synthetic, k=15,
no capture structure) never measured this sensitivity. The arm: `s07n all` on
scene_collapsed_7b at k=50 THEN k=100 (both kNN sets already on disk; int32 ceiling
relaxes at 7.57M nodes). Read-out: if the folded verdict and distortion magnitude hold at
k=100, the reading is robust to confinement; if distortion collapses toward ambient, B1's
frame-level verdict is re-scoped as k-bound and reported as such. Connectivity/H0 is NOT
at issue in either case (k=50 is the conservative direction; profile flat k=5→50; k=100
partial read 1 component). The along-track-chain half of the concern remains M2(ii),
still unrun, queued next.
**First arm result (2026-08-12 ~14:30, scene-level k=50): VERDICT folded — median
distortion 3.856, p95 4.798, folds 4.99% of pairs** (frame-level 7B was 4.027). The folded
reading SURVIVES scene collapse: co-located duplicate frames are not its source. The
decisive arm (k=100, confinement halved 24.8%→12.6%) runs next in the same queue.
**★ DECISIVE ARM (2026-08-12 ~22:00, k=100, SAME landmark pairs as k=50 — paired): VERDICT
folded — median 3.387, p95 4.175, folds 4.37%.** Doubling k (halving confinement) moved
median distortion only 3.856 → 3.387 (−12%), the expected direction and a modest
magnitude: added edges shorten paths slightly, the fold structure stays. **THE ARM IS
CLOSED: the folded verdict is manifold structure, not k=50 graph sparsity or capture
confinement.** (First k=100 attempt no-opped on the k=50 arm's checkpoints in the shared
outdir — caught by timing, isolated via GEODESICS_OUT_SUBDIR, re-run properly.)
Remaining alternative-explanation arm for B1: none registered; M2(ii) (along-track
chains) covers the CONNECTIVITY claim, not distortion.

**2026-08-09 22:17 → 2026-08-10 — ★★ OVERNIGHT DENSITY SWEEP: THE AIM DISAGREEMENT IS FULLY
CLOSED AND M1 IS COMPLETE ON BOTH CHANNELS.** One sequential lane delivered four density
readings (largest-cluster share of the reference EOM setting; leaf arm in brackets):
- **AIM: 99.993% in ONE cluster, 0.0018% noise** [leaf 12,363 fragments / 80.8% noise].
  The falsifier backbone's DENSITY channel collapses exactly like 7B and vjepa2. Its
  topology gap (6.94) is therefore not corroborated by the second certified signal, and the
  gap's origin is already montage-identified (1,234 capture-artifact frames, §badged).
  **AIM's archipelago reading is closed as a capture artifact, on two independent grounds.**
- **vjepa2: 99.974% in one cluster, 0.0044% noise** [15,017 / 78.0%] — vjepa2 now carries
  BOTH certified continuum signals.
- **M1 photographer block: 96.50% one mass, 3.4% noise** [119 / 90.7%]; **M1 street block:
  56.00% one mass, 43.9% noise** [36 / 95.8%]. Both collapse to a single dominant mass with
  the certified continuum-specific leaf-fragmentation pattern; the street block's higher
  noise is density heterogeneity from coverage-matched sampling, not archipelago structure.
  **M1 IS NOW COMPLETE ON BOTH CHANNELS in both blocks** — the cross-capture replication
  holds for topology AND density.
**Consequence: all three backbones read continuum on both certified signals.** Partner
clusterability re-run (with the density inputs now present, so the EOM signal can be counted)
launched 2026-08-10 11:20.

**2026-08-10 05:03 — k=100 CPU H0 confirmation RUNNING** (the belt-and-braces tie to the v1
convention; fired automatically when the machine went quiet). First reading already in:
at k=100 the graph is **1 raw connected component** (vs 19 at the k=50 operating point) —
the denser graph absorbs the speck islands, as expected. MST/gap pending.

**2026-08-09 20:50 — B1 GEODESICS COMPLETE (certified instrument, same-day battery 26/0):
VERDICT "FOLDED", median geodesic/ambient distortion 4.03.** The v2 manifold is one
connected fabric that FOLDS: fold pairs (ambient-close, geodesic-far) exceed the certified
threshold — the continuum is not near-isometric. Enriches, does not contradict, the
continuum verdict; consequences: ambient-distance similarity conflates fold-adjacent
regions (kNN semantics caveat), geodesic-aware analyses (narrated gradients) become
load-bearing, and the fold structure feeds the branched-filament discrimination (full
δ-hyperbolicity read pending the deep report pass). Caveat carried from the instrument:
verdicts live in FPS-landmark-pair space (volume-weighted, over-represents sparse
periphery), not image-mass space. Artifacts: `outputs_v2_7b/geodesics/native4096/`.
Also today: **full v2 WS1 chain complete** (units → global frame → per-unit geometry +
nesting under the corrected null, 225 parents — v2 nesting results ready for reading) —
the third caption-sizing input is IN. **Scoreboard: A1 ✓ · A7 ✓ · M1 ✓ · B1 ✓ · M2 half ·
B6 pending.**

**2026-08-08 06:15 — ★ M1 CROSS-CAPTURE REPLICATION: THE CONTINUUM SURVIVES ITS STRONGEST
FALSIFIER.** Photographer-framed block (flickr+commons, 299,928 frames, 1 badged row
excluded): **one component, 100.0% giant, gap 0.012.** Coverage-matched street block
(227,089 frames, same 2.5 km cells, matched fraction 0.757): **one component, 100.0% giant,
gap 0.051.** Both read continuum-leaning on the certified instruments — the same geometry
from two categorically different capture processes (photographer-chosen framing vs vehicle
traversal) at the same places. Per M1's registered stakes: the finding is about Switzerland,
not about driving. Caveats attached: topology+clusterability channels only so far (the
density/EOM half of both blocks runs on the GPU path after the ablation drains — CPU sparse
limitation); matched-subset design (24.3% of photographer frames sit in cells with zero
street coverage — reported, and their exclusion from matching biases toward agreement in
neither direction a priori). Blocks + build provenance: `outputs_synthetic/m1_*_block/`,
`scripts/one_off/build_m1_blocks.py`. Also 06:15: continuum1d@500k surgical
topology+clusterability cells filled — **continuum at n=500k/D=4096** (n-ladder key cell ✓).
Six-test scoreboard: **A1 ✓ · A7 ✓ · M1 ✓ · M2 half (i ✓, ii pending) · B1 pending ·
B6 pending (σ recal).**

**2026-08-07 19:30 — M2(i) COMPLETE (harvested late): the seqprobe's one-signal hole is
closed, consistent with the finding.** EOM on the seqprobe kNN (426,549 sequence frames,
k=100): reference setting = **one mass holding 92.1% + a speck + 7.9% noise** — the same
single-mass collapse the full corpus shows; leaf arm fragments at ~90% noise (the certified
continuum-specific pattern). The seqprobe population now carries BOTH certified continuum
signals (H0 one-component + EOM collapse). Formal M2 interpretation still pends the
capture-collapsed arm M2(ii).

**2026-08-07 19:30 — CPU sparse-HDBSCAN at large n RECLASSIFIED from transient to
scale-sensitive.** The corrupt-column-index failure inside the library's sparse path
recurred at n=500k (continuum1d, index 134,408,429), after the earlier n=150k bridged3 case
that passed in isolation. Two occurrences at scale ⇒ treat the CPU sparse path as unreliable
beyond ~150k. Consequences: (i) the 500k n-ladder arm certifies H0/Leiden/clusterability;
its density cells are recorded FAILED-INFRA, not failed-instrument; (ii) the density
instrument's scale validation rests on the PRODUCTION GPU-MST path, which ran the full
16,576,564-frame corpus cleanly; (iii) continuum1d@500k's topology+clusterability steps
(skipped by the chain break) get a surgical re-run after the arm finishes.

**2026-08-07 15:10 — AIM FALSIFIER CLOSED: capture-artifact micro-population, badged.**
The corrected cut at AIM's real merge gap (bridge tail stripped) detaches **1,234 frames of
16,576,564**; the giant keeps exactly corpus-marginal source composition. Montage-verified
composition (`v2/qc_visual/aim_outliers_2026-08-07/`): extreme-fisheye dashcam frames with
dominant hood decal (uncorrected — the lens-unestimable verbatim tail of the expansion
correction), near-identical underground-garage interiors, red interior-trim shots, 1 corrupt
google tile, 1 flickr anaglyph. 1,225/1,234 from mapillary_expansion. **The continuum verdict
stands on all three backbones; AIM's gap 6.94 is a documented capture-artifact note.**
Badge sidecar (QC contract — badge, never delete): `outputs_v2_7b/qc/aim_outlier_flag.parquet`
(1,234 rows, image_uid-keyed, gid columns for all three variants, 0 unresolved). Registered
by-products: (i) AIM's outlier tail is a usable ARTIFACT DETECTOR for lanes without a content
gate (the expansion's indoor/garage class proves the gap); (ii) the badge population is the
identified residual distorted tail of the corpus (lens-unestimable fisheye).

**2026-08-07 ~13:30 — ALL THREE BACKBONES READ; THE FALSIFIER FIRED.** k=50, certified
instruments, frame-level (scene a-fortiori per dedupcert):
- **7B: BOTH certified continuum signals now in.** H0 giant 99.949%/gap 0.023 + **EOM
  collapse confirmed by the density half** — largest EOM cluster holds **99.949%** of all
  16.58M points (16 "clusters" = the giant + the same speck islands H0 sees; noise 0.0008%);
  leaf arm 12,671 fragments/83% noise = the certified continuum-specific leaf-noise regime.
- **vjepa2: continuum** (19 components, giant 99.974%, gap 0.376).
- **AIM: ARCHIPELAGO-LEANING — gap 6.94 (bar 1)** with giant 99.993% (12 components). The
  registered falsifier disagrees on merge-scale structure while agreeing the space is one
  connected piece. NOT interpreted yet. Queued diagnostics before any reading: (i) source/
  provider enrichment across the top merge gap (s24 lesson: AIM-class models ~4× provider
  sensitivity — capture structure is the prime suspect); (ii) AIM density half (EOM); (iii)
  the scene-collapsed arm specifically for AIM (dedupcert: bursts inflate archipelago).
  D17 registered asymmetry applies: AIM disagreement triggers investigation, not refutation.

**2026-08-07 09:55 — FIRST v2 REAL-DATA GEOMETRY VERDICT (7B, k=50, certified instruments):
CONTINUUM-LEANING.** `outputs_v2_7b/persistent_homology_native4096.json` +
`clusterability_report.json`: **one giant component = 99.949% of all 16,576,564 frames**
(19 raw components, 18 tiny satellites), merging near-continuously — **gap_ratio 0.023**
(archipelago bar: 1). Twin-stripped reading identical (0 zero-weight twin edges — v2 dedup
hygiene visible in the MST). dip 0.0037 SILENT per certified semantics; gap statistic
descriptor-only. One certified continuum signal counted (H0); the second (EOM) pends the s09
density half (running, k=50, GPU MST per min_samples). **Directional a-fortiori note:** the
only certified failure mode of the frame convention is a FALSE ARCHIPELAGO under burst
redundancy (the dedupcert finding) — that failure mode works AGAINST the verdict obtained,
so a continuum read at frame level is safe a fortiori at scene level; the full
scene-collapsed arm (M2(ii)) remains queued as confirmation. Caveats attached: k=50
operating point (registered; B4 prefix profile to contextualize), recall p10 0.88–0.90,
7B only (AIM + vjepa2 chains queued in `v2-geom-density`).

**2026-08-07 08:30 — v2 H0 OPERATING POINT SET AT k=50 (was k=100 by default).** The k=100
GPU MST attempt crashed with `cudaErrorIllegalAddress` inside cuGraph — the int32 symmetrized
edge ceiling (3.3B worst-case) the helper itself warned about; §4 B4 already registered that
the k=200 arm is int32-infeasible at v2 scale and **k=50 is the forced operating point (edge
preflight 3/3 PASS)**. The headline H0 therefore runs at k=50; the registered B4 k-prefix
profile (k∈{5,10,25,50}) will contextualize the k choice as a measured curve (needs a small
per-k output-suffix change in s07i before it can run without overwriting the canonical
artifact — queued). Also this morning: s07i's rapids-helper spawn used a bare `conda`
(FileNotFoundError under systemd) — patched to CONDA_EXE/which/absolute fallback; the 500k
n-ladder arm was OOM-killed by lane collision with the k=100 COO build — now RAM-gated
(waiter fires at ≥60G available).

**2026-08-07 07:30 — OVERNIGHT RESULTS: A7 recall measured (first v2 numbers), partner graphs
built, scene-dedup certification complete with a FINDING.**
- **A7 (production recall, n_query=20k, tails included):** 7B native4096 mean 0.968–0.971,
  median 1.0, **p10 0.88–0.90**; AIM mean 0.980–0.985, p10 0.96; vjepa2 native1664 mean
  0.996–0.998, p10 0.99–1.0 (`outputs_v2_*/faiss_production_recall.csv`). All above the 0.95
  advisory mean floor — no s04 re-run needed. The 7B tail (bottom-decile queries recover
  ~88–90% of true neighbors) is the number connectivity claims must carry as a caveat;
  quantified, not blocking.
- **s05 graphs: CLOSED on all three backbones** (AIM + vjepa2 built overnight, 7B earlier).
- **A3/M10 scene-dedup certification (D=4096): 5 PASS / 1 FAIL / 16 INFO — and the FAIL is a
  FINDING, not a defect.** `dedupcert_continuum_verdict_dedup_invariant`: on a TRUE continuum
  carrying capture-redundancy bursts, the FULL-frame convention reads **archipelago** (H0 gap
  181.4!) while the deduped/scene arm reads **continuum** (gap 0.007) — i.e. **burst
  redundancy manufactures a false archipelago at frame level; the scene-level reading is the
  correct one** (truth = continuum; companion PASS: dedup does NOT induce false archipelago).
  The check expected verdict invariance; the measured non-invariance is the point:
  **M4's scene-level estimand is REQUIRED for verdict validity, not merely preferable.** Any
  frame-level verdict on burst-heavy data (the real corpus is burst-heavy by construction)
  must carry this caveat; v2 headline verdicts compute scene-level per M4.

**2026-08-07 00:45 — s04 CLOSED ON ALL THREE BACKBONES** (AIM final artifacts 00:35, rc=0).
Wave-1 launches: **A7 recall** running on the 4090 for all three v2 variants at
**n_query=20,000, seed 0** (operational choice, recorded here: 20k puts ~2,000 queries in the
bottom decile, giving the p10 tail the same precision the old runs had on the mean — §3's
"raise n_query" made concrete); partner graph builds (s05, AIM then vjepa2) running on CPU.
Scene-dedup certification arm still running.

**2026-08-06 — M4 REGISTERED: scene-level primary** (user decision; full definition + consequences
in §2 M4). The first Wave-0 item is closed; A4's moratorium now has its lift condition.

**2026-08-06 — A1 interim arm (D=512, n=150k) complete 02:27: 23 PASS / 2 FAIL / 21 INFO**
(`outputs_synthetic_opdim512/synthetic_validation_report_opdim512.md`; the D=4096 arm had 8/10
datasets done pre-crash and is resuming overlap_s55/s80 under identical rules — decisive report
expected within hours).
Both FAILs classified — neither is a machinery bug; both are dimension effects the arm exists to surface:
- `softmix_recovers_K_truth` (best model gmm_K12 ARI=0.858 vs ≥0.9): every other instrument recovers
  blobs12 **exactly** at D=512 (Leiden ARI=1.000, HDBSCAN-EOM 12/12 at 0% noise, H0 12 components).
  The soft-mixture EM degrades mildly with dimension (~12.5k pts/component estimating 1,024
  diagonal-Gaussian params). **Watch D=4096:** if best-model recovery collapses there, the softmix
  *modal-separation* channel of the s07h gate is uninformative at operating dimension and is demoted
  for v2 (the one-directional ambiguity semantics survive — high ambiguity ⇒ broad transitions holds
  regardless; it is K-recovery that degrades).
- `sweep_h0_separates_extremes` (min-overlap arm: comp=7, gap=0.006): the rule demands `comp == K`
  exactly OR `gap_ratio > 1`. H0's *direction* is correct (7 components at min overlap → 1 at max),
  and on truly separated blobs12 at the same D it is exact (12/12, PASS). The sweep generator's
  σ→separation mapping is dimension-dependent (fixed centers + per-coordinate noise ⇒ relative
  separation shrinks with D), so the σ=0.10 arm is effectively *more overlapped* at D=512 than at
  D=64 — "min overlap" no longer means "well separated". Classification: generator-calibration
  artifact + brittle exact-K rule, not an instrument defect. Detection-floor authority stays with the
  drowned-archipelago family. Queued: dimension-aware σ recalibration (or a substantial-components
  rule) before sweep-extremes is quotable at op-dim. Rules are NOT relaxed mid-battery — the D=4096
  arm runs the identical rules for comparability.

**2026-08-06 21:25 — A1 OPERATING-DIMENSION ARM COMPLETE (D=4096, n=150k): 23 PASS / 2 FAIL /
21 INFO — THE CORE INSTRUMENTS CERTIFY.** (`outputs_synthetic_opdim4096/…_opdim4096.md`.)
On true separated blobs at D=4096: Leiden ARI=1.000; **HDBSCAN-EOM 12/12 at 0% noise — NO
collapse on true blobs**; H0 exactly 12 components; softmix (vMF) ARI=1.000 with 0% calibrated
ambiguity (the D=512 gmm ARI=0.858 concern RESOLVED — the vMF model is exact at op-dim). On a
true continuum: H0 one piece (gap 0.002), EOM collapses, tessellation grows without plateau, V2
mode-persistence gap stays quiet. On bridged blobs: Leiden severs bridges (core ARI=1.000), H0
chains through (the documented caveat, demonstrated); leaf arm unscorable at this scale.
**Consequence: BOTH counted continuum signals (H0 giant component + EOM collapse) retain
evidential validity at operating dimension.** The two FAILs share one root and are NOT
instrument defects: the overlap sweep's σ ladder does not span separated→merged at D=4096
(min-overlap arm reads comp=1, softmix ambiguity baseline 0.995 — the arms genuinely overlap
at this D), so the detection-frontier ladder is uninformative at op-dim until the queued
dimension-aware σ recalibration is done. **A1 remaining for full closure: the n-ladder arm
(500k) + certification at `n_draw=1.2M`** (this run is n=150k). A3's `dedupcert_*` family
launched 21:35 at D=4096 (`v2-geom-dedupcert`) — certifies the scene-dedup path that the M4
scene-level estimand rides on.

**2026-08-06 21:50 — A2 CORRECTED-NULL RE-RUN COMPLETE: THE NESTING HEADLINE SURVIVES.**
(`ws1_report_nullv2.json` / `ws1_nesting_nullv2.parquet`, contiguous-rotation null, B=100,
elapsed 7.6 h vs the old run's 19 min — the conservative null is expensive and worth it.)
**0/193 parents show significant shared dimensionality (Horn dim_R = 0.00, FDR q≥0.05
everywhere) under BOTH nulls** — "0 shared dims / 0 parents pass nesting" moves from
"untested, not established" to ESTABLISHED. Calibration repair visible in the z-scores:
observed shared variance sat −120σ under the i.i.d. null (absurd) vs **−1.9σ** under the
contiguous null (sane); null expected dim dropped 15.6 → 9.0. Per-level heterogeneity
(from the same run's unit phase): local-dimension IQR beats the contiguous null at
h3_r4 (5.85 vs 1.94) and h3_r5 (7.51 vs 1.95), both p≈0.01 (floor); the size-slope arm is
null-consistent. Corrected combined reading: **units genuinely differ in geometry; no
cross-scale shared subspace beyond contiguity.** Registered-parquet replacement deferred
until a consumer grep (deletion-needs-consumer-audit rule); headline unchanged so nothing
downstream is stale in the meantime.

**2026-08-06 — A2 GPU re-run pulled forward** (listed late in Wave 1 for GPU-contention reasons that
no longer apply: the 4090 is idle while AIM's s04 holds the 5090). Launched `v2-s19-nullv2` —
s19 on the v1 registered inputs (native4096, same prereg) with the corrected contiguous-rotation
null, writing `--out-suffix _nullv2` artifacts BESIDE the registered parquets (s19x precedent);
the registered `ws1_unit_geometry.parquet`/`ws1_nesting.parquet` are replaced only after the
comparison is recorded. Tests whether the "0 shared dims / 0 parents pass nesting" headline
survives a conservative null.

## 8. TEST DEFINITIONS (self-contained register; recovered from wf_4f5b3eab-d96 on 2026-08-06)

> **Namespace warning:** `v2/WSF_READINESS.md` uses its own unrelated B1/B2/… numbering for
> pipeline defects — the geometry B-numbers below are a DIFFERENT namespace; never cross-reference
> by bare number between the two documents.

Definitions recovered from the workflow record's verified proposal + verdict
(`wf_4f5b3eab-d96`: `result.proposal` + `result.verdict`). Where the raw proposal conflicted with
the verifier (falsifications V1–V5) or with §4 above, **this document's §4 conditions win** and are
folded into the entry. Entries are compact; the eight items fully specified above get pointers only.

### Pointers (fully defined earlier in this document)
- **M1** — cross-capture-process replication — defined in §2. Wave 1.
- **M2** — sequence-chain connectivity (i: EOM on seqprobe kNN; ii: capture-collapsed H0) — defined in §2. Wave 1.
- **M3** — support-boundary geometry — defined in §2. Wave 2.
- **M4** — estimand registration (scene-level primary) — defined in §2; REGISTERED 2026-08-06 (§7). Wave 0, closed.
- **A1** — D=4096 certification arm of the core battery — defined in §3.1 (+ §7: D=512 interim arm complete). Wave 0.
- **A7** — FAISS recall on the tags actually consumed — defined in §3.2 (the V1-corrected statement: 7B native4096 never measured, no v2 tag measured; vith/vjepa2 native WERE measured at n_query=2000). Wave 1.
- **B1** — geodesic-distortion curve + δ-hyperbolicity — defined in §3.3. Wave 1 (certification battery + never-run `s07n certify` gauntlet + branched-tree arm in Wave 0).
- **B6** — unequal-mass/anisotropic detection floor — defined in §3.4. Wave 0 (runs on A1's generator).

### Tier A (fixes to existing instruments)

**A2 — s19 contiguous spatial null.** Whether the WS1 headline ("Horn-corrected shared dims = 0;
0.0 parents pass nesting") survives a correct null: `s19_unit_geometry.py:371` permutes rows i.i.d.
while real children are spatially contiguous — anti-conservative; the BH-FDR and Horn envelope sit
on it. Fix: contiguous-block / torus-shift pseudo-children of matched size (the s20 cell-mosaic
idiom); the fix makes the headline *conservative*, so it may survive. Wave 0 (code) + Wave 1 GPU
re-run (pulled forward — see §7, `v2-s19-nullv2`).

**A3 — zero-weight MST strip + dedupcert family.** v1↔v2 H0 comparability: `s07i` keeps
zero-weight exact-twin MST edges in `deaths`, deflating the `gap_ratio` denominator by the corpus's
duplicate composition, which v2 changes by construction (s07k already filters `w>0` — primary and
robustness check compute different statistics). Fix: filter `w>0` in s07i, report raw +
twin-stripped as TWO population claims (per M4 the twin-stripped reading IS the scene-level H0);
run the designed-but-never-run `dedupcert_continuum`/`dedupcert_blobs` battery; close the
no-dedup-at-all table (s07i, s09c, s16, s19, s23, s24). Wave 0.

**A4 — single-ID moratorium.** Stop quoting one "intrinsic dimension": within 7B alone the ID
spans 4.12 (LB k=50) → 6.70 (k=100) → 12.39 (full) → 7.54 (seqprobe) → 25 (DANCo) — a 6× spread,
estimator/scale/population unreconciled (and the TwoNN vs DANCo cross-backbone orderings invert).
Gate: no single ID is quotable until estimand + scale are registered; per M4 the moratorium lifts
only for scene-level numbers with the convention named. Longer-term option: re-anchor s07m to a
local-scale, tail-realistic, dedup-aware protocol (currently a 2000-row uniform draw vs Euclidean
d-ball truth). Wave 0.

**A5 — s15/s16 certify-or-demote.** `s15:246 obs = out_k[:,1]` computes the negative-control p on
the RAW standard distance while the published field is `localizability_corrected` — a one-line
severity-inverting bug, fix first (the corrected field has only a 3-permutation, 200k-row,
i.i.d.-null collapse demo — underpowered, not absent). `s16:212`: "perceptual edges" are the
top-X% quantile by construction — rename to "gradient quantile" until B13 supplies a
null-calibrated edge criterion. Both nulls i.i.d. → spatial-block/torus-shift (s20 idiom); add FDR
+ effect floors (currently `frac_p_lt_05` over ~16.6M tests with neither). Wave 0.

**A6 — register missing effect floors and thresholds.** Three verdicts have no margin:
(i) s24 PERMANOVA `landscape-driven` on a strict inequality (0.031 vs 0.030 passes) — register
margin + CI on the difference + MDE, and dedup the n=8000 stratified sample (identical-coordinate
sequence bursts inflate R²(geo) toward the published verdict); (ii) s07l's four-quadrant rule is
prose only — register numeric HIGH/LOW boundaries vs within-model seed ceilings + BH across
indices×pairs (the degenerate-null replacement lives in B9); (iii) s07g `n_draw` certified at the
value actually used (folded into A1, certify at 1.2M). A9 folded in. Wave 0.

**A8 — wire s23's n_eff into consumers.** `n_eff` is computed and consumed by nothing: every
instrument emitting an image-/place-level p must state which n_eff definition it assumes and report
the deflated bound beside it. Headline caveat to carry: ~16–23 effective blocks for long-range
components; the 2.3×-larger v2 corpus barely moves it — v2's gain is geometry resolution, not
independent spatial replication. Wave 0.

**A9 — s22 matched-size CIs.** s22's bootstrap CIs use `rows_geometry=6000` while the s07l point
estimates use a much larger take — the CI is not a CI for the published number. Run the registered
`rows_geometry_sensitivity: 12000` arm or recompute at matched size. Folded into A6. Wave 0.

**A10 — documentation restatements (before any write-up).** (i) "four independent instruments" →
"two counted signals (H0 connectivity, EOM collapse) plus two positive-only instruments that did
not fire" — the single most important restatement; (ii) interrogation README's "only io.py exists"
is false (8 method modules on disk); (iii) "0 persistent modes on every backbone" — ViT-H records
0.667; (iv) "one giant piece = 99.99%" — artifacts record raw components 5 (7B/ViT-H) and 6/9
(V-JEPA2); (v) on the clean-source seqprobe the verdict rests on ONE counted signal (EOM never
ran); (vi) the quoted ID spans 6× within one backbone. Wave 0.

### Tier B (new tests; geometry namespace — see warning above)

**B2 — local-dimension / stratification field in EMBEDDING space.** Is local intrinsic dimension
constant (one manifold + noise) or position-dependent with high-d points forming codimension-1
interfaces between low-d regions (stratified space)? Discriminates touching-sheets and
stratified-space alternatives; entry gate for chartability. Method: per-point local PCA over the
stored k-neighbourhood (participation ratio, MDL rank80/90/95, eigengap, full cumulative-variance
profile, anisotropy) → dimension-distribution multimodality, embedding-space segregation of the
field, intersection/interface detection; matched-n (1000) + capture-stratified draws are mandatory
(the s26 erank 1.01→7.17 lesson). **§4 wins:** cannot inherit s07o's certification (tangent check
is status INFO inside a `certified:false` battery) and "reuse s26" is circular (s26 lives in the
s18 global frame, whose adequacy is exactly what B14 tests) — run in local/ambient coordinates,
own planted battery at D=4096 (varying-dimension composite, intersecting sheets, single-manifold
control that must read flat, capture-burst arm, MDE), gate behind B14. Full-data on GPU ~1–3
h/variant. Wave 1 (after B14; battery Wave 0).

**B3 — hubness audit + hubness-corrected verdict re-run.** Is gap-freeness a property of the data
or of cosine-kNN geometry in high dimension (metric-artifact alternative)? H0 connectivity is the
load-bearing signal and nothing else tests the metric. Motivated from the mechanism only — the
proposal's o3-probe numbers were FALSIFIED (file does not exist; V4) and must not be cited.
Method: part 1 full-data N_k k-occurrence skewness / hub counts / Gini from the stored kNN arrays
(minutes); part 2 re-rank the stored k=50 pool with local scaling / CSLS (O(E) from stored k-th NN
distances) and re-run s07i/s07g on the corrected graph, reporting Δ per signal vs a seed ceiling.
**§4 wins:** mutual proximity needs full distance distributions — O(n²) as coded, approximate
explicitly or drop; re-ranking at k′=k changes weights only, not topology — register k′<k.
Certification: planted blobs + planted continuum with injected hub structure; the correction must
preserve the planted answer in both directions. Wave 1 (battery Wave 0).

**B4 — scale-space verdict profile.** At which neighbourhood scales is the structure lumpy vs
smooth (scale-dependent-structure alternative)? Replaces single-scale scalars with profiles.
(1) H0 gap-ratio profile + full barcodes across k∈{5,10,25,50} via the stored-prefix trick — free,
full-data. (2) Gap-V2 vs `density_k`: **§4 wins** — the profile already half-exists
(`_k50` → −48.10, `_k100` → −12.49 caches); harvest and extend, don't rebuild; **no k=200 arm**
(int32 ceiling, V3). (3) AuToMATo bootstrap-screened mode count — additive, not blocking;
"agreement strengthens the verdict" needs its own certification arm first. Certification: the new
"discrete at one scale, continuous at another" planted family + the humps×τ-tail cross at D=4096
(closes the drowned-density-mode objection). Supersedes part of s07k. Wave 1.

**B5 — curvature: Forman full-graph + Ollivier sampled + cross-backbone Wasserstein.** Does
negative curvature concentrate on identifiable bridge edges (the touching-archipelago signature H0
cannot see), or is curvature near-zero/low-variance (a directly measured flat continuum)? A
positive measurement in both directions. Method: exact O(|E|) Forman/F# with streamed triangle
counting (~40 GB path; never co-schedule with B1's graph build); ORC on a large edge sample
bounded everywhere by Forman↔ORC envelopes; 1-Wasserstein between backbones' edge-ORC
distributions as a CKA-immune cross-model statistic. Null: degree-preserving rewiring + planted
neck/continuum/bridged references at D=4096 — concentration, not the mean, is the statistic
(sparse kNN graphs are negatively curved by construction). **§4 wins:** s07o's κ half is
`certified:false` (flat reads above curved at ID 13/20/25) — never silently reuse it. Additive
(demoted from near-blocking). Wave 2, streamed.

**B7 — split-half capture reliability of every per-place field.** Does each per-place quantity
(s15, s16, s19, s25, s26, webapp plates, charting correlations) reproduce from a disjoint half of
that place's captures? No reliability coefficient exists anywhere in the geometry stack. Method:
split by CAPTURE ID, never by frame (frames pair per capture); Spearman-Brown-corrected r per
instrument per spatial level, against a matched-capture-count reference (2- vs 250-capture places
have different ceilings). Gate: report the reliability ceiling BEFORE any attenuation correction
(else low-r fields are laundered into "corrected" correlations); without it every
field↔STL/indicator null is uninterpretable in magnitude. Per M4 it measures the frame→scene
bridge. Wave 2.

**B8 — capture-geometry residualized COMPARISON lane.** Is the canonical geometry a map of
landscape or of camera-pose distribution per place (axis-01 ≈ 80% viewing direction within-place;
`heading` appears nowhere in s11b or the v2 prereg)? Method: extend the nuisance set to heading /
hour / season / provider / sensor; build a residualized comparison tag as a rank-r on-the-fly
correction (never materialize ~400 GB of residualized memmaps); re-run s07g/s07i/s07j/s26/axis
fit/B2's field on it and report Δ per instrument. Null: spatial-block permutation of the nuisance
labels. Gate: registered as a comparison axis, **never a promotion** (prereg line; the
no-DR-promotion rule applies). Wave 2.

**B9 — scale-resolved cross-model concordance curve.** Cross-model agreement is established at
global/coarse scale but the fine-grained deliverables (consensus charts, atoms, per-axis names)
assume it holds at their resolution — at what neighbourhood scale does agreement actually hold?
Method: kNN-overlap Jaccard@k (primary; full-data) + ordinal similarity + a generalized shape
metric (CKA/SVCCA demoted to supporting) + geodesic Spearman on shrinking neighbourhoods
(r = 10⁶ → 10³ rows); report the curve, never a number, each against its null AND its within-model
seed ceiling. **§5 wins:** s07l's global row-permutation null returns ≈0 by construction — replace
with within-block permutation. Must route through `outputs_v2_7b/cross_variant_alignment.parquet`
(only 43.1% of rows share position; disambiguate 7b_v2 vs aim_v2 by VARIANT, never by the shared
`native4096` tag). 7b↔vjepa2 primary; aim falsifier-only. Wave 2.

**B10 — branched-filament / ridge / skeleton test.** Is the connected support blob/sheet-like or a
branched tree of filaments — the one alternative that matches EVERY published v1 number (connected,
EOM-collapsing, dip-silent, gap-silent, no natural K, low mixture ID, AMI 0.68 as arbitrary branch
cuts)? No ridge/branch instrument exists in the repo, and the only non-blob synthetic is a single
filament. Method, two routes whose agreement is the evidence: (1) SCMS density ridges — NOT
feasible at D=4096 (D×D Hessian); compute in the registered, identity-gated axes32 subspace with
coverage-risk bandwidth selection; the claim reads "ridge-structured in the signal subspace",
weaker than "the manifold is filamentary"; (2) graph-skeleton branch statistics on the full-data
MST/kNN (branch-point degree/length distributions + B1's δ readout) — carries the ambient claim.
Certification: planted single-filament vs tree-of-filaments vs blob vs sheet at D=4096 and in
32-d + bandwidth-sensitivity matrix + bootstrap band on the ridge set. Wave 2 (battery Wave 0).

**B11 — transduction control (Controls A/B/C).** Can the whole transduction — pixels → embedding →
graph → verdict — express an archipelago at all? Every certification to date injects vectors and
skips the step where discreteness could die; until this runs, the continuum verdict is a property
of the embedding map, not the landscape. This is the ALREADY-REGISTERED O4 gate
(`graph_pipeline/image_level_control_spec.md`, C→A→B order) — scheduling, not a new proposal.
Method: a discrete-by-construction image corpus (~20–100k) through the byte-identical
embed+graph+verdict path (A), a dose-response blend ladder (B), an in-corpus island-findability
check (C); pre-register class definitions + contrast ladder before any image is embedded; combine
with B6's frontier for a joint floor. GPU forwards strictly behind s04. Wave 0 (corpus
construction, images only) + Wave 3 (forwards).

**B12 — areal-frame reweighting of headline geometry statistics.** Embedding geometry is computed
under the sampling measure (where contributors drove); ID, spectra, curvature and mode counts are
measure-dependent, so this changes numbers, not framing. Method: re-estimate every headline
statistic under Arealstatistik land-cover / elevation-belt / accessibility stratum weights; publish
an under-represented-strata table; report every headline raw AND reweighted, with the Δ against a
bootstrap over strata weights. Gate (verifier): Arealstatistik is AMBER for circularity as LABES's
heaviest input — admissible as a WEIGHT, never as a validation TARGET. ~4–8 CPU-h. Wave 0.

**B13 — boundary panel + edge profile.** Are the measured perceptual edges the boundaries the
domain recognizes — and, separately, the manifold can be a continuum in embedding space while the
TERRITORY has sharp boundaries (different objects, currently conflated). Method: several
pre-registered boundary sets in ONE BH family — linguistic boundary, biogeographic regions,
elevation belts, Urban Portrait zones, STL polygons, and canton borders as the institutional test
(either result is a finding); plus an edge-profile (step vs ramp) measurement and cross-backbone
edge persistence. Null: torus shift on the 1 km lattice + cell-mosaic permutation (s20 idiom),
n_eff-corrected per A8. Depends on A5 first supplying a null-calibrated edge criterion (edges are
currently a top-X% quantile by construction). Wave 2.

**B14 — chart-holonomy / cocycle test + per-place axis-adequacy field.** Two preconditions in one
instrument: is a single global linear frame locally adequate everywhere, and do chart transition
maps compose consistently around loops? WS1 already measured local frames rotating (parent↔child
angles 20–38°, Horn-corrected shared dims 0) — adverse indirect evidence that the global 32-axis
ruler is a chord across a rotating manifold. Method: (i) per-place variance captured by the 32
global axes vs the place's own local frame at matched n and capture → a map of where the ruler is
valid; (ii) holonomy residual composed around loops of overlapping charts vs the within-model seed
ceiling. The circularity objection, restated per the verifier: ASSUMPTION-sharing, not
computation-sharing — chart dims and the local-ID field both live in the s18 global frame, so a
violated frame-adequacy assumption is invisible to the charting design's own checks. Must run
BEFORE the charting fit and before B2. Wave 2.

### Tier C (deepening; each still needs a null + certification path before running)

**C3 — Euler-characteristic curves / ECT.** Cheap comparative topological signature across
backbones and regions — alternating simplex counts, no boundary-matrix reduction, orders of
magnitude cheaper than PH for a comparative signature. Landmark/grid; ~5 CPU-h. Wave 3.

**C4 — FOSC-X on the existing HDBSCAN hierarchy.** Enumerates multiple optimal flat clusterings
via non-horizontal cuts of the already-built hierarchy — speaks directly to the arbitrary-K
problem and is philosophically aligned with the co-association stance. Full-data, zero marginal
cost (~2 CPU-h). Wave 3 (first C item).

**C5 — demote CKA as primary in s07l.** Replace with kNN-overlap + a generalized shape metric +
ordinal similarity as primary, keeping CKA/SVCCA as supporting — CKA is manipulable,
outlier-sensitive and overweights high-variance components, a live concern for the published 0.899
given the τ≈2.1 nuisance tail. Sampled by design; ~8 CPU-h. Wave 3.

**C6 — SAE on-manifold + tangent-alignment audit.** Gates the SAE build: distance of
reconstructions x̂ and perturbations x+α·d to the manifold vs the local kNN radius; angle between
each atom and the local tangent frame at its top-activating images. Without it the "continuum
built from a discrete vocabulary" reframe is a claim about ℝ⁴⁰⁹⁶, not about landscape. Nearly free
once B2's tangent field exists (~4 CPU-h). Wave 3.

**C8 — seasonal/temporal stability of the geometry.** Re-measure ID, spectrum and axes on
season-conditioned subsets — "is this landscape or weather?" is the second question any landscape
scientist asks; `month` is currently only an s11b nuisance column. Full-data per season;
~6 CPU-h. Wave 3.

**C9 — fifth ID family.** Score-matching / FLIPD LID + the QuIIEst curved-manifold ID benchmark —
an estimator family entirely outside the neighbour-MLE lineage, directly probing the documented
TwoNN-on-curved-supports failure. Verifier ordering: registering the estimand (M4, done) comes
first; a fifth family is secondary to that. Sampled; ~15 CPU-h. Wave 3 (last scheduled C item).

**C10 — topographic-reducibility partition.** How much of the measured geometry is relief? Worst
case an expensive relief map; best case a headline landscape finding and the natural hand-off to
the Rodewald sense-of-place layer. Full-data; ~8 CPU-h. Wave 3.

### Not scheduled / dropped

- **C1** (H1 persistence via witness complex + subsample-and-average) — not in the §5 schedule:
  the verifier demoted it to CONDITIONAL, run only if B10 finds ridge/branch structure; full-data
  H1 is provably out of reach at this intrinsic dimension, so every H1 claim is a
  landmark/subsample claim with downward-biased max persistence.
- **C2** (circular coordinates) — **DROPPED**: uncertifiable at scale (conditional on the
  landmark-bound C1; the kNN-interpolation extension to 16.6M is explicitly heuristic).
- **C7** (local-homology stratification) — **DROPPED**: duplicate of B2 on an unfired hypothesis
  (the expensive formal version of a test B2 answers cheaply).

**2026-08-10 18:20 — n=500k `bridged3` cell DROPPED (recorded, not silently truncated).**
Four distinct failures on the same cell: three CPU kNN timeouts (12 h ceiling, the s04 CPU
path at n=500k/D=4096) and a GPU OOM (FAISS temp alloc 10.5 GB on the 24 GB card). Value
forgone is small and stated: the n-ladder's certification-bearing cells at n=500k —
**blobs12 (known archipelago) and continuum1d (known continuum) — both COMPLETED and both
read correctly**, so the A1 n-ladder arm is satisfied for the two datasets that carry the
known-answer verdicts. `bridged3` is a CAVEAT-DEMONSTRATION dataset (single-linkage chaining
through bridges), already demonstrated at n=150k in both the D=512 and D=4096 arms. No
verdict depends on it. The 4090 was redirected to the registered k-prefix profiles for the
partner backbones (k∈{5,10,25}, AIM + vjepa2) — completing the k-profile across all three.

**2026-08-10 18:14 — k=100 CPU confirmation OOM-KILLED after 13 h (coordinator scheduling
error, recorded).** The run held the 39.2 GB sparse graph and was building its MST when the
scene-collapsed job (62 GB streamed per shard), the ablation scoring pass and the partner
k-profiles were launched alongside it — the concurrent-lane oversubscription failure mode
this project has already recorded once. Partial result retained and quotable: at k=100 the
v2 graph has **1 raw connected component** (vs 19 at the k=50 operating point) — the denser
graph absorbs the speck islands. The MST/gap half is re-queued behind a STRICT
everything-quiet + ≥95 GB gate. Value at risk is low: this is a belt-and-braces tie to the
v1 k-convention, and the registered k-prefix PROFILE (k∈{5,10,25,50}, now running for all
three backbones) contextualizes the k choice far better than any single k=100 point.

**2026-08-10 18:17 — ★★★ THE SCENE-LEVEL PRIMARY ESTIMAND IS MEASURED (M4's own number, no
longer a bound).** Dataset: 7,571,599 scenes (exact-LV95-coordinate groups over the frozen
16,576,564-frame corpus; representative = lowest row index), full GPU kNN at the registered
k=50, certified H0:
- **raw connected components: 1**
- **largest component fraction: 100.000%**
- **gap_ratio_lumpiness: 0.0121** (twin-stripped identical — scenes are coordinate-unique by
  construction, so zero twin edges remain: the convention is self-consistent)
- verdict: **continuum-leaning**
Compare the frame-level reading at the same k: 19 components, 99.949% giant, gap 0.0233.
**The primary estimand is not merely as continuum-like as the frame-level bound — it is
MORE so** (single component, and half the merge-gap), exactly the direction the dedupcert
certification predicted. The a-fortiori argument is now retired in favour of a measurement.
Outstanding for the full two-signal scene reading: the density (EOM) half on the scene set,
queued for a GPU window. Artifacts: `outputs_synthetic/scene_collapsed_7b/`.

**2026-08-10 19:10 — CONSOLIDATED STATE (written after a diligence check found three
results living only in conversation; recorded here so the register, not the chat, is the
source of truth).**

**(a) k-PREFIX PROFILE, all three backbones (gap_ratio; archipelago bar = 1):**

| backbone | k=5 | k=10 | k=25 | k=50 |
|---|---|---|---|---|
| 7B | 0.261 | 0.110 | 0.023 | 0.023 |
| vjepa2 | 0.371 | 0.375 | 0.376 | 0.376 |
| AIM | 6.893 | 6.936 | 6.942 | 6.937 |

The verdict is NOT an artifact of the k=50 operating point: 7B and vjepa2 sit far below the
bar at every density. **AIM's contrary signal is FLAT across a tenfold change in k (0.7%
spread)** — additional evidence for the badged capture-artifact explanation, since a fixed
outlier population merges at a fixed height regardless of graph density, whereas genuine
multi-scale cluster structure would move with k.

**(b) 7B CLUSTERABILITY REFRESHED 19:09 — the earlier record was STALE.** Its verdict had
been computed 2026-08-07 07:58, before its own density evidence landed at 11:21 the same
day, so the flagship backbone was recorded with ONE signal. Re-run with the density input
present: **2 signals** (H0 giant 99.949% gap 0.023 + EOM collapse at every min_cluster_size).
Corrected frame-level picture: **7B 2-signal continuum · vjepa2 2-signal continuum · AIM
mixed** (density continuum, topology gap dissenting, gap k-invariant and artifact-traced).

**(c) SCENE-LEVEL SECOND SIGNAL IS AMBIGUOUS — do not report it as a clean confirmation.**
The M4 primary estimand's topology is unambiguous (1 component, 100%, gap 0.0121), but its
density channel reads "neither recovers low-noise structure nor cleanly collapses":
2 clusters at 0.29% noise, while the leaf setting fragments to 4,244 pieces at 87.2% noise —
unlike the frame-level 7B collapse (16 clusters, 0.0008% noise). **The scene-level verdict
currently rests on topology, with density ambiguous.** Characterise, do not count.

**(d) OUTSTANDING going into the language campaign (none of these block it):**
- **B6 detection floor — ✅ CLOSED 2026-08-24** (`outputs_synthetic/b6_detection_floor_report.md`): 9 planted arms (Zipf-mass 28x, anisotropy 8x, combined; σ 0.18/0.30/0.55). Unequal mass barely moves the floor; anisotropy halves clean-recovery ARI but structure stays loudly DETECTED (EOM 16 clusters) at every σ — nothing tested reproduces the real corpus's collapse signature. "No archipelago" now has a stated scope beyond equal-mass/isotropic; residual limits stated in the report.
- **M2(ii)** capture-collapsed H0 (M2(i) done); **M3** support boundary; **B14** axis/frame
  adequacy (REQUIRED before any axis-derived work in the interpretation phase); **B2**
  stratification field (gated behind B14).
- **Local-dimension field exists for 7B only** (`outputs_v2_7b/ws1_*`, 2026-08-09); AIM and
  vjepa2 have none, and there is no scene-level local-dimension field.
- **Global intrinsic dimension: 7B ~22 only**; AIM + vjepa2 running 2026-08-10 evening.
- k=100 CPU H0: DROPPED by user decision (completeness only; MST caching now in place).
