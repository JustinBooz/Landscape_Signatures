> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 design — manifold charting: a local-chart decomposition as the candidate Q3 construct form

**Status: DESIGN (tranche-1 authorship, 2026-07-31; user-decided IN SCOPE — `ANALYSIS_REFRAME.md`
§5.4: "designed first (validation battery + cross-model tying defined before fitting), then fit
after the core geometry measurements exist to validate it against").** The charting is **a model
of the manifold and is always presented as such**; the Q2 measurement layer is its ground truth.
Fit slot: mid-Aug, after WSF phase-3 rigor outputs land (`ANALYSIS_REFRAME.md` §6).

---

## 1. Why an atlas of local charts is the candidate construct form

The Q3 construct must be *"a generalizable characterization that survives all three models"* —
today's best candidate is the consensus-axes frame (one global linear ruler). But the WS1 verdict
(`embedding_structure_experiment.md` §9) says a single global frame structurally under-describes
the object:

- **Adaptive dimensionality (H1 supported):** how many axes a place needs is a place-specific
  property (municipality local ID ~6–20; the "dial").
- **Frames rotate rather than nest (H2 answered: no):** Horn-corrected shared dims 0 at every
  chain; parent↔child principal angles ≈20–38°. Each locality carries its own locally-adapted
  tangent frame.
- **Continuum, not archipelago:** no gaps to cut at; any partition is a convention.

That is, verbatim, the mathematical definition of a manifold that needs an **atlas**: overlapping
**local charts**, each with its own (low, locally-adaptive) dimension and its own frame, glued by
transition maps on the overlaps. Charting makes the WS1 finding *constructive*: instead of "frames
rotate" as a negative result about nesting, the construct becomes the explicit set of local frames
plus how they rotate into one another. It is the principled generalization of the consensus axes
(one chart, global) to the locally-adapted regime the measurements demand — and WS1 §8 already
hands the same object to the bidirectional model as the "adaptive-latent" target, so a validated
atlas has a second consumer for free.

**Standing epistemic contract (repeated wherever the atlas is reported):** the measurements (Q2)
are what is *true* about the embeddings; the atlas is a *compression of them into a usable form*.
Chart boundaries and chart count are modeling conventions on a continuum — never "discovered
regions", exactly as K=48 archetypes are a documented granularity convention. If the atlas fails
validation (§9), the construct falls back to Q2 + consensus axes (§11) with nothing lost.

## 2. Ground truth: the Q2 measurement layer

The charting is validated against — and must never be allowed to redefine — these measured fields:

| measurement | source | role for charting |
|---|---|---|
| local intrinsic dimension (per-unit, h3 ladder; bias-robust anchors) | s19/s19x, s07j, s07m | per-chart dim target |
| local PCA frames + principal angles (rotation structure) | s17–s19 (WS1) | chart-frame target |
| graph geodesics vs ambient; distortion fields | **s07n** (tranche-1, new) | within/cross-chart metric fidelity |
| curvature (only if battery-certified on known-curvature surfaces) | **s07o** (tranche-1, cert-gated) | where linear charts must fail |
| gradient / perceptual-edge field | s16 | transition-zone location |
| H0 topology + clusterability verdicts | s07i, s07g | global-shape consistency |
| cross-model geometry concordance machinery | s07l | reused per matched chart (§6) |

## 3. Candidate parametrizations and recommendation

**(a) Landmark-anchored charts (deterministic local tangent PCA).** Landmarks by farthest-point /
k-medoid sampling on a stratified dedup-collapsed sample; each chart = a landmark's kNN
neighborhood with a local PCA frame at measured local rank; membership by nearest-landmark
(soft: kernel over landmark distance). No training, no seeds beyond the landmark draw,
deterministic, directly auditable, and nearly a re-organization of the Q2 measurements
themselves. **No global alignment step** (LTSA-style global eigen-embedding at ~20M rows is both
infeasible and unnecessary — the construct needs charts + transition maps, not one global
coordinate system).

**(b) Mixture of local linear charts (MPPCA-style soft mixture).** M charts, each an affine map
to a d_m-dimensional local coordinate space, soft responsibilities, EM. Fitted (not just
anchored), gives calibrated soft membership — the only form that *represents* transitions the way
s09c does (a 0.5/0.5 point is a measured transition, not an error). Full-data EM is proven
in-house (s09c mixture EM runs full-data on the 5090 in torch; `rigor.py` owns tested E/M
primitives). Auditable: every chart is a linear object with a spectrum.

**(c) Chart VAE (nonlinear charts / chart autoencoders).** Handles curvature inside a chart, but:
training instability, seed variance, opaque failure modes, and validation must go through the
decoder — a poor fit to this project's certifiable-instrument ethos. The WS1 curvature story also
does not yet justify it: the linear-vs-nonlinear gap is a *measured per-area index*, so we can
check first whether linear charts under-fit, instead of assuming they do.

**Recommendation — staged, mirroring the MDN→flow-matching escalation pattern (overview §6.2):**

1. **Tier-A baseline: landmark-anchored charts** — fit first, cheap, measurement-adjacent; it is
   the floor every fitted model must beat and the sanity anchor if EM misbehaves.
2. **Tier-B model of record: MPPCA-style soft mixture of local linear charts**, initialized from
   Tier-A landmarks, per-chart dim initialized from the measured local-ID field (§4). This is the
   registered atlas *if it passes §9*.
3. **Tier-C escalation only: chart-VAE**, admissible only where the validated per-chart linear
   residual demonstrably exceeds what the measured curvature index predicts linear charts can
   achieve — i.e., escalation is *triggered by a Q2 measurement*, never by taste.

## 4. Fitting design (per backbone)

- **Space:** the raw native tag (`native4096` 7B/AIM, `native1664` V-JEPA2), L2-normed fp16 mmap;
  never a DR representation. Content-gated, dedup-collapsed rows for fitting; full-corpus scoring.
- **Responsibility conditioning (the s09c lesson):** raw-4096 Gaussian responsibilities saturate
  (assignment entropy ~0.005 bits — a high-D artifact). Registered mitigations: per-chart variance
  floors + temperature-calibrated responsibilities (calibration target: the soft-membership
  entropy field must be *usable*, and its high-entropy set must be non-degenerate), with the
  option to evaluate responsibilities in a global rank-r *measurement* frame (the WS1 ruler —
  explicitly a ruler, not a representation; atoms/frames still live in raw space).
- **Chart count M is a dial:** sweep M ∈ {64, 128, 256, 512} with a pre-stated held-out
  reconstruction knee rule (the archetype-K-sweep protocol verbatim). The expectation, stated in
  advance: **no natural M** (continuum). M of record is then a documented convention chosen at the
  smallest M passing §9 — and is reported as a convention, never a finding.
- **Per-chart dimension d_m:** initialized from the measured local-ID field at the chart's
  spatial/embedding support (matched-n convention; bias-robust anchor scaling per s07m), refined
  by per-chart Marchenko–Pastur noise-edge cut. d_m is where "adaptive dimensionality" becomes a
  *parameter*, closing the loop with H1.
- **Transition maps:** for every overlapping chart pair (shared soft mass above a floor), the
  affine map between their local coordinates on the overlap, with residual recorded. The atlas
  artifact = {charts (anchor, frame, d_m, spectrum), responsibilities (CSR), transition graph
  (edges + maps + residuals)}.
- **Seeds:** ≥3 EM seeds; cross-seed chart matching (greedy/LAP on responsibility co-occupancy)
  gives the within-model stability ceiling used throughout §6.
- Never touches the canonical clustering; standalone module; no N×N anywhere (responsibilities
  are N×M streamed in blocks; overlaps via sampled pairs).

## 5. Validation against Q2 (the measurements are ground truth)

Registered checks, each a *model-vs-measurement* comparison, computed on held-out spatial blocks:

1. **Dim fidelity:** per-chart d_m vs the measured local-ID field over the chart's support —
   rank correlation + calibration slope, at matched n.
2. **Frame fidelity:** chart frames vs WS1 per-unit local PCA frames (principal angles vs the
   analytic + spatial-shuffle nulls); crucially the atlas must reproduce the measured
   **rotation** structure — inter-chart principal-angle distribution ≈ the measured parent/child
   & neighbor-unit angle distribution (≈20–38°), not ≈0 (that would mean the atlas collapsed to
   a global frame) and not null-level (uncoupled charts).
3. **Metric/geodesic fidelity (s07n):** within-chart Euclidean distance vs graph geodesic on
   sampled pairs (distortion within charts must be small); chart-path length (hopping through
   transition maps) vs graph geodesic on sampled cross-chart pairs; the s07n distortion field
   should be *low inside charts, high across chart boundaries*.
4. **Curvature consistency (s07o, only if certified):** per-chart linear residual co-locates with
   the measured curvature index; no real-data curvature claim is made if s07o fails its battery.
5. **Transition-zone consistency:** the responsibility-entropy field vs the s16 gradient/edge
   field (rank correlation on the shared spatial support) — transitions where transitions are
   measured.
6. **Reconstruction earn-back:** held-out reconstruction error must beat a **parameter-matched
   global PCA** (same total parameter count) by a pre-registered margin — otherwise the atlas is
   not earning its locality and the construct stays with the global consensus axes.
7. **Topology consistency:** the chart-overlap graph must be connected in the way H0 says the
   data is (one dominant component, no fake islands).

## 6. Cross-model tying — what "survives all three models" means operationally

Fit **per backbone independently** (each in its own space, own d_m profile), then align through
the shared corpus — never by comparing weight spaces:

1. **Correspondence:** exact `image_uid` key joins across backbones (v2 contract; the v1
   positional rowmap is forbidden). Twin rows masked per the s07j/s07l convention.
2. **Chart matching:** charts matched across backbones by responsibility-weighted co-occupancy
   (soft Jaccard) on the shared corpus; mutual-best + sparse LAP; **null** = spatial-block
   permutation of one side's assignments; **ceiling** = within-backbone cross-seed matching.
3. **Within-chart geometry concordance (the real test):** for each matched chart pair, run the
   s07l machinery *restricted to the chart's shared rows* — debiased CKA / SVCCA / Procrustes on
   chart-local coordinates, kNN-overlap within the chart — each vs its permutation null and the
   within-model ceiling. Matched charts must agree on the local geometry, not merely on which
   images they claim.
4. **Transition-structure agreement:** edge-weight correlation between the two backbones'
   chart-overlap graphs (through the chart matching), vs a degree-preserving null — do the
   atlases agree on *how the charts glue*, which is the part of the construct a partition can't
   even express.
5. **Registered operational definition — a consensus chart:** matched 7B↔V-JEPA2 (the
   cross-family confirm pair) above null at FDR q<0.01, with within-chart geometry concordance
   ≥ a pre-registered fraction of the within-model ceiling, stable across seeds on both sides.
   **The consensus atlas** = the consensus charts + the agreed part of the transition graph +
   per-chart stability bounds. **This object is the candidate Q3 construct.**
6. **AIM is one-directional** (D17; s07l `ONE_DIRECTIONAL_VARIANTS`): AIM chart matches are
   annotations that may falsify (e.g., a "consensus" chart whose AIM counterpart is a pure
   capture-source chart forces re-inspection) but can never upgrade a chart to consensus.
7. **Model-specific residue:** charts (or chart dims) with no cross-family partner at adequate
   power are quarantined and *reported* as representation artifact — the Q3 contract's other
   half. Power is quantified (small/rare charts get an MDE-style floor, not a verdict).
8. **Reporting symmetry with s07l:** the four-quadrant logic carries over — high within-chart
   geometry agreement with low chart-assignment agreement still means "same manifold, different
   conventions of cutting", and is reported as such, not as model-specificity.

## 7. Q4 attachment — human-perceptible qualities on chart coordinates

Chart-local coordinates are the substrate qualities attach to:

- **Per-chart probes:** the three grounding legs (VLM concepts A/B; Leg-C vocabulary-probe
  scores; SAE atoms from `design_sae_crossmodel.md`) + LABES/STL/geodata are regressed onto
  chart-local coordinates. A quality *attaches* to a chart direction if the probe generalizes
  across a buffered spatial split AND survives transport through the §6 correspondence onto the
  matched chart of the other confirm backbone.
- **Naming protocol:** identical discipline to the SAE doc §7 — QC-gated montages (chart cores +
  along-chart-direction strips), probe terms first, VLM at naming only, provenance recorded,
  charts cited by ID + exemplars (names are annotations; the Plate-I axis-number rule).
- **Consensus-axes cross-walk:** each registered atlas axis is decomposed over the charts (which
  charts carry which axes, at what angle) — the legibility bridge between the old construct form
  and the new one.
- **Leakage note:** all of this is read-only interpretation on frozen embeddings — none of it
  conditions any served image→location path (the §6.4 contract is untouched); if the atlas later
  parameterizes the bidirectional model's adaptive latent, geo/LABES stay on the
  location→signature side.

## 8. Compute budget (single 5090, one GPU job at a time)

- **Tier-A landmarks:** stratified sample → FPS/k-medoid (CPU/GPU minutes); per-landmark local
  PCA streaming over the mmap — hours, CPU-tolerable.
- **Tier-B EM:** responsibilities N×M in blocks (21M × 512 fp16 ≈ 21 GB streamed, never resident);
  per-iteration cost ≈ a few N×M×d̄ matmuls — the s09c precedent says full-data EM at this scale
  is GPU-hours. With M-sweep × 3 seeds × 3 backbones: **≈ 2–3 GPU-days**, serialized behind the
  WSF schedule via `systemd-run --user -p ManagedOOMPreference=avoid`, niced, thread-capped.
- **Validation + tying:** streaming/sampled (s07l-style), CPU-heavy but bounded; runs beside GPU
  lanes. No stage may require the graphs deleted by the orchestrator (consume s04 kNN artifacts,
  not s05 graph .npz).

## 9. Registered acceptance criteria (fixed before fitting; exact numbers frozen in the prereg
amendment, not invented at analysis time)

The atlas is **presented as the construct's form only if ALL pass** on the held-out spatial split:

- A1 dim fidelity: per-chart d_m vs measured local ID, rank-corr ≥ threshold at matched n.
- A2 frame fidelity: inter-chart angle distribution consistent with the measured rotation
  structure (two-sided: rejects both global-frame collapse and null-level decoupling).
- A3 geodesic fidelity: within-chart distortion ≤ threshold; boundary/interior distortion
  contrast in the measured direction.
- A4 earn-back: beats parameter-matched global PCA on held-out reconstruction by the registered
  margin.
- A5 stability: cross-seed matched-chart fraction ≥ threshold (else the atlas is EM noise).
- A6 battery certification (§10) passed — no certification, no real-data verdicts.

Consensus-chart *fractions* (how much of the atlas survives cross-model) are **characterized, not
gated** — the fraction is the finding, whatever it is; A1–A6 gate only whether the atlas is a
faithful model at all. (The characterize-don't-gate rule applies to results; model validation is
what gating is for.)

## 10. Synthetic certification battery (verdict-refusal, `synthetic_validation.py` pattern)

CPU-only, small, isolated under `outputs_synthetic/`, marker e.g. `CHARTING_BATTERY_CERTIFIED.marker`;
the module refuses A1–A6 evaluation and all §6 verdicts until it exists:

- **Known-atlas surfaces:** swiss-roll / sphere-patch / varying-dimension composites (a 3-d region
  grafted to an 8-d region through a neck) with known charts, dims, frames, geodesics — recovery
  of d_m profile, frame angles, transition structure against known answers.
- **Continuum control:** a single smooth manifold with *no* natural chart count — the M-sweep
  knee rule must stay quiet (no fake "natural M"), mirroring the V2-gap certification ethos.
- **Nuisance-tail robustness:** planted atlas + the 7B-spectrum-matched nuisance tail (reuse
  `outputs/spectrum_7b_sample_eigs.npy` machinery) — charts must recover signal-space structure
  at the real τ.
- **Cross-model known answer:** two views (random rotations + noise + view-private dims) of the
  same planted atlas — §6 tying must recover the planted chart correspondence; independent-atlas
  negative control must report null-level consensus (calibrates FDR).
- **Saturation probe:** high-D responsibility saturation reproduced synthetically; the §4
  calibration mitigations must demonstrably restore a usable entropy field.

## 11. Failure modes and the honest fallback

| failure | answer |
|---|---|
| charts reified as "regions/types" | §1 contract + fixed reporting language; boundaries are conventions on a continuum |
| M presented as a discovery | pre-stated sweep + expectation of no natural M; M of record = documented convention |
| EM degeneracy (empty charts, saturation) | variance floors, temperature calibration, Tier-A fallback init, battery saturation probe |
| nuisance charts (provider/season) | per-chart nuisance panel (s11b list), badges; AIM falsifier annotation |
| coverage-driven charts (Mapillary density, not landscape) | chart support vs coverage-prior comparison (the §6.3 ethos); charts must not simply tile sampling density |
| twin inflation of matching | dedup-collapsed fit/score corpora + twin masks |
| seed instability read as model-specificity | seed ceilings normalize every cross-model number |
| linear charts under-fit curvature | measured curvature triggers Tier-C escalation; never assumed |
| i.i.d. eval leakage | buffered spatial-block splits everywhere |
| validation circularity | Q2 measurements are computed by the registered rigor steps, independent of the atlas; the atlas never feeds back into them |

**The honest fallback, stated in advance:** if A1–A6 fail (or certification fails), the atlas is
reported as a negative modeling result and **the Q3 construct remains the Q2 measurement layer +
the consensus axes with their stability bounds** — which is a complete, defensible construct on
its own. Charting is an attempt to give the construct a better *form*; the program does not
depend on the attempt succeeding.

## 12. Module contract and integration

- **Module:** `graph_pipeline/interrogation/charting.py` (fits the interrogation family: shared
  hardened `io.py`, per-variant dirs, `active_reduction_tag()`, standalone, never in
  `run_pipeline.STEPS`, canonical clustering untouched).
- **CLI:** `landmarks` / `fit` / `validate` / `tie` / `qualities` / `battery` / `selftest` —
  checkpoint-driven, resumable, idempotent, fail-loud; `--selftest` CPU-only synthetic end-to-end
  (no GPU, no network, no real artifacts); `validate`/`tie` refuse without the certification
  marker AND without the Q2 artifacts they score against (missing ground truth = hard exit, not a
  skipped check).
- **Orchestrator (proposed amendment for the integrator; this doc edits nothing):** joins the
  `_run_wsf_v2.sh` phase-6 Tier-2 tail behind an env knob (e.g. `WSF_RUN_CHARTING=1`), sequenced
  after s07n(/s07o) and the phase-3/4 outputs it validates against, per-backbone `fit` then a
  hub-level `tie`; artifact-gated like the sae/ivica hooks
  (`$HUB/interrogation/charting_${TAG}_m*_summary.json`, `charting_consensus_summary.json`).
- **Consumers:** Q3 construct report (with the SAE T1 features and consensus axes); Q4
  naming/grounding path; the bidirectional model's adaptive-latent redesign (WS1 §8) as a later,
  separate work item.

## Open questions (resolve at build)

1. Responsibility space: raw-native with floors+temperature vs the global rank-r ruler frame —
   the battery's saturation probe should decide; registered default is raw-with-calibration,
   ruler-frame as the documented alternative arm.
2. Spherical geometry: embeddings are L2-normed — fit charts with vMF-flavored responsibilities
   (`rigor.py` has the E/M) vs Gaussian-on-the-sphere-tangent; leaning tangent-Gaussian for
   chart-coordinate interpretability, vMF arm as a robustness check.
3. Whether Tier-A landmark charts alone could BE the model of record if Tier-B fails A5
   (stability) but Tier-A passes A1–A4 — plausible and cheaper; keep it admissible.
4. Chart granularity for Q4 attachment: qualities on per-chart directions vs on transition-graph
   edges (some perceptible qualities may live in the *glue*, e.g. Röstigraben-like transitions).
5. Exact threshold numbers for A1–A6 and the consensus-chart definition: frozen in
   `PREREG_AMENDMENTS_DRAFTS.md` before any fit, with the Q2 distributions (once landed) used
   only to set *scales*, never to peek at outcomes.
