# v2 design — SAE feature discovery with cross-backbone matching (Q3 construct instrument)

**Status: DESIGN (tranche-1 authorship, 2026-07-31; ANALYSIS_REFRAME §6 slot "design docs → build",
fit mid-Aug on v2 corrected embeddings).** Expands `INTERROGATION_METHODS.md` Tier-2 §5 (`sae.py`)
into a buildable spec, per the user-accepted decision (`ANALYSIS_REFRAME.md` §5.2): Leg C is staged
**probes → SAE → (bridge optional)**, and the SAE stage carries the distinguishing requirement —
**cross-backbone feature matching** — that makes it a **Q3 construct instrument**, not just an
interpretability layer. Nothing here trains on v1 vectors (the one hard rule: a vocabulary learned
on distorted embeddings would bake the axis-01 vortex + source artifacts into the atoms).

---

## 1. Role in the program

Three distinct jobs, one instrument:

1. **Q3 construct evidence.** The prize question is whether a *generalizable characterization
   survives all three models*. The axis atlas answers it with ~32 global linear directions; the SAE
   answers it at a much finer granularity: does a **discrete, stable concept vocabulary** (thousands
   of atoms) emerge in DINOv3-7B, and does the *same* vocabulary emerge — up to activation-level
   correspondence — in V-JEPA2 (different SSL family)? Matched features are candidate *real*
   structure; unmatched-but-stable features are **model-specific residue, explicitly quarantined**.
2. **Leg C stage 2.** A concept channel independent of generative captioning (the three-legged
   grounding, `ANALYSIS_REFRAME.md` §3). Independence lives in **discovery** — atoms are found with
   zero language supervision; VLMs enter at **naming only** (§7), and every name carries provenance.
3. **The continuum-compatible vocabulary reframe.** Reporting language is fixed in advance: the SAE
   does NOT rediscover clusters. The registered finding it can support is *"a continuum built from a
   discrete, stable concept vocabulary that mixes continuously"* — atoms are directions/factors, and
   per-image codes are mixtures. An SAE atom is never called a "type" or a "signature" on its own.

## 2. Inputs and levels

| level | data | rows/tokens | dim | coverage |
|---|---|---|---|---|
| **CLS (scene)** | L2-normed fp16 mmaps per backbone | ~19–21M gated rows | 7B 4096 · AIM 4096 · V-JEPA2 1664 | full corpus |
| **patch, Layer A (region)** | `.patch16x256.pt` sidecars — 16 region tokens, pinned random projection `patch_projection_d4096_k256_seed0.npz` (sha1-gated) | ~16× corpus ≈ 320M tokens | 256 (projected) | full corpus |
| **patch, Layer B (full grid)** | ~200k-image stratified full-token sample | ~200k × grid ≈ 2–3×10⁸ tokens | native (4096/1664) | sample only |

- **Corpus contract:** content-gated rows only (`landscape_score` primary cut, pre-registered);
  **dedup-collapsed** for training and scoring (one frame per phash scene group — twins inflate
  feature frequency and cross-model agreement, the s07j/s07l lesson); joins by **`image_uid`**
  (v2 has no positional identity; the v1 rowmap is FORBIDDEN on v2 rows).
- **Two patch designs, bridged.** The reference patch dictionary trains on **Layer-B RAW tokens**
  (full native dim — no projection artifacts in the atoms; 2×10⁸ tokens is ample). A second,
  cheap **projected-space SAE** trains on Layer-A 256-D region tokens to give *corpus-wide*
  per-region feature fields (webapp maps). The bridge: for Layer-B images, region-pool the raw
  grid and push through the pinned projection → Layer-A-equivalent tokens; both SAEs score the
  same tokens; features are matched raw↔projected by the §6 machinery. Projected atoms that have
  no raw partner are *projection artifacts* and are badged as such.
- CLS is the primary Q3 instrument (the construct is scene-level); patch SAEs serve Leg-C
  localization + the eventual WS3d-style causal checks, and are allowed to lag CLS.

## 3. Architecture and sparsity

**Primary: TopK SAE** (per backbone, per level).
`z = TopK(W_e (x − b_pre), k)`, `x̂ = W_d z + b_pre`, decoder columns unit-norm, untied weights,
MSE objective. Justification:

- **No L1 shrinkage bias** and no λ tuning — k *is* the sparsity contract, directly comparable
  across backbones with different native dims and activation scales (essential for §6: matched
  sparsity regimes, or matching statistics are confounded by sparsity mismatch).
- Deterministic active-set semantics make the synthetic battery (§8) crisp: recovery is measured
  against a known k_true.
- JumpReLU is the fallback if TopK's fixed-k proves wrong for heavy-tailed scene complexity
  (some scenes genuinely need more concepts — the WS1 adaptive-dim "dial"); record the swap as an
  amendment, don't run both silently.

**Two registered add-ons, both optional-but-designed-in:**

- **Matryoshka ordering** (nested prefix losses at m ∈ {512, 2048, dict}): gives a coarse→fine
  vocabulary consistent with the archetype nesting result (growing K refines, never reshuffles) and
  lets the cross-model match be read at multiple granularities. Cheap; on by default.
- **Archetypal (RA-SAE) decoder constraint** (atoms as convex combinations of data points) as a
  *comparison arm only* — it generalizes the project's own AA layer and is markedly seed-stable,
  but constrains atoms to the data hull; run one RA arm per backbone to quantify how much of the
  TopK dictionary is hull-expressible. Never the primary (the constraint is a modeling choice the
  battery can't fully separate from the data).

**Grid (registered before fitting; AMENDED 2026-08-15, user: meet the interpretability-lab
minimum):** dict ∈ {16384, 32768}; k ∈ {32, 64}; seeds ∈ {0,1,2}; CLS level on all three
backbones; **PRIMARY = 32768 (8× on 4096-d — the 2026 vision-SAE standard configuration;
k=64 is the field's companion default)**; plus a **32× anchor arm** (dict 131072, 7B only,
seed 0 — the LLM-lab baseline scale; ~13 GB optimizer state, single-5090 feasible). The
original {4096} rung is dropped (below current practice); expansion is still quoted as
dict/dim per backbone — matched *dict size*, not matched expansion, because the match
target (§6) is the shared corpus, not the model's own width. **Dict size remains a dial,
not a discovery** — the literature's own spread (1× interpretable in domain vision work,
32× lab baseline) is the evidence; no "natural dictionary size" claim without a pre-stated
knee rule of archetype-K-sweep strength. Budget grows to ~3–6 GPU-days.

## 4. Training data sampling and compute budget (single 5090)

- **Sampling:** seeded, stratified **source × 5 km-block** (the `make_patch_sample_list.py`
  pattern), dedup-collapsed, content-gated. CLS trains on the full gated corpus via shuffled
  block-streaming from the mmap (172 GB for 4096-D — random-access NVMe is the bottleneck, not
  FLOPs; stream shard-shuffled blocks, shuffle within a RAM buffer). Held-out **spatial-block
  eval split** (reuse the bidir buffered `spatial_block` machinery) for all reconstruction/probe
  numbers — i.i.d. held-out rows are leaky under spatial autocorrelation.
- **Budget arithmetic:** a 4096→16384 TopK SAE step at batch 8192 is ~6–7 TFLOP fwd+bwd — well
  under a second on the 5090; ~2.5k steps/epoch over 21M rows ⇒ minutes-to-tens-of-minutes per
  epoch, I/O-permitting. Optimizer state for the 16k dict ≈ 4–5 GB VRAM; trivially fits.
  **Whole registered grid ≈ 2–4 GPU-days** (3 backbones × 4 configs × 3 seeds CLS, + Layer-B raw
  patch SAE on the anchor backbone, + one RA arm, + scoring passes). Runs **one GPU job at a
  time** (F9 lesson), niced, via `systemd-run --user -p ManagedOOMPreference=avoid`, serialized
  behind the WSF phase schedule — never concurrent with extraction or clustering lanes.
- Scoring passes (§5–§6) are streaming matmul + sparse writes; CPU-tolerable, GPU-cheap.

## 5. Scoring and per-feature statistics

One `score` stage per fitted SAE emits, per feature: activation frequency, mean/max activation,
dead flag (freq < 1e-6 of scored rows), **CSR codes** for the corpus (`[N×dict]`, the reduction-
tag-style artifact of `INTERROGATION_METHODS.md`), plus a per-feature nuisance panel: correlation
of activation with provider/source, month, UGC flag, and the s11b nuisance list. Features whose
top correlate is a capture variable are badged `nuisance_suspect` — **badged, never deleted**
(the QC contract). Per-feature LABES/geodata/STL enrichment tables feed naming (§7).

## 6. Cross-backbone feature matching — the distinguishing requirement

Features of different backbones live in incomparable weight spaces (4096 vs 1664, arbitrary
rotations); the only common ground is **behavior on the shared corpus**. All matching therefore
happens in activation space:

1. **Shared scoring corpus S:** one fixed, seeded, spatially-stratified, dedup-collapsed,
   content-gated sample, |S| ≈ 1M, identical `image_uid` set for every backbone (exact key join —
   no hub, no rowmap). Twin rows masked per the s07j/s07l convention.
2. **Activation matrices:** `A_v ∈ R^{|S|×dict}` per backbone (sparse, standardized per feature).
   Cross-backbone similarity `C = corr(A_a, A_b)` computed as a dict×dict sparse matmul —
   dict×dict (≤16k²) is permitted; the no-N×N rule concerns row space and is never violated.
3. **Matching:** mutual-best-match first; then optimal assignment restricted to the top-64
   candidate edges per feature (sparse LAP / min-cost flow — full dense Hungarian at 16k×16k is
   O(n³) and is *not* attempted; this restriction is registered, and the mutual-best tier is
   reported separately so the LAP step can't manufacture matches).
4. **Null (chance-aware, spatial):** row permutations of one activation matrix by **spatial-block
   shuffle** (block-level permutation, not i.i.d. — spatial autocorrelation inflates naive nulls;
   same ethos as the CAV torus-shift plan) → per-feature null max-corr distribution → matches
   declared at FDR q<0.01 via `rigor.benjamini_hochberg`.
5. **Ceiling (the s07l ethos):** within-backbone **across-seed** matching under the identical
   protocol = the attainable ceiling given SAE stochasticity. Cross-backbone matched fraction is
   always reported *relative to* the seed ceiling, never as a raw percentage.
6. **Frequency-stratified reporting:** matching power collapses for rare features; report matched
   fraction per activation-frequency decile with an MDE-style floor (a rare feature that fails to
   match is "underpowered", not "model-specific").
7. **Seed-stability prerequisite:** a feature enters cross-backbone matching only if it is
   seed-stable within its own backbone (max cross-seed corr above the same null machinery).
   Unstable features are SAE noise, tier T3, excluded from all construct claims.

**Consensus tiers (registered semantics):**

- **T1 consensus feature:** seed-stable in both 7B and V-JEPA2 AND matched 7B↔V-JEPA2 above null.
  These are the Q3 construct candidates.
- **T2 model-specific residue:** seed-stable in one backbone, no cross-family partner at adequate
  power. Explicitly quarantined and *reported* — representation artifact until shown otherwise.
- **T3 noise:** not seed-stable.
- **AIM is one-directional** (D17 / `PREREG_AMENDMENTS` #4, mirrored in s07l's
  `ONE_DIRECTIONAL_VARIANTS`): an AIM match can never upgrade a feature's tier (AIM agreement may
  falsify, not confirm, generality). AIM match flags are carried as annotations; a T1 feature
  whose AIM analog is demonstrably a capture artifact triggers re-inspection of the pair.

**The extension-vs-intension caveat (named, load-bearing):** activation correlation certifies
shared *extension* (the same images fire), not shared *intension* (the same visual cause). Two
different concepts that co-occur geographically will correlate. Mitigation is registered:
(a) matched pairs are additionally scored on **within-region partial correlation** (spatial-block
fixed effects removed — does the pair still co-fire within 5 km blocks?); (b) patch-level
co-localization for pairs that exist at both levels (do they fire on the same *regions*?);
(c) the eventual WS3d-style causal ablation is the ceiling check, out of scope here but the
integration point is kept (atoms have decoder directions = ready-made steering/ablation targets).

## 7. The naming stage (VLM at naming ONLY)

Discovery is language-free; names are added afterward, with provenance, in this order:

1. **QC-gated sampling.** Atom top-activation bands are constructed extremes — exactly the sample
   kind the F10 forensics showed concentrates capture artifacts. The QC instrument
   (`qc_archetype_images.py` semantics: probe-calibrated detectors, precision-first thresholds,
   exclusion only at sampling, badge-never-filter) gates every montage; whiteout/dark-forest
   guard-negative discipline applies.
2. **Montages:** top-K activating frames + a random-positive band + a **minimal-pair strip**
   (matched-context low-activation frames) per atom. Montage-first: look before naming.
3. **Indicator-channel evidence (VLM-independent; REWRITTEN 2026-08-05 per `LEGC_DESIGN.md`
   stage 3):** the retired term-vocabulary probes no longer exist — the language-free evidence
   attached to an atom is its stage-3.1 DIRECT-TARGET associations (survey/physical targets at
   their own unit of analysis, power-gated) with `provenance=indicator-channel`, plus the
   per-atom LABES/geodata/STL enrichment. No term list is ever generated from probes.
4. **VLM naming (allowed here, and only here):** the two refreshed VLMs caption the QC-cleaned
   montage samples; `pole_terms.py`-style contrastive distillation (atom-positives vs matched
   negatives, min-z cross-VLM consensus) yields `provenance=vlm` terms — extraction, consensus,
   and collapse per the CERTIFIED chain of `LEGC_DESIGN.md` §A4–A6 (battery marker required). **Cross-leg disagreement
   (probe terms vs VLM terms) is an artifact alarm and a finding**, per the QC memory.
5. **Reference discipline:** atoms are cited by **ID + exemplars**; names are annotations with
   provenance and uncertainty, mirroring the Plate-I axis-number rule — a name never becomes the
   atom's identity in any registered table.
6. **Name verification (ADDED 2026-08-14 per `LEGC_DESIGN.md` §A1):** every `provenance=vlm`
   name is detection-scored — a roster rater sees the name only and classifies held-out
   top-band positives vs matched-context negatives; verified = exceeds the decile-matched
   decoy-name null (95th quantile). Badges `name_verified`/`name_unverified`; never filtered.
   Battery precondition: the planted-name check. Full spec in LEGC_DESIGN §A1.

## 8. Validation battery — synthetic planted-feature certification

The matcher and the fit render **verdicts** (matched/unmatched, tier assignments), so both refuse
real-data verdicts until certified, exactly the `synthetic_validation.py` pattern (CPU-only, small
synthetic, isolated under `outputs_synthetic/`, marker-gated e.g. `SAE_BATTERY_CERTIFIED.marker`):

- **Planted dictionary:** n_true atoms (random unit directions with controlled coherence), Zipf
  activation frequencies, k_true-sparse codes, dense nuisance component + a spectrum-matched decay
  tail (reuse the drowned-family spectrum trick). Known answers: recovery (Hungarian-matched
  atom-cosine / MCC ≥ threshold), dead-rate accuracy, shrinkage check.
- **Absorption/splitting probe:** plant a parent⊃child feature hierarchy; the fit's
  absorption/splitting *measurements* (not assumptions — SAEBench ethos) must flag it.
- **Cross-"backbone" known answer:** two views = two random orthogonal transforms of the same
  latents + per-view noise + view-private planted features. The §6 matcher must recover the shared
  features as matches (identity mapping through the planted correspondence) and report the private
  features unmatched. **Negative control:** two views of *independent* latents must produce
  null-level matches (calibrates the FDR machinery).
- **Frequency-power curve:** planted rare features quantify the §6.6 MDE floor on synthetic truth.
- **Gates carried from `INTERROGATION_METHODS.md`:** dead-feature <5%, absorption/splitting
  measured and reported, Hungarian/LAP cross-seed stability.

## 8b. AMENDMENT 2026-08-23 — frontier recipe upgrade (user-directed review)

A focused review against the Aug-2026 literature (SAEBench ICML'25; Gao et al. 2024;
Bussmann Matryoshka reference implementation; Pach et al. NeurIPS'25 vision-SAE) produced
three mid-run changes, implemented BEFORE 36 of the 37 grid fits ran, and re-certified:
1. **Selector: exact-k TopK → BatchTopK** (top-k·B selected globally over the flattened
   batch; threshold-EMA carried for variable-L0 threshold encoding at score time). The
   SAEBench-leading selector at our L0; the vision-SAE literature's default.
2. **Matryoshka prefixes applied ON TOP OF the batch-level selection** (the Bussmann
   order — the absorption result motivating Matryoshka is specific to this combination).
3. **Dead features: resampling → AuxK auxiliary loss** (Gao 2024: 7% vs 64.7% dead at
   scale), plus 400-step LR warmup and the decoder-parallel gradient projection.
Certification: the battery now runs the FULL PRODUCTION configuration (a fidelity gap —
it had run matryoshka-off — closed), and PASSES 8/8; en route it caught and explained a
real behavior (dominant-feature splitting under BatchTopK without Matryoshka: the two
highest-frequency planted atoms split 2–6 ways; Matryoshka suppresses it, as documented).
Training budgets: primary codes arms + anchor at 20 epochs (convergence-informed; the
scaling-law reading says fixed-5-epoch budgets were likely short); secondary arms 5.
**Matcher upgrades REGISTERED, to implement before the match stage runs** (fits are
running; matching is downstream): (a) an optimal-transport arm (Sinkhorn over the same
correlation affinity) beside top-64 LAP — LAP forces near-bijectivity and mishandles
split features; (b) seed-stability relaxed from per-atom to SUBSPACE level (principal
angles/CCA between seed feature-spans) per the 2026 reproducible-subspaces result —
per-atom identity drift is common while functional subspaces are stable.

## 9. Failure modes (each with its designed-in answer)

| failure | answer in design |
|---|---|
| dead features / dict collapse | dead-rate gate (<5%), resample-or-shrink policy, battery-checked |
| feature splitting / absorption | measured (SAEBench-style), Matryoshka coarse levels as the absorption-robust read |
| nuisance atoms (provider/season/UGC) | §5 nuisance panel, `nuisance_suspect` badge, s11b cross-check; never silently dropped |
| twin/near-dup inflation | dedup-collapsed train+score corpora; twin masking in S |
| frequency hijack of matching | standardized activations, frequency-stratified reporting, MDE floor |
| extension≠intension false matches | within-region partial correlation, patch co-localization, causal-ablation hook |
| Hungarian infeasible at 16k | top-64 sparse LAP, mutual-best tier reported separately |
| seed instability masquerading as model-specificity | seed-stability prerequisite + seed ceiling normalization |
| reifying atoms as clusters | fixed reporting language (§1.3); atoms are mixture components on a continuum |
| naming overreach | provenance-tagged names, ID+exemplar citation, cross-leg disagreement alarm |
| projected-space (Layer-A) artifacts | raw↔projected bridge matching; unbridged atoms badged projection-artifact |
| i.i.d. leakage in eval | spatial-block held-out split everywhere |

## 10. Integration — module contract and WSF Tier-2 hooks

- **Module:** `graph_pipeline/interrogation/sae.py` (the planned slot; shared I/O through the
  hardened `interrogation/io.py`). Standalone, NOT in `run_pipeline.STEPS`; honors
  `active_reduction_tag()` + per-variant output dirs; conditions on the raw native tag only;
  never touches the canonical clustering.
- **CLI subcommands:** `fit` / `score` / `stability` / `match` / `name-prep` / `battery` /
  `selftest` — each checkpoint-driven, resumable, idempotent (re-run skips existing artifacts),
  fail-loud (`sys.exit(1)`; no silent fallback). `--selftest` is CPU-only on small synthetic data,
  end-to-end, no network, no real-artifact reads. `battery` writes the certification marker;
  `match`/tier verdicts **refuse to run without it**.
- **Existing hook:** `_run_wsf_v2.sh` phase-6 Tier-2 tail (`WSF_RUN_TIER2=1`) already calls
  `interrogation.sae fit --variant 7b_v2 --tag native4096` and gates on
  `$HUB/interrogation/sae_${TAG}_m*_k*_summary.json`. That hook covers the anchor fit only.
  **Proposed orchestrator amendment (for the integrator; this doc edits nothing):** extend the
  tail to per-backbone fits (7b_v2, vjepa2_v2, aim_v2) + a hub-level `match` step gated on all
  three summaries, artifact `$HUB/interrogation/sae_crossmodel_match_summary.json`. Sequenced
  after phase-3 (needs the frozen mmaps + dedup selector + content gate; mid-Aug slot).
- **Downstream reuse, not new plumbing:** naming flows through the existing
  `caption_archetypes.py` / `pole_terms.py` / `qc_archetype_images.py` path with *atom* as the
  sampling unit; CSR codes flow to webapp per-atom layers; `textbridge` (if built) may auto-name
  atoms but its names inherit `provenance=caption-derived` (it trains on VLM captions — it is NOT
  a Leg-C-independent namer, and is recorded as such).

## 11. Registered deliverables

- Per-backbone dictionaries (+ atoms, codes CSR, per-feature stats/nuisance panel) as
  reduction-tag artifacts in the variant dirs.
- `sae_crossmodel_match` report: T1/T2/T3 tier tables, matched fraction vs seed ceiling per
  frequency decile, null calibration, AIM annotations, extension-caveat panels.
- The Q3 handoff: the **T1 consensus-feature set with stability bounds** — an input to the
  construct alongside the consensus axes (and the charting atlas, `design_manifold_charting.md`),
  not a partition and not a typology.
- Battery report + certification marker; naming tables with provenance.

## Open questions — RESOLVED 2026-08-05 in `v2/LEGC_DESIGN.md` §C
(kept for the record; the resolutions there are binding: 1 = single Layer-A config
bridge-validated; 2 = absolute k; 3 = probes never a matching channel; 4 = S for matching,
the pinned classification corpus for stage-3. `LEGC_DESIGN.md` also registers the
checkpoint/resume amendment to §10 and the module build-state warning.)

1. Layer-A projected-space SAE: worth its own grid, or a single config validated purely through
   the raw↔projected bridge? (Cost is small; value depends on webapp demand for per-region maps.)
2. TopK k for V-JEPA2: match k absolutely (32/64) or scale with native dim? Registered default is
   absolute match; the battery should probe sensitivity.
3. Whether `match` should also consume the Leg-C probe scores as a third correlation channel
   (probe-anchored matching) or keep probes strictly at naming — leaning strictly-at-naming to
   preserve the legs' independence.
4. Scoring-corpus size |S|=1M vs full-corpus scoring for the match step (full is affordable for
   CLS; 1M is registered as the primary to keep the null machinery tractable — confirm at build).

## §8c Matcher amendment (2026-08-25, measurement-forced — BEFORE any match run)
The three certified primary fits measured a dictionary-size asymmetry far beyond what
the §6 matcher was designed for: **30,166 live atoms (7B) vs 870 (AIM) vs 4,024
(V-JEPA2)** at identical width/budget/sparsity/recipe (FVU 0.180 / 0.087 / 0.032 —
reconstruction quality runs INVERSE to vocabulary size, which is why this is read as
genuine representational compressibility, not a training pathology: dead latents from
bad optimization would raise FVU, not lower it). Consequences, all implemented now:
1. **Live-atom denominators everywhere** (`live_mask`, >=10 fires). A dead atom has
   nothing to match by construction and must never move a coverage statistic.
2. **Coverage is DIRECTION-EXPLICIT, never one scalar.** `match_backbones` now reports
   fraction of live A atoms with a significant partner AND fraction of live B atoms,
   each with its own block-shuffle null and BH family, plus LAP coverage of live A.
   The legacy `matched_fraction` is retained ONLY as a LAP-pair diagnostic and is
   explicitly NOT a corpus coverage figure — at 35x asymmetry a 1-1 LAP can cover at
   most 2.9% of the 7B dictionary, and quoting that as "matched fraction" would be the
   same denominator error the §8 battery already caught once.
3. **OT/Sinkhorn arm** (the registered upgrade, now load-bearing rather than optional):
   entropic OT with uniform marginals permits many-to-one, so a set of 7B atoms may
   share one AIM atom instead of being forced into an assignment that cannot exist.
   Reported per row: partner + transported-mass concentration (a row whose mass smears
   over many partners HAS no partner).
4. **Subspace-level seed stability** (registered upgrade): principal angles between
   seeds' top-r decoder spans, r swept. Per-atom cross-seed matching is
   rotation-ambiguous whenever atoms split or near-tie — the identical pathology the
   axis instrument hit (s32 Amendment 4) — so a dictionary can be genuinely
   reproducible while every individual atom "fails" a per-atom test.
Battery gains three arms, all gating: asymmetric-dictionary recovery from BOTH
directions (256 vs 24 atoms on the same planted views), OT concentration on real vs
scrambled partners, and the subspace seed-stability grid. The match stage REFUSES until
the amended battery certifies.

### §8c Amendment 2 (2026-08-25, battery-forced — a LATENT PRODUCTION BUG)
The amended battery's asymmetric arm exposed a defect that would have silently produced
**zero cross-model matches on real data while the structure was plainly present**. The
§6.4 resolution guard checked only `1/(n_perm+1) <= q`, but under Benjamini-Hochberg the
k-th discovery needs `p <= q*k/m`. Measured on planted truth: 33 A-side features
recovering planted atoms at **median observed |corr| 0.749** ALL failed at m=256,
q=0.01, 500 permutations — the empirical floor 1/501 = 0.0020 exceeds the BH threshold
33/256*0.01 = 0.0013. The symmetric arm passed only because its smaller m (64) put the
threshold above the floor; the bug was invisible until dictionaries were asymmetric
enough to raise m. At production scale (30,166 live 7B atoms) the empirical route would
need ~10^6 permutations, so this was not a tuning issue but a dead end.
**Fix:** (1) GPD peaks-over-threshold tail estimation (`rigor.gpd_tail_pvalue`, the
tested primitive the §6.4 docstring already anticipated) is now the production p-value
path below the empirical floor; (2) the guard is restated against BH multiplicity — it
refuses unless the null resolves `q * max(min_detect_frac, 1/m)`, with the detectable
fraction stated rather than assumed. Recorded as a near-miss: a plain "0 matched atoms"
result would have read as a substantive cross-model finding.

### §8c Amendment 3 (2026-09-01, ADVERSARIAL REVIEW — prior results VOID)
A four-lens adversarial review with independent verification found the permutation
null INVALID as deployed. `_block_perm_from` exchanged blocks only within equal-size
classes; at v2 scale 438 of 2,128 spatial blocks have a unique size, so a verifier
reproducing the production sampler and seeds measured **83–86% of rows never moving**
(analytic E = 84.4%). A null that preserves five-sixths of the pairing cannot test that
pairing. **Consequence: the 7b↔aim and 7b↔vjepa2 match artifacts are VOID** and are
retained only as forensic record.
**Replacement:** `_torus_shift_perm` — rows placed in spatial-block order, one series
cyclically shifted by a random offset drawn away from the ends. Every row moves
(measured 0.000 unmoved across production-scale draws), within-series spatial
autocorrelation is preserved exactly, and the cross-model pairing is destroyed. This is
the torus-shift idiom already registered elsewhere in the programme (B13 lattice null).
**Battery corrections (the battery could not have caught this):** synthetic blocks are
now HETEROGENEOUS in size (the old equal-size blocks made the broken null look sound),
and a new gate `null_actually_permutes` requires ≥99% of rows to move.
**Still open from the review, not yet addressed:** (a) 100% of rejections came from GPD
tail extrapolation below what 500 permutations resolve — the multiple-testing family
(m = 32,768 including dead atoms) must be reduced or the significance route changed;
(b) 49 b-side atoms firing <10 times in 1M rows cleared FDR; (c) the OT concentration
gate was certified at |corr|≈0.75 and is unreachable at production magnitudes
(~0.002 observed); (d) the marker does not cover `rigor.py`, which owns the GPD.

### §8c Amendment 4 (2026-09-01) — OT arm demoted to REPORTED, NOT GATED
The optimal-transport concentration arm has no valid control as built. Its null was a
COLUMN SHUFFLE of the correlation submatrix, which permutes which partner a row points
at while leaving that row's value distribution untouched — so per-row transported-mass
concentration is identical in both arms. Measured on planted data with clean 0.75
partners: real 0.0488, shuffled 0.0488, i.e. exactly the 5% that the construction
guarantees. The earlier "real > scrambled" gate was therefore decided by noise (it
passed and failed on consecutive identical runs), and the replacement enrichment gate
failed for the same underlying reason.
A valid control computes concentration on a NULL CORRELATION MATRIX built from the
registered torus-shift permutation (where no true partners exist), not on a reshuffling
of the observed one. Until that is implemented the arm is reported without a verdict.
The instrument's load-bearing statistics — direction-explicit significant-partner
coverage over the live family, with empirical and tail-extrapolated routes reported
separately — are unaffected.

### §8c Amendment 5 (2026-09-02, second adversarial re-audit — pair-1 result VOID)
Amendment 3's open item (a) was verified as a defect, not a caveat: the GPD route fit
`n_exceed = 250` of 500 permutation maxima with an UNCLAMPED shape, and a negative
fitted shape gives a finite upper endpoint — every observation beyond it received an
EXACT-ZERO p-value. The "GPD-primary" route was anti-conservative by construction, and
the 2026-09-01 pair-1 json (7b×aim: 3,466 / 32,755 live A-side "significant") is VOID
(`outputs_v2_7b/interrogation/VOID_pre_amendment5_2026-09-02/`). Second defect: the
Sinkhorn kernel `exp(−C/reg)` was float32 and overflowed at the registered `reg`, so the
coupling was NaN and the reported `ot_distinct_partners = 1 / concentration 0.0` were
artifacts, not measurements.
**Primary significance is now the pooled-standardised permutation p.** Per live atom,
z_i = (obs_i − μ_i)/sd_i from its own 500 null draws; the reference pool is ALL live
atoms' standardised null draws (n_perm · n_live values, floor 1/(n_perm·n_live+1)); BH
over the live family only, q = 0.01. This is exact (no extrapolation) and resolves far
below 1/501 because it pools. Its admissibility condition — that the standardised nulls
are exchangeable across atoms — is REPORTED as a homogeneity diagnostic (median / IQR /
5–95 % of the per-atom standardised 95th percentiles vs the pooled one); a wide spread
is a finding against pooling, not something to hide.
**GPD stays, reported not primary:** 15 % tail (75 of 500), shape clamped ≥ 0 with an
exponential-MLE fallback, p clamped to floor/10, so it can never return 0. The plain
empirical route (1/501 floor) is reported alongside. Coverage now carries all three
counts per direction plus `significance_primary = "pooled_standardized"`.
**OT:** float64, row-max-stabilised kernel; a non-finite coupling is EMITTED (partner −1,
NaN ratio, concentrated = False) and never read as a number.
**Evidence persistence:** each pair writes `*_evidence.npz` (obs / null maxima / live
masks / LAP, mutual-best, OT partners / anchor rows) and `*_atoms_{a,b}.parquet` (per-atom
z, all three p-values, all three q=0.01 flags), so any route can be recomputed without a
re-run. `rigor.gpd_tail_pvalue` gained an opt-in `shape_floor` (default None — s19/s20
consumers byte-identical). The battery marker now sha-pins `sae_match.py + sae.py +
rigor.py` (closes Amendment 3 item (d)) and re-certified 12/12 after this amendment
(`outputs_synthetic/sae_match_battery_amend5.log`). Items (b) (rare b-side atoms) and (c)
(OT gate magnitude) remain characterised-not-gated per Amendment 4.
