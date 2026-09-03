> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Amendment 2 to CONCEPT_DERIVATION_DESIGN.md — QUEUED (user, 2026-08-05)

Staged as a separate file because the consolidated-review amendment pass (wf_d0737f9d-736) was
writing the main document when these decisions landed. **Merge into the main doc once that pass
completes and verifies**, then delete this file (no-stale-results policy).

---

## A2.1 — Molmo2-O-7B becomes a FULL THIRD DISCOVERY FAMILY, run as its OWN CAMPAIGN

**User decision:** *"Yes, queue it, it should be its own campaign."*

**What changes.** §4.6's "one-directional third leg" (10k-frame annex; a Molmo agreement can never
upgrade a tier) is **retired**. Molmo2-O-7B captions the same stratum as the other two and enters
the family-separated pipeline as a peer: its own unit extraction, its own dictionary, its own
seed-stability, and full participation in cross-family matching.

**Why the old framing was wrong (recorded so it is not reintroduced).** One-directionality was
borrowed from AIM's registered D17 asymmetry. That reasoning does not transfer: AIM is
one-directional because of a specific prereg amendment about its role as a backbone falsifier.
Molmo2 is not a weaker instrument — per the 2026-08-05 VLM research it has the strongest
dense-captioning pedigree of the three (purpose-built on human dense-caption data) and is the only
member with fully open training data, i.e. the most reproducible concepts of the roster. The
demotion was a cost decision presented as a principle.

**What it buys, concretely.**
- **Consensus becomes 2-of-3 majority** instead of bare two-way agreement.
- **It supplies the arbiter defect S21 identified.** With two families, a concept that Gemma splits
  and Qwen merges is forced into L2 ("model style or hallucination residue") — a real concept
  misfiled as an artifact, with nothing able to adjudicate. A third family resolves split/merge
  cases by majority. A2.1 therefore **partially supersedes S21's split/merge tier**: keep the
  many-to-many edge machinery and the union-reconstruction floor, but the tier assignment is now
  decided by majority structure rather than by a bijection-repair heuristic.
- **A better ceiling for S20.** Three families give two additional cross-family ceilings and make
  the ratio's denominator less dependent on any single pair.
- Tier semantics to register: **L1 = majority (≥2 of 3) matched above null**, with the 3-of-3
  subset reported separately as the strongest tier; **L2 = single-family only** (quarantined);
  the underpowered/inconclusive splits (S6) apply unchanged at each level.
- Molmo remains one-directional in exactly one place, where it is genuinely earned and is a
  different job: the **stage-3 indicator-rating tiebreak** (LEGC §3.2, median-of-three on |Δ|≥2).

**Its own campaign (the user's framing, adopted as a build contract).** Molmo does NOT ride the
stage-[10] launch:
- Separate env (the `transformers==4.57.1` pin is incompatible with `vlm_gemma4`'s 5.10.2) —
  build `vlm_molmo2` per the VLM plan's §3 discipline, or use the vLLM path.
- Separate systemd unit + driver (house pattern: `_run_molmo_captions.sh`, unit `v2-molmo-cap`,
  `ManagedOOMPreference=avoid`, artifact-gated, resumable).
- **Runs on the 4090** (7B fits 24 GB), which frees when AIM's kNN drains — so it does not
  contend with the 5090 queue (VLM pilot → SAE fits → Gemma caption campaign). The two campaigns
  can therefore run CONCURRENTLY, one per device.
- Its own calibration pilot before the campaign, mirroring VLM_REFRESH_PLAN §5 (CapArena-Auto +
  OVFact + JSON adherence on the same ~50 frames), so the third family is certified on the same
  instruments as the other two rather than trusted by association.
- Cost at the previously-registered R size (~60k frames): ≈12–15 GPU-h on the 4090. **But see
  A2.2 — the size is no longer fixed.**

## A2.2 — CAPTION VOLUME IS DEFERRED UNTIL THE GEOMETRY TESTS COMPLETE

**User decision:** *"we won't know how many captions until the geometry tests are done."*

This resolves a tension the review left open, and it is statistically clean — but only if the
right thing is deferred. **Separate the sampling DESIGN from the sample SIZE:**

**FIXED NOW (cannot be retrofitted — these are what the review's S3/S4/S10 fixes protect):**
- The stratum is a **random spatial sample, not constructed extremes** — the property that makes
  coverage estimable at all.
- The **design cell** (2.5 km LV95 grid) and the **inference block** (5 km), pinned as numbers,
  concept-independently (S4).
- The seeded, buffered **R_fit / R_test block split** (S3) — the single irreversible fix; a split
  imposed after captioning cannot undo selection.
- **Never QC-filtered** (filtering biases the estimand), stratification by frame-density stratum
  (S10), and the held-out-stratum arm's block reservation (S17).
- The per-family separation and the prompt-ablation arm P's existence.

**DEFERRED UNTIL GEOMETRY COMPLETES:** the number of frames — total n, frames per cell, and the
allocation across strata.

**Why deferring size does not contaminate the coverage estimator.** The sizing inputs are
**embedding-side** measurements (s15 localizability, s16 gradient field, s19 local intrinsic
dimension, SAE atom density and frequency spectrum); the coverage estimand is **caption-side**
(block-incidence mass of linguistic-unit types). Choosing n from geometry is therefore sizing from
an independent measurement, not peeking at the outcome — unlike, say, growing R until Ĉ_T looks
good, which would be exactly the forbidden move. **Registered guard: n is fixed ONCE, from
pre-stated geometry criteria, BEFORE any caption in R is generated, and never revised upward after
seeing a coverage number.** The run rule (§7.5) remains the accumulation diagnostic; it may not be
used to justify enlarging R post hoc.

**Why this is better than my uniform 10-per-cell.** Geometry gives a principled allocation:
regions of high local intrinsic dimension or high atom density are where concept variety is
concentrated and where a fixed-per-cell sample under-describes. Allocation proportional to a
pre-registered geometry statistic (with a floor per stratum so rare strata stay estimable, and
design weights carried into the Horvitz–Thompson estimand per S10) dominates a uniform draw at the
same budget.

**⚠ AMENDED SEQUENCING GUARD (user concern, 2026-08-05 — geometry audit consequence).** The
geometry statistics that SIZE the caption sample (s15 localizability, s16 gradient, s19 local
dimension, SAE atom density) are the same instruments the geometry audit found defective
(v2/GEOMETRY_TEST_PROGRAMME.md): s19's null was i.i.d.-scattered (fixed 2026-08-05, re-run
queued), the ID estimand is unregistered (6× spread), s16's "edges" are a top-quantile by
construction, and the certification battery ran 64× below operating dimension. Therefore:
**"geometry program completes" in the binding order MEANS "completes ON FIXED INSTRUMENTS" —
Wave-0 fixes applied (A2/A3/A5/M4/A4), the s19 v2 re-run done on the corrected null, the A1
D=4096 certification arm passed, and the B14 axis/global-frame adequacy check run before any
axis-atlas-derived quantity is used for allocation.** Caption sizing may not consume a
pre-fix geometry number under any circumstances — sizing from a defective instrument would
bake its artifact into the language corpus irreversibly.

**Consequences for the registered text:**
- §16 **Q1 is re-scoped**: no longer "approve n = 60k"; now "approve the sampling DESIGN now,
  size after geometry, from these pre-stated criteria" — and the GPU-hour band becomes a per-frame
  rate (≈2 models × 5k captions/GPU-h on the 5090 tier, plus Molmo's separate 4090 campaign)
  rather than a total.
- §7's T-dependent numbers stay as written (they depend on the **block** ladder 2.5/5/7.5/10 km
  and T≈2,000 at 5 km, not on n).
- §12.4's binding order becomes: **WSF p0.4b content gate → B8 feasibility arithmetic → geometry
  program completes → n fixed from pre-stated criteria → R/P frozen → stage [10] + the separate
  Molmo campaign.**
- The B7 cost band and every "~250k / ~380k captions" figure become **rate × TBD**, not totals.

## Merge checklist
1. Wait for wf_d0737f9d-736 to complete + verify.
2. Rewrite §4.5/§4.6 (three families, majority consensus, S21 superseded in part), §16 Q1/Q3,
   §12.1/§12.3/§12.4 (Molmo campaign modules, rates not totals, binding order), §2.1 (design fixed
   / size deferred), §7.6 clause text where it assumes a known n.
3. Delete this file.
