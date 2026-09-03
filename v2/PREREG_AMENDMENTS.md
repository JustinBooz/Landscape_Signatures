# Pre-registration amendment log

Versioned record of every change to `PREREGISTRATION.md` and every threshold/protocol decision,
per gate O11 discipline. Columns: had ANY v2 outcome been seen when the change was made?
(v2 embeddings do not exist as of the latest entry — every "seen" below refers to v1-only data.)

| # | date | change | reason | v2 outcomes seen? |
|---|---|---|---|---|
| 0 | 2026-07-14 | Initial registration (draft 1): G1–G7 absolute thresholds derived from the O2 v1 baseline. | O2 finding (85% provider-locked). | none (v1 only) |
| 1 | 2026-07-15 | Full rewrite (draft 2), pre-launch, following the external audit (`AUDIT_2026-07-15.md`). (a) All gates pinned to the M1 corrected-only v1-footprint corpus — draft 1 was composition-unpinned and auto-failed at the expanded composition (V2-01). (b) Thresholds recalibrated against the new spatially-matched null `o2b_spatial_null` — draft 1's G1 mean-dom target (<0.45) sat below its own stated source-blind floor (0.458), unsatisfiable (V2-01). (c) Bing-named sub-gates struck — vacuous on a bing-free corpus (V2-01/D3). (d) G7 re-registered on the pinned `o3b_id_protocol` (draft 1's "<16" already passed on distorted v1 full-data LB = 11.7 — zero power; baseline conflated estimators) with the Apple A0→A1 paired ΔID as primary and the mapillary_pano counter-signal (9.3 < clean 13.0) registered (V2-05). (e) G2 transfer-projection protocol registered (refit scorers, corr ≥ 0.999 validation) — draft 1's named clauses were unscorable on re-derived axes (V2-14). (f) G5 AMI clauses given a computed v1 baseline (0.3407) and a row-intersection protocol; AMI(v1,v2) demoted to descriptive (V2-15). (g) G6 given deduped-variant and within-corrected-source populations; O3 demoted from settled to prior (V2-12/16). (h) Seq-residual clause added as a registered alternative explanation with a discriminating probe (V2-11). (i) Decision table, program-GO rule, holdout artifact (`confirmatory_holdout_r6.json`), and this log added (V2-22). | External audit; all calibration on v1-only data (o2b, o3b run 2026-07-15). | none (v1 only) |

| 2 | 2026-07-15 | Post-rewrite corrections from the same-day adversarial review of draft 2 (still pre-launch, v1-only data): (a) §1/G5(c) locked-community split corrected — the draft misread `o2_source_purity_table.csv` (61 was seq-dominated among all 116, not among the 98 locked): correct split 59 seq / 39 non-seq (google 16, apple 9, pano 8, bing 6) → 33 post-bing-strike; G5(c) restated 33 → ≤ 11. (b) G3 split into G3-M1/G3-M2 legs so trigger and action share a population (a fov72-induced artifact is only detectable at M2); fov90 crops retained until that verdict. (c) G7's mapillary_pano registered with its small-pool caveat (n capped at 38,073 < matched 60k) + a downsampled like-for-like check at scoring; o3b gains a ≥90%-kept validity rule. (d) The confirmatory-holdout buffer geometry sealed (r7 children of holdout cells were leaking ~0.7% of rows into dev; artifact regenerated — dev 73.0%). (e) The o2 baseline doc's draft gate section marked SUPERSEDED. (f) The seqprobe driver corrected to invoke the certified V2 instrument (`--gap-null manifold --gap-readout modes --gap-ensemble-verdict` + s05/s06 prerequisites) — the s07g argparse default is the retired sphere/dispersion descriptor and must never carry the verdict. | Same-day adversarial review of the fix pass (29 confirmed findings, session workflow wf_19046862-873). | none (v1 only) |

| 3 | 2026-07-15 | **v2 third backbone swapped: DINOv3 ViT-H/16+ (`vith16plus`) → AIM-7B (`apple/aim-7B`, AIMv1, autoregressive pure-pixel).** User decision, **reversing register D10** (which deferred AIM beyond v2); D10 is marked SUPERSEDED and the swap is registered as D17 (`DECISIONS_2026-07-15.md`). The v2 backbone trio becomes **7B (DINOv3 self-distillation) · AIM-7B (autoregressive pixel) · V-JEPA2 (masked-latent)**. **Registered protocol (pinned here, pre-launch):** (a) framing is IDENTICAL across backbones — the same corrected 518 crop; only the model's input resize differs; (b) **AIM runs at its NATIVE 224px** (patch-14 → 256 tokens), **not** the 518 crop and **not** pos-embed interpolation to 518 — AIM was trained/benchmarked at 224 (84.0% frozen attentive probe) and interpolating positional embeddings on a **causal** model is off-distribution (precedent: V-JEPA2 already runs at its native 384px, not 518); (c) readout = **patch-token mean-pool** (AIM has no CLS), then L2-norm, pooling fixed for the whole study; (d) tag = `native<width>`, **width read from the loaded checkpoint, never from a paper table** — `graph_pipeline/config.py`'s `aim_v2` variant carries a PLACEHOLDER dim and **fails loudly at import** until Phase 3 pins the verified literal. Caveats carried forward unchanged: DFN-2B **curation-level** CLIP footnote (data selection, not training target), apple-sample-code license, no-CLS pooling, and the **pre-registered frozen linear/kNN probe before AIM fields are trusted**. **Rationale:** three *distinct SSL paradigms* strengthen the representation-generality claim far more than two DINOv3 sizes + JEPA — vith16plus was a within-family **scale** control, so a continuum surviving DINO+AIM+JEPA is objective-general, not DINOv3-specific. **What is lost (registered, not hidden):** the within-DINOv3-family scale control, and v1's 7B-vs-vith cross-backbone AMI 0.68 has **no v2 counterpart** — both v2 cross-backbone comparisons (7B↔AIM, 7B↔V-JEPA2) are now cross-paradigm. **Cost:** ~4 GPU-days at 13.8M (vs vith's ~2.5); campaign ≈ 23 GPU-days (plan band 23–26 with margin). **No gate threshold or scoring frame changed** — G1–G7 are scored on the 7B backbone exactly as registered. | User decision 2026-07-15; paradigm coverage > within-family size control. | **none — no v2 embedding of ANY backbone exists** (pre-outcome amendment: the swap is registered before a single v2 embedding is computed, so no AIM/vith outcome could have motivated it) |

| 4 | 2026-07-15 | **AIM contract measured — entry #3's stated rationale is PARTLY FALSIFIED, and AIM's registered status is downgraded.** Measurements: `v2/aim_lane/aim_contract_report.json` + `probe_results.json` (checkpoint `aim_7b_5bimgs_attnprobe_backbone.pth`, 6.445B params, read directly). **(a) Two clauses of #3's rationale are measured-WRONG and are withdrawn:** AIM's positional embeddings are **analytic SinCos** (`pos_embed_is_parameter=false`) so they extrapolate to ANY resolution with **no interpolation**, and attention is **non-causal at inference** (`attn_is_causal_at_inference=false`). #3 justified 224-native partly by "interpolating positional embeddings on a **causal** model is off-distribution" — that argument is void. **The 224-native decision STANDS on its surviving grounds:** the model was trained at 224/256 tokens (518 would feed it 1,369 tokens it never saw), and 518 costs ~5× the compute for no measured gain. **(b) Verified contract:** trunk width **4096** (read from the checkpoint, never assumed — `config.py::aim_v2` now pins it), no CLS token, 256 tokens @224, **dtype trap**: *unpatched* bf16 FAILS ("expected scalar type Float but found BFloat16") → registered dtype is **bf16 weights + the required SinCos patch** (equivalence vs fp32 cos **0.999982**, VRAM **12.97 GB**), NOT fp32+autocast (cos 0.999932, weights alone **26.54 GB**). **Correction of this entry's own first draft:** it pinned fp32+autocast by false analogy to V-JEPA2's RoPE trap — arithmetically impossible alongside the pinned throughput, since 26.54 GB of fp32 weights exceed the pinned B=64 bench's 17.62 GB *total* peak. bf16-patched is both closer to fp32 AND half the memory; `--dtype f32-autocast` remains supported. **(c) READOUT REGISTERED = mean-pool over blocks 14–19, then f32 L2-norm.** The checkpoint's `attentive` head (`head.*`, the readout behind AIM's published **84.0%**) is **ImageNet-1k LABEL-TRAINED** → using it would import label supervision into a frozen-SSL extraction, the same disqualifier that ruled out AIMv2/EVA/BEiT (`PEER_BACKBONE.md`). It is retained as a **diagnostic only**, never for study fields. Entry #3's citation of "84.0% frozen attentive probe" as evidence of AIM's quality is therefore **withdrawn** — that number is not attainable under a label-free readout. **(d) Frozen-probe gate RESULT (kNN top-1; the gate `PEER_BACKBONE.md §4` registered as non-negotiable):** in-domain **STL (33 Swiss landscape classes, chance 0.0303): DINOv3-7B 0.300 · AIM meanpool-14-19 0.196 · AIM meanpool-last 0.184** (attentive 0.236, contaminated); CIFAR-10: DINOv3 0.9935 · AIM meanpool-14-19 0.719 · AIM meanpool-last 0.382. **→ AIM's label-free readout is materially weaker than DINOv3 (~65% of its in-domain kNN accuracy). Per the registered gate, AIM enters v2 as a DELIBERATELY-WEAKER ROBUSTNESS CONTROL, NOT a quality peer** — and every v2 report must say so. **(e) REGISTERED ASYMMETRY of AIM's G6 evidence (new, load-bearing):** because a weaker representation blurs structure, **a continuum on AIM is WEAK evidence FOR representation-generality** (a low-fidelity encoder returns "continuum" almost regardless), whereas **persistent modes on AIM would be STRONG evidence AGAINST** the continuum. AIM's G6 reading is therefore registered as **one-directional**; it may not be cited as positive confirmation of generality. The generality claim rests on 7B ↔ V-JEPA2, with AIM as a falsifier. **(f) Cost, measured:** AIM @224 with the production early-exit (stop after block 19 — blocks 20–32 are unused by the registered readout) = **104.9 img/s → 1.52 GPU-days @13.8M** (vs 2.41 running all 32 blocks). The swap is **cheaper than the vith16plus it replaces** (~2.5 GPU-days eager), so #3's stated "+1.5 GPU-days" cost is withdrawn — the swap SAVES ~1 GPU-day. | Post-measurement correction; the AIM setup lane's verified checkpoint/probe/bench results. | **none — no v2 embedding of any backbone exists.** All AIM numbers here are frozen-probe/bench measurements on CIFAR-10 + a v1 STL slice, not v2 outcomes. |

| 8 | 2026-07-15 | **Three registered claims corrected against measurement, + the D16 provenance guarantee amended to `{0, 2}`.** (a) **Apple's registered FOV "capped ~58–66°" is FALSE** — census of the live lane's own emitted `meta.json` (n=4,249) reads **mean 45.41°, median 38.95°, range 38.95–66.50°**; only **8.17%** land in 58–66° and **83.67% fall below 58°**. Corrected in D8, STAGING A1, PREREGISTRATION §3 (V2-11), CROP_FIX. **Consequence — the residual widens, it does not narrow:** the post-fix apple-vs-google framing contrast is **≈45° vs 72° (~1.6× linear FOV)**, a materially bigger competing explanation for source-locked structure than V2-11 assumed. (b) **The "~25% `fallback_fov`" claim is FALSE — measured 0 of 4,249 (0.00%)**; the resolve split is 85.55% `metadata` (fov 42.71°) / 14.45% `metadata_nearest` (fov 61.39°, ≤15 m donor). The fixed-constant subset (`fov_h=1.70, cy=0.28` → a constant 62.05°) **has not been produced at all**, so it is **UNTESTED (n=0), not clean** — it must be re-audited the moment it appears, as it retains the coherent-artifact mechanism. Corrected in RESEARCH_BRIEF O13, REVISION_PLAN. **Registered caveat:** `metadata_nearest` remains a "not this pano's own lens" tier and its crops are systematically wider, so **resolve status is confounded with FOV** and the two cannot be read as a clean lens-model test. (c) **`mapillary_sequence` "already clean" is FALSE** (finding first recorded in amendment #6, now propagated out of the amendment log into the operative docs, which still asserted it): 4.99% `camera_type=fisheye`. Corrected in CROP_FIX, PROGRAM_SPEC, README, REVISION_PLAN, D6. **This entry decides no policy:** it propagates amendment #6's measurement + the user's 2026-07-15 principle (fisheye **corrected or filtered, never silently ingested as "clean native"**) into the operative docs, which had continued to assert "already clean" while the amendment log already knew otherwise. The gate contract and the Policy A/B variants live in `WSC_SCRAPE_SPEC.md` §0–§1; `reshard_sequence_v2.py` defaults to `--fisheye exclude --null exclude`, pinned in `gate_policy.json`. (d) **D16's "every v2 embedding traces via `image_uid` to a `crop_version=2` crop" is FALSE** for the 1.53M seq rows: `reshard_sequence_v2.py` copies them verbatim at **`crop_version=0`** (2 would falsely claim a correction that never happened; 1 is the v1 distorted generation). Amended to the **`{0, 2}`** form — *"either a `crop_version=2` corrected crop (google/apple/mapillary_pano) or a `crop_version=0` clean-native seq frame byte-identical to its v1 archive member (sha1-verified); NO v2 embedding traces to `crop_version=1`"* — and the **post-extraction provenance audit spec is corrected in every doc that states it** (D16, PROGRAM_SPEC §6, README, REVISION_PLAN §Stage-C + Phase 3) to accept `{0, 2}`, assert seq→0 / reprojected→2, and assert none→1. The guarantee's INTENT (no distorted pixels enter v2) is preserved exactly; the literal "== 2" is not. A bare `== 2` audit would have failed all 1.53M seq rows. **No gate threshold, population, or scoring frame changed.** | Measurements: `qc/v2_corrected_geometry.md` §5 + `qc/geom_check/apple_resolve_census.parquet` (n=4,249, achieved `fov_deg` from emitted meta); `qc/seq_and_expansion_geometry.md` §1 (20k rows, 100% API resolution); `reshard_sequence_v2.py:58-69,449,465` (crop_version=0). | **none — no v2 embedding of any backbone exists.** All figures are crop-lane output geometry + provider metadata, not v2 model outcomes. |

**Freeze protocol:** the commit that freezes analysis choices before the confirmatory full-data
pass is recorded here as its own entry. Any entry after v2 embeddings exist must state exactly
which v2 outcomes had been seen.

---

## Amendment 5 — 2026-07-15 — **RETRACTED IN FULL (see Amendment 7)**. ~~the crop-distortion PREMISE was partly false~~

**Prompted by:** the user asking to SEE the corrected crops, observing that the detector "never
actually detected the distortion even though it was very obvious to the eye." Correct: `crop_qc`
reads **AUROC 0.563 on apple** and passes 90-100% of known-distorted crops. Validating the fix with
another automated detector would have repeated that error, so the output was inspected by eye.

**Finding (measured, `graph_pipeline/outputs/qc/v2_visual/PREMISE_CORRECTION.md`):** the program's
founding claim — "~77% of the corpus is geometrically distorted" — is **false**. Only **~29%**
(apple 27% + bing 1.6%) is geometrically distorted. **Google (45%) and mapillary_pano (3.4%) were
never bent**: v1 used the SAME gnomonic `Equi2Pers(fov_x=90)` that v2-fov90 uses (v1-vs-v2 pixel
correlation **0.954**, mean abs diff 0.047); their only defect was a `resize((2048,1024))`
downscale, costing **2.79x sharpness**. The "vortex" is what a *correct* 90-degree rectilinear
projection does to a ground-heavy view — it is still present in v2-fov90 and vanishes only at
fov72, i.e. by re-framing.

**Why v2 still proceeds unchanged:** a 2.79x sharpness gap across 45% of the corpus is a
first-order provider signature (frozen SSL ViTs are blur-sensitive; cf. V2-11's below-Nyquist
finding), and apple's barrel is a genuine geometric error whose correction is now visually
confirmed. The axis-01 smoking gun (`axis01+` 398/400 google vs `axis01-` 400/400 apple) survives
with a corrected mechanism: it separates *soft/wide/ground-heavy google* from *barrel apple*. The
O2 provider-locking predictions are therefore unchanged.

**What DOES change:** (a) google's re-download is registered as a **resolution+framing** fix, not a
de-distortion; (b) **O1's FOV warning becomes MORE load-bearing** — fov90->fov72 is now revealed as
a *purely* framing intervention with no distortion-fix component to justify it, so the dual-FOV
emission (D8) and the registered **G3-M2** leg must carry the whole burden of proving fov72 earns
its place; (c) the audit's own blind spot is recorded: `AUDIT_2026-07-15.md` verified the
reprojection *math* but never asked whether the v1 baseline was actually distorted.

**No gate, threshold, population or scoring frame changes** — G1-G7 never referenced the 77%
figure. **v2 outcomes seen: none** (no v2 embedding of any backbone exists; this is a measurement
of v1-vs-corrected *pixels*, not of any v2 result).

---

## Amendment 6 — 2026-07-15 — mapillary_sequence is NOT "clean": ~5% is genuinely fisheye

**Status: FINDING RECORDED, DECISION PENDING (user).** No gate/threshold/population changed yet.

**The irony:** v2 exists to fix *panorama-derived* crops. Measurement says those are fine (amendment
#5: google was never bent; #4/O14: corrected apple shows no barrel above k1~0.05). The distortion
that survives into v2 is in the source we **exempted from all correction** — `mapillary_sequence`,
21% of v1, waved through as "native frames, already clean" (`CROP_FIX.md`) and re-extracted whole
by D6.

**Measured** (`graph_pipeline/outputs/qc/seq_and_expansion_geometry.md`): seq `pano_id` is
literally `{img1_id}_{img2_id}` — both are live Mapillary image ids, so ground-truth camera
metadata was retrievable from the Graph API all along and nobody looked. 20,000 random seq rows,
100% resolved:

| camera_type | share | est. frames |
|---|--:|--:|
| perspective | 92.77% | — |
| **fisheye** | **4.99%** | **~76,443** |
| null | 2.23% | ~34,000 |

Closed device set: GoPro HERO7 Black, GoPro Max, BlackVue DR900S-1CH, DR900M-1CH.
**WS-C expansion pool** (20,000 ids, 100% resolved): **2.79% fisheye (~190,836)** + 7.35% null =
**10.14% not-verified-perspective (~693,576)**; stable at 2.0–3.3% across EVERY candidate road cut,
so the pending cut choice does not affect it.

**The consistency problem:** ~76k fisheye seq frames alone are **67% the size of the entire bing
source (113,538) that v2 DROPS as unfixable**; seq+expansion fisheye ≈ **267k frames — 2.4x bing**.
Ingesting them uncorrected while dropping bing for distortion is not defensible on any consistent
rule. This is O9's warning ("an unaudited action-cam fisheye monoculture labeled clean") now
quantified — and it applies to v1 seq, not only to the expansion.

**The gate is FREE:** `camera_type` is Graph-API metadata, no pixels required. D7 already mandates
capturing `camera_type/make/model` at WS-C scrape time; this extends the same gate to the v1 seq
rows (which D6 re-extracts) and supplies the number that decides the policy.

**Options for the user (decision required — changes corpus composition, D6/D7):**
1. **Exclude** verified-fisheye frames (~76k seq + ~191k expansion) — consistent with the bing drop.
2. **Badge and keep** — retains coverage, but v2 then contains 267k known-distorted frames under a
   "clean" label, and `camera_type` must become an s11b nuisance column + a registered G1–G5
   covariate.
3. **Correct them** — a fisheye→rectilinear lane for a closed 4-device set (defocuses the campaign).

**Instrument note (bears on #4/O14):** this lane's known-answer test on 1,603 ground-truth-labelled
frames scored the bow instrument at **AUC 0.478 (p=0.71)** — it ranks true fisheye *below* true
perspective — and injected barrel into real frames was undetected up to **k1=0.30** (`bow_p90`
0.171 undistorted vs 0.169 at severe barrel; scene content dominates ~5x). This does NOT overturn
amendment #4: that verdict rests on the *pooled-chain, paired, cluster-bootstrap* design (which
independently found the per-image readout inert and fixed it), not on the per-image AUC used here.
It does mean **per-image line-bow must never again be cited as a distortion detector on
photographs**, and that #4's k1~0.05 floor is the pooled design's floor, not the instrument's.

**v2 outcomes seen: none** — all of this is v1/pool metadata, not a v2 result.


---

## Amendment 7 — 2026-07-15 — **Amendment 5 is RETRACTED. The v2 premise stands.**

Amendment 5 claimed google's v1 crops were never geometrically distorted (only 2.79x soft), on the
strength of n=6 arbitrary panos measuring r=0.954 vs their v2-fov90 re-crops. **That claim is false
and is withdrawn in full.**

**Why it was wrong:** the v1 diagnosis states google is *"MIXED — horizon crops OK; ground-heavy
crops warp"*. The six sampled panos were horizon-ish — the unaffected subset. A null measured on
the unaffected subset was generalized to 45% of the corpus.

**The evidence that settles it** (`graph_pipeline/outputs/qc/v2_visual/axis01_vortex_fix.jpg`): the
`axis01+` pole — **398/400 google frames, the exact images the v1 VLM named "rural wilderness"** —
shows severe radial vortex smearing. 22 of those panos are already re-cropped by the live campaign,
and the same-pano before/after shows **v2 repairs them completely**. The user identified this from
first-hand knowledge of the pole images; the retraction is theirs, not the audit's.

**Consequences:** README/CROP_FIX are restored to the original ~77% premise. The crop distortion is
real, extensive, content-dependent (not UGC — 0% of google; not suffix; not a bad batch — 318
distinct tars; not a non-2:1 squash — 0/45,589), and is the reason v2 exists. The google/pano
re-download is justified as a **genuine de-distortion**, not merely a sharpness fix. O1's FOV
concern reverts to its original weight (fov72 is a lever bundled WITH a real correction, not a
standalone framing change).

**Amendments 4 and 6 are unaffected** (apple's correction is measured clean; seq/expansion fisheye
is metadata-verified). **v2 outcomes seen: none.**

---

## Amendment 9 — 2026-07-15 — WS-C expansion BUILT; three planning constants measured-false

**User decision:** build the expansion (high priority). Delivered + verified offline, nothing run:
`mapillary_expansion_scrape.py` (selftest PASSED), `--expansion` single-frame mode in the AIM and
V-JEPA2 extractors (99/99 and 49/49), and a tested-but-**unapplied** patch for the LIVE 7B
(`v2/patches/extract_7b_expansion_mode.patch`, `git apply --check` clean). **Blocker cleared:**
every extractor was hard-wired to img1/img2 PAIR samples and hard-errored on single frames, so
>50% of v2 could not have been embedded at all.

**Measured (`v2/WSC_FEASIBILITY.md`; 2,050 downloads / 43 Graph requests / 0×429 / 0×5xx):**
- **Download 30.1–40.2 frames/s** *while google+apple run* → expansion **1.9–2.5 days**, hides
  entirely under the GPU critical path.
- **GPU +6.91 days** (7B 5.15 · AIM 0.73 · vjepa2 1.03) → campaign ~10 → **~17 GPU-days**.
- **Gate:** `camera_type` is EXACTLY a sequence property (ICC = 1.000) → the fisheye gate runs at
  sequence level: **1,178 requests / ~10 min**, not 136,651 / ~19 h (**116× cheaper**). The `<null>`
  stratum is per-frame metadata gaps, **not a camera** (929/929 sibling-resolvable nulls →
  perspective), so **Policy B** (exclude fisheye, KEEP nulls) is adopted — this REVERSES the
  conservative exclude-nulls default of amendment #6 **on evidence**, recovering ~24k real frames.
- Exact counts: `is_pano` **345,356** → flat pool **6,832,545**; fisheye on the *thinned* pool
  **3.15% (215,313)** — higher than the 2.79% raw-pool estimate; gated expansion **6.62M**.

**Three constants corrected (all load-bearing, all ~2×):**
1. **Bytes/crop: 43.4 kB → 88.6–135.1 kB measured** (2.0–3.1×). Core+seq ALONE lands at **0.80 TB**
   against a plan budgeting 0.6 TB for all 13.8M. PROGRAM_SPEC §4 fixed.
2. **PROGRAM_SPEC §4 reasons from "~1.85 TB free"; `df` says 1.15 TB** — stale by 0.7 TB, so its
   "not a blocker" conclusion does not survive. Fixed.
3. **M3 7B extraction 6.6 d → 5.15 d** — the 6.6 was computed at the **eager 12.0 img/s** in the
   same doc that pins the **compiled 14.87**. STAGING fixed.

**Storage verdict:** the expansion does **NOT** fit if crops accumulate (needs 2.09 TB; 1.15 root +
0.55 NVMe = 1.70 TB → **short 396 GB**). It fits only via **chunked stream-and-delete** (already
PROGRAM_SPEC policy) and/or reclaim. Also found: the seq lane **re-encodes JPEGs it already has at
q90 — +44% bytes for generation loss**; verbatim passthrough is smaller AND lossless (saves 271 GB
on the expansion, ~36 GB on seq) → **recommended for WS-C**.

**No gate threshold, population, or scoring frame changed.** **v2 outcomes seen: none.**

## #10 — expansion scrape OOM: unbounded future retention (2026-07-16, engineering; no science impact)

**Not a protocol amendment** — logged here because it interrupted the M3 expansion build and the
frame counts in flight changed. No gate, threshold, or registered instrument is affected (all gates
score at M1, which excludes the expansion — D1).

`mapillary_expansion_scrape.py --run` was killed by systemd-oomd at 557,201/6,650,064 frames with a
**60.3 GB cgroup peak**, despite `ManagedOOMPreference=avoid`. Cause: the run loop submitted all
133,002 batches upfront (`futs = [ex.submit(...) for b in batches]`) and drained with
`as_completed(futs)`. `futs` holds every future for the whole run, and a completed future holds its
`._result` — i.e. the batch's downloaded JPEG bytes. Those bytes were already in the tar and would
never be read again, but were never freed: 557,201 x ~92 kB = 51 GB, matching the peak.

This was **not bad luck — the run was arithmetically doomed**: retention scales linearly with corpus,
so the full 6.65M target needed ~600 GB. It could never have completed on a 125 GB box.

**Fix:** bounded submission window (`window = max(workers*3, 64)`) + drop each future the instant its
payload is consumed. Measured on the real dispatch pattern with synthetic 92 kB payloads:
**old 5.18 GB / 60k frames (scales with corpus) -> new 0.52 GB (flat)**. Live after restart: anon RSS
**flat at 8.83-8.86 GB over 30k frames (~0 kB/frame)**; the residual `MemoryCurrent` ramp is page
cache from tar writes (reclaimable), which is why `MemoryCurrent` alone was a misleading leak metric —
use `memory.stat: anon`. Restarted under `MemoryMax=24G` so any regression dies bounded, not fatal.

**Data integrity across the kill: intact.** The ShardWriter's crash-safety contract held exactly as
designed — the torn `.tar.part` (2,194 frames) was never entered in `done_ids` (the done-ledger is
written last), so 555,007 status rows == 555,007 done_ids, all unique, and the torn shard's frames
requeued naturally. Zero loss, zero corruption from a hard SIGTERM.

Also fixed while here: the gate-violation abort `break` only exited the payload loop, not the futures
loop (it drained the remaining futures instead of stopping); it now halts the run. And the Mapillary
token was moved from the untracked `mapillary_census.py` literal into `.env` (verified ignored by
`.gitignore:35`, mode 600) — restarts previously depended on an exported shell variable, which is why
the unit could not be restarted unattended.
