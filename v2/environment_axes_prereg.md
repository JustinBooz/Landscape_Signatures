# v2 legible environment axes — pre-registration (v0.1, 2026-09-03)

**Status: REGISTERED BEFORE THE BATTERY AND BEFORE ANY REAL-DATA RUN.** Written after the
user's ruling of 2026-09-03 ("identify and name the missing structure, whether it is local or
global … every axis that contains visual information about the environment (not source, camera,
etc.), whether that information is specific to one zone/place, shared amongst some but not all …
being specific about what environmental information is legible to the models"; a DINO-family
frame "if it is more stable and interpretable" is allowed). Amendments land as dated edits
BEFORE first real-data use, never after. §9 lists what needs the user's approval before the
report is published; nothing in §9 changes what is computed.

## 1. Object
The complete inventory of shared linear directions of the frame-level representation, each
carrying three measured properties and a verbatim-term name:
- **count carried to the instrument's floor** (the registered global run stopped at k = 32 under
  a since-removed 0.7 floor; its curve is right-censored below 0.586; the local lane (s34,
  `v2/local_axis_discovery_prereg.md`) then found 320/329 within-zone axes to be corpus-wide
  directions the global count had missed, with K@0.8 scaling with n — the residual is a
  continuing SHARED spectrum, not region-specific structure);
- **attribution**: environment content vs capture apparatus, measured through photograph content
  and through within-place capture covariates — two independent badges, never a filter;
- **extent**: WHERE the axis's information is legible and varies (the variance geography of the
  score), reported as a per-zone profile and summarized by convention;
- **name**: measured terms verbatim from the certified language chains (Ø prompts, Ø invented
  labels).
The local lane asked "does this direction exist elsewhere?"; this registration asks "where does
this information live?" — the two are different questions and both are kept.

## 2. Frames (two, both run; neither is promoted)
- **F3 — the registered three-family frame**, 7B / AIM / V-JEPA2 native CLS, s32 instrument
  UNCHANGED (`v2/axis_discovery_prereg.md` + Amendments 1–5), same anchor rows
  (`O7/axis_discovery/sample_rows_anchor.npy`, n = 1,000,000), same seed 20260824, same rank
  grid {128, 256, 512}; `--max-k 128` so the containment curve is UNCENSORED down to bar 0.5.
  **Identity gate:** components 1–30 must reproduce the registered axes (per-axis |cos| ≥ 0.999
  on every view) or the run is voided and the discrepancy reported — nothing is re-derived
  silently. This IS the "extension run queued behind the confirmation chain".
- **FD — the DINO-family frame**, 7B native CLS × ViT-L/16 raw backbone CLS (1024-d, the
  `<stem>.vitl.cls.pt` sidecars of the certified patch stream, gathered into the 7B row order by
  `image_uid` — positional identity forbidden; variant key `vitl_v2`), same anchor rows, seed
  20260824, ranks {128, 256, 512}, `--max-k 128`. Two views ⇒ the pairwise floor is the single
  pair; the deflated block-permutation null and half-vs-full containment are unchanged.
  Every FD axis is **tagged** `family-general` if its 7B loading lies in the span of the F3
  extended 7B axes (containment |cos| ≥ 0.8 to the F3 span, the registered bar) else
  `DINO-specific`. Tags are reported; the DINO-specific tail is never dropped. FD requires
  `PATCH_STREAM_CERTIFIED.marker` and a complete ViT-L CLS gather (2,028 shards; missing shards
  listed).
- Rationale (recorded, not tested): same-family agreement lifts the pairwise floor so more of the
  spectrum survives, and ViT-L is text-aligned at patch level (the prompt-free naming channel);
  the F3 tag keeps the representation-generality claim for the core.

## 3. Inventory (step 1; s32 verbatim)
K published as a curve over bars {0.95, 0.9, …, 0.5}; **K@0.8 = operating convention**; the
binding gate at the stop (containment / pairwise floor / held-out floor / null) is reported per
k, and `ceiling_reached` must be False (else max_k is raised and the run repeated — a recorded
amendment, not a silent change). **Subsumption check of the local lane:** every shipped s34
axis (329) is projected on the extended F3 span of its own view; containment cos reported per
axis with the s34 class; the s34 finding is closed as "subsumed" only if ≥ 90 % of the
`global-missed` axes reach cos ≥ 0.8 — otherwise the unsubsumed axes are listed as open.

## 4. Attribution (step 2; per axis, per frame score s = (e − μ)·a on the 7B view)
Computed on the anchor rows (1M, stratified) for F3 and FD alike.
- **4a capture share (within place).** Cells = 100 m EPSG:2056 squares. After removing cell
  fixed effects, the within-cell variance of s explained by the capture covariates of the
  manifest — `source`, `image_type`, `fov_variant`, `suffix`, `is_ugc`, `camera_type`, capture
  month — as a one-way η² per covariate and a joint R² (OLS on one-hot, cells with ≥ 2 frames).
  Also reported: the between-cell share of the total variance (place share). Badge
  `capture-suspect` if joint within-cell R² ≥ 0.10 (the s27 / s34 bar). Never a filter.
- **4b content profile (photograph content only).** Pole deciles (top / bottom 10 % of s on the
  anchor rows ∩ the 55,971 caption frames for channel A; ∩ the 200,000-frame ViT-L fit sample
  for channel B) run through the certified s37 primitives verbatim: channel A Fightin'-Words
  log-odds z of caption-term presence vs the 5 km block-shuffle maxT null (all 11,571 measured
  terms of all caption models, reject at 0.05); channel B DINO.txt region × term similarity
  profile of the pole's frames' top regions; localization = per-cell axis-score profile of the
  pole frames (s37 direct channel). Agreement badge `language_agree` as in s37.
- **4c environment share.** The measured vocabulary is partitioned ONCE, before any axis is
  looked at, into `environment` and `capture` terms by a closed rule: a term is `capture` iff it
  matches the fixed apparatus/artifact list of §9.1 (vehicle interior, lens, sensor and
  post-processing artifacts); everything else is `environment`. Environment share of a pole =
  fraction of its significant channel-A terms (and separately its channel-B top-15) that are
  `environment`. Badge `capture-content` if BOTH poles have environment share < 0.5 in BOTH
  channels. Axis-level attribution = the pair of badges (4a, 4c); disagreement between them is
  reported, not resolved.

## 5. Extent (step 3; the variance geography of each axis)
- **Units:** the 53 joint zones (`dimzones_assignment.parquet::zone_z_joint_k48`, frame → nearest
  2 km lattice node, as s34) for the profile; 5 km cells for the map.
- **Per (axis, zone), at matched n:** draw n_z = 3,000 frames as 150 equal 500 m blocks × 20
  (s34 rung B; zones below 150 blocks use rung A 40 × 10 and are flagged `small-n`; zones below
  40 blocks are listed, not scored). Two quantities: **agreement** r_min(z) = min pairwise
  correlation of the views' projections on the axis inside the zone (legible iff ≥ 0.3, the s32
  floor); **spread** ρ(z) = SD_z(s) / SD_corpus(s) (varying iff ≥ 0.5). Legible-and-varying
  fraction f_a = kept-frame-weighted fraction of scored zones with both. The full profile
  (r_min, ρ per zone) is the deliverable; f_a is its summary.
- **Spatial range:** empirical semivariogram of s on the anchor rows (pairs within 10 km, 20 log
  lags, nugget from the 0–50 m lag), exponential fit ⇒ practical range in km and nugget share.
- **Convention (badge, never a filter; labels subject to §9.2):** `place-specific` f_a < 0.2,
  `regional` 0.2–0.8, `national` ≥ 0.8 — the same cut points as the s34 classification, so
  the two lanes read on one scale.

## 6. Names (step 4; measured terms verbatim)
An axis's published name is the verbatim top-5 channel-A terms of each pole (z-ranked) with the
channel-B top-5 beside them and the `language_agree` badge; the certified caption→concept chain
(`legc_axis_concepts.py`, 223,884-caption cache) is re-run on the extended F3 axes as the
concept-level companion. No synthesized label, no averaging across channels. Every emitted
term is Ø-audited (s37 arm e) against the caption inventory. The term lists go to the user
before publication (§9.3).

## 7. Battery (marker-gated; `derive` REFUSES without a sha-pinned marker)
- **arm 1 uncensored count:** 3 views, planted 40 shared latents with geometrically decaying
  strength + private + noise; K@0.8 = the number of latents above the deflated null (exact),
  curve monotone non-increasing in the bar, `ceiling_reached` False at max_k 64.
- **arm 2 identity:** re-running with max_k raised leaves components 1..K_old identical
  (|cos| ≥ 0.999).
- **arm 3 attribution:** planted `capture` latent (varies with a block-level source factor
  within cells) vs planted `environment` latent (varies with place): within-cell joint R² ≥ 0.5
  for the capture axis, ≤ 0.05 for the environment axis; place share ordering reversed.
- **arm 4 extent:** 20 planted zones; a latent varying in 3 zones only ⇒ f ≤ 0.2; in all ⇒
  f ≥ 0.8; in 10 ⇒ 0.2 < f < 0.8; variogram practical range recovers the planted correlation
  range within ×2 on a planted Gaussian field.
- **arm 5 family tag:** a latent shared by views 1–2 only ⇒ `DINO-specific`; shared by all ⇒
  `family-general` (containment vs the 3-view span).
- **arm 6 subsumption:** the s34 battery's arm-2 shared-local latent is contained in the
  extended span (cos ≥ 0.8).
- Naming arms are s37's and the caption-concept chain's own certified batteries (markers
  required); the Ø audit is re-run over every emitted term.

## 8. Sequence, compute, outputs
1. F3 extension: now, CPU, through the gated queue (`_gated_run.sh`; the registered run used
   rank 512 at n = 1M — same footprint). 2. FD: after the ViT-L corpus pass completes (ETA
   ≈ 2026-09-06; a waiter gates on the stream marker + 2,028 CLS sidecars), gather → derive.
3. Attribution/extent/names per frame as soon as its inventory lands (CPU; channel B is the one
GPU stage). Outputs `O7/env_axes/{F3,FD}/`: `discovery_report.json` (curve, gates, identity),
`axes_<v>.npy`, `attribution.parquet` (4a, 4c, badges), `pole_terms.json` (4b, names),
`extent_profile.parquet` (axis × zone r_min, ρ), `extent_summary.parquet` (f_a, range_km,
nugget, badge), `family_tags.parquet` (FD), `s34_subsumption.parquet`,
`env_axes_report.{json,md}` — one table: axis · K-rank · binding gate · family tag ·
capture badge · content badge · extent badge · f_a · range · name terms. Script
`graph_pipeline/s38_environment_axes.py`; driver `scripts/one_off/_run_env_axes.sh`; waiter
`scripts/one_off/_env_axes_fd_waiter.sh`; marker
`outputs_synthetic/env_axes_battery/ENV_AXES_BATTERY_CERTIFIED.marker`.

## 9. Open for user approval (report-time text; computation does not wait on it)
1. **The capture-term list** (§4c): the closed apparatus/artifact list that partitions the
   measured vocabulary — drafted from the vocabulary itself and shipped as
   `O7/env_axes/capture_terms_DRAFT.txt` for approval; the partition is versioned with the
   report.
2. **The three extent labels** (`place-specific` / `regional` / `national`) and the two
   attribution badges (`capture-suspect`, `capture-content`) — wording.
3. **The per-axis name term lists** before any publication or webapp use.

## Amendment 1 (2026-09-03 14:30 — AFTER stage 1 on the 30 registered axes, BEFORE the extension and FD)
User mandate 2026-09-03: "recover as many dimensions/axes associated with landscape/environmental
information at whatever spatial scale and sort them from confounds." Four changes, each with both
numbers kept where stage 1 already reported one:
1. **Season is environment state, not apparatus.** `capture-suspect` is now badged on the joint
   within-100 m R² of the APPARATUS covariates only (source, image type, fov, suffix, UGC,
   camera); capture month gets its own `seasonal` badge at the same 0.10 bar. Stage-1 under the
   original rule: 15/30 suspect, of which 11 were month-only (recorded in RESULTS §3c).
2. **Source invariance (new test, arm 8).** Per axis, the min pairwise cross-view |r| INSIDE each
   capture source at matched n = 20,000 (sources below that n are not scored); an axis whose
   views agree only when sources are mixed is `source-bound` (min over sources < 0.3). Badge,
   never a filter. "Environment axis" in the report = not capture-suspect ∧ not capture-content
   ∧ not source-bound; `seasonal` is reported beside it, not counted against it.
3. **GPU evaluation of the deflated null (arm 7).** s32 on disk is untouched; at run time the
   permutation null's (n × r)ᵀ(n × r) products run on the GPU in strict fp32 (TF32 off) with the
   SAME permutation stream and the same float64 eigen-solve; certified per-perm (max relative
   difference < 1e-3 vs the CPU implementation on the battery field) and, on real data, by the
   identity gate on axes 1–30 plus the registered K curve. Reason: 1.3 h/component on CPU made
   the count-to-the-floor a week-long job with no checkpoint.
4. **Capture-term list** adopted as `env_axes/capture_terms.txt` (the draft + the source /
   platform names the caption models emit as terms: google, mapillary, apple, streetview, dash,
   webcam). Editable; the partition version is recorded in every report.

## Amendment 2 (2026-09-03 16:00 — the DINO track; BEFORE any FD real-data use)
User ruling 2026-09-03: "investigate the global and local dimensions and axes more specifically on
the DINOv3 models, even derive DINO specific regions and clusters … cross backbone is great, but
conservative and may be limiting our access to information unnecessarily." Recorded reasoning: the
agreement floor has never been the binding gate (pairwise 0.84–0.93 at the registered stop;
stability bound), and the 0/324 cluster outcome came from within-7B tests; what the shared frame
costs is by construction — MCCA returns only directions AIM and V-JEPA2 also carry. The DINO track
therefore adds information rather than loosening a gate. **FD is promoted from a tagged sensitivity
to a first-class frame; F3 stays the family-general reference the tags are measured against.**
1. **DINO global axes** = the FD frame (§2), unchanged; count to the floor; tags kept. Within-7B
   sensitivity: 7B CLS × 7B 8×8 patch-mean on the 200,000-frame fit sample (pooling invariance
   inside one model) — runs when the 7B fit-sample 8×8 pass (`v2/patch_stream_prereg.md`) lands;
   listed as pending until then.
2. **DINO regions** = the existing certified 7B variety-field zones: `zone_z_joint_k48` is the
   joint of the 7B DIMENSION and 7B APPEARANCE fields (s27), computed from 7B alone; the
   cross-backbone Jaccard in s34 was a tie-break badge only. No re-cut. (Correction of the design
   note that called them "mixed across backbones".)
3. **DINO local axes** = s34 run on the FD frame: residualize 7B and ViT-L on the FD global span,
   same ladder, same tests; output `O7/local_axes_FD/`; s34 takes `--frame FD` (variants, global
   axes, partner rows from the FD frame; instrument otherwise verbatim; battery re-run, marker
   re-pinned).
4. **Names, DINO-only channel:** ViT-L patch-level term localization (s37 channel B + direct
   localization) for every F3 and FD axis pole — runs when the region-token fit-sample gather
   (`outputs_v2_vitl/region_axes/gather/fit8_aligned.npy`) and the text-term matrix exist (the
   patch downstream chain, peer-owned); until then channel A only, stated in the report.
   Implemented 2026-09-04 as `graph_pipeline/s38b_channel_b.py` (own battery / marker so the
   sha-pinned s38 lane stays untouched): pole = top/bottom decile of the axis score over the
   200,000 fit frames; term profile = mean region·term cosine of the pole's 64-cell tokens minus
   the corpus mean, ranked; localization = per-cell mean similarity to the pole's top-10 terms,
   pole minus all, z against 50 block permutations of the pole labels (5 km); env share of the
   top-15; agreement with channel A = overlap@10 of the verbatim lists (`language_agree` ≥ 3;
   Spearman not computed for frame axes — channel A persists top-20 only).
   Amendment 2026-09-05 00:20 (after the first F3 channel-B run, before FD): exact-string
   overlap scored 0/70 although the two channels read the same content (channel A ranks single
   words, the DINO.txt text tower ranks multi-word phrases — "tranquil woodland setting" vs
   "canopy"); the agreement statistic is now WORD-level — a channel-A term counts as matched
   when all of its content words occur in the words of channel B's top-10 (stop-word list in
   the module); the exact-string count is reported beside it. Battery gate added; F3 re-run.
   Same night, two more (recorded before the FD channel-B run): (a) localization is the
   WITHIN-FRAME relative profile (cell minus frame mean, pole vs all) — the absolute version
   was dominated by the frame-level term offset and read nearly uniform over cells; (b)
   `dirt` removed from the capture list (captions use it for dirt trails / roads; channel B
   showed "dirt hiking trail" poles being mis-scored as capture) — `capture_terms_CHANGELOG.txt`.
5. **DINO clusters:** the 7B Leiden communities (`cluster_labels_leiden.parquet`, tested within 7B
   by s07g→s14: 0/324 candidate signatures, capture-confounded) are reported to the Element Atlas as
   DINO modes within the continuum; the signature gate is NOT re-run.
Sequence: F3 extension (running) → FD gather + derive when the ViT-L stream certifies → FD
attribution/extent/names → s34 on FD → channel B when its inputs land.

## Amendment 3 (2026-09-05 08:45 — direction naming in the shared image–text space; BEFORE any run)
User: "we're triangulating axis labels in a shared embedding space … triangulate the terms in a global
embedding space as well … push the axis naming further using just the two DINO models" ("Go ahead").
Rulings recorded the same morning: names stay top-5 verbatim terms per pole; every emitted term is
kept, none flagged (the term-category inventory — apparatus, impossible place, evaluative, activity,
vehicles, transient light, viewpoint, lemma fragments — is recorded for later rulings).
1. **Text-aligned DINO frame FDt** = 7B native CLS × ViT-L DINO.txt GLOBAL vector (the 2048-d
   `global` of every sidecar = concat of the projected CLS and the mean aligned patch token, the
   image side of `encode_image_with_patch_tokens`, L2-normed at load), same anchor rows, same s32
   instrument, GPU null, max_k 128; family tags vs F3 as for FD; subspace overlap with FD reported
   (what the alignment head changes).
2. **Channel C — direction naming.** The 11,571 measured terms are embedded in the same global
   space (`embed_texts` → T_full, Meta 80-template averaging, L2-normed; `region_terms/
   text_full_matrix.npy`). For every FDt axis, cos(term vector, ViT-L loading) for all terms; z per
   term against a hub-corrected null: 500 random unit directions drawn in the image-global data
   covariance (Σ^½ r, Σ from the anchor rows), per-term mean/sd of the cosine — terms that align with
   every image direction get no credit. Positive pole = top-5 terms by z (+ sign), negative pole =
   top-5 by −z; significance = |z| ≥ 3 reported. No frames, no poles: the axis DIRECTION is named.
3. **Terms as points in the axis frame.** Coordinates of every term on the K axes (the same
   cosine matrix, z-scored) → `term_coordinates.parquet`; vocabulary legibility = max |z| over axes
   (a term with no axis at |z| ≥ 3 is "not carried" by the frame); term clusters in the K-space
   (k-means, k selected by silhouette over 8–64; reported, not gating) give pole-level term groups.
4. **Patch-space directions (frame FDp, fit sample).** 7B CLS × mean of the 64 aligned region tokens
   over the 200,000 fit frames (`region_axes/gather/fit8_aligned.npy`), s32 instrument at n = 200k
   (rank grid {64, 128, 256}; the fit sample is stratified per source × 5 km block; 5 km blocks);
   direction naming against `text_patch_matrix` (the patch projection); localization = per-cell
   projection of each frame's region tokens on the axis (z of pole frames vs all, block null).
5. **Triangulation table.** Per axis: channel A (captions), channel B (region tokens of pole frames),
   channel C (direction) top-5 each; word-level overlaps A–B, A–C, B–C; `triangulated` = a word shared
   by all three. Disagreement is reported, never resolved by hand.
Battery (own module `s38c_direction_naming.py`, marker): (a) a planted term direction is the top term
of an axis built along it, |z| ≥ 3; (b) a planted hub term (aligned with the data mean) gets |z| < 3
on random axes; (c) the planted term sits at the extreme coordinate of its axis; (d) patch-space:
planted direction recovered from synthetic tokens, planted cells localized. Ø audit on every term.
Outputs `O7/env_axes/FDt/`, `O7/env_axes/FDp/`, `region_terms/text_full_matrix.npy`,
`env_axes/triangulation_{FDt,FDp}.{parquet,md}`.
Amendment 3a (2026-09-05 22:40, AFTER the first FDp channel-C run, BEFORE FDt's): ranking by z alone
promoted off-manifold abstract terms whose null sd is tiny ("recommend", "price", "international";
thousands "significant" on one pole). Rule now: z ≥ 3 against the hub-corrected null is the
SIGNIFICANCE gate; the actual cosine with the loading is the RANK (significant terms first, by
cosine). The first FDp table is superseded (re-run with the amended rule); battery arms use the
same rule.
Amendment 3b (2026-09-05 22:55, AFTER the second FDp run, BEFORE FDt's; supersedes 3a): even with
the cosine rank, text-space hubs aligned with the image MEAN direction ("urban noise", "intriguing",
"elegant") outranked concrete terms — the raw cosine null does not center the data. Channel C's
statistic is now the **covariance-weighted correlation** corr(t, a) = tᵀΣa / √(tᵀΣt · aᵀΣa) with Σ
the centered image data covariance (rank 512): exactly the correlation, over the corpus, between a
term's image similarity and the axis score, computed in closed form. Off-manifold and mean-aligned
terms contribute nothing. Significance = corr ≥ 0.3 (the registered agreement-floor convention) and
z ≥ 3 against 500 random directions in the data covariance; rank = corr. Term coordinates and the
legibility map use the same statistic (legible = |corr| ≥ 0.3 on some axis). Battery arms re-based
on a field with a MEAN-aligned hub (no variance) and planted variance along the planted terms; all 8
gates PASS. The second FDp table is superseded.

## 10. Language
No prompts anywhere. Names are measured terms verbatim, cited with the channel and the z.
Axes are numbered within their frame (F3-k, FD-k); the frame is always stated.
