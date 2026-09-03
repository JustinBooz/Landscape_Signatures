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

## 10. Language
No prompts anywhere. Names are measured terms verbatim, cited with the channel and the z.
Axes are numbered within their frame (F3-k, FD-k); the frame is always stated.
