# Whole-view exterior sufficiency: independent photographic controls

25 September 2026. Two previously frozen exact-UID photograph panels
were scored **after** their direct visual verdicts: the equal-source
160-photo intact-cohort audit with nine clear failures, and the
192-photo high/low review-queue challenge with 26 clear failures.
All other images in each panel showed useful exterior at the review
scale, sometimes with apparatus or appearance confounds. The checks
join original global rows to the already complete full-corpus ViT-L
8×8 role summary; `scripts/one_off/audit_scene_exterior_sufficiency.py`
persists per-photo rows, source-input hashes and a result receipt under
`graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/scene_exterior_sufficiency_audit/`.
No caption, STL label or coordinate supplies a photographic verdict.
This is a threshold-free, post-hoc ranking diagnostic, not a new mask.

| Frozen panel | Clear failures | Low mean landscape mass AUC for failure | High mean uncertain mass AUC | High mean tunnel mass AUC |
|---|---:|---:|---:|---:|
| Equal-source intact 160 | 9 | **0.929** (photo-bootstrap 0.843–0.993) | **0.994** (0.982–1.000) | 0.854 (0.729–0.949) |
| Queue-stratified 192 | 26 | **0.883** (0.806–0.945) | **0.918** (0.856–0.969) | 0.730 (0.635–0.812) |

Mean capture-atom mass is less informative for scene failure (AUC
0.706 and 0.651, respectively); a cave or portrait need not look like
camera hardware. The 192 panel was explicitly selected on uncertain
atom share and tunnel/night motif, so its uncertain/tunnel AUCs are
**selection-confounded** and are not an independent replication of
those specific rankings. Mean landscape mass was not the selector,
though correlated with it. The 160-panel nine failures are a
conservative lower bound, and its bootstrap interval is wide because
there are only nine failures. Neither panel estimates national
prevalence or supports automatic rejection at an observed cutoff.

The separate 96-photo cell audit exposes a crucial counterexample:
Mapillary expansion row **15267004** is severely defocused and has no
readable exterior at 8×8 scale, yet its mean landscape-consistent mass
is **0.810**, close to the intact-exterior median in that panel
(approximately **0.814**). Thus atom evidence can prioritize likely
enclosures/non-environmental views but cannot by itself certify
**visibility**. Sharpness/obscuration must be an independent continuous
review cue, with snow, fog, rain, night and overexposure assessed by
whether actual exterior remains readable rather than automatically
excluded. A clean scene-sufficiency decision should abstain when cues
conflict, and route the exact original for review or finer inspection.

This completes the evidence basis for a two-stage *candidate*:
whole-view sufficiency evidence first, then the independently validated
within-image region-atom ranking on mixed views. It does **not** yet
choose a safe scene-admission threshold, validate boundary deletion,
or authorize calling the current 15.9M ViT-L reconstruction clean.
Those operating decisions need prospective all-source error costs and
downstream axis/region stability under plausible masks.
