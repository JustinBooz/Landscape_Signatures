# Bidirectional model — v2 retrain plan (§B2 fold-in)

**Driver:** `bidirectional_model/_run_v2_retrain.sh` (manual launch only; `--dry-run` prints the
resolved plan). **Corpus:** Dataset v2, `LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096`
(`graph_pipeline/outputs_v2_7b`, N2≈13.8M). **Source:** `v2/DEFERRED_BACKLOG.md` §B2 shortlist
items 3–4 (+ the optional StabilityHead enable, adopted here as default-on).

## 1. What changes vs the v1 model of record (`phase6_structured`)

| Change | Mechanism | Default in the v2 recipe |
|---|---|---|
| **MDN density calibration** (cov@90 ~0.69 → target 0.90 — the single standing quantitative open item, flat across phases 4–6) | (a) in-training interval-coverage term: `train.py --cov-calib-weight` → `loss.coverage_calibration_loss` (soft-ECDF coverage penalty at nominal 50/90 on the batch, differentiable via a sigmoid HPD-mass estimator; **0.0 default = byte-identical objective**); (b) post-hoc scalar variance temperature: `eval_field.py --fit-sigma-temp` (alias `--calibrate-density`) fits `s` on half the held-out spatial-split val queries so cov@90 hits 0.9, reports cov@50/80(≈ECDF)/90 before/after on the other half, saves `variance_temperature` in `calib_*_calibration.json` next to the checkpoint deliverables (apply at inference as `scale_tril *= s`) | `--cov-calib-weight 0.1` (env `BIDIR_V2_COV_CALIB_WEIGHT`); post-hoc scaler always runs in stage 6 on both checkpoints |
| **phase-6b/6c fold-in** | structured-sphere retrain adopts the 6c recipe verbatim (`_run_phase6c_structured.sh`): learned Kendall-Gal block weights (`--uncertainty-weight-blocks`) + λ-ramped source adversary (`--source-adv-weight 0.3 --source-adv-lambda-ramp --source-adv-lambda-max 2.0`) on **source-residualized block targets** (`--residualize-source-targets`, targets from `residualize_block_targets.py`); and — the missing half — an `eval_field_deliverables` pass on BOTH the plain field recipe and the 6c candidate, so 6c is promoted/rejected on numbers instead of remaining trained-but-unevaluated | on (stage 5) |
| **StabilityHead ON** | `--stability-head --stability-weight 0.1` (env `BIDIR_V2_STABILITY_WEIGHT`); built+wired since phase-4 (`model.StabilityHead`, `loss.stability_target` BCE vs the batch co-association), leakage-safe (`z_img` only), never enabled in v1 — enabling turns the s07g continuum verdict into a queryable per-image core-vs-boundary transition score (Röstigraben / lakeshores) | on (stage 5) |

Everything else (hedge MDN 128 comps, WS2a adaptive geo-sigma + spread 0.1, WS2b edge 0.1,
coassoc 0.2 over the native Leiden ensemble, B=8192, coords_hires, buffered `spatial_block`
split) is the phase-4/6 recipe unchanged — the comparison isolates the three B2 items.
RankHead stays OFF (B2 optional; needs the v2 WS1 s19 local-ID artifact and a separate
decision that the adaptive-rank field is a wanted deliverable). Tier-C flow matching stays
unbuilt (D). The canonical clustering is untouched throughout.

## 2. B2 rationale (why these three, why now)

The backlog's closing recommendation: during the phase1→6 retrain on the corrected corpus,
fold in the deferred items where "designed but off-by-default" becomes "trained on the
corrected corpus" at low marginal cost. Density calibration closes the only standing
quantitative open item on the field; the 6c eval pass closes the "trained but never
evaluated into deliverables" gap (6b/6c exist only as checkpoints today); StabilityHead is a
zero-risk additive output (weight-gated, z_img-only) that makes the continuum finding
queryable per image. Field metrics were flat across phases 4–6, so none of this is expected
to move the clustering verdicts — the deliverable is a better-calibrated, more queryable
field on v2, plus an evidence-based keep/drop decision on the 6c recipe.

## 3. Stage chain (strictly sequential, artifact-gated via `test -s`, resumable)

0. **preflight** — requires `outputs_v2_7b/{manifest.parquet, embeddings_normed.mmap +
   shape, V2_ALIGNMENT_ATTESTED.marker, leiden ref labels, ≥2-run native ensemble,
   geodata/LABES sidecars, s15/s16 parquets}`; refuses any non-`outputs_v2_*` output dir and
   a set `BIDIR_SKIP_ALIGNMENT_GATE`. (`data.py` now resolves the alignment gate to
   `V2_ALIGNMENT_ATTESTED.marker` under `*_v2` — the v1 repair marker never certifies v2 rows.)
1. **caches** — `rebuild_artifacts --spec coords_hires` refits encoder caches keyed `*_7b_v2`;
   splits are the seeded in-train buffered `spatial_block` mode (passed explicitly everywhere).
2. **§6.3 field gate** — `eval_field --space raw --split spatial_block --prior-floor-eps 0.05`;
   the driver STOPS unless GO (mean gain > 0.1 nats AND > 60% queries positive — the same rule
   `train.check_field_gate` re-checks).
3. **backbone** — phase1-equivalent `coords_only` run (`checkpoints/v2_phase1_backbone`).
4. **field recipe** — phase-4 recipe + coassoc (`checkpoints/v2_phase4_field`) = the PLAIN baseline.
5. **structured (6c)** — `build_semantic_subspaces → precompute_block_targets →
   residualize_block_targets` (needs the v2 `flora_vflora/v_flora.npy` + `arch_varch/v_arch.npy`
   channel extractions — separate GPU lanes, NOT launched by this driver), then the 6c retrain +
   StabilityHead + cov-calib (`checkpoints/v2_phase6c_structured`).
6. **deliverables** — `eval_field_deliverables` on both checkpoints; `--fit-sigma-temp` on both
   (cov@90 before/after + saved temperature); joint-space §6.3 probe on the candidate; verdict.

## 4. Expected artifacts

- `checkpoints/v2_phase1_backbone/`, `v2_phase4_field/`, `v2_phase6c_structured/` (each:
  `final.pt`, `best_val_nll.pt`, `metrics.jsonl`)
- `eval/v2/field_report.{json,md}` (§6.3 gate), `field_report_joint_phase6c.{json,md}`
- `eval/v2/field_deliverables_v2_phase4.{json,md}`, `field_deliverables_v2_phase6c.{json,md}`
- `eval/v2/calib_v2_phase4_calibration.{json,md}`, `calib_v2_phase6c_calibration.{json,md}`
  (incl. `variance_temperature`; cov@50/90 before/after on the held-out report half)
- `eval/v2/v2_recipe_verdict.md` (§5 rule applied)
- `outputs_v2_7b/subspaces/{B_veg,B_arch_perp,z_mean,veg_coords,arch_coords,arch_present,
  source_id,veg_coords_resid,arch_coords_resid}.npy`
- logs: `bidirectional_model/v2_retrain_logs/driver.log`

## 5. Promote/reject rule (pre-stated)

**PROMOTE `v2_phase6c_structured` to model of record iff** (vs `v2_phase4_field`):
field does not regress — MDN gain ≥ plain − 0.05 nats AND median mode error ≤ plain + 1 km —
AND in-model calibration is no worse — |cov@90 − 0.9| ≤ plain's |cov@90 − 0.9|.
Otherwise **REJECT** (the plain field recipe stays of record; the 6c checkpoint is kept as an
evaluated negative). The source-adversary readout (`source_adv_acc`, chance 0.167) and the
post-hoc temperature are reported alongside but are not gates. Inference should apply the
promoted checkpoint's fitted `variance_temperature`.

## 6. HOLD — do not launch

**Do not launch until (a) the v2 extraction/clustering lands** (manifest +
`V2_ALIGNMENT_ATTESTED.marker` + native4096 reference/ensemble Leiden + s15/s16 + re-keyed
sidecars in `outputs_v2_7b`) **and (b) the WS-F M1 gates pass**, and the user gives the go.
The driver is started manually only (systemd-run pattern in its header); it never launches
the extraction, clustering, or channel-extraction lanes itself, and stage 0 hard-fails on any
missing input. `--dry-run` is safe at any time.
