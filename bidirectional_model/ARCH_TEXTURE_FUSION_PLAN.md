# Architecture/Texture fusion — executable plan (saved 2026-07-08)

**Status: APPROVED NEXT STEPS, not yet started.** This is the follow-on to the 2026-07-06→08
program recorded in `bidirectional_model/AUDIT_2026-07-06.md` (Addenda 1–6). It is written to
be executable without additional context. Read the **Contracts & house rules** section before
running anything. NOTE: `bidirectional_model/fusion_spec.md` is a DIFFERENT document (the
cross-backbone DINOv3×V-JEPA fusion) — do not confuse the two.

## 0. Context and evidence (why this plan looks the way it does)

- **Architecture channel: LICENSED.** `v_arch` (building-pixels crop-and-re-embed, 25,145
  frames, `graph_pipeline/outputs/arch_varch/`) predicts construction year within
  building-density bands at R² 0.177 vs 0.124 for the buildings-removed control
  (`outputs/flora_arch_gate/arch_within_band_report_{varch,nonarch_ctrl}.md`). The arch AUX
  head (targets from geodata, no descriptors needed) is already trained in
  `checkpoints/phase5_arch/` and improved the field (+1.78 nats MDN gain, 19.8 km mode error).
- **Texture direct-appearance channel: REJECTED.** `v_texture` (99,677 frames,
  `outputs/flora_vflora/`, files named `v_flora*` for legacy reasons) collapses to R² ≈ 0
  within every elevation band and is ≈ its vegetation-removed control everywhere
  (`within_band_report_{vtexture,nonveg_ctrl}.md`). One pre-registered fallback remains:
  the L3 teacher projection (F-0.1 below). λ_f stays 0 unless F-0.1 passes.
- **Teacher artifacts (T2/T3 complete 2026-07-08 11:55):**
  `outputs/flora/teacher/prototypes.npy` = **(3056, 4096) float16** (2,474 species + 115
  genus + 467 genus_sparse rows; index in `prototypes_index.parquet`),
  `teacher_embeddings.npy` (71,749, 4096) + `teacher_labels.parquet`.
- **Coverage is the binding constraint** for any fusion: v_arch covers 0.35% of the 7.2M
  rows, v_texture 1.4%. Full-scale use needs either scale-up extraction or distillation
  (tested in F-0.3).
- **Open question F-0.2 must answer before any model input-fusion:** the whole-scene
  embedding already CONTAINS the building pixels; whether v_arch adds information beyond
  `z_img` is unproven (its proven value so far is attribution/licensing via controls).

## Contracts & house rules (violating these invalidates results)

1. **Leakage (§6.4, CLAUDE.md):** v_arch/v_texture/teacher projections are IMAGE-derived →
   allowed as image→location inputs. Geodata/LABES/building tables remain TARGET-only.
2. **F8:** everything that touches manifest/sidecars goes through the `bidirectional_model.data`
   layer or asserts `global_index == arange(N)` itself. Never positional loads without that check.
3. **Canonical untouched, no crowning:** fused tags are labeled COMPARISON AXES. Never modify
   `outputs/embeddings_normed.mmap`, never promote a fused tag, never overwrite canonical
   Leiden artifacts. New artifacts get NEW paths.
4. **Splits:** anything reported uses `train.spatial_block_split` (2 km blocks, 1 km buffer)
   or the gate machinery's spatial-block CV + 5 km buffer. The burst split is reproduction-only.
5. **Env:** conda `baukultur_vpr` via ABSOLUTE paths
   (`/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python` or
   `/home/jubooz/anaconda3/condabin/conda run --no-capture-output -n baukultur_vpr python`).
   Never `.venv`, never `uv`. GPU Leiden (s06) needs the `rapids_umap` env (see memory
   "GPU env routing") — everything else here runs in baukultur_vpr.
6. **Long/GPU jobs:** one strict-sequential systemd user lane per job:
   `systemd-run --user --unit=<name> -p ManagedOOMPreference=avoid bash <abs-driver.sh>`,
   with the standard no-stomp GPU gate (memory.used < 2048 MiB AND no compute apps except
   gnome-remote-desktop, 2 consecutive 120 s checks), Slack notify via `WEBHOOK_URL` in
   `$REPO/.env`, fail-fast with rc checks. NEVER two GPU lanes in parallel. NEVER edit a
   running bash driver file.
7. **Crash resilience (extractors/inference-over-memmap):** checkpoint + resume; treat
   rc 99 (CUDA), 134 (heap abort), 139 (segfault) as retryable-from-checkpoint, ≤24 attempts;
   CUDA errors inside python = mark in-flight chunk failed + flush + `sys.exit(99)`.
8. **Heredocs that need numpy/pandas use the CONDA python binary directly**
   (`/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'EOF'`); system `python3` has
   no numpy (killed a lane on 2026-07-08). `conda run python -` does NOT forward stdin.
9. **Tests before launches:** every code change lands with smoke tests;
   `CUDA_VISIBLE_DEVICES="" .../bin/python -m pytest bidirectional_model/tests/ -q`
   must be green (currently 118) before any lane launch.
10. **Reporting:** each stage appends an addendum to `AUDIT_2026-07-06.md` (or a successor
    audit file) and updates the project memory. Deliverable files live in the repo, not /tmp.
    No stale results: superseded reports are replaced, not annotated.

---

## Stage F-0 — three cheap decisive pre-tests (~1 day, mostly CPU; run all three)

### F-0.1 Texture teacher projection (T4 probe) — texture's last stand

**Purpose:** does the *compositional reading* (similarity to species/genus prototypes) carry
within-elevation signal that raw appearance did not?

**Steps:**
1. New script `bidirectional_model/build_vtexture_proto.py` (CPU, ~minutes):
   - Load `outputs/flora_vflora/v_flora.npy` (99,677×4096 f16) → float32, L2-normalize rows.
   - Load `outputs/flora/teacher/prototypes.npy` (3056×4096 f16) → float32, L2-normalize rows.
   - `S = V @ P.T` → (99,677, 3056) cosine similarities, float16.
   - Also build the genus-aggregated variant: group prototype columns by
     `prototypes_index.parquet` genus (species rows share their genus; `taxon.split()[0]`),
     per-genus MAX over columns → `S_genus` (99,677, n_genera).
   - Save `outputs/flora_vflora/v_flora_proto.npy` (S) and `v_flora_proto_genus.npy`
     (S_genus). The gi file is the existing `v_flora_gi.npy` (row-aligned by construction —
     same row order as v_flora.npy).
2. Run the pre-registered probe on BOTH variants (CPU, nice, ~5 min each):
   ```
   cd /home/jubooz/landscape_signatures
   nice -n 10 /home/jubooz/anaconda3/condabin/conda run --no-capture-output -n baukultur_vpr \
     python -m bidirectional_model.eval_texture_within_band \
     --descriptor graph_pipeline/outputs/flora_vflora/v_flora_proto.npy \
     --descriptor-gi graph_pipeline/outputs/flora_vflora/v_flora_gi.npy --tag vproto
   ```
   (and `--descriptor .../v_flora_proto_genus.npy --tag vproto_genus`)

**Decision rule (pre-registered):** GO iff, in the report's headline table, at least 2 of
axes 1–3 have **within-band mean R² ≥ +0.05**. Otherwise **λ_f = 0 permanently**; record the
NO-GO in the audit and close the texture-channel question (three instruments + the fallback
will then all agree).

### F-0.2 Marginal-information test for v_arch (gates ALL of Stage F-2)

**Purpose:** does v_arch add anything BEYOND the whole-scene embedding, which already contains
the building pixels?

**Steps:**
1. New script `bidirectional_model/build_varch_concat.py` (CPU, ~1 min):
   - `gi = np.load("outputs/arch_varch/v_arch_gi.npy")` (25,145 sorted global indices).
   - Gather `z = embeddings_normed.mmap[gi]` (use `bidirectional_model.data.open_embedding_memmap()`
     + sorted gather; rows are already L2-normed) → float32.
   - `va = np.load("outputs/arch_varch/v_arch.npy")` → float32, L2-normalize rows.
   - Save three descriptors to `outputs/arch_varch/`:
     `desc_zonly.npy` = z; `desc_concat.npy` = `[z/√2 ; va/√2]` (25,145×8192, f16);
     (optional third: `desc_varch_resid.npy` = va − ẑ(va|z) via ridge, for attribution).
2. Run the arch probe on both, SAME support (the script auto-restricts to descriptor gi):
   ```
   nice -n 10 conda run ... python -m bidirectional_model.eval_arch_within_band \
     --descriptor graph_pipeline/outputs/arch_varch/desc_zonly.npy \
     --descriptor-gi graph_pipeline/outputs/arch_varch/v_arch_gi.npy --tag zonly
   ```
   (and `--descriptor .../desc_concat.npy --tag zconcat`)

**Decision rule:** input-fusion (Stage F-2) proceeds iff
`R²(zconcat) ≥ R²(zonly) + 0.03` in BOTH the GLOBAL row and the `dens 32-1000` row.
Otherwise **drop Stage F-2 entirely** — the arch story is the aux head (already trained,
phase-5) + the λ-typology (F-1).

### F-0.3 Distillation fidelity (decides F-1's coverage path)

**Purpose:** can a head g: z_img → v_arch reproduce the crop descriptor from the full frame,
giving full-N coverage without a 1–2 GPU-day extraction?

**Steps:**
1. New script `bidirectional_model/eval_arch_distill_fidelity.py` (CPU, ~30 min):
   - Data: the 25,145 (z, v_arch) pairs from F-0.2 step 1 (reuse `desc_zonly.npy` + normalized
     v_arch).
   - Spatial-block 5-fold CV with buffer: reuse `eval_texture_arch_gate.block_id/make_folds/
     train_mask` on the frames' LV95 coords (join via manifest by gi — assert
     global_index-ordered). Blocks 20 km, buffer 5 km.
   - Models per fold: (a) Ridge(alpha=10) z→v_arch; (b) the small MLP from
     `eval_texture_residual_headroom.fit_mlp` (in=4096, out=4096, 25 epochs) — crib, don't
     re-derive.
   - Metric: held-out **mean cosine(ĝ(z), v_arch)** (L2-normalize predictions first),
     reported per fold + pooled, for ridge and MLP.
   - Output: `outputs/arch_varch/distill_fidelity.md` + `.json`.
**Decision rule:** cosine ≥ 0.85 → distillation path for F-1 (path A). 0.75–0.85 → prefer
scale-up (path B) but distillation acceptable if GPU time is scarce. < 0.75 → path B required.

**F-0 lane:** all three are CPU-safe together; run as ONE sequential nice-10 driver
(`_run_f0_pretests.sh`, pattern-copy from `_run_varch_acceptance_only.sh`), notify per step,
write `F0_PRETESTS_DONE.marker`. Then STOP and report — F-1/F-2 need the decision rules applied
and (for scale-up) an explicit user OK for the GPU-days.

---

## Stage F-1 — the λ-typology (the flora/arch spec's deliverable) [gated on F-0.3 path choice]

**Goal:** a labeled family of architecture-forward typologies
`z_repr(λ) = [z_img ; λ·v̂_arch]` run through the existing pipeline as comparison-axis
reduction tags. Canonical untouched.

1. **Full-coverage channel v̂_arch (7,215,142 × 4096 f16):**
   - Path A (distilled): batch-infer g over `embeddings_normed.mmap` (GPU, chunked 8192,
     checkpointed like the extractors; ~1–2 h) → `outputs/varch_distilled.mmap` (+ shape json).
   - Path B (scale-up): rerun the varch lane with `--per-band 30000` (covers all ~189k
     reachable near-building frames; 1–2 GPU-days), then distill from 189k pairs (better g),
     then path A's inference.
   - **Semantics of absence:** frames with no building within 50 m get v̂_arch := 0
     (a meaningful "no built fabric" signal, not missing-at-random) — implement by zeroing
     rows where geodata `nearest_gwr_distance_m > 50` (load via the data layer, gi-verified).
2. **Fused tag matrices:** for λ ∈ {0.25, 0.5, 1.0}: per-block L2 (z block already normed;
   normalize v̂ block), concat `[z ; λ·v̂]`, renormalize rows → write to the path returned by
   `graph_pipeline.config.reduced_embeddings_path("archfused_l{025,050,100}")` + matching
   `reduced_shape_path` json (read that function's default branch for the exact naming — do
   NOT hardcode a guessed path). 8192-D f16 × 7.2M ≈ 118 GB per λ — check disk first;
   if tight, run λ = 0.5 only (the family can be extended later).
3. **Pipeline runs:** for each tag:
   `LANDSCAPE_VARIANT=7b REDUCTION_TAG=archfused_l050 REFERENCE_ONLY=1
   conda run -n baukultur_vpr python run_pipeline.py --start 4` (kNN s04 → graph s05 →
   Leiden s06; s06 GPU needs rapids_umap per the env-routing memory, else CPU fallback is
   automatic but slow). One lane per tag, strictly sequential.
4. **Pre-register the comparison BEFORE looking at results** (`config/archfused_comparison.yaml`):
   AMI(fused, canonical); per-community building-era composition shift (join geodata year);
   STL purity/enrichment delta (s12b machinery); s11 spatial coherence delta; verdict language
   ("the λ-knob splits communities X,Y along era gradients" — never "better clustering").
5. Deliverable: `graph_pipeline/outputs/archfused_comparison.md` + audit addendum.

## Stage F-2 — model input-fusion (phase-6) [gated on F-0.2 GO]

1. `model.py`: optional arch-input adapter, flag-gated, default OFF byte-identical:
   `EmbeddingTower` gains optional `aux_in_dim` — forward takes `(emb, aux, aux_mask)` and
   concatenates `[first-block features ; adapter(aux)·mask]` before the remaining blocks;
   adapter = LayerNorm→Linear(4096→256)→GELU. Missing rows: aux=0, mask=0.
2. `data.py`: descriptor bank loader (`varch_distilled.mmap` full-N, or sparse real +
   mask from gi), wired through `fetch_batch` as `arch_desc`/`arch_desc_mask` (fp16, same
   sorted-gather trick as embeddings).
3. `train.py`: `--arch-input <mmap>` flag; phase-6 = the phase-5 recipe + this flag
   (keep the arch AUX head too), 25k steps B=8192, ckpt-dir `checkpoints/phase6_fusion`.
   Lane-pattern driver with the floored §6.3 gate + in-lane eval (copy `_run_phase5_arch.sh`).
4. Judge against phase-5 baselines: MDN gain +1.78 / mode 19.8 km / cov@90 0.70 /
   spread-ρ −0.42 / joint +1.91. Report deltas; smoke tests for adapter identity-when-off.

---

## F-0 RESULTS (2026-07-08, `outputs/arch_varch/f0_pretests.log`)

| test | result | rule | verdict |
|---|---|---|---|
| F-0.1 texture proto | within-band ax1–3 mean +0.012 (vproto), +0.012 (genus); GLOBAL ~0.53 collapses | ≥2 axes ≥+0.05 | **NO-GO — λ_f=0 PERMANENT** |
| F-0.2 arch marginal | concat vs z-only: GLOBAL +0.158/+0.120 (Δ+0.038 PASS), dens32+ +0.182/+0.159 (Δ+0.024 fail) | +0.03 in BOTH | **NO-GO (soft) — skip F-2 adapter** |
| F-0.3 distill z→v_arch | ridge **0.736** (folds 0.731–0.739), MLP 0.669 | ≥0.85 distil / <0.75 scale-up | **path B (scale-up) for genuine full-coverage** |

**Interpretation (decisions applied):**
- **Texture closed.** Compositional reading recovered nothing raw appearance didn't — 4th
  agreeing instrument. λ_f=0 forever; do not revisit without a new descriptor family.
- **Arch aux head is the validated win** (phase-5: +1.78 nats, 19.8 km). Keep it.
- **F-2 (model input adapter): DROP.** Marginal signal real but modest (Δ0.024–0.038) and
  below the pre-registered bar; the aux head already pulls most building structure into z_img.
- **F-1 coverage:** distillation caps at 0.736 (stable) — ĝ(z) captures ~74% of the crop
  direction; the independent ~26% is exactly F-0.2's marginal signal. A distilled λ-typology
  (path A) is therefore ~"amplify z_img's building-era directions," NOT independent injection.
  A genuine independent full-coverage v̂_arch needs scale-up extraction (path B, ~1–2 GPU-days,
  needs explicit user OK).
- **Recommended sequence (cheap-first):** run the DISTILLED λ-typology (path A, ~1–2 h GPU
  inference, honest as an "architecture-emphasized reduction tag") as a directional read; only
  if it reorganizes communities along era gradients in a publishable way, THEN justify path B
  scale-up for the defensible version. Alternatively, bank the validated wins (aux head +
  the four acceptance findings) and stop — that is already a complete, publishable result.

---

## SUBSPACE DIAGNOSTIC RESULT (2026-07-08, the reframe — supersedes the F-0 gating)

`eval_subspace_cca.py` → `outputs/arch_varch/subspace_cca_report.md`. Target = the
delta (crop − grayed control), so it isolates the veg/arch-SPECIFIC contribution.

- **Subspaces EXIST, strongly.** Canonical correlations veg 0.95/0.93/0.92…, arch
  0.97/0.96/0.95… A top-16 veg subspace predicts NDVI R² 0.48 and elevation 0.65
  (full-z: 0.56/0.80 — i.e. ~85% of full-z's power in 16 dims). Arch top-16: density
  0.37 (full-z 0.49), building-year 0.07 (full-z 0.18 — year needs more dims; bump
  n_comp to ~32 for arch, or accept density as the stronger arch axis).
- **veg ∩ arch overlap:** median principal angle 40.9°, 5 shared dirs <30° — mostly
  separable (good for Option 1) but a real entangled core (alpine vernacular building
  ↔ alpine vegetation).
- **CONSISTENCY (the headline Q — "do dims stay consistent across images / need to?"):
  the subspace ROTATES with context but the rotation is SEMANTICALLY FREE.** Per-band
  principal angles to the global subspace are 20–30° (median), rising to 51° in the
  alpine 1500 m+ band, with some directions fully context-specific (max ~85–90°) —
  confirming WS1's "frames rotate rather than nest." BUT rotation_cost ≈ 0 everywhere
  (±0.01): a band-local projector predicts the targets NO better than the global
  projector applied in-band. So a single GLOBAL projector is adequate — it loses
  ~15–20% to compactness (16 dims vs full z) but ~nothing to rotation.
- **VERDICT: Option 1 (global subspace reduction-tag) is VALIDATED.** No per-image
  adaptive projector (Option 2/3) needed to capture biome/elevation/density. Caveat:
  the alpine band rotates most + scores lowest, so if alpine differentiation becomes a
  priority, that is the one place a local projector might later help (rotation_cost is
  still only +0.004 there — negligible for now).

**F-1 RUN + VERDICT (2026-07-09 00:44, tag `archfused4096`, λ_a=2, full
REFERENCE_ONLY kNN→SNN→Leiden; `outputs/subspaces/fused_typology_compare.md`):**
AMI(fused, canonical) = **0.753** — the amplification substantially reorganizes the
typology — but canton coherence is **unchanged** (0.2363 → 0.2362 overall; +0.003
in the building-dense stratum; big built communities stay pan-Swiss at max-canton
share 0.11–0.19). **Mechanism:** the 48-d arch subspace mixes regionally-distinctive
vernacular style (the 3.35× residual) with pan-Swiss building-TYPE/urbanization
structure, and type dominates the subspace variance (density R² 0.37 ≫ year 0.07) —
amplifying the whole subspace sorts by building type ACROSS cantons, cancelling the
regional gain. Frame-level canton lift (arch coords alone) does not transfer 1:1 to
typology-level organization.

**Candidate next experiment (not launched):** split the arch coords into
REGION-predictive vs TYPE directions (LDA/CCA of the 48-d coords vs canton on the
25k building frames), amplify only the regional fraction → `archregional4096` tag →
same (fully debugged) lane. ~7 min materialize + ~4.5 h pipeline.

## Prohibitions

- Do NOT retrain/modify phases 1–5 or their checkpoints. Do NOT touch canonical artifacts.
- Do NOT run F-1 path B (GPU-days) without explicit user approval.
- Do NOT interpret within-band `skill_img_vs_geo` as signal when absolute R² ≈ 0 (the geo
  baseline is strongly negative within bands — the 2026-07-08 texture verdict's lesson).
- Do NOT proceed past a failed decision rule "because the code is already written."
- Reduced-tag memmaps MUST be written RAW (`np.memmap(..., mode="w+")`), NOT
  `np.lib.format.open_memmap` — the pipeline reads them via `config.load_memmap`
  (raw + shape.json, no header). An `.npy` header offsets every row into garbage
  (2026-07-08: cos(fused,canonical)≈0 + NaN row 0 caught by a pre-pipeline sanity
  check). Always spot-check `cos(fused,canonical)` (~0.95–0.99 for a gentle λ
  reweight) + finiteness before spending pipeline GPU-hours on a new tag.
