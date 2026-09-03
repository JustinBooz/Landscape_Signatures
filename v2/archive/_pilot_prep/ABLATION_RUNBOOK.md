# Prompt-ablation runbook (Stage-A, v2 VLM concept-derivation campaign)

**Prepared 2026-08-07.** Executes `config/prompt_ablation_preregistration.yaml`
via `graph_pipeline/vlm_ablation.py`. **Nothing below is launched** (yaml
`execution.launches_nothing`); every stage is one command the coordinator runs
after explicit user go-ahead. All selftests pass offline in both envs
(`.../python vlm_ablation.py selftest`).

## Constants (all stages)

```bash
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
PY_BAUK=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
PY_VLM=/home/jubooz/anaconda3/envs/vlm_gemma4/bin/python
# every GPU stage:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID   (default FASTEST_FIRST put the 4090 at index 0)
#   under PCI_BUS_ID: index 0 = RTX 5090 (32 GB, display GPU), index 1 = RTX 4090 (24 GB)
#   HF_HUB_OFFLINE=1               (instrument frozen after prefetch)
#   LANDSCAPE_VARIANT=7b_v2        (anchor routing; v1 dirs are write-refused)
# GPU mapping: gemma4 (12B bf16 ~24 GB weights) MUST run on the 5090
#   (CUDA_VISIBLE_DEVICES=0); qwen35 / molmo2 fit the 4090
#   (CUDA_VISIBLE_DEVICES=1) — two strict-sequential lanes, never parallel
#   models on one card, ONE model per process (fresh CUDA context).
```

Artifacts root: `$PIPE/outputs_v2_7b/prompt_ablation/`
(`frames/ preflight/ captions/ units/ radius/ ground/ scores/ decision/ audit/`).
Logs: `$REPO/v2_data/logs/ablation_*.log`. Long stages use
`systemd-run --user -p ManagedOOMPreference=avoid` with absolute conda paths
(foreground/nohup gets killed; oomd prefers dedicated user units).

## Stage 0 — frame draw (CPU, ~15–30 min, disk-bound tar scan)

```bash
systemd-run --user --unit=abl-draw -p ManagedOOMPreference=avoid \
  --working-directory=$PIPE \
  --setenv=LANDSCAPE_VARIANT=7b_v2 --setenv=OMP_NUM_THREADS=6 \
  $PY_BAUK $PIPE/vlm_ablation.py draw-frames
```

3000 main (2.5 km LV95 cell stratified, largest-remainder, seeded
`SEED=20260807`) + 150 adversarial (qc/aim_outlier_flag.parquet pool —
montage-verified corrupt / dashcam-hood / indoor) + 200 audit earmark (subset
of main). Excludes qc-flagged uids from main; dedup one-per-(source,
sample_key) + exact-coord; resolves JPEGs via embedding_file→tar +
sample_key member (`sample_corpus_images.py` convention). Check
`frames/frames_report.json` marginals (source/image_type/fov_variant vs
corpus) before proceeding.

## Stage 1 — preflight, CPU part (template capture; ~1 min/model, no GPU)

Run per model, separate invocations (vlm_gemma4 env — it holds the pinned
processors):

```bash
cd $PIPE && for M in gemma4 qwen35 molmo2; do
  env LANDSCAPE_VARIANT=7b_v2 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= \
    $PY_VLM vlm_ablation.py preflight --model $M ; done
```

This renders each model's chat template with the image and **no user text**
(canonical Ø form; empty-text fallback captured as evidence), sha256s it, and
**appends a dated amendment block to the prereg yaml** (sanctioned by
`meta.amendment_policy` + `arms.empty.template_rendering`; registered entries
untouched — re-runs are idempotent on an unchanged hash). Review the yaml diff
and commit it before stage 2.

## Stage 2 — preflight, GPU probes (~5–10 min/model, one short load each)

```bash
# 5090 lane (gemma4):
systemd-run --user --unit=abl-pf-gemma4 -p ManagedOOMPreference=avoid \
  --working-directory=$PIPE \
  --setenv=LANDSCAPE_VARIANT=7b_v2 --setenv=HF_HUB_OFFLINE=1 \
  --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID --setenv=CUDA_VISIBLE_DEVICES=0 \
  $PY_VLM $PIPE/vlm_ablation.py preflight --model gemma4 --gpu
# 4090 lane (afterwards, sequentially):
#   same command with --model qwen35 then --model molmo2 and CUDA_VISIBLE_DEVICES=1
```

Gates (yaml `models.*.preflight_gates`): Ø non-degenerate probe batch;
Qwen non-empty + think-free (vllm#35574 class); Gemma channel-tag-strip
residue; Molmo greedy assertion; registry hf_id/revision/bf16 pins.
`preflight_<model>.json` must read `"verdict": "PASS"` with
`gpu_probes_done: true` — **generate refuses to run otherwise.**

## Stage 3 — generation (GPU; the long stage)

15 arm×model cells; Ø/A/B/B-det ≈ 3,150 calls each, C ≈ 6,300 (two channels).
At ~2–4 s/call: ≈2–3.5 h per cell (C double). Two strict-sequential lanes:

```bash
# Lane A — 5090, gemma4, all arms (~15–24 h):
systemd-run --user --unit=abl-gen-gemma4 -p ManagedOOMPreference=avoid \
  --working-directory=$PIPE \
  --setenv=LANDSCAPE_VARIANT=7b_v2 --setenv=HF_HUB_OFFLINE=1 \
  --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID --setenv=CUDA_VISIBLE_DEVICES=0 \
  --setenv=TOKENIZERS_PARALLELISM=false \
  /usr/bin/bash -c 'for A in empty freelist open open_detailed hybrid; do
    '"$PY_VLM"' vlm_ablation.py generate --arm $A --model gemma4 \
      >> '"$REPO"'/v2_data/logs/ablation_gen_gemma4.log 2>&1 || exit 1; done'
# Lane B — 4090, qwen35 then molmo2 (~20–30 h total): same loop with
#   CUDA_VISIBLE_DEVICES=1 and --model qwen35, then --model molmo2.
```

Resumable per record (append-only jsonl, fsync'd); a CUDA fault aborts the
process for a fresh-context relaunch (relaunch the same unit — done work is
skipped). Completion artifact: `captions/arm-<arm>_<model>.DONE.json`.
Decode configs come from the yaml (gemma sampled T1.0/p.95/k64; qwen
T0.7/p.8/k20/presence 1.5, thinking disabled via chat_template_kwargs; molmo
greedy); per-record provenance includes prompt sha, seed, decode, timings.

## Stage 4 — unit extraction (CPU, minutes)

```bash
cd $PIPE && env LANDSCAPE_VARIANT=7b_v2 OMP_NUM_THREADS=6 \
  $PY_BAUK vlm_ablation.py extract
```

Freelist lines ARE units; prose arms via spaCy `en_core_web_lg` **if
installed** (D-A1 decision — see ambiguity register), else the recorded
`heuristic_v1` fallback. Toponym backstop invariant. Extractor identity is
stamped into `units/extract_report.json` and every score artifact.

## Stage 5 — match-radius calibration (HUMAN STEP, blocking)

```bash
cd $PIPE && env LANDSCAPE_VARIANT=7b_v2 $PY_BAUK vlm_ablation.py pairs --n 200
#  -> radius/pairs_for_judgment.csv : human fills `equivalent` (1/0),
#     ~100 equivalent / ~100 close-negative (yaml radius_calibration)
cd $PIPE && env LANDSCAPE_VARIANT=7b_v2 $PY_BAUK vlm_ablation.py calibrate-radius
```

**score/ground/decide refuse to run without `radius/radius_calibration.json`**
(no silent default radius exists). Also fill the hand-audit file now:
`prompt_ablation/audit/hand_audit.csv` with columns `image_uid,readable`
(the 200 earmarked frames; feeds m7's verified-readable set — without it m7
runs PROVISIONAL on the main set).

## Stage 6 — grounding (Molmo2 pointing, GPU 4090, ~1–2 h/arm)

```bash
systemd-run --user --unit=abl-ground -p ManagedOOMPreference=avoid \
  --working-directory=$PIPE \
  --setenv=LANDSCAPE_VARIANT=7b_v2 --setenv=HF_HUB_OFFLINE=1 \
  --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID --setenv=CUDA_VISIBLE_DEVICES=1 \
  /usr/bin/bash -c 'for A in empty freelist open open_detailed hybrid; do
    '"$PY_VLM"' vlm_ablation.py ground --arm $A \
      >> '"$REPO"'/v2_data/logs/ablation_ground.log 2>&1 || exit 1; done'
```

~500 claims/arm, `Point to the {CONCEPT}.` parsed from `<points…>` tags (m6a).
The m6 gate is Ø-anchored — the **empty arm must be grounded too**.

## Stage 6b — one-time gtr-t5-large prefetch (network, before scoring)

```bash
env HF_HUB_OFFLINE=0 $PY_BAUK -c "from transformers import AutoTokenizer, T5EncoderModel; \
AutoTokenizer.from_pretrained('sentence-transformers/gtr-t5-large', revision='51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d'); \
T5EncoderModel.from_pretrained('sentence-transformers/gtr-t5-large', revision='51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d')"
```

(MiniLM `1110a243…` is already cached; both revisions are pinned in
`vlm_ablation.EMBEDDERS`.)

## Stage 7 — scoring (CPU, the long CPU stage: ~hours/arm, up to ~1–2 days total)

```bash
systemd-run --user --unit=abl-score -p ManagedOOMPreference=avoid \
  --working-directory=$PIPE \
  --setenv=LANDSCAPE_VARIANT=7b_v2 --setenv=HF_HUB_OFFLINE=1 \
  --setenv=OMP_NUM_THREADS=8 --setenv=OPENBLAS_NUM_THREADS=8 \
  $PY_BAUK $PIPE/vlm_ablation.py score
```

m1–m10 per arm → `scores/metrics_arm-<arm>.json` + `scores/metrics_summary.json`.
The m2 point estimate is the registered 200 full-pipeline split-halves (the
cost driver — `--splits 25` gives a fast preview pass; the registered run must
be at 200). Second-embedder re-derivation + radius ±20% sweep + hubness/CSLS
run inside the same command.

## Stage 8 — decision (CPU, ~1 h)

```bash
cd $PIPE && env LANDSCAPE_VARIANT=7b_v2 HF_HUB_OFFLINE=1 \
  $PY_BAUK vlm_ablation.py decide
```

Applies `decision_rule_verbatim` (gates → S_norm ranking → B=1000 stratified
bootstrap CIs → equivalence ±5% / burden +10% / Ø rule / straddle→cheaper).
Outputs `decision/verdict.json` (machine) + `decision/decision_report.md`
(human). Emits `PENDING` if any gate is not yet evaluable (missing grounding
or arm-A echo base) instead of guessing.

## Selftests (offline, CPU, no GPU/network — run anytime)

```bash
cd $PIPE && env -u LANDSCAPE_VARIANT HF_HUB_OFFLINE=1 $PY_BAUK vlm_ablation.py selftest
# or per subcommand: vlm_ablation.py <subcommand> --selftest
```

## Ambiguity register (yaml-unspecified points, resolved in the harness — flag to the user; unresolved ones go back to the registration)

1. **Draw seed** — the yaml specifies "seeded" but no value; harness pins
   `SEED=20260807`, recorded in `frames_report.json`.
2. **Spatial stratification grid** — unspecified; harness reuses the
   campaign's registered 2.5 km LV95 design cell (CONCEPT_DERIVATION_DESIGN
   §2.1/§7.2a).
3. **Adversarial source** — the yaml describes the classes but not the pool;
   harness uses `qc/aim_outlier_flag.parquet` (montage-verified: corrupt +
   dashcam hood + indoor = exactly the named classes) + optional
   `--offdomain-list` for extra hand-picked off-domain uids.
4. **Dedup guards** — one frame per (source, sample_key) + exact-coord dedup
   before the draw (the frames-pair-per-capture and coord-dup lessons);
   funnel counts recorded.
5. **Ø canonical form** — "image and NO user text" implemented as an
   image-only content list (no empty text item); the empty-text variant is
   captured as evidence only. A template crash on the canonical form fails
   preflight for that model (the registered hard gate).
6. **Ø decode** — the yaml pins per-model decode for all arms; Ø uses the
   same per-model decode configs.
7. **v1 `_clean_caption`/garbage-retry banking NOT applied** — the ablation
   stores raw output (plus only the registered gemma tag-strip); loops/
   refusals are measured (m5), not retried. One generation per (frame, arm,
   model, channel), seeded.
8. **Prose-arm extractor** — registered instrument is spaCy `en_core_web_lg`
   (not installed in baukultur_vpr; D-A1 decision pending). Harness uses
   spaCy when importable, else the deterministic `heuristic_v1` fallback,
   identity recorded everywhere. **User must decide the spaCy install before
   the scored run** (extractor change mid-ablation would be an amendment).
9. **Toponym NER fallback** — without spaCy, a Swiss gazetteer +
   Lake/Mount-pattern heuristic (recorded). With spaCy: GPE/LOC/FAC NER.
10. **Emerged vocabulary (m1) & S_norm (m2) operate on the POOLED cross-model
    unit set** (per arm); Chao2/Ĉ etc. are within-model as registered.
11. **Inner bootstrap fidelity** — margin CIs (B=1000) recompute S_norm per
    replicate with 25 inner splits and a fixed full-data region map (full
    re-linkage at B=1000 is compute-infeasible); the m2 point estimate always
    uses the registered 200 full-pipeline splits. `--boot/--boot-splits`
    override.
12. **gtr-t5-large loader** — `sentence_transformers` is not installed in
    baukultur_vpr; fallback is T5EncoderModel mean-pool (omits the ST dense
    projection). Loader identity is recorded in every score artifact.
    **Recommend installing sentence-transformers (conda env) or approving the
    mean-pool loader before scoring.**
13. **m6d "invented-scene"** operationalized as: non-UNREADABLE adversarial
    output whose units hit ≥3 main-set consensus regions.
14. **m8 indicator matching** — 31 indicators from `config/legc_vocabulary.yaml`
    (name + definition head), matched at 2× the unit radius
    (sentence-scale texts); reported-not-optimized as registered.
15. **Echo gate with a zero freelist base rate** — the registered rule
    (≤ 3× base) is applied literally; if arm A's base is 0, any echo fails.
16. **Cheapness ordering** — measured m9 GPU-s/1k primary, structural
    Ø<A<B<B-det<C as tiebreak.
17. **`ground` subcommand added** (not in the original six) — m6a needs its
    own GPU stage after extract; `score` marks m6a pending without it.

## Artifact map

| Stage | Artifact |
|---|---|
| 0 | `frames/frames.parquet`, `frames_report.json`, `frames/jpg/*.jpg` |
| 1 | `preflight/template_<model>.json` + dated yaml amendment blocks |
| 2 | `preflight/preflight_<model>.json` (verdict PASS required) |
| 3 | `captions/arm-<arm>_<model>.jsonl` (+ `.DONE.json`) |
| 4 | `units/units_arm-<arm>_<model>.parquet`, `extract_report.json` |
| 5 | `radius/pairs_for_judgment.csv`, `radius/radius_calibration.json`, `audit/hand_audit.csv` |
| 6 | `ground/ground_arm-<arm>.jsonl` |
| 7 | `scores/metrics_arm-<arm>.json`, `scores/metrics_summary.json` |
| 8 | `decision/verdict.json`, `decision/decision_report.md` |
