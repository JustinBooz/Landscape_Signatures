> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# WS-F v2 campaign runbook

Human-facing companion to `graph_pipeline/_run_wsf_v2.sh` (the one strict-sequential orchestrator).
Everything below assumes the v2 dataset (corrected + reshard + expansion tars, extracted `.pt` sets
for the trio) has **landed**; the orchestrator refuses to run ahead of its inputs (every step is
artifact-gated on real outputs, never markers).

## 0. Launch (the only supported way)

```bash
# ALWAYS via systemd-run (foreground/nohup launches get killed — repo long-runner rule):
systemd-run --user --unit=wsf-v2 \
  --working-directory=/home/jubooz/landscape_signatures/graph_pipeline \
  -p ManagedOOMPreference=avoid \
  /usr/bin/bash /home/jubooz/landscape_signatures/graph_pipeline/_run_wsf_v2.sh --milestone M1
```

**Before the first real launch:** `bash _run_wsf_v2.sh --dry-run --milestone M1` — prints the fully
resolved plan and the pass/fail status of every prerequisite (envs, binaries, tar dirs, battery
certification, v1 write-protection) without running anything heavy.

## 1. The phase map (what runs, where, on what)

| Phase | What | Env / resource | Human gate? |
|---|---|---|---|
| 0 | substrate: reconcile → **manifests ×3** (+attestation markers) → **rowmap** → pHash → dedup selector | baukultur_vpr, CPU (pHash 24-core, ~1–2 d) | no |
| 1 | per-variant core: s02→s05 → **s06 Leiden in `rapids_umap`** (GPU) → s07→s14 prelim | both envs; ONE GPU lane | no |
| 2 | **M1 GATE CHECKPOINT**: structure derivation → G2 transfer-axes → o2b null → **score_gates** → G7 (o3b + paired arms) → **decision table → STOP** | baukultur_vpr, mostly CPU | **YES — re-launch with `--ack-gates M1`**; a G1/G4/G5 FAIL writes `WSF_HALT.json` which machine-blocks VLM regardless of flags |
| 3 | rigor finish (registered order; s07i **before** s07g; G6 population battery ×{full,dedup}; s14 `--require-gates` terminal) | one GPU job at a time | no |
| 4 | WS1/WS2 probes (`_run_ws12_v2.sh`; s19 GPU-ONLY) | GPU serialized | no |
| 5 | stats extension v2 (`_run_stats_extension_v2.sh`) | CPU | no |
| 6 | interpretation + **VLM + ws3d** (`_run_vlm_v2.sh`, `_run_ws3d_v2.sh`) | `vlm_gemma4` GPU | **YES — `--ack-vlm`** AND `PHASE4_GO.ok` AND no `WSF_HALT.json`; the VLM driver stops at its two human QC gates |
| 7 | final: G6 verdict harvest → gate re-score → final decision table (`--amendments-attested`) → readiness report | CPU | attestation flag |

## 2. The M-ladder (milestones)

- **M1** (default) = corrected core + seq, v1 footprint, **fov90 (the sole FOV — user decision
  2026-07-16; fov72 deleted/reclaimed)** — **the gate-scored corpus**. Plain `outputs_v2_*` dirs.
- **M2 = REMOVED.** The ladder is now **M1 core → M3 expansion**. The FOV-standardization lever
  (old G3-M2) is isolated on the **mapillary_pano dual-emission lane only** (small-scale; prereg
  amendment drafted). The `V2_MILESTONE=M2` machinery remains in config/interp_common/rowmap as
  dead-but-armed isolation code — do not use it unless a framing arm is ever revived.
- **M3** = + expansion (+ pano_ch). `--milestone M3`, expansion tar dir added.
- Gates are **scored on M1** (D1); M3 compositions are reported, never gated.

## 3. Expected durations (measured throughputs)

| Stage | Time |
|---|---|
| Extraction (upstream of this driver) | ~17–18 GPU-days (7B ladder 13.5 · AIM 1.5 · V-JEPA2 2.1–2.6) |
| Phase 0 (pHash the long pole) | ~1–2 days CPU |
| Phase 1 per variant (kNN+graph+Leiden @13.8M) | ~2× the v1 wall-clock; VRAM-bound s06 |
| Phases 2–5 | days-scale, CPU-dominated |
| Phase 6 VLM (two-VLM captioning) | multi-day GPU (vlm_gemma4) |

## 4. Failure playbook

- **A step fails** → the driver dies loudly with the log path (`graph_pipeline/wsf_v2_logs/`). Fix,
  re-launch same flags — every completed step skips via its artifact.
- **`WSF_HALT.json` present** → a registered gate FAILED. Do **not** delete the file; the only
  legitimate lift is a `decision_table` re-run that no longer halts (D15). The registered
  decision-table ACTION for that gate governs what happens next.
- **Suspected wrong-milestone artifact** → check the dir suffix first; the rowmap parquet carries
  `rowmap_milestone`/`rowmap_n_rows` metadata and s07e refuses mismatches; `--clean-milestone-dir
  DIR --yes` applies the registered stale-artifact deletion list.
- **OOM in s05/graph** → `WSF_MIN_FREE_GB` guard should have blocked; check `free -g`, kill
  competing lanes (BLAS-thread segfault lesson), re-launch.
- **s06 silently slow** → you're in the wrong env (baukultur_vpr has no RAPIDS → CPU Leiden);
  the driver routes s06 through `rapids_umap` — don't run it by hand outside the driver.
- **A sub-driver refuses under M3** → it must mention V2_MILESTONE (the orchestrator grep-gates
  this); all four shipped sub-drivers pass. (M2 no longer exists.)

## 5. What the operator must NEVER do

- Run any `*_v2` step without `REDUCTION_TAG` exported (config raises — do not work around it).
- Point `CROSS_VARIANT_ALIGNMENT` at `outputs/cross_variant_alignment.parquet` (v1 rowmap,
  hub=vith16plus) for any v2 work — consumers refuse it; do not "fix" the refusal.
- Write into `graph_pipeline/outputs*` v1 dirs (phase 0 write-protects them; v2 lives in
  `outputs_v2_*`).
- Port v1 axis names / pole_terms / ws3d verdicts forward (v2 axes are NEW axes; the identity
  check refuses v2 by design).
- Quote a deduped-G6 number before the battery re-certification (M10) artifact exists — the
  decision table checks for it.
