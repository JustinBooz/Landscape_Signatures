> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Patch-token handoff — instructions for the campaign operator

> **2026-07-17 UPDATE: steps 1–2 below are now AUTOMATED** by the finalization driver
> (`scripts/archive_ingestion/_run_v2_finalize.sh`, auto-triggered by unit `v2fin-waiter` when the
> four download lanes drain — order: manifest → Layer-B list → backfill → manifest re-run). This doc
> remains the reference for the mechanisms + manual recovery. Hole count is FIXED at 99 shards.

**Written 2026-07-17 for the agent operating the live v2 campaign.** State + exactly what to run,
when. Spec: `scripts/archive_ingestion/PATCH_TOKENS.md`. User decision: patch tokens persist,
as many as feasible (Layer A all images · Layer B ~200k full-grid sample).

## Current state (verified 06:58 today)

- **Layer A is LIVE on the 7B stream.** `v2stream-7b` is extracting with `PATCH_TOKENS` on; every
  new shard writes a `.patch16x256.pt` sidecar (16 region tokens × 256-D fp16) within seconds of its
  `.pt`. The projection artifact is pinned: `training_data_v2_7b/patch_projection_d4096_k256_seed0.npz`
  (sha1-verified on every reuse — a drift is a hard error, never silent).
- **The new forward path is CERTIFIED**: `_sanity_patch_cls.py` ran 06:52 —
  **(A) CLS plain-vs-`forward_features` cosine = 1.000000** (the post-restart embeddings are
  byte-equivalent to the legacy path); (B) sidecar tokens match an independent recompute to
  **per-region cos ≥ 0.999** (max|Δ| 1.17e-2 = the TF32-on-GPU vs fp32-on-CPU matmul path, benign +
  deterministic; the script's tolerance is now cosine-based and documents this).
- **~99 pre-restart shards are HOLES** (`.pt` without sidecar) — backfillable, enumerated live by
  `_run_patch_backfill.sh --dry-run`.
- ⚠ **`v2stream-7b` is a TRANSIENT systemd unit**: `systemctl --user stop` DESTROYS it (there is no
  `start` after stop — it must be re-`systemd-run`). It was relaunched 06:55 **with
  `-p ManagedOOMPreference=avoid`** (the original launch lacked it). If you ever need to
  stop/relaunch:
  ```bash
  systemd-run --user --unit=v2stream-7b -p ManagedOOMPreference=avoid \
    /usr/bin/bash -c "bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_run_v2_stream_extract.sh >> /home/jubooz/landscape_signatures/v2_data/logs/stream_7b.log 2>&1"
  ```

## What to run, when (three actions, in order)

**1. BACKFILL the ~99 hole shards — after the 7B stream drains** (script refuses while the unit is
active; same GPU + output dir):
```bash
bash scripts/archive_ingestion/_run_patch_backfill.sh --dry-run     # inspect holes first
systemd-run --user --unit=patch-backfill -p ManagedOOMPreference=avoid \
  /usr/bin/bash /home/jubooz/landscape_signatures/scripts/archive_ingestion/_run_patch_backfill.sh
```
Mechanism: batched quarantine (`.pt` → `.pt.stale`, default 10/batch) → the extractor's normal resume
re-extracts those tars WITH tokens → per-batch verification (fresh `.pt` + sidecar both present) →
`.stale` cleanup. Cost ≈ 21 GPU-hours for ~1.1M images. **HARD ORDERING: backfill must complete
BEFORE `build_corrected_manifest.py` runs** (re-extraction rewrites `.pt` bytes + `.rows.json`
fingerprints, `backfilled=true`); if the manifest already ran, re-run it after.

**2. LAYER B sample list — after the v2 manifest + attestation exist** (it refuses earlier):
```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/archive_ingestion/make_patch_sample_list.py --variant 7b_v2 --n 200000 \
  --out training_data_v2_7b/patch_full_sample_uids.txt
```
Seeded, stratified source × 5 km-block (selftested: proportions + determinism). Then export
`PATCH_FULL_SAMPLE=<that file>` in the extraction environment. Rows already extracted get Layer B
via the backfill pass if the list exists by then — **so generate the list before running the
backfill if you want Layer B captured in the same GPU pass** (order: manifest → list → backfill).
Note the circularity resolution: manifest-before-backfill is fine for the LIST (the manifest is
re-run after backfill anyway per the hard ordering above).

**3. AIM + V-JEPA2 lanes**: their extractors carry the same gate (`PATCH_TOKENS` default-ON for
v2). No action needed — just do NOT set `PATCH_TOKENS=0`. Token sources are pinned per model
(AIM: per-token mean over blocks 14–19, the registered readout window; V-JEPA2: final image-path
grid). Layer A adds ~113 GB/backbone.

## Storage arithmetic (needs your D14 reconciliation)

Layer A trio ≈ **+339 GB** against **647 GB free (2026-07-17 08:50)**. Covered if the D14 transients
(expansion crops after extraction+QC; fov72 already reclaimed ~204 GB — fov90 is the production
framing and is NOT a transient) are reclaimed on schedule. If it runs tight, the registered fallback is Layer A on **7B only** (113 GB — already
flowing) and defer AIM/V-JEPA2 Layer A; record either way in `PREREG_AMENDMENTS_DRAFTS.md`
(two draft lines for the Layer A/B contract + projection recipe are already there awaiting
promotion).

## Sanity tooling (rerunnable anytime the GPU is free)

`scripts/archive_ingestion/_sanity_patch_cls.py` — stop-the-stream-first one-shot (needs ~20 GB
VRAM): re-certifies CLS equivalence + sidecar integrity on the newest shard. Alignment-proof
(matches rows by `sample_key`, never tar order — the 7B collate batch-blocks rows).

## Also on your desk (unrelated to tokens, flagged earlier)

- ~~v2probe-seq~~ RESOLVED: the D5 seq-probe completed on a later attempt — verdict continuum-leaning
  on clean seq (`outputs_synthetic/seqprobe_7b/`); the two failed units were stale earlier attempts (reset).
- The first-92-shards note in the extractor's manifest accounting will show `backfilled=true` rows
  after step 1 — expected, not an anomaly.
