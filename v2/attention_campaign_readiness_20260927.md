# Attention scene-graph campaign: readiness

Updated 2026-09-28 after the user-authorized measurement repair. **Not production-launched.**
Accepted numbers have one home in [RESULTS](RESULTS.md); user rulings in [DECISIONS](DECISIONS.md),
repair forensics in `results_1_audit.md` F40. The former smoke's certification and layout-based storage/time
projection are withdrawn, not reusable launch evidence.

## Fixed design

- Original photograph into ViT-L, DINO.txt and MoGe-3 `t1369_r1`; correct integer-mask E support filters the part
  cuts and pooling. Covered pixels are a diagnostic, not production input.
- Four layers, eight depth-3 parts per layer, 28 unordered pair rows with both directed attentions.
- Full-pixel depth and scaled log-MAD/IQR, >=50% validity, measured distance tiers; crop-adjusted FOV and lens
  provenance; recorded Apple gravity where available, otherwise qualified MoGe up or flagged camera axes.
- Persist normals, camera/horizon evidence, removed attention shares, complete atom-cell associations,
  both vocabularies/ranks/nulls, reference support flags, shared terms, scene context and dependency hashes.
- Display estimated metres with the ×1.25 sensitivity band and near / 30 m transition / far; qualify front/behind,
  test occlusion on four-neighbor boundary evidence, keep depth-between separate from image-plane betweenness.
- No sampled production discovery reference. The explicitly scoped 12-image repair smoke is engineering validation
  only; its small-reference words are not accepted names or national semantic calibration.

## Current gates

| Gate | State / next action |
|---|---|
| Measurement/schema repair | Built; current CPU and scoped GPU receipts are in `scene_graph_campaign/repair_smoke_v4/` and `repair_battery.json`. |
| Identity and coverage | Smoke identities complete; production requires the entire chosen eligible ledger. Missing stages/fields/rows, stale code/input hashes and unresolved failures cannot pass. |
| Resumption | Dependency-bound shard receipts; atomically selected alternating reference checkpoints and RNG state. An unchanged completed reference is reused without changing its fingerprint. |
| MoGe refine-1 pin | Existing model certification retained. New smoke is Google-only; do not treat it as a new all-source or recorded-Apple GPU parity certification. |
| Population | Candidate ledgers remain U4E8 / U8E8. No sample cap is introduced. Resolve the existing population decision before production. |
| Storage/runtime | OPEN: full atom/ternary tables invalidate the former 96,345-byte layout estimate. Re-project across sources and support levels; choose and approve mounted roots. The driver requires `SG_BYTES_PER_ROW`. |
| Sequence and resources | Existing caption/priority/recorded-gravity gates remain; all heavy jobs enter the memory-gated queue. |
| Launch authority | OPEN: the repair request authorizes validation, not a full-corpus launch. Driver requires `SG_GO=1`, rule and roots. |

## Reproduce the repair checks

Use the existing conda environments, not `.venv`:

```bash
cd /home/jubooz/landscape_signatures
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  graph_pipeline/attention_lane/test_scene_graph_contract.py
bash scripts/one_off/_gated_run.sh 24 scene-graph-repair \
  bash scripts/one_off/_run_scene_graph_repair_smoke.sh
OPENBLAS_NUM_THREADS=1 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/scene_graph_repair_checks.py \
  --root graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/repair_smoke_v4
```

The runner fixes its native identities in `scope.json` before extraction. It writes only the separate corrected
root, then runs reference, words, assembly, verification with `--scope smoke`, and the fine-outline renderer.
Legacy `smoke/` is never overwritten. A code/input change that invalidates the fingerprint requires a new root
via `SG_SMOKE_ROOT`; it is never bypassed by copying or editing receipts.

## Eventual production

`scripts/one_off/_run_scene_graph_campaign.sh` re-enters the shared memory gate and validates current repair
receipts. Set `SG_RULE`, approved `SG_ROOT`, reviewed `SG_BYTES_PER_ROW`, and `SG_GO=1` only after the above open
gates and explicit go. A root containing smoke `scope.json` is refused. Stages remain configurable with `SG_STAGE`.
Production verification defaults to `--scope production`; it cannot inherit the smoke scope.
