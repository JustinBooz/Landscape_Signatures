# Identity check of the attention_pass env (2026-09-21 21:18, CPU only)

**Result: the new env gives exactly the same numbers as the two envs it combines.** One process can load all three
models and read each photo once.

Every number below is in `identity_report.json`. The code is `identity_gate.py` (sha1 66a17b5b), run by
`run_identity_gate.sh all`. All four steps ran this same code (`steps_ran_this_code: true`). Nothing used a GPU.

## 1. ViT-L backbone and DINO.txt head (8 photos)
**Photos:** 8 fit-sample frames.
- 4 quick-look photos, one each from apple, flickr, google and mapillary_sequence.
- 4 commons frames from one other sidecar, picked at random with seed 20260921.

Each frame's stored JPEG was decoded by the stream's own decoder.

| Check | Result |
|---|---|
| Decoded 518 crop, new env vs `dinotxt` env | identical bytes, 8 of 8 |
| Decoded crop vs the quick look's stored crop518 | identical (max difference 0) |
| Raw backbone patch tokens, new env vs `dinotxt` env | **max abs difference 0.0** (bitwise equal) |
| Text-aligned patch tokens, global 2048-d, CLS | bitwise equal |
| Pooled 8x8 aligned tokens vs the stream's stored reference | cosine min **0.999999** (bar was 0.999) |
| Pooled 8x8 raw tokens vs the stream's stored reference | cosine min **1.000000** (bar was 0.999) |
| Largest single-value difference vs the stored reference (share of its largest value) | 0.12 % aligned, 0.04 % raw |
| Text encoder, 2 measured terms x 80 templates, new env vs `dinotxt` env | tokens and embeddings bitwise equal |

The small differences from the stored references are expected. The stream ran on a GPU in tf32 and stored its
results in fp16, while this check ran on CPU in full fp32. The model file is the stream's own: the `dinotxt_bridge.py`
sha1 matches, and both weight copies pass their sha256.

## 2. Attention maps and patch graph (same 8 photos)
- Attention was hooked on the DINO.txt model's own backbone at layers 12, 18 and 24. The maps are bitwise equal
  between the two envs.
- On the 4 quick-look photos, those maps rounded to fp16 are **exactly equal** to the stored quick-look maps. The
  quick look used a separate plain copy of the backbone, so the pass can hook the model it already loads for DINO.txt.
  No second backbone copy is needed.
- The patch graph (the Fiedler vector and the 8 nested groups) is identical to the stored quick look in both envs,
  even though numpy and scipy use different maths libraries in the two envs.
- The CLS attention sent to the 4 register tokens at layer 24 ranged from 0.32 to 0.60 across the 8 photos. This
  confirms the earlier note (about 45 %) that registers must be excluded and the rest renormalised.

## 3. MoGe-3 at the adopted setting (2 photos, 3 runs)
**Setting:** 1,369 tokens with no refinement. The config sha1 (1afc5df5) equals that of the stored
`depth_reliability_t1369_r0` outputs.

**Photos:** 19 (google, FOV given) and 12 (flickr, FOV estimated).

- **New env vs `depth_metric` env, both CPU fp32:** depth, mask and normals are **bitwise equal** in all 3 runs.
- **New env on CPU (fp32) vs the stored GPU run (fp16):**

| Photo, run | Median depth diff | 95th pct | Largest | Mask agrees | Near/boundary/far changed (33x33 cells, x1.25 band) | Normal angle median / 95th | FOV out CPU vs GPU |
|---|---|---|---|---|---|---|---|
| 19, estimated FOV | 0.11 % | 0.15 % | 0.4 % | 99.999 % | 0 of 1,089 | not stored | 86.44 vs 86.41 deg |
| 19, given FOV (primary) | 0.08 % | 0.14 % | 0.4 % | 99.999 % | 0 of 1,089 | 0.009 / 0.031 deg | 90.0 vs 90.0 |
| 12, estimated FOV (primary) | 0.07 % | 0.11 % | 0.5 % | 99.999 % | 0 of 1,089 | 0.014 / 0.072 deg | 69.26 vs 69.24 deg |

**Honest caveat:** this row mixes two changes at once, CPU vs GPU and fp32 vs fp16. The adopted fp16 setting cannot
run on CPU in any env: MoGe's own code fails ("Input type (c10::Half) and bias type (float) should be the same"; see
ENV_NOTES.md). The earlier GPU smoke put fp16 vs fp32 alone at a median log-ratio of 0.0003 to 0.0013
(`env_smoke/out/smoke_gpu.json`). The differences here are of that size, and no zone call moved. What this check
proves is that the new env computes MoGe-3 exactly as `depth_metric` does. It does not prove GPU fp16 equality; that
needs the short GPU check below.

## 4. One process, one read
Both models were loaded in one process. Each MoGe photo was fed the same decoded array that the ViT-L tower had just
used. Peak memory was 7.1 GB, including the DINO.txt text encoder. On CPU a photo takes about 1.2 s for ViT-L plus
attention and about 2 s for MoGe-3.

## Not checked yet
- **GPU behaviour of this env.** GPUs are off limits until the scene caption backfill is done. First step when they
  are free, through `_gated_run.sh`: the same 8 frames on the stream's tf32 path, and MoGe-3 fp16 compared with the
  stored `t1369_r0` outputs.
- **The pass itself.** The per-node vector storage, the word scoring against the channel-B vocabulary and the
  registration text are not built here.

The float arrays behind these numbers are in `/media/jubooz/DISK_2/tmp/attention_pass_identity/` (180 MB). They are
scratch and can be rebuilt in about 3 minutes.
