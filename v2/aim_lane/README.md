# AIM-7B third-backbone lane — install + measured contract

Working notes for the v2 third backbone (user decision 2026-07-15: **AIM-7B replaces
vith16plus**; AIM runs at its **native 224**, not the 518 crop). This directory is the
measurement lane only — it does not touch `v2_data/` or any extractor owned by the
parallel workflow.

## Install recipe (reproducible)

```bash
# 1. DO NOT `pip install aim` -- PyPI `aim` is the aimhubio experiment TRACKER and it
#    claims the same `aim` import name. Wrong package.
git clone --depth 1 https://github.com/apple/ml-aim.git tools/ml_aim

# 2. The AIMv1 package is `aim-v1` and lives in the aim-v1/ subdir (repo is split v1/v2).
#    Its deps are torch>=2.0.0, torchvision, huggingface_hub -- all already present.
#    --no-deps is MANDATORY: our torch is a pre-release (2.12.0.dev20260401+cu128) and
#    PEP 440 excludes pre-releases from `>=2.0.0` matching, so a dep-resolving install
#    can try to "fix" torch -> would replace the cu128 nightly and kill sm_120 Blackwell.
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/pip install --no-deps ./tools/ml_aim/aim-v1
```

Verified post-install: `torch 2.12.0.dev20260401+cu128`, `cuda 12.8`, `sm (12, 0)` — untouched.

## Corrections to PEER_BACKBONE.md (verified against source, not trusted)

| PEER_BACKBONE says | Actual |
|---|---|
| `load_pretrained("aim-7B-5bimgs")` | arch string is **`aim-7B-5B-imgs`** |
| HF `apple/aim-7B` | `load_pretrained` pulls from **`apple/AIM`**; `apple/aim-7B` 307-redirects to `apple/AIM-7B`, a *different* repo (HF-mixin `pytorch_model.bin` route) |
| license `apple-sample-code-license` | HF card says **`apple-amlr`** (Apple ML Research license) |
| "patch-14, 224px-native → **interpolate positional embeddings** for the 518px crop" | **No interpolation exists.** Pos-embed is `SinCosPosEmbed`, computed **analytically from (h,w)** at every forward — not an `nn.Parameter` table. Nothing to interpolate at any resolution. |
| "AIM-7B is large; read the true width" | correct to distrust — measured width is in `aim_contract_report.json` |

## Architecture facts (read from source + checkpoint)

- `aim_7B`: `embed_dim=4096`, `num_blocks=32`, `num_heads=32`, `patch_size=14`, `img_size=224`.
- `ViTPreprocessor(..., cls_token=False)` → **no CLS token**; readout must pool patch tokens.
- Attention is `layers.Attention` with `is_causal=False` at inference — AIM pretrains with
  prefix-causal masks precisely so downstream feature extraction is **bidirectional**.
- **No RoPE.** Additive sin-cos, and q/k/v come from a single `qkv` Linear → the V-JEPA2
  trap (RoPE upcasts q/k, mismatching v in SDPA under manual bf16) **cannot occur here**.
- `LAYERS_BEST["aim-7B-5B-imgs"] = (14..19)` — AIM reads its best features from the
  **middle** layers, not the last (their README: "the intermediate 6 layers that provide
  the best performance"). Trunk `post_transformer_layer = AverageLayers((14..19))`, whose
  output is what the attentive head consumes; `post_trunk_norm` is **discarded** on that path.
- The attentive head (`AttentionPoolingClassifier`) ships pretrained BUT is trained with
  `nn.CrossEntropyLoss()` on **ImageNet-1k labels** (`main_attnprobe.py`, README §attention
  probe). It also carries `BatchNorm1d` running stats fitted on IN-1k.

## MEASURED RESULTS (2026-07-15)

### Contract (all read from the loaded checkpoint / live model, never assumed)

| fact | value |
|---|---|
| **TRUE trunk width** | **4096** (from `preprocessor.patchifier.proj.weight.shape[0]`) |
| patch size | 14 · 32 blocks · 32 heads |
| backbone params | **6,445,404,160** (~6.4B — "7B" is nominal) |
| CLS token | **absent** in ckpt AND `model.preprocessor.cls_token is None` → must pool |
| pos-embed | `SinCosPosEmbed`, **not** an `nn.Parameter`; analytic per forward |
| tokens @224 | **256** (16×16), pos-embed `[256, 4096]` → **zero interpolation** |
| attention @inference | `is_causal=False` (prefix-attention design → bidirectional readout) |
| ckpt load | `missing=[]`, `unexpected=['head.linear.bias']` (upstream defect, below) |
| VRAM | bf16 **12.97 GB** · fp32 **26.54 GB** (of 32) |

### Two REAL bugs/traps found

1. **`load_pretrained` is broken for aim-7B as shipped.** The head checkpoint contains
   `head.linear.bias`, but `models._aim()` builds `AttentionPoolingClassifier` with
   `linear_bias=False` and never forwards a `linear_bias` kwarg. `load_head=True` implies
   `strict=True` → the *documented* call in PEER_BACKBONE raises
   `RuntimeError: Unexpected key(s) in state_dict: "head.linear.bias"`. Fix: load with
   `strict=False` but **assert the discrepancy is exactly that one key** (see `aim_common.py`)
   so a genuinely corrupt checkpoint still fails loudly. `head.linear` is unused by our readout.
2. **A dtype trap — the AIM analogue of the V-JEPA2 RoPE trap. It is real and it bites.**
   `SinCosPosEmbed` hardcodes `torch.arange(...).float()` → pos-embed is **always fp32**;
   `ViTPreprocessor.forward` then does `pos_embed.to(tokens.device)` — **device only, never
   dtype** — so `bf16 tokens + fp32 pos_embed` promotes to fp32 and the next bf16 LayerNorm
   dies: `expected scalar type Float but found BFloat16`. **Measured: unpatched bf16 cannot
   run at all** (`unpatched_bf16_runs: false`). The `.to(dtype=bfloat16)` recipe used for
   DINOv3-7B therefore does NOT transfer to AIM.

   Two fixes measured against an fp32 reference on the same 8 real frames:

   | mode | cos vs fp32 (meanpool_best) | weights VRAM |
   |---|---|---|
   | fp32 weights + `autocast(bf16)` (V-JEPA2 precedent) | 0.999932 | 26.54 GB |
   | **bf16 weights + sincos dtype cast (PINNED)** | **0.999982** | **12.97 GB** |

   The patch is *more* faithful than autocast and uses half the memory (sin/cos are still
   computed in fp32 and only stored in bf16). **Pinned: `bf16_patched`.**

### Throughput (pure GPU forward, data loading excluded)

Harness validated: **DINOv3-7B @518 benches 12.1 img/s**, matching the project's measured
v1 production rate of 12.0 img/s — so the AIM numbers below are directly comparable.

| model / mode | B=128 img/s | GPU-days @13.8M |
|---|--:|--:|
| DINOv3-7B @518 (B=32) | 12.1 | **13.17** |
| AIM @224, full 32 blocks | 67.0 | **2.38** |
| AIM @224, **stop at block 19** (all `meanpool_best` needs) | **106.2** | **1.50** |

B=256 OOMs. **AIM is ~5.5× (full) to ~8.8× (stop@19) cheaper than DINOv3@518** — i.e. **~1.5–2.4
GPU-days, not the ~4 estimated in D17, and cheaper than vith16plus's ~2.5.** Blocks 20–31 are dead
compute for the pinned readout (the probe layers are 14–19), worth a 37% saving.
**Caveat:** these exclude image decode. AIM's GPU path is so fast that extraction becomes
**data-loading bound** (our probe run managed only ~16.6 img/s single-threaded on large JPEGs) —
the extractor needs parallel decode workers to realize this.

### Frozen-quality probe (SANITY FLOOR, not a benchmark reproduction)

Nothing is trained. Cosine kNN@20, bank→query, bootstrap CI. Each backbone at **its own
registered protocol** (DINOv3 518/CLS, AIM 224/mean-pool). STL uses a **spatially blocked**
5 km checkerboard split with a 500 m buffer, so it cannot be won by place recognition (F11 lesson).

| readout | CIFAR-10 top1 (chance .100) | STL landscape top1 (chance .0303) |
|---|--:|--:|
| DINOv3-7B CLS | **0.9935** | **0.3000** |
| AIM attentive (IN-1k-supervised head) | 0.9700 | 0.2358 |
| **AIM meanpool_best (14–19) — PINNED** | 0.7190 | **0.1961** (6.5× chance) |
| AIM meanpool_last (32) | 0.3820 | 0.1842 |

**Verdict: AIM's frozen mean-pool readout is USABLE but measurably WEAKER than DINOv3**
(0.196 vs 0.300 on landscape = 65% of DINOv3; 6.5× vs 9.9× chance) — exactly what
PEER_BACKBONE predicted ("plan for the third backbone to be the weakest and noisiest of the
trio"). This supports reporting AIM as a **deliberately-weaker robustness control, not a
quality peer** (PREREGISTRATION §0 precondition).

## Pooling decision: **mean-pool of layers 14–19, L2-normed. Attentive head REJECTED.**

The attentive head *does* exist pretrained (so it was a live option) and is stronger. It is
rejected anyway:

1. **It is ImageNet-1k LABEL-supervised.** `main_attnprobe.py` trains it with
   `nn.CrossEntropyLoss()` on IN-1k. Using its `x_cls` would inject label supervision into
   the embedding — the same *category* of contamination that made PEER_BACKBONE disqualify
   AIMv2 (there via text, here via labels). It also carries `BatchNorm1d` running stats fitted
   on IN-1k, applied to Swiss landscape frames.
2. **Its advantage is concentrated exactly where it is least relevant.** The head helps hugely
   on object semantics (CIFAR +0.251) and only marginally on landscape (STL +0.040). The purity
   cost buys little where this study operates.
3. Mean-pool is the registered protocol (D17 / PROGRAM_SPEC §WS-E) and AIM's standard readout.

**Layers 14–19 over last-32:** confirmed on our OWN data (CIFAR 0.719 vs 0.382 — decisive;
STL 0.196 vs 0.184 — same direction but **CIs overlap**, so weak there), not merely inherited.
Disclosure: the 14–19 index set was selected by AIM's authors to maximise IN-1k probe accuracy,
so it carries a mild *hyperparameter-level* IN-1k signal — far weaker than supervised weights,
and independently corroborated by our CIFAR result.

### Caveats (stated, not buried)

- The probe slice comes from the **v1 archetype image cache** (raw source frames at mixed
  sizes), not v2 corrected crops. Both backbones get identical framing (resize-shortest +
  center-crop preserves the same region fraction), so the *relative* comparison is valid;
  absolute numbers are not the v2 production path.
- The AIM-vs-DINOv3 gap **conflates model and input resolution** (224 vs 518, 5.4× fewer
  pixels). That is the decision-relevant contrast (what v2 will actually run), *not* a
  controlled model comparison.
- STL labels are location-derived polygon labels; a street frame need not visually express its
  polygon's type. That noise hits both backbones equally.
- CIFAR-10 is 32px upsampled — a weak proxy for 518px landscape; included for the o4 precedent.

### Tag collision (now actual, not hypothetical)

Width 4096 **equals DINOv3-7B's**, so the registered `native<width>` tag makes AIM's tag
`native4096` — **the same string as 7B's**. `config.py` already anticipates this: it collides
only in cross-backbone *reports*, never on disk (tags are scoped by variant `OUTPUT_DIR`).
Follow its instruction — **disambiguate by variant, not by tag**. Phase 3 pins
`aim_v2["embedding_dim"] = 4096` (setup override: `AIM_EMBEDDING_DIM=4096`).

## Files

- `aim_common.py` — loader + the three readouts (`meanpool_best`, `meanpool_last`, `attentive`).
- `aim_contract_bench.py` — contract verification + throughput bench → `aim_contract_report.json`.
- `dino_bench.py` — DINOv3-7B@518 throughput on the same harness → `dino_bench.json`.
- `probe_prep.py` — builds both probe sets (CIFAR-10; STL landscape type w/ spatial split).
- `embed_probe.py` — embeds a probe set with either backbone at its own registered protocol.
- `probe_score.py` — cosine kNN@20 accuracy + bootstrap CI → `probe_results.json`.
- `pardl.py` — parallel-range downloader (HF single-stream ~4.5 MB/s → ~11.7 MB/s at 8 ways).
