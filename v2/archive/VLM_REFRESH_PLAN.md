> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# VLM refresh plan — v2 characterization models

> **RE-VERIFIED CURRENT 2026-08-05** (user-requested full re-research; workflow wf_a557a956-680:
> repo-requirements + 4 web sweeps → synthesis → adversarial verification of every load-bearing
> claim against primary sources, incl. a fresh HF newest/trending sweep for the last 60 days).
> **Verdict: the registered pair STANDS — `google/gemma-4-12B-it` (primary, 5090, bf16, token
> budget 560) + `Qwen/Qwen3.5-9B` (consensus partner), with `allenai/Molmo2-O-7B` as the
> registered third-leg tiebreaker.** No ≤14B general-purpose open VLM from a major lab appeared
> Jun–Aug 2026; everything stronger on paper (Qwen3.6-27B, Gemma-4-26B/31B, 35B-A3B MoE) only
> fits via quantization, which is REJECTED as a numeric-protocol change; Molmo2-8B and
> InternVL3.5 fail backbone independence vs Qwen (both Qwen3 LLMs); GLM-4.6V-Flash is
> triple-disqualified (AIMv2 encoder = anti-circularity conflict with the AIM-7B analysis
> backbone; vendor-documented repetition loops; EN/ZH-only). Independence of the pair is
> maximal: gemma-4-12B is encoder-free (no vision tower exists to share) on a Gemma backbone;
> Qwen3.5-9B is Alibaba early-fusion on the Qwen3.5 hybrid backbone.
> Two table corrections from verification: InternVL3.5 license is Apache-2.0 (not MIT);
> the 35B MoE is ~70 GB bf16 (the "36 GB" figure was an fp8 build). Env re-confirmed live:
> transformers 5.10.2 imports `gemma4_unified`/`qwen3_5`; no bump needed.
> §5's calibration pilot (CapArena-Auto + OVFact on ~50 frames) remains the launch gate.
>
> **USER-CONFIRMED 2026-08-05: "we will use those three."** The v2 language-layer roster is
> LOCKED: gemma-4-12B-it (primary) · Qwen3.5-9B (consensus) · Molmo2-O-7B (third leg).
> Next gate = the §5 pilot on a free GPU, then the caption campaign.

> **STATUS: RESEARCH + PLAN (2026-07-31). Not yet executed — feeds `_run_vlm_v2.sh` stage [10],
> whose launch precondition is exactly this re-verification ("the MODELS registry must be
> re-verified before launch — the VLM field turns over monthly", `caption_archetypes.py`).**
> Scope: pick the captioner pair for the v2 generation (v2 README §"VLM layer upgrades to the
> latest Gemma + Qwen weights with re-calibration"), the env delta, and the calibration gates.
> Nothing here touches v1 artifacts; v1 captions/pole_terms are never ported (WSF B25).

Hardware assumed: **RTX 5090 32 GB + RTX 4090 24 GB**. Precision protocol: **bf16, one fixed
protocol for every image** (the consistency contract). Two independent labs, independent LLM
backbones, both openly licensed — the v1 instrument design, unchanged.

---

## 1. Model landscape as of late July 2026 (web-verified 2026-07-31)

### 1.1 Google — Gemma line

Latest line = **Gemma 4** (no newer Gemma family as of this check; the Apr release plus one
mid-cycle size addition in June).

| Model | Params (total) | Released | Arch | bf16 weights | Fits |
|---|---|---|---|---|---|
| `google/gemma-4-E2B-it` | 5.1B (2.3B eff.) | 2026-04-02 | encoder+LLM | ~10 GB | both |
| `google/gemma-4-E4B-it` | 8B (4.5B eff.) | 2026-04-02 | encoder+LLM | ~15–16 GB (cached: 15 GB) | both |
| **`google/gemma-4-12B-it`** | **11.95B** | **2026-06-03** | **encoder-free "Unified"** | **~24 GB** | **5090 only** |
| `google/gemma-4-26B-A4B-it` | 25.2B (3.8B act.) | 2026-04-02 | MoE | ~50 GB (all experts resident) | neither |
| `google/gemma-4-31B` | 30.7B | 2026-04-02 | dense | ~62 GB | neither |

- Family announcement + sizes + **Apache 2.0** license (a real change vs the custom Gemma-3
  terms): <https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/>,
  <https://ai.google.dev/gemma/docs/core/model_card_4>.
- 12B Unified announcement (2026-06-03, encoder-free — raw image patches projected straight
  into the decoder, no separate vision tower):
  <https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/>,
  <https://www.marktechpost.com/2026/06/03/google-deepmind-releases-gemma-4-12b-an-encoder-free-multimodal-model-with-native-audio-that-runs-on-a-16-gb-laptop/>.
- Vision input: variable aspect ratio/resolution under a **fixed visual token budget
  ∈ {70, 140, 280, 560, 1120}**; H and W must be divisible by 48; Gemma 4 does NOT apply
  ImageNet mean/std normalization (its own patch embed rescales to [-1,1]) —
  <https://ai.google.dev/gemma/docs/core/model_card_4>,
  <https://huggingface.co/docs/transformers/en/model_doc/gemma4>.
- min transformers: family `model_type: gemma4` needs ≥5.5 (v1 note, verified in the v1 run);
  the 12B is a **separate `model_type: gemma4_unified`** — present in our installed 5.10.2
  (verified locally, §3), documented in current transformers (v5.14 docs):
  <https://huggingface.co/docs/transformers/en/model_doc/gemma4>.
- VRAM: 11.95B × 2 B ≈ 23.9 GB of bf16 weights; third-party "runs bf16 in ~24 GB"
  (<https://llmrun.dev/model/aeon-7-gemma-4-12b-it-aeon-abliterated-k4-bf16>). **Beware:**
  several blogs claim "16 GB" for the 12B — that is arithmetic-impossible at bf16 and refers
  to quantized runs; do not plan headroom from those pages.

**Captioning-relevant quirks (Gemma-4-12B):**
- Emits **empty thought-channel tags** (`<|channel>thought…`) even with thinking disabled
  (E2B/E4B do not) — the response parser must strip them; prior-turn thoughts must never be
  fed back: <https://huggingface.co/google/gemma-4-12B-it>.
- **Images must precede text** in the message for best behavior (same card).
- Card recommends LOW token budgets for captioning; our protocol wants scene detail — pin
  **560** for every image (never vary per image: consistency > per-image fidelity).
- **fp16 patch-embed accumulation overflow** on high-contrast patches produced garbage
  (`<unused49>`) in llama.cpp — the encoder-free 6912-wide reduction hits fp16 Inf:
  <https://github.com/ggml-org/llama.cpp/issues/24146>. bf16 has the range, but this is our
  exact known failure class (cf. the vjepa2 RoPE-upcast lesson): **load bf16 never fp16**, and
  if garbage/empty captions appear on glitch-heavy frames, force the patch projection fp32.
- Drops non-Latin script in OCR-ish reads (minor for landscape); place-name hallucination
  observed in the audio path — our prompts already forbid location guessing.

### 1.2 Alibaba — Qwen-VL line

The dedicated Qwen-VL line was folded into the natively-multimodal main line: **Qwen3.5**
(Feb–Mar 2026) is the current open generation with small dense sizes; **Qwen3.6** (Apr 2026)
is the newest open release but ships **only 27B dense + 35B-A3B MoE**; **Qwen3.7** (May 2026)
is **closed, API-only** — not eligible.

| Model | Params | Released | Multimodal | bf16 weights | Fits |
|---|---|---|---|---|---|
| **`Qwen/Qwen3.5-9B`** | 9B dense | 2026-02/03 | native | ~18 GB (cached: 19 GB) | both (4090 tight) |
| `Qwen/Qwen3.5-4B` | 4B dense | 2026-02/03 | native | ~8 GB | both |
| `Qwen/Qwen3.6-27B` | 27B dense | 2026-04-22 | native (image+video) | ~54 GB | neither |
| `Qwen/Qwen3.6-35B-A3B` | 35B (3B act.) | 2026-04-16 | per family docs | ~70 GB | neither |
| Qwen3.7-Max / -Plus | — | 2026-05-20 | — | **no open weights** | excluded |

- Qwen3.6 releases + Apache 2.0: <https://github.com/QwenLM/Qwen3.6>,
  <https://huggingface.co/Qwen/Qwen3.6-27B> (card confirms natively multimodal, Apache 2.0,
  thinking mode ON by default, 262K default context can OOM).
- Qwen3.6 **shares model_type/classes with Qwen3.5** (loads via the same `qwen3_5` code
  path): <https://docs.nvidia.com/nemo/megatron-bridge/nightly/models/qwen/qwen35-vl.html>.
- Qwen3.5 line + small dense sizes (9B/4B/2B/0.8B), transformers support contributed
  2026-02-09: <https://huggingface.co/docs/transformers/en/model_doc/qwen3_5>,
  <https://artificialanalysis.ai/articles/qwen3-5-small-models>,
  <https://huggingface.co/Qwen/Qwen3.5-9B>.
- No small Qwen3.6 dense exists (checked explicitly; the small sizes remain 3.5-generation):
  <https://willitrunai.com/blog/qwen-3-gpu-requirements>.
- Qwen3.7 closed/API-only: <https://mysummit.school/blog/en/qwen-alibaba-review-2026/>
  (secondary source — no official "weights won't come" statement found; treat as current-state).

**Captioning-relevant quirks (Qwen3.5-9B):** thinking/reasoning preamble by default — the
existing suppression in `caption_archetypes.py` (system-side "no reasoning restatement")
carries over and must be re-probed. No captioning-specific regressions found in the wild for
3.5-9B — evidence is thin, not absent; the pilot (§5) is the real check.

### 1.3 Bottom line

- **Gemma leg: a genuine upgrade exists** — `gemma-4-12B-it` (2026-06-03) is the newest
  open-weight Gemma VLM and the largest that fits a 32 GB card at bf16.
- **Qwen leg: no upgrade fits.** Everything newer than Qwen3.5-9B in the open Qwen line is
  ≥27B dense (bf16 ≥54 GB). `Qwen3.5-9B` **remains the latest open Qwen VLM that fits our
  hardware at bf16** — "re-verified current" is the correct outcome, not a forced swap.
- Quantizing Qwen3.6-27B (8-bit ≈ 27 GB) to chase recency is REJECTED for the caption
  instrument: it changes the numeric protocol mid-instrument and 27 GB + vision activations
  has no safe margin on 32 GB. Revisit only if a ≤12B Qwen3.6/3.7 open checkpoint appears.

## 2. Recommendation

| GPU | Model | Why |
|---|---|---|
| RTX 5090 32 GB | `google/gemma-4-12B-it` (bf16, visual budget 560) | newest Gemma; ~24 GB weights + single-image activations fits with ~6–8 GB headroom |
| RTX 4090 24 GB | `Qwen/Qwen3.5-9B` (bf16) | latest open Qwen VLM that fits; ~18 GB weights, cap context + max_new_tokens |

- Registry patch (stage-[10] precondition): **add a NEW key** `gemma4-12b` →
  `{"id": "google/gemma-4-12B-it", "family": "itt", "lab": "Google", "llm": "Gemma4"}`.
  Never rename/reuse the `gemma4-e4b` key — stage-A caption caches are keyed by model name;
  a reused key would silently mix models in one cache.
- Default pair becomes `--models qwen3.5,gemma4-12b`. `gemma4-e4b` stays in the registry as
  the documented fallback (already cached, v1-proven).
- Independence is preserved: different lab AND different LLM backbone (Gemma4 vs Qwen3.5).
- Scheduling: if the 4090 is free, the two legs may run concurrently on SEPARATE cards —
  but this is a heavy-GPU launch decision (explicit user OK required; v2 lanes may own the
  cards). The conservative default is the v1 pattern: strict-sequential on the 5090, one
  model resident at a time (19 + 24 GB > 32 — co-residency is impossible anyway).

## 3. Env-compat delta for `vlm_gemma4`

Verified on the installed env (2026-07-31): transformers **5.10.2**, torch
**2.12.0.dev20260408+cu128** (nightly), torchvision **0.27.0.dev20260407+cu128**.
`transformers.models` already contains **`gemma4_unified`** (+`gemma4`, `qwen3_5`) — i.e.
**no transformers bump is required** for gemma-4-12B-it or Qwen3.5-9B.

- **Do NOT run a blind `pip install -U transformers`.** A bump can drag in stable torch,
  which CPU-stalls on the no-ECC 5090 (established 2026-06; nightly cu128 is load-bearing),
  and torchvision must stay the date-matched nightly installed `--no-deps`.
- Processor delta: the 12B path uses `Gemma4UnifiedProcessor`/`AutoProcessor` (encoder-free —
  no separate image tower; no ImageNet normalization; H,W % 48 == 0 handled by the
  processor). The captioner's `family: "itt"` (HF image-text-to-text) interface is unchanged;
  the only code-side additions are (a) stripping empty thought-channel tags from 12B output,
  (b) pinning `visual token budget = 560` explicitly in the processor kwargs so a library
  default change can never move the protocol.
- Only if `google/gemma-4-12B-it`'s `config.json` declares `transformers_version` > 5.10.2
  (check at prefetch, §4) does a bump enter the picture — then bump transformers ONLY
  (`--no-deps`-style discipline), re-verify Qwen3.5 loads, and record versions (§6).

## 4. Weights: sizes and location

Current convention (keep it): `from_pretrained` auto-fetches into the HF hub cache
`~/.cache/huggingface/hub/` — `models/weights/` holds only the frozen *backbone* checkpoints
(DINOv3/AIM/V-JEPA2), and the VLM weights do NOT move there (they are replaceable
instruments, not identity-bearing backbones; provenance is recorded per §6 instead).

| Repo | Download (bf16 safetensors) | State |
|---|---|---|
| `Qwen/Qwen3.5-9B` | ~19 GB | already cached |
| `google/gemma-4-E4B-it` | ~15 GB | already cached (fallback) |
| `google/gemma-4-12B-it` | **~24 GB — to fetch** | disk check first; cache lives on the home volume |

Prefetch step (CPU-only, no GPU): `huggingface_hub.snapshot_download("google/gemma-4-12B-it")`,
then **resolve and record the revision commit hash** and pin it via
`from_pretrained(..., revision=<hash>)` in the registry entry. After prefetch, stage [10] can
run `HF_HUB_OFFLINE=1` so a mid-run upstream repo edit cannot change the instrument.

## 5. Re-calibration before any v2 captions are used

The QC instrument (`qc_archetype_images.py`) is upstream of the captioner and is **already
re-run from scratch for v2** by `_run_vlm_v2.sh` stages [7]–[9] (metrics → montages → HUMAN
GATE 1 seed-parts → recalibrate/train τ@precision≥0.98 with recall≥0.5 + guard-FP<2% gates →
score-full → annotate → HUMAN GATE 2 `QC_APPROVED.ok`). That chain is a hard precondition of
stage [10] and needs no change here. What CHANGES with new captioner weights is the
model-side calibration, all of it before committing 100k+ captions:

1. **Selftest + parse-contract probe (CPU/GPU-light):** run each model on the synthetic/QC
   probe images; verify (a) exact-`'ILLEGIBLE'` compliance on the known-junk probes (the
   detectors' guard sets — whiteout, dark-forest — must NOT trigger ILLEGIBLE), (b) the
   structured line formats parse (`CONVERGENCE:`, `AXIS NAME:`, `CONFIDENCE:`, `AGREEMENT:`),
   (c) thinking/thought-channel suppression leaves clean text (12B empty-tag strip; Qwen
   preamble suppression), (d) no garbage-token outputs on the glitch-probe frames (the fp16
   overflow class, §1.1).
2. **Paired pilot (~300–500 images, both models):** frames are a **seeded random spatial
   draw from the v2 corpus** — NOT the v1-style "caption-set" of constructed extremes
   (amended 2026-08-07, user: the archetype layer is demoted under the v2 reframe, and the
   instrument must be calibrated on the population it will actually caption, i.e. the
   stratum-R-style random frames of the concept-derivation design). Caption the same frames
   with `gemma4-e4b` AND `gemma4-12b`; read length/vocabulary drift and lens-term rates
   (`pole_terms.py` lens stoplist was tuned on v1 output — re-check `lens_suspect` behavior
   on the new model's phrasing). This is the go/no-go evidence for the 12B swap; if the 12B
   pilot shows instability, ship v2 on `gemma4-e4b` (still a valid Gemma-4 leg) and record why.
3. **Cross-model agreement re-baseline:** the v1 agreement figure (0.430) is instrument-
   specific and does NOT carry over; compute the pilot agreement and treat it as the v2
   baseline. A collapse (≪ v1) on clean probe images is an alarm (cf. the F10 lesson:
   cross-model name disagreement = artifact alarm), not a "models improved" story.
4. Only then stage [10] full stage-A + Σ, then stage [11] --patch (Stage-B region prompts
   re-probed the same way — the red-box compliance is model-specific).

## 6. Version provenance

Record, machine-readable, at caption time (extend the per-model meta the captioner already
writes under `outputs_v2_7b/vlm_characterization/`):

- HF repo id + **pinned revision hash** per model; download date.
- `transformers`/`torch`/`torchvision` exact versions + the conda env name.
- Prompt-set hash (the five prompts), visual-token-budget (560), dtype (bf16), decode params.
- Generation stamp (`7b_v2` anchor) — already enforced by `interp_common` anchor routing;
  v1/v2 caption caches can never mix (gid-collision guard in `caption_archetypes.py`).
- The registry snapshot itself (MODELS dict entry used) into the run log.

## 7. Go/no-go checklist (stage [10] launch gate)

- [ ] `PHASE4_GO.ok` + `QC_APPROVED.ok` exist (v2 gates [G], [7]–[9] — unchanged).
- [ ] MODELS registry re-verified against the hub **on launch day** (this doc ages monthly).
- [ ] `gemma-4-12B-it` prefetched; revision hash pinned; disk headroom confirmed (≥30 GB free
      before fetch); `HF_HUB_OFFLINE=1` for the run.
- [ ] `config.json` `transformers_version` ≤ 5.10.2 confirmed, else env-bump done + Qwen3.5
      reload re-verified (§3) + versions recorded.
- [ ] bf16 load verified on the 5090; single-image forward < 30 GB peak (torch
      `max_memory_allocated`); NO fp16 anywhere in the path.
- [ ] §5 probes 1–3 passed: ILLEGIBLE contract, parse contracts, thought-tag strip, no
      garbage tokens on glitch probes, pilot agreement ≥ sanity floor vs `gemma4-e4b`.
- [ ] GPU window + explicit user OK (never auto-launch; v2 lanes may own the cards).
- [ ] Fallback documented: `gemma4-e4b` (cached, v1-proven) if any 12B gate fails; the pair
      `qwen3.5,gemma4-e4b` remains a valid instrument.

## 8. Open questions / explicit uncertainties

- **Qwen3.6 vision quality at 27B is untestable here** — we cannot audit whether the Qwen leg
  is "one generation behind" in capability; the mitigation is that the leg's role is
  independent-lab agreement, not SOTA captioning.
- The gemma-4-12B **release-vs-transformers-version** interplay is verified only by the local
  module listing (`gemma4_unified` present in 5.10.2); a hub-side revision could still bump
  `transformers_version` later — hence the launch-day config check.
- Conflicting third-party VRAM claims for the 12B ("16 GB") were discarded on arithmetic;
  our ~24 GB weights figure is parameter-count-derived + one corroborating source. The §7
  measured-peak gate is the real check.
- Qwen3.7's closed status rests on secondary press; if open 3.7 weights ≤12B appear before
  launch, re-run §1 (the registry re-verification would catch this).
- Whether stage-B region (red-box) prompting behaves as well on the encoder-free 12B as on
  encoder-based Gemma variants is unknown — no published evidence either way; §5 probe 4
  covers it empirically.
