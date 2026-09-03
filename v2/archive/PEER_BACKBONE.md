> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Peer reconstruction-SSL backbone — recommendation

> **STATUS: ADOPTED for v2 as the THIRD BACKBONE (user decision 2026-07-15) — AIM-7B @224 native.**
>
> **PROBE GATE RESULT (2026-07-15) — AIM enters as a DELIBERATELY-WEAKER ROBUSTNESS CONTROL, NOT a
> quality peer.** The gate this document registered (§4) was run and AIM did not clear the peer bar:
> kNN top-1 on the **in-domain** STL task (33 Swiss landscape classes, chance 0.030) reads
> **DINOv3-7B 0.300 vs AIM 0.196** with the registered label-free readout (~65% of DINOv3);
> CIFAR-10 reads 0.9935 vs 0.719. **The 84.0% headline below is NOT attainable here:** that number
> comes from the checkpoint's `head.*` **attentive probe, which is ImageNet-1k LABEL-TRAINED** —
> using it would import label supervision into a frozen-SSL extraction, the same disqualifier this
> document applies to AIMv2/EVA/BEiT. It is a diagnostic only (it reads 0.236 STL / 0.97 CIFAR).
> **Registered readout = mean-pool over blocks 14–19 + L2** (last-layer mean-pool is far worse —
> 0.184 STL / 0.382 CIFAR — the known autoregressive end-specialization). **Registered asymmetry:**
> a continuum on AIM is *weak* evidence FOR generality (a low-fidelity encoder blurs structure and
> returns "continuum" almost regardless); persistent **modes** on AIM would be *strong* evidence
> AGAINST. AIM's G6 reading is one-directional — a falsifier, never positive confirmation.
> Measured contract: width **4096**, no CLS, analytic SinCos pos-embed (no interpolation at any
> resolution), non-causal at inference, **bf16 + required SinCos patch** (unpatched bf16 cannot run;
> cos 0.999982 vs fp32 at 12.97 GB — fp32's 26.54 GB would not fit the pinned throughput config).
> Cost: **1.52 GPU-days** @13.8M with the stop-at-block-19 early exit — *cheaper* than the
> vith16plus it replaces. Full record: `PREREG_AMENDMENTS.md` #4; raw: `v2/aim_lane/*.json`.
> This document's recommendation (§3: "Pick: AIM-7B") is now the v2 decision, registered as **D17**
> (`DECISIONS_2026-07-15.md`, superseding D10's deferral) and logged as amendment **#3**
> (`PREREG_AMENDMENTS.md`). AIM-7B is **not a fourth backbone** — it **replaces DINOv3 ViT-H/16+
> (`vith16plus`)**, so the v2 trio spans three *distinct SSL paradigms*: DINOv3 self-distillation ·
> **AIM autoregressive-pixel** · V-JEPA2 masked-latent. Everything below stands as written except the
> **registered protocol pins AIM at its NATIVE 224px, not the 518 crop** — see §4, which supersedes
> the 518/pos-embed-interpolation assumption in §2/§3's cross-cutting contract.
> Every caveat below still binds: the DFN-2B **curation-level** CLIP footnote, the
> apple-sample-code license, the no-CLS pooling requirement, and the **pre-registered frozen probe
> before AIM's fields are trusted**.

## 1. Honest verdict on peer availability

**No — there is no large, big-data, pure-*masked-pixel* MAE that truly peers DINOv3-7B / V-JEPA-2.1-G on frozen-feature quality.** The pixel-reconstruction family has a structural weakness that is exactly the thing this study depends on: frozen linear/kNN quality. Two facts to hold together:

- The one **strict masked-pixel MAE at true scale** — MAE ViT-2B/14 (and ViT-6.5B) on IG-3B, from the MAWS release — matches DINOv3 on params *and* data (billions of unlabeled images), but **its frozen quality is unpublished and structurally soft** (canonical MAE ViT-H frozen linear probe ~76.6% IN-1k vs DINOv3 ~88%). It has never been advertised as a frozen extractor.
- The one pixel model with a **credible frozen number at scale** — AIM-7B (84.0% IN-1k, attentive-probe) — is **autoregressive-pixel, not masked-pixel**, and carries a curation-level (not target-level) CLIP caveat from its DFN-2B corpus.

So the real choice is a triangle: *strict-masked + big-data + weak/unknown frozen* (MAE-2B) vs *autoregressive-pixel + big-data + best-frozen + minor curation caveat* (AIM-7B) vs *strict-masked + clean + small-data + weak-frozen* (MAE-H/IN-1k). There is no single option that is masked, big-data, and frozen-strong at once. **Plan for the third backbone to be the weakest and noisiest of the trio** — which is fine, even useful, for the robustness argument (a continuum/axis finding that survives a weaker, differently-biased pure-pixel representation is objective-general), provided you pre-register a frozen probe before trusting its fields.

Constraint #1 explicitly admits autoregressive-pixel as a qualifying pure-pixel objective, so AIM is on the table despite not being "MAE-style masking."

## 2. Ranked candidates

### #1 — AIM (AIMv1) ViT-7B  *(also 3B / 1B / 0.6B)*
- **Objective:** autoregressive raw-pixel prediction — causal ViT, per-patch normalized-pixel MSE in raster order. Distinct from DINOv3 (self-distillation / EMA-teacher assignment) and V-JEPA (masked-*latent* prediction); AIM predicts in **pixel space** with no learned/semantic target.
- **Scale:** 7B params (direct peer to DINOv3 ViT-7B); pretrained on **DFN-2B+ (~2B web images, 80% DFN-2B + 20% IN-1k oversampled)** — a genuine large-data peer, not IN-1k-only.
- **Frozen quality:** best in the family — frozen-trunk **attentive-probe IN-1k 84.0%** (3B 83.3%, 1B 82.3%, 0.6B 79.4%), no saturation with scale; beats MAE on 15 recognition benchmarks. **Caveat:** headline is attentive-probe, and there is **no CLS token** (per-patch objective) → a plain mean-pool/CLS linear probe reads lower.
- **Contamination:** **PASS (pure-pixel target)** — no CLIP/text/tokenizer/latent teacher. One flagged caveat: DFN-2B corpus was assembled by a **CLIP-based data-filtering network** → language touched *data selection*, not the training target. Materially weaker than EVA/BEiT target-contamination; does not disqualify.
- **License:** apple-sample-code-license (research-permissive, more restrictive than OSS/CC — check before redistribution).
- **Weights + API:** `github.com/apple/ml-aim`, HF `apple/aim-7B` (also 600M/1B/3B).
  ```python
  from aim.v1.utils import load_pretrained
  model = load_pretrained('aim-7B-5bimgs', backend='torch')   # torch/jax/mlx
  logits, features = model(val_transforms(img).unsqueeze(0))   # 'features' = frozen embedding
  ```
- **Tradeoff:** best frozen quality + truest scale peer, at the cost of (a) autoregressive rather than masked mechanism and (b) a curation-level CLIP caveat. **Trunk width is large — read the embedding dim from the loaded checkpoint, do not assume.**

### #2 — MAE ViT-2B/14 on IG-3B  *(MAWS pure-MAE stage-1; ViT-6.5B sibling exists)*
- **Objective:** canonical **masked-pixel MAE** (75% mask, normalized-pixel MSE). The literal "MAE-style masked reconstruction" the task named — cleanest paradigmatic contrast to DINO+JEPA.
- **Scale:** ~1.9–2B params (6.5B sibling available); pretrained on **IG-3B (~3B public Instagram images, unlabeled, NO CLIP filtering)**. Matches both the param bar *and* the big-data bar.
- **Frozen quality:** **the key risk — unproven to you.** MAWS publishes only *finetuned* IN-1k (87.8%); pure-MAE frozen/linear numbers are deliberately not headlined because they are MAE's Achilles heel. At 2B/IG-3B they should beat IN-1k MAE, but **you MUST run your own linear/kNN probe before committing.** Pool patch tokens (attentive/avg); the frozen CLS is poor for MAE.
- **Contamination:** **CLEANEST of all options** — pixel target, unlabeled corpus, zero CLIP anywhere. (Do **not** use the `mae_maws`/WSP sibling checkpoints — those add a hashtag weakly-supervised stage. Take only `pretrain/mae/`.)
- **License:** **CC-BY-NC 4.0** (cleaner/more permissive than AIM's Apple license, non-commercial).
- **Weights + API:**
  ```python
  torch.hub.load('facebookresearch/maws', model='vit_2b14_mae')  # also vit_h14_mae, vit_6.5b14_mae
  # weights: https://dl.fbaipublicfiles.com/maws/pretrain/mae/vit_2b14.pt
  ```
- **Tradeoff:** maximal objective-purity + cleanest license + strict-masked mechanism, but **frozen quality is the gamble** — likely the weakest frozen extractor of the trio, and unbenchmarked.

### #3 — MAE ViT-H/14 (He et al. 2021, IN-1k)  *(purest, but small-data)*
- **Objective:** classic masked-pixel MAE (75% mask, normalized-pixel target). Fully canonical.
- **Scale:** 632M params; **ImageNet-1k only (~1.28M images)** — fails the big-data bar; not a scale or data peer.
- **Frozen quality:** frozen linear probe **~76.6% IN-1k** (ViT-L 75.8%); the documented honest weakness — shines only after fine-tuning (87.8%@448).
- **Contamination:** **fully CLEAN** — pixel target, no CLIP/text anywhere. The purest option.
- **License:** facebookresearch/mae weights Attribution-NonCommercial; also `timm vit_huge_patch14_mae`, HF `facebook/vit-mae-huge`.
- **Weights:** `https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_huge.pth`. Trivial CLS/GAP extraction — **the simplest 518px center-crop frozen path of any candidate.**
- **Tradeoff:** cleanest + simplest to extract, but smallest, weakest-frozen, and IN-1k-scale — a data-scale peer mismatch against DINOv3-7B/V-JEPA-G.

### Honorable mention — Hiera-H/14 (MAE-pretrained hierarchical, IN-1k, ~673M)
Clean masked-pixel MAE objective, but **architecturally the least drop-in**: hierarchical multi-scale output, no single CLS — you pool final-stage tokens, which breaks a like-for-like CLS/518px comparison. IN-1k-scale, rarely used as a frozen extractor. Skip unless you specifically want a hierarchical-arch control.

### Disqualified — do NOT use (language/CLIP contamination or objective overlap)
- **AIMv2** — decoder autoregresses image patches **AND text tokens** → direct language supervision. (Its 89.5% frozen IN-1k and easy HF availability are a trap; use AIMv1.)
- **EVA / EVA-02** — MIM target = **CLIP features**.
- **BEiT / BEiTv2** — targets = DALL-E/VQ-KD tokens trained under CLIP supervision.
- **BEiT-3** — explicitly multimodal image+text.
- **data2vec / data2vec2** — target = EMA self-teacher **latent** features → overlaps V-JEPA's paradigm, not a distinct pixel objective.
- **iBOT** — online-tokenizer self-distillation → overlaps DINOv3's paradigm.
- **iGPT / SimMIM** — objective-clean but rejected: iGPT is obsolete/low-res; SimMIM is Swin-hierarchical (non-uniform extraction) with a weak frozen story.

## 3. Recommended pick + fallback

**Pick: AIM-7B (`apple/aim-7B`), autoregressive pure-pixel.** For *this* study the deciding factors line up behind AIM:

- **Peer-ness that is real, not nominal.** MAE-2B matches params/data on paper, but a backbone whose frozen quality is unpublished and structurally ~10+ points below DINOv3 risks producing fields so noisy that a null result becomes uninterpretable (is the continuum objective-general, or did the extractor just fail?). AIM-7B is the only pixel model with a *demonstrated* frozen number (84.0%) at a *true 7B* scale on *2B* images — it gives the robustness claim actual teeth.
- **Objective-purity is preserved.** The hard constraint is on the *target*, and AIM's target is pure normalized pixels. Constraint #1 admits autoregressive-pixel. The DFN-2B curation caveat is *data-selection* CLIP-touch, not target contamination — a footnote to disclose, not a disqualifier. This keeps the pure-visual premise intact while buying the frozen quality MAE-2B can't guarantee.
- **Distinct paradigm delivered.** Adding pixel-space prediction to DINOv3 (self-distillation) + V-JEPA (masked-latent) cleanly spans the **three major SSL paradigms** — exactly the axis the robustness argument wants.

If VRAM-constrained, **AIM-3B (83.3% frozen) is a cheap, near-equal substitute** — use it without apology.

**Fallback: MAE ViT-2B/14 on IG-3B (MAWS pure-MAE).** Choose this if a reviewer insists on *strict masked-pixel* mechanism and/or *zero* CLIP involvement in the corpus (its IG-3B has none, vs AIM's DFN filter), and you are willing to eat the license restriction (CC-BY-NC) and the frozen-quality gamble. **Non-negotiable gate: pre-register and run a frozen linear/kNN probe on a labeled slice before trusting its embeddings** — this is the one checkpoint whose frozen quality is genuinely unknown. If that probe comes back weak, drop to reporting it as a deliberately-weaker robustness control, not a quality peer.

Do **not** default to MAE ViT-H/IN-1k as the primary: its IN-1k data scale is a real mismatch against a 7.2M-image Swiss-landscape study and both scale-peer backbones, and its frozen probe (~76%) is weak. Keep it only as a *clean-purity sanity control* if you want a third strict-masked point.

**Best-of-both, if budget allows:** co-run AIM-7B **and** MAE-2B and show the finding survives across *both* autoregressive-pixel and masked-pixel. If picking one, AIM-7B.

**Cross-cutting extraction contract (applies to whichever you pick):** neither model gives a strong CLS — **pool patch tokens** (attentive ideal, mean-pool the standard AIM readout / acceptable for MAE), fix the pooling across the study, L2-normalize, store as a native memmap sidecar exactly like the DINOv3/V-JEPA runs. **Read the true trunk width from the loaded checkpoint** (AIM-7B is large; MAE-2B ~1408–2560-D depending on config) — do not tag from memory.

> **⚠ Resolution clause SUPERSEDED by the registered D17 protocol.** This paragraph originally said:
> *"Both are patch-14, 224px-native → **interpolate positional embeddings for the 518px center crop**,
> same as the existing backbones."* **That is NOT what v2 does.** The registered protocol runs **AIM at
> its NATIVE 224px** (patch-14 → 256 tokens). Reasons: AIM was trained and benchmarked at 224 (the
> 84.0% frozen attentive-probe headline is a 224 number), and interpolating positional embeddings on a
> **causal** model is off-distribution in a way it is not for a bidirectional ViT — the raster-order
> prediction task ties the pos-embeds to a fixed token grid. Precedent inside this project: V-JEPA2
> already runs at its native 384px rather than 518. **Framing is still identical across backbones** —
> every backbone reads the same corrected 518 crop; only the model's input resize differs. See §4.

## 4. WS-E slot-in — the REGISTERED protocol (D17)

**This section supersedes the earlier "~13 GPU-days, 518 + pos-embed interpolation, fourth backbone"
sketch**, which was costed for a *518-resolution addition* to a locked 3-backbone WS-E. Neither
premise holds: AIM runs at **224 native** and **replaces** vith16plus.

**Registered extraction contract (pinned by the user 2026-07-15 — do not vary):**
- **Input:** the **same corrected 518 crop** every other backbone reads — framing is identical across
  backbones; only the model's input resize differs. The crop is resized to AIM's **native 224px**
  (patch-14 → **256 tokens**). **No 518. No positional-embedding interpolation.**
- **Readout:** **patch-token mean-pool** (AIM has **no CLS** — the objective is per-patch), then
  **L2-norm**. Pooling is fixed for the whole study. Note the honest gap: the 84.0% headline is an
  *attentive*-probe number; a mean-pool readout reads lower, and we accept that — the frozen probe
  (below) measures what we actually get, not what the paper advertises.
- **Tag:** `native<width>`, **width read from the loaded checkpoint** — never from a paper table.
  **RESOLVED 2026-07-15: the width is 4096**, read from the checkpoint
  (`v2/aim_lane/aim_contract_report.json`) and pinned as a literal in `graph_pipeline/config.py`'s
  `aim_v2` variant (no env override — an env-settable width would reintroduce the silent-corruption
  risk the guard exists to stop). If the pinned width collides with an existing backbone's (e.g. 4096 == 7B), the
  `native<width>` **tag string** collides in cross-backbone *reports* though never on disk (tags are
  scoped by variant OUTPUT_DIR) — disambiguate by variant, not by tag.
- **Storage:** width-dependent — each 1024 dims of AIM ≈ **28 GB per copy** at 13.8M fp16
  (`PROGRAM_SPEC.md §4`).

**Cost: 1.52 GPU-days at 13.8M — MEASURED** (104.9 img/s at 224 native, batch 64, stop-at-block-19;
the registered blocks-14–19 readout never needs blocks 20–32). This is *cheaper* than the
vith16plus it replaces (~2.5), so the swap **saves ~1 GPU-day**; campaign ≈ **17–18** GPU-days.
The earlier "~4 GPU-days / +1.5 days" estimate is withdrawn. The 224-native input is what buys this: 256 tokens vs the 518-crop token
count, roughly offsetting AIM's 7B parameter count against DINOv3-7B's measured 12 img/s. **This is
an estimate, not a measurement** — the D13 throughput pilot must re-baseline AIM before the schedule
is trusted.

**Slot-in:** run the frozen AIM-7B forward per the contract above, pool→L2→memmap, then flow the
`native<width>` tag through the *existing* cross-representation geometry (s07l
CKA/SVCCA/Procrustes/kNN-overlap) and clusterability/H0 probes (s07g/s07i) as the **third** backbone
— an autoregressive-pixel point that either confirms the continuum is representation-general across
**all three SSL paradigms** (self-distillation · masked-latent · autoregressive-pixel) or localizes
where it isn't. Cross-backbone joins are **exact `image_uid` key joins** — v2 needs no rowmap and no
hub variant (v1's rowmap hubbed on vith16plus precisely because positional `image_id` was not a
cross-backbone key; `image_uid` dissolves that problem).

**Gates that still bind before AIM is trusted:**
1. **Frozen linear/kNN probe on a labeled slice, pre-registered, run first.** This family's frozen
   quality is the one unproven variable, and our mean-pool readout is weaker than the published
   attentive probe. If it comes back weak, AIM is reported as a deliberately-weaker robustness
   control, **not** a quality peer — that is still a usable result (a finding surviving a weaker,
   differently-biased representation is objective-general), but it must be labeled honestly.
2. **DFN-2B curation footnote** must be disclosed wherever AIM's objective-purity is claimed: the
   corpus was assembled by a CLIP-based data-filtering network → language touched *data selection*,
   never the training target. Materially weaker than EVA/BEiT target contamination; a footnote, not a
   disqualifier.
3. **apple-sample-code license** — research-permissive but more restrictive than OSS/CC. Read it
   before any redistribution; v2 is an internal corpus, which keeps this simple.
4. **No-CLS pooling** is a contract, not a detail: fix mean-pool study-wide, or cross-backbone
   geometry compares two different readouts.

**What the swap costs (registered in D17, repeated here so this doc doesn't oversell):** vith16plus
was the **within-DINOv3-family scale control**. Dropping it means v2 cannot separate *scale* from
*objective* — a 7B↔AIM divergence is attributable to neither alone — and **v1's 7B-vs-vith AMI 0.68
has no v2 counterpart** (both v2 cross-backbone comparisons are now cross-paradigm). That is the
deliberate price of the stronger generality claim.