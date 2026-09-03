"""
Generative-VLM characterization of the archetypes (vlm_characterization_spec.md).
=================================================================================
Caption the archetype representative samples (build_archetype_samples.py →
archetype_samples.parquet; pixels via extract_archetype_images.py →
outputs/archetype_images/) with ONE FIXED PROTOCOL across every image, with
**TWO independent-lab VLMs** (robustness — a caption is an instrument reading;
agreement across labs = trustworthy, divergence = model-dependent name), then
synthesize per-archetype (+contrastive for axis poles) per model AND a
cross-model agreement.

KEY METHOD CONSTRAINTS (spec):
- CONSISTENCY > per-image fidelity. The unit is the aggregate +pole/−pole (or
  set) contrast; varying handling by source/resolution would confound it with
  the camera. Every image → the IDENTICAL operation: the 518 model-input
  center-crop (what DINOv3 saw) + optional boxed salient region, same prompt,
  same for both models.
- Measured detail (sharpness=variance-of-Laplacian) is an AUDITED COVARIATE,
  never a handling switch; the VLM self-reports illegible images ('ILLEGIBLE').
- Open vocabulary — no candidate term list (the Rodewald-defined scoring is a
  separate deferred phase; future_work.md WS3c).
- TWO independent labs (default Qwen3.5-9B (Alibaba) + Gemma-4-E4B (Google) — different lab AND
  different LLM backbone): per-model characterizations + a cross-model agreement
  flag; a name rests on where the labs concur. (Model registry web-verified
  2026-06; the VLM field turns over monthly — RE-CHECK MODELS{} before any run.)

GPU-gated, runs in the **vlm_gemma4** env (clone of baukultur_vpr with
transformers 5.10.2 + NIGHTLY cu128 torch — gemma-4's `model_type: gemma4`
needs transformers >= 5.5; the 2026-06-09 note claiming baukultur_vpr is
OBSOLETE). DO NOT launch without an OK + a GPU window. Model imports are lazy
so this file compiles without touching the GPU. VRAM-safe: ONE model resident
at a time (19+15 GB > 32).
    conda run -n vlm_gemma4 python caption_archetypes.py \
        --models qwen3.5,gemma4-e4b [--patch] [--limit N]

If archetype_samples.parquet carries the finalize columns (2026-07 VLM
refresh), only `caption_set` rows are captioned/synthesized and only
`stage_b_set` rows get the --patch region pass; without the columns the
legacy whole-parquet behavior is unchanged.
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import interp_common  # noqa: E402

# Generation-scoped anchor routing (WSF B23): OUTDIR/IMG_DIR/SAMPLES are
# variant-scoped, so a v2 run starts with EMPTY stage-A/B caches — the caches
# are keyed by bare positional gid with skip-if-done, and v1/v2 gids collide
# numerically with different images (v1 captions must never leak into v2).
interp_common.require_anchor_variant("caption_archetypes")
OUT7 = interp_common.anchor_dir()
if interp_common.is_v2():
    interp_common.assert_v2_write_dir(OUT7, "vlm_characterization")
SAMPLES = os.path.join(OUT7, "archetype_samples.parquet")
IMG_DIR = os.path.join(OUT7, "archetype_images")
ATLAS = os.path.join(OUT7, "axis_atlas")
OUTDIR = os.path.join(OUT7, "vlm_characterization")
TARGET = 518               # the model input crop (must match the extractor)

# INDEPENDENT-lab models, current as of 2026-06 (web-verified — the VLM field
# turns over ~monthly; RE-CHECK before any run). Independence is judged at BOTH
# the lab AND the LLM-backbone level (a shared backbone shares failure modes).
# All openly licensed, auto-fetched by from_pretrained (no token). All expose
# the HF-standard image-text-to-text interface (family "itt").
MODELS = {
    # Alibaba — Qwen3.5 is NATIVELY multimodal (in HF transformers 2026-02-09);
    # the current Qwen vision model (supersedes the dedicated Qwen3-VL line).
    "qwen3.5":     {"id": "Qwen/Qwen3.5-9B", "family": "itt",
                    "lab": "Alibaba", "llm": "Qwen3.5",
                    # §6 provenance: pinned hub revision = the v1 instrument
                    # (vlm_weights_download.log:3; the single cached snapshot).
                    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"},
    # Google DeepMind — Gemma 4 (Apr 2026, Apache-2, multimodal). Most-current +
    # a maximally independent lab. E4B = small/single-GPU; 26B-A4B = MoE (4B
    # active) higher quality if VRAM allows.
    "gemma4-e4b":  {"id": "google/gemma-4-E4B-it", "family": "itt",
                    "lab": "Google", "llm": "Gemma4",
                    # §6 provenance: the v1 instrument snapshot —
                    # vlm_weights_download.log:6 resolved THIS hash on
                    # 2026-06-08, before the v1 caption campaign; the other
                    # cached snapshot (ee0ef60…) is a 2026-08-04 refs/main
                    # re-resolve, post-campaign. Pin the campaign one.
                    "revision": "fee6332c1abaafb77f6f9624236c63aa2f1d0187"},
    # Google DeepMind — Gemma-4-12B "Unified" (2026-06-03; encoder-free,
    # model_type: gemma4_unified — present in installed transformers 5.10.2).
    # v2 PRIMARY leg (v2/VLM_REFRESH_PLAN.md §2): the newest open Gemma that
    # fits the 5090 at bf16 (~24 GB weights). NEW key on purpose — caption
    # caches are keyed by model name; reusing "gemma4-e4b" would silently mix
    # models in one cache. Loads via AutoProcessor -> Gemma4UnifiedProcessor.
    "gemma4-12b":  {"id": "google/gemma-4-12B-it", "family": "itt",
                    "lab": "Google", "llm": "Gemma4",
                    # fp16 patch-embed accumulation overflows on high-contrast
                    # patches (plan §1.1; cf. the vjepa2 RoPE-upcast lesson):
                    # bf16 ALWAYS — never fp16, never "auto".
                    "torch_dtype": "bfloat16",
                    # plan §3: pin the visual token budget so a library default
                    # change can never move the protocol. VERIFIED MECHANISM
                    # (CPU probe 2026-08-07): the kwarg is `max_soft_tokens`
                    # (Gemma4UnifiedImageProcessorKwargs, allowed {70,140,280,
                    # 560,1120}; class default 280) — from_pretrained propagates
                    # it to the image processor, and the adapter ALSO force-sets
                    # the attribute (belt and braces). The budget is a CAP: a
                    # square 518 crop yields 529 soft tokens (23x23 merged grid)
                    # + boi/eoi = input delta 531. The earlier name
                    # `visual_token_budget` was silently swallowed -> 280/258.
                    "processor_kwargs": {"max_soft_tokens": 560},
                    # plan §1.1: the 12B emits EMPTY thought-channel tags even
                    # with thinking disabled (E4B does not) — strip on decode,
                    # per-model gated so other models decode byte-identically.
                    "strip_thought_tags": True,
                    # §6 provenance (v2_data/logs/vlm_prefetch.log).
                    "revision": "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7"},
    "gemma4":      {"id": "google/gemma-4-26B-A4B-it", "family": "itt",
                    "lab": "Google", "llm": "Gemma4"},
    # Gemma-4-26B-A4B MoE — the HEADLINE/quality model (user-directed
    # 2026-08-14; caption criteria amendment headline_26b). bf16 PRESERVED by
    # pooling both GPUs (device_map auto + max_memory caps); weights live in
    # the Data_1 cache (driver sets HF_HOME). Encoder+LLM class
    # (Gemma4ForConditionalGeneration), NOT the 12B's unified arch — no
    # max_soft_tokens kwarg; preflight probes verify effective token counts.
    "gemma4-26b":  {"id": "google/gemma-4-26B-A4B-it", "family": "itt",
                    "lab": "Google", "llm": "Gemma4",
                    "torch_dtype": "bfloat16",
                    # Pooled-load record (2026-08-15): device_map="auto" keeps a small
                    # (~1 GB) CPU spill — accelerate reserves largest-module
                    # headroom per device and the 1.6 GB MoE layers eat the
                    # margin. A hand-built explicit map was tried and REVERTED:
                    # each fix exposed the next unhooked cross-device boundary
                    # (tied embed/lm_head, embed_vision bmm) — dispatch hooks
                    # are the auto planner's job. The spill only affects this
                    # bootstrap/preflight path; the production 26B lane serves
                    # via vLLM PP=2 with explicit layer placement (no spill).
                    "device_map": "auto",
                    "max_memory": {0: "30GiB", 1: "23000MiB", "cpu": "60GiB"},
                    "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"},
    # AI2 Molmo2 (Jan 2026) — fully open DATA + SOTA grounding; -O on AI2's OWN
    # OLMo LLM ⇒ backbone-independent. Best pick for reproducibility.
    "molmo2-o":    {"id": "allenai/Molmo2-O-7B", "family": "itt",
                    "lab": "AI2", "llm": "OLMo",
                    # registered v2 third-leg tiebreaker; §6 provenance
                    # (v2_data/logs/vlm_prefetch.log).
                    # bf16 pin added 2026-08-09: entry predated the pilot and
                    # lacked the dtype key -> "auto" loaded the fp32 checkpoint
                    # (28 GB) and OOM'd the 24 GB card. Prereg mandates bf16.
                    "torch_dtype": "bfloat16",
                    "revision": "784410650d12be9bc086118fdefa32d2c3bced86"},
    # Alibaba dedicated-VL, prev gen (Oct 2025) — purpose-built vision/grounding;
    # keep as an option (its grounding may beat the natively-mm models for the
    # patch work — validate at run time).
    "qwen3-vl":    {"id": "Qwen/Qwen3-VL-8B-Instruct", "family": "itt",
                    "lab": "Alibaba", "llm": "Qwen3"},
    # Shanghai AI Lab — tiebreaker. Needs transformers>=4.52.1.
    "internvl3.5": {"id": "OpenGVLab/InternVL3_5-8B-HF", "family": "itt",
                    "lab": "Shanghai AI Lab", "llm": "InternLM/Qwen"},
}

# RETIRED 2026-08-07 (user ruling: "the v1 prompts need to disappear and never come
# back"). The v1 caption prompt named the country, stated the study purpose, and
# enumerated the ontology — three documented contamination mechanisms (v2/PROMPT_DESIGN.md).
# The replacement is chosen by the pre-registered prompt ablation and set here ONLY
# after the user approves its exact text. Until then any caption attempt fails loudly.
CAPTION_PROMPT = None  # sentinel: using it raises; no caption can run on v1 wording
REGION_PROMPT = (
    "A region of this scene is outlined by the red box. Describe ONLY what is "
    "inside the box, using the rest of the scene as context. Same rules: visible "
    "content only, no location guesses; only if the boxed region is unreadable "
    "say 'ILLEGIBLE'."
)
SYNTH_PROMPT = (
    "Below are {n} independent descriptions of images drawn from one group in a "
    "Swiss landscape study. In 3-4 sentences, state the landscape content that "
    "RECURS across them (the shared character of the group), then note any "
    "notable minority content. Be concrete; do not invent. End with one line: "
    "'CONVERGENCE: high|medium|low' for how consistent the descriptions are."
)
CONTRAST_PROMPT = (
    "Two groups sit at opposite ends of one continuous landscape axis. "
    "GROUP +:\n{plus}\n\nGROUP -:\n{minus}\n\nIn 2-3 sentences, name what "
    "DISTINGUISHES + from - (the content that increases along the axis), "
    "ignoring what they share (sky, generic road, scene gist). Then one line: "
    "'AXIS NAME: <short phrase>' and 'CONFIDENCE: high|medium|low'."
)
AGREE_PROMPT = (
    "Two different vision-language models, trained independently by different "
    "labs, each characterized the SAME group of Swiss landscape images:\n\n"
    "MODEL A ({a}):\n{ca}\n\nMODEL B ({b}):\n{cb}\n\nDo they agree on the "
    "landscape content? State the content BOTH report (the robust core), then "
    "any content only one reports. End with one line: "
    "'AGREEMENT: high|medium|low'."
)


def log(m):
    print(f"[caption] {m}", flush=True)


# ---- the fixed image operation: reconstruct the 518 center-crop -------------
def center_crop_518(pil):
    """resize shortest edge -> TARGET, center-crop TARGET (the extractor's
    adaptive_transform geometry — the exact pixels DINOv3 saw). Identical for
    every image regardless of source/resolution = the consistency contract."""
    from PIL import Image
    w, h = pil.size
    s = TARGET / min(w, h)
    pil = pil.resize((round(w * s), round(h * s)), Image.BICUBIC)
    w, h = pil.size
    l, t = (w - TARGET) // 2, (h - TARGET) // 2
    return pil.crop((l, t, l + TARGET, t + TARGET))


def detail_covariate(pil518):
    """sharpness (variance of Laplacian) on the 518 crop. Audited covariate only
    — catches blur/flare/compression that resolution misses; NOT a handling
    switch (consistency contract: every image gets the identical operation)."""
    g = np.asarray(pil518.convert("L"), np.float64)
    lap = (-4 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0)
           + np.roll(g, 1, 1) + np.roll(g, -1, 1))
    return {"sharpness_varlap": float(lap.var())}


# ---- VLM adapter — the modern HF-standard image-text-to-text path -----------
# All current models (Qwen3-VL, Molmo2, InternVL3.5-HF) expose
# AutoModelForImageTextToText + a processor chat template with image content.
# This generic path is far more version-robust than per-model classes — but the
# VLM field moves monthly: VERIFY the call against the installed transformers at
# env setup, and RE-CHECK MODELS{} for newer releases before any run.
import re as _re
# Some instruct VLMs (Qwen3.5) prepend a task-restatement / reasoning preamble
# ("The user wants a detailed description of the provided image…") before the actual
# answer — which would pollute the aggregate synthesis. Strip only clearly-meta leading
# sentences so the caption is the description itself; conservative (well-known preambles
# only) so genuine descriptive openers ("The scene depicts…", "The image shows a road…")
# are kept untouched. Paired with `enable_thinking=False` in `_gen`.
_PREAMBLE_RE = _re.compile(
    r"^\s*(?:"
    r"the user (?:wants|is asking|would like|is requesting|needs)\b[^.\n]*[.\n]"
    r"|here(?:'s| is)\b[^.\n:]*[:.\n]"
    r"|okay[,!.]?\s|sure[,!.]?\s|certainly[,!.]?\s|of course[,!.]?\s"
    r"|i(?:'ll| will| am going to| can)\b[^.\n]*[.\n]"
    r"|based on the (?:provided )?image,?\s+the user\b[^.\n]*[.\n]"
    r")", _re.IGNORECASE)
def _clean_caption(t):
    if not t:
        return t
    prev = None
    while t and t != prev:      # iterate: a model may stack two preamble sentences
        prev = t
        t = _PREAMBLE_RE.sub("", t, count=1).lstrip()
    return t.strip()


# Gemma-4-12B (encoder-free Unified) emits EMPTY thought-channel tags even with
# thinking disabled (model card; E2B/E4B do not). When those channel markers are
# plain-text markup rather than registered special tokens, skip_special_tokens
# leaves them in the decode. Strip (a) thought-channel blocks whose content is
# empty/whitespace, (b) bare channel/framing markers around the final answer.
# PROVISIONAL grammar (card writes the tag as "<|channel>thought…"): the stage-1
# probe (vlm_pilot_probes.py) re-decodes a sample with skip_special_tokens=False
# to pin the real tag forms — tighten these regexes there if they differ. Gated
# per-model by the registry flag `strip_thought_tags`, so qwen3.5 / gemma4-e4b
# decoding is byte-identical to the v1 behavior.
_THOUGHT_EMPTY_RE = _re.compile(
    r"<\|channel\|?>\s*thought\s*(?:<\|message\|?>)?\s*(?:<\|end\|?>)?\s*",
    _re.IGNORECASE)
_CHANNEL_FRAME_RE = _re.compile(
    r"<\|channel\|?>\s*(?:final|answer)?\s*(?:<\|message\|?>)?|<\|end\|?>",
    _re.IGNORECASE)


def _strip_thought_tags(t):
    if not t or "<|" not in t:
        return t
    t = _THOUGHT_EMPTY_RE.sub("", t)
    t = _CHANNEL_FRAME_RE.sub("", t)
    return t.strip()


class Adapter:
    def caption(self, pil, prompt, max_new=256): raise NotImplementedError
    def caption_batch(self, pils, prompt, max_new=256):
        return [self.caption(p, prompt, max_new) for p in pils]
    def text(self, prompt, max_new=320): raise NotImplementedError


class ImageTextToTextAdapter(Adapter):
    def __init__(self, hf_id, spec=None):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        spec = dict(spec or {})           # registry entry ({} = legacy behavior)
        self.spec = spec
        self._strip_thought = bool(spec.get("strip_thought_tags"))
        rev = spec.get("revision")        # §6 pinned instrument identity (None = unpinned)
        pk = dict(spec.get("processor_kwargs") or {})
        self.proc = AutoProcessor.from_pretrained(
            hf_id, trust_remote_code=True, revision=rev, **pk)
        # Belt and braces: composite-processor from_pretrained swallows unknown
        # kwargs SILENTLY (the first 12B probe ran at the 280 default because a
        # wrong-named kwarg vanished without error). Force-apply every pinned
        # processor kwarg onto the matching sub-processor/processor attribute;
        # the pilot probe verifies the EFFECTIVE image-token count either way.
        for _k, _v in pk.items():
            for _tgt in (getattr(self.proc, "image_processor", None), self.proc):
                if _tgt is not None and hasattr(_tgt, _k):
                    setattr(_tgt, _k, _v)
                    break
        # attn_implementation="sdpa": avoid the flash-attention kernel that threw
        # `cudaErrorIllegalAddress` for Qwen3.5 (corrupted the CUDA context → 94% of
        # captions failed). sdpa is PyTorch-native + stable. Fall back if unsupported.
        # Pooled multi-GPU loading (2026-08-15, gemma4-26b headline entry):
        # device_map/max_memory come from the registry spec; default "cuda"
        # keeps every existing single-GPU entry byte-identical.
        dm = spec.get("device_map", "cuda")
        if spec.get("device_map_json"):
            import json as _json
            _p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              spec["device_map_json"])
            dm = _json.load(open(_p))
        mkw = dict(torch_dtype=spec.get("torch_dtype", "auto"),
                   device_map=dm, revision=rev, trust_remote_code=True)
        if spec.get("max_memory"):
            mkw["max_memory"] = {
                (int(k) if str(k).isdigit() else k): v
                for k, v in spec["max_memory"].items()}
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                hf_id, attn_implementation="sdpa", **mkw).eval()
        except (ValueError, TypeError):
            # Free attempt 1's partial allocations BEFORE retrying — the
            # 26B pooled load OOM'd here (2026-08-15): a late ValueError left
            # the ~28 GiB allocator-warmup block held, and the retry's own
            # warmup could not fit beside it.
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            self.model = AutoModelForImageTextToText.from_pretrained(
                hf_id, **mkw).eval()

    def _gen(self, content, max_new):
        msgs = [{"role": "user", "content": content}]
        kw = dict(add_generation_prompt=True, tokenize=True,
                  return_dict=True, return_tensors="pt")
        try:  # Qwen3.x: suppress the reasoning/task-restatement preamble; gemma ignores it
            inp = self.proc.apply_chat_template(msgs, enable_thinking=False, **kw)
        except Exception:
            inp = self.proc.apply_chat_template(msgs, **kw)
        inp = inp.to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new,
                                      do_sample=False)
        txt = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                     skip_special_tokens=True)[0].strip()
        if self._strip_thought:
            txt = _strip_thought_tags(txt)
        return _clean_caption(txt)

    def caption(self, pil, prompt, max_new=256):
        return self._gen([{"type": "image", "image": pil},
                          {"type": "text", "text": prompt}], max_new)

    # ---- batched generation (2026-07-03 throughput fix: single-image calls
    # ran ~5s/caption effective; left-padded batched greedy decode gives 3-4x
    # on the 5090 with the SAME prompt + crop per image — the consistency
    # contract is about image handling, which is unchanged) -----------------
    def _gen_batch(self, contents, max_new):
        torch = self.torch
        msgs = [[{"role": "user", "content": c}] for c in contents]
        kw = dict(add_generation_prompt=True, tokenize=False)
        try:
            texts = [self.proc.apply_chat_template(m, enable_thinking=False, **kw)
                     for m in msgs]
        except Exception:
            texts = [self.proc.apply_chat_template(m, **kw) for m in msgs]
        per_imgs = [[it["image"] for it in c if it.get("type") == "image"]
                    for c in contents]
        tok = getattr(self.proc, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
        flat = [im for sub in per_imgs for im in sub]
        try:
            inp = self.proc(text=texts, images=flat if flat else None,
                            padding=True, return_tensors="pt")
        except Exception:
            # some processors want per-sample nested image lists
            inp = self.proc(text=texts,
                            images=per_imgs if any(per_imgs) else None,
                            padding=True, return_tensors="pt")
        inp = inp.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new,
                                      do_sample=False)
        plen = inp["input_ids"].shape[1]      # left-padded: shared offset
        outs = self.proc.batch_decode(out[:, plen:], skip_special_tokens=True)
        if self._strip_thought:
            outs = [_strip_thought_tags(t) for t in outs]
        return [_clean_caption(t.strip()) for t in outs]

    def caption_batch(self, pils, prompt, max_new=256):
        """Batched caption with a sticky fallback: on the first NON-CUDA batch
        failure this adapter permanently reverts to the proven single-image
        path (correctness first); a CUDA fault propagates (abort+resume)."""
        if len(pils) == 1 or getattr(self, "_batch_broken", False):
            return [self.caption(p, prompt, max_new) for p in pils]
        contents = [[{"type": "image", "image": p},
                     {"type": "text", "text": prompt}] for p in pils]
        try:
            return self._gen_batch(contents, max_new)
        except Exception as e:
            if _is_cuda_fault(e):
                raise
            self._batch_broken = True
            log(f"batch path disabled ({type(e).__name__}: {str(e)[:110]}) — "
                f"reverting to single-image generation")
            return [self.caption(p, prompt, max_new) for p in pils]

    def text(self, prompt, max_new=320):
        return self._gen([{"type": "text", "text": prompt}], max_new)


def _write_model_meta(name, spec):
    """§6 provenance (v2/VLM_REFRESH_PLAN.md) — a machine-readable instrument
    identity record written into OUTDIR every time the model is loaded for a
    caption run: repo id + pinned revision, exact lib versions + env, the
    prompt-set hash, decode params, and the registry snapshot used. Non-fatal
    on failure (provenance must never block captioning)."""
    try:
        import hashlib
        import datetime
        import torch
        import transformers
        prompts = "\n---\n".join([p for p in [CAPTION_PROMPT, REGION_PROMPT, SYNTH_PROMPT,
                                  CONTRAST_PROMPT, AGREE_PROMPT] if p])
        meta = {"name": name,
                "registry_entry": spec,   # incl. id/revision/dtype/proc kwargs
                "prompt_set_sha1": hashlib.sha1(prompts.encode()).hexdigest(),
                "decode_params": {"do_sample": False,
                                  "max_new_tokens": {"caption": 256, "text": 320}},
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "conda_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
                "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
                "generation_anchor": os.environ.get("LANDSCAPE_VARIANT", ""),
                "loaded_utc": datetime.datetime.utcnow().isoformat() + "Z"}
        try:
            import torchvision
            meta["torchvision"] = torchvision.__version__
        except Exception:
            pass
        os.makedirs(OUTDIR, exist_ok=True)
        json.dump(meta, open(os.path.join(
            OUTDIR, f"model_meta_{name}.json"), "w"), indent=2)
    except Exception as e:
        log(f"model meta write failed (non-fatal): {e}")


def load_model(name):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}' — registered: {list(MODELS)}")
    spec = MODELS[name]
    log(f"loading {name} ({spec['id']}, {spec['lab']}/{spec.get('llm','?')})...")
    if spec["family"] == "itt":
        _write_model_meta(name, spec)
        return ImageTextToTextAdapter(spec["id"], spec)
    raise ValueError(f"unknown family {spec['family']}")


# ---- Stage A: per-image captions (per model) --------------------------------
def _is_cuda_fault(e):
    """A CUDA-context-fatal error: once it fires, the context is dead and every subsequent op
    fails, so we must ABORT (and re-attempt on a fresh process), NOT mark-ILLEGIBLE-and-continue
    (which silently produced the 2026-06-09 65%-garbage caches). Consumer 5090 has no ECC, so
    these glitches are rare-but-undetectable; resilience is the only defence."""
    s = str(e).lower()
    return any(k in s for k in ("cuda error", "cublas", "illegal memory", "launch fail",
                                "device-side assert", "misaligned address", "out of memory", "cudnn"))


# A NON-ILLEGIBLE caption can still be JUNK: a task-restatement / reasoning preamble that
# _clean_caption could not strip, a refusal, a degenerate near-empty answer, or a token-loop.
# Banking these as real captions silently produced the 2026-06-09 622-entry echo cache and would
# poison synthesis; they must NOT count as progress and must be RE-ATTEMPTED (bounded), like a
# CUDA fault. Conservative on purpose (clear junk only) so a real description that merely opens
# with "I can see…" is never discarded.
_GARBAGE_PREFIX_RE = _re.compile(
    r"^\s*(?:"
    r"the user (?:wants|is asking|would like|is requesting|needs)"
    r"|i(?:'m| am) sorry\b|i cannot\b|i can't (?:comply|help|assist)|i'?m unable|i am unable"
    r"|as an ai\b|sure[,!]?\s+here|okay[,!]?\s+here"
    r")", _re.I)


def _is_garbage(t):
    if not t:
        return True
    c = t.strip()
    if len(c) < 25:                                  # a real scene description is never this short
        return True
    if _GARBAGE_PREFIX_RE.match(c):                  # echo/refusal preamble survived cleaning
        return True
    toks = c.split()
    if len(toks) >= 8 and len(set(toks)) <= 3:       # token-loop degeneracy
        return True
    return False


def _caption_value(v):
    return v.get("caption") if isinstance(v, dict) else v


def caption_status(v):
    """Single source of truth for a caps entry's state — used by stage A (skip / re-attempt),
    completion, synthesis, the driver's progress gate, and the final QA backstop:
      'good'                  — a real, usable caption
      'illegible'             — model-reported (fresh-context-confirmed) / unprocessable image
                                (terminal; excluded from synth, NOT garbage — a legitimate verdict:
                                the degenerate-capture communities c112-c115 are whiteout/tunnel)
      'illegible_unconfirmed' — model said ILLEGIBLE once; needs ONE fresh-context confirmation
                                (guards against pre-crash degraded-state ILLEGIBLE-spew)
      'garbage'               — echo/refusal/degenerate, still RETRIABLE (next pass re-attempts)
      'garbage_persistent'    — junk on 3 greedy attempts -> terminal (counts AS garbage in QA)
      'cuda'                  — CUDA-fault stub (context died; drop + re-attempt fresh)"""
    if isinstance(v, dict):
        err = str(v.get("error", ""))
        if _is_cuda_fault(err):
            return "cuda"
        if err.startswith("garbage_persistent"):
            return "garbage_persistent"
        capv = str(_caption_value(v) or "").strip()
        if capv.upper() == "ILLEGIBLE" and (err.startswith("illegible_unconfirmed")
                                            or err == "garbage"):
            # a model-issued ILLEGIBLE verdict in the confirmation flow. err=='garbage' is the
            # legacy 2026-06-09 mislabel (the len<25 rule caught the sanctioned answer): those
            # carry _garbage_tries — >=2 means the verdict was already reproduced on a fresh
            # context, so it IS confirmed-illegible (no third re-caption).
            n = int(v.get("_illeg_tries", 0) or v.get("_garbage_tries", 0) or 1)
            return "illegible" if n >= 2 else "illegible_unconfirmed"
        if err.startswith("garbage"):
            return "garbage"
    c = _caption_value(v)
    s = c.strip() if isinstance(c, str) else ""
    if not s or s.upper() == "ILLEGIBLE":
        return "illegible"
    return "garbage" if _is_garbage(s) else "good"


def _is_good_caption(v):
    return caption_status(v) == "good"


def _is_done(v):
    """No re-attempt needed: a good caption, a terminal illegible, or garbage that exhausted its
    3 greedy retries. A CUDA fault, retriable garbage, or an unconfirmed ILLEGIBLE is NOT done."""
    return caption_status(v) in ("good", "illegible", "garbage_persistent")


def _bank_caption(caps, gid, cap, crop, model_name):
    """The per-caption verdict machinery (unchanged semantics, factored out so
    the batched and single paths share it): ILLEGIBLE needs one fresh-context
    confirmation; garbage is retriable x3 then terminal; else good."""
    if (cap or "").strip().upper() == "ILLEGIBLE":
        # the model's prompt-sanctioned verdict (genuine for the whiteout/tunnel communities
        # c112-c115) — a legitimate answer, NOT garbage. But a degraded pre-crash model could
        # spew ILLEGIBLE too, so require the verdict to REPRODUCE on one fresh-context
        # re-attempt before banking it terminal.
        prev = caps.get(gid)
        n = 1
        if (isinstance(prev, dict)
                and str(prev.get("caption", "")).strip().upper() == "ILLEGIBLE"):
            n += int(prev.get("_illeg_tries", 0) or prev.get("_garbage_tries", 0) or 0)
        if n >= 2:
            caps[gid] = {"caption": "ILLEGIBLE", "detail": detail_covariate(crop),
                         "error": f"illegible_confirmed:{n}"}
        else:
            caps[gid] = {"caption": "ILLEGIBLE", "detail": {},
                         "error": "illegible_unconfirmed", "_illeg_tries": n}
        return
    if _is_garbage(cap):
        # a real-looking but JUNK answer (echo / refusal / degenerate; ILLEGIBLE handled
        # above). Do NOT bank it as a caption (it would poison synthesis + count as false
        # progress). Greedy decoding is deterministic, so bound the re-attempt at 3 tries,
        # then accept the image as ILLEGIBLE so one stubborn image can never block the run.
        prev = caps.get(gid)
        tries = (prev.get("_garbage_tries", 0) if isinstance(prev, dict) else 0) + 1
        if tries >= 3:
            caps[gid] = {"caption": "ILLEGIBLE", "detail": detail_covariate(crop),
                         "error": f"garbage_persistent:{tries}"}
            log(f"[{model_name}] {gid}: garbage x{tries} (greedy-stable) -> terminal ILLEGIBLE")
        else:
            caps[gid] = {"caption": cap, "detail": {}, "error": "garbage",
                         "_garbage_tries": tries}
        return
    caps[gid] = {"caption": cap, "detail": detail_covariate(crop)}


def stage_a(df, model_name, vlm, limit=None):
    from PIL import Image
    os.makedirs(OUTDIR, exist_ok=True)
    cap_path = os.path.join(OUTDIR, f"image_captions_{model_name}.json")
    caps = json.load(open(cap_path)) if os.path.exists(cap_path) else {}
    # Drop CUDA-faulted stubs — the context died mid-generate, so they are NOT real captions; a
    # resume must RE-ATTEMPT them on a fresh context (else one mid-run crash poisons the cache as
    # "complete"). Garbage entries are KEPT (their retry counter must survive) and re-attempted via
    # the not-_is_done() loop test below.
    _bad = [g for g, v in caps.items() if caption_status(v) == "cuda"]
    for g in _bad:
        del caps[g]
    if _bad:
        log(f"[{model_name}] dropped {len(_bad)} CUDA-faulted entries for re-attempt (resume)")
    todo = df.drop_duplicates("global_index")
    if limit:
        todo = todo.head(limit)
    BATCH = max(1, int(os.environ.get("VLM_BATCH", "8")))
    n_total = len(todo)
    banked = [0]                                 # banked-this-run counter
    pend = []                                    # [(gid, crop)] awaiting generate

    def flush():
        if not pend:
            return
        try:
            outs = vlm.caption_batch([c for _, c in pend], CAPTION_PROMPT)
            pairs = list(zip(list(pend), outs))
        except Exception as e:
            if _is_cuda_fault(e):
                # context is dead — checkpoint and ABORT for a fresh-context resume.
                # None of this batch is banked, so all of it is re-attempted.
                json.dump(caps, open(cap_path, "w"))
                log(f"[{model_name}] FATAL CUDA fault (batch of {len(pend)}) after "
                    f"{len(caps)} banked — aborting for fresh-context resume: {str(e)[:150]}")
                raise
            # non-CUDA whole-batch failure: replicate the old per-image semantics
            pairs = []
            for gid_, crop_ in pend:
                try:
                    pairs.append(((gid_, crop_), vlm.caption(crop_, CAPTION_PROMPT)))
                except Exception as e2:
                    if _is_cuda_fault(e2):
                        json.dump(caps, open(cap_path, "w"))
                        log(f"[{model_name}] {gid_}: FATAL CUDA fault after {len(caps)} "
                            f"banked — aborting for fresh-context resume: {str(e2)[:150]}")
                        raise
                    # a non-CUDA per-image failure (odd content) is genuinely unprocessable
                    log(f"{gid_}: caption error {e2}")
                    caps[gid_] = {"caption": "ILLEGIBLE", "detail": detail_covariate(crop_),
                                  "error": f"caption:{e2}"}
        for (gid_, crop_), cap in pairs:
            _bank_caption(caps, gid_, cap, crop_, model_name)
        banked[0] += len(pend)
        pend.clear()
        if banked[0] % (BATCH * 6) < BATCH:      # checkpoint every ~48 banked
            json.dump(caps, open(cap_path, "w"))
            log(f"[{model_name}] stage A: {banked[0]} banked this run / {n_total} in set")

    for r in todo.itertuples():
        gid = str(int(r.global_index))
        if gid in caps and _is_done(caps[gid]):
            continue
        jpg = os.path.join(IMG_DIR, f"{gid}.jpg")
        if not os.path.exists(jpg):
            continue
        try:
            crop = center_crop_518(Image.open(jpg).convert("RGB"))
        except Exception as e:
            # a corrupt/odd file must not crash (or infinitely re-loop on resume)
            # the run — mark it done as ILLEGIBLE so synthesis skips it.
            log(f"{gid}: image error {e}")
            caps[gid] = {"caption": "ILLEGIBLE", "detail": {}, "error": f"image:{e}"}
            continue
        pend.append((gid, crop))
        if len(pend) >= BATCH:
            flush()
    flush()
    json.dump(caps, open(cap_path, "w"))
    log(f"[{model_name}] stage A done: {len(caps)} captions")
    return caps


# ---- Stage B: patch grounding (scaffold; spec Mechanism B) -------------------
def stage_b(df, model_name, vlm, limit=None):
    """Patch-level REGION captioning (Mechanism B). Requires the cross-backbone salient regions
    from `stage_b_patch` (`extract <variant>` x3 -> `regions`). For each exemplar, draw each
    region's box on the 518 model-input crop (directed attention + full-scene context) and caption
    it with REGION_PROMPT -> region_captions_<model>.json, tagged with the region's signals/axis."""
    from PIL import Image, ImageDraw
    import stage_b_patch as SB
    rfiles = ([f for f in os.listdir(SB.REGION_DIR) if f.endswith(".json")]
              if os.path.isdir(SB.REGION_DIR) else [])
    if not rfiles:
        log("stage B: no salient-region files — run `python stage_b_patch.py extract <variant>` "
            "x3 then `python stage_b_patch.py regions` first; skipping region captioning")
        return
    cap_path = os.path.join(OUTDIR, f"region_captions_{model_name}.json")
    caps = json.load(open(cap_path)) if os.path.exists(cap_path) else {}
    todo = df.drop_duplicates("global_index")
    if limit:
        todo = todo.head(limit)
    n_cap = 0
    for i, r in enumerate(todo.itertuples()):
        gid = str(int(r.global_index))
        if gid in caps:
            continue
        rjp = os.path.join(SB.REGION_DIR, f"{gid}.json")
        jpg = os.path.join(IMG_DIR, f"{gid}.jpg")
        if not os.path.exists(rjp) or not os.path.exists(jpg):
            continue
        try:
            base = center_crop_518(Image.open(jpg).convert("RGB"))
        except Exception as e:
            log(f"{gid}: image error {e}")
            caps[gid] = {"error": f"image:{e}"}
            continue
        rj = json.load(open(rjp))
        sc = base.size[0] / rj.get("grid", SB.GRID)             # grid cell -> pixels
        BATCH = max(1, int(os.environ.get("VLM_BATCH", "8")))
        regs, boxed_list = [], []
        for reg in rj["regions"]:
            y0, x0, y1, x1 = reg["box"]
            boxed = base.copy()
            ImageDraw.Draw(boxed).rectangle(
                [x0 * sc, y0 * sc, x1 * sc, y1 * sc], outline=(255, 0, 0), width=4)
            regs.append(reg)
            boxed_list.append(boxed)
        cap_texts = []
        for s in range(0, len(boxed_list), BATCH):
            chunk = boxed_list[s:s + BATCH]
            try:
                cap_texts.extend(vlm.caption_batch(chunk, REGION_PROMPT))
            except Exception as e:
                if _is_cuda_fault(e):
                    # context died — checkpoint completed images and ABORT for a fresh-context
                    # resume. Do NOT bank this gid (so the whole image is re-attempted, never
                    # falsely 'done' with a batch of CUDA-induced false-ILLEGIBLE regions).
                    json.dump(caps, open(cap_path, "w"))
                    log(f"[{model_name}] {gid}: FATAL CUDA fault during region caption after "
                        f"{len(caps)} images — aborting for fresh-context resume: {str(e)[:150]}")
                    raise
                # non-CUDA chunk failure: old per-region semantics
                for b in chunk:
                    try:
                        cap_texts.append(vlm.caption(b, REGION_PROMPT))
                    except Exception as e2:
                        if _is_cuda_fault(e2):
                            json.dump(caps, open(cap_path, "w"))
                            log(f"[{model_name}] {gid}: FATAL CUDA fault during region caption "
                                f"after {len(caps)} images — aborting: {str(e2)[:150]}")
                            raise
                        log(f"{gid} region: caption error {e2}")
                        cap_texts.append("ILLEGIBLE")
        out = []
        for reg, cap in zip(regs, cap_texts):
            if cap != "ILLEGIBLE" and _is_garbage(cap):
                cap = "ILLEGIBLE"            # keep echo/degenerate junk out of the region aggregate
            out.append({"box": reg["box"], "signals": reg["signals"],
                        "agreement": reg["agreement"], "dominant_axis": reg["dominant_axis"],
                        "caption": cap})
            n_cap += 1
        caps[gid] = {"regions": out}
        if (i + 1) % 25 == 0:
            json.dump(caps, open(cap_path, "w"))
            log(f"[{model_name}] stage B: {i+1} imgs / {n_cap} regions")
    json.dump(caps, open(cap_path, "w"))
    log(f"[{model_name}] stage B done: {len(caps)} images, {n_cap} region captions -> {cap_path}")


# ---- Stage Σ: per-model synthesis + cross-model agreement -------------------
# VRAM-safe: ONE model resident at a time (Qwen 19 GB + Gemma 15 GB > 32 GB). We
# gather caption texts per archetype first (no GPU), then load each model ONCE to
# write its syntheses/contrasts, then load the judge ONCE for the agreement pass.
def _free(vlm):
    """Evict a model from VRAM so the next one fits — the ONE-MODEL-AT-A-TIME
    guarantee (19 GB Qwen + 15 GB Gemma > 32 GB card ⇒ both resident = OOM).
    CAUTION: a bare `del vlm` here frees only THIS function's local reference; the
    CALLER still holds `vlm`, so the model survives and the next
    `load_model(... device_map='cuda')` allocates the 2nd model alongside it → OOM.
    So we reach INTO the adapter and drop its GPU-resident members (`.model`,
    `.proc`), which releases the card regardless of the caller's reference."""
    try:
        import gc
        import torch
        for attr in ("model", "proc"):
            if hasattr(vlm, attr):
                try:
                    delattr(vlm, attr)
                except Exception:
                    pass
        del vlm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _safe_text(vlm, prompt, what):
    """A failed text generate() must not crash the synthesis pass — log + sentinel."""
    try:
        return vlm.text(prompt)
    except Exception as e:
        log(f"text-gen error ({what}): {e}")
        return f"[unavailable: {e}]"


def _safe_text_retry(vlm, make_prompt, caps, what):
    """Generate text, SHRINKING the caption budget on CUDA-OOM until it fits.
    The synthesis prompt is many captions joined; the big model (Gemma ~24 GB
    resident) can OOM allocating attention over a long join while the small one
    (Qwen) fits. Retrying with fewer captions is the headroom-safe fix; a true
    failure still degrades to a sentinel rather than crashing the pass."""
    import torch
    last = None
    for cap in caps:
        try:
            return vlm.text(make_prompt(cap))
        except Exception as e:
            last = e
            log(f"text-gen retry ({what}, cap={cap}): {e}")
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache(); torch.cuda.synchronize()
            except Exception:
                pass
            if "out of memory" not in str(e).lower() and "cuda" not in str(e).lower():
                break                       # non-OOM error: fewer captions won't help
    return f"[unavailable: {last}]"


def _good_synth(s):
    return isinstance(s, str) and len(s) > 30 and not s.startswith("[unavailable")


def samples_fingerprint(df):
    """sha1 over sorted 'archetype_id:gid' of the rows Σ will synthesize from
    (identical rule in build_archetype_samples.samples_fingerprint). A prior
    characterization may only seed a resume if its fingerprint matches —
    otherwise the sample sets changed and every synthesis must regenerate
    (the 2026-07 naming-redo guard)."""
    import hashlib
    keys = sorted(f"{a}:{int(g)}" for a, g in
                  zip(df.archetype_id, df.global_index))
    return hashlib.sha1("\n".join(keys).encode()).hexdigest()


def stage_synth(df, model_names, limit=None):
    caps_by_model = {}
    for m in model_names:
        cp = os.path.join(OUTDIR, f"image_captions_{m}.json")
        caps_by_model[m] = json.load(open(cp)) if os.path.exists(cp) else {}
    models = [m for m in model_names if caps_by_model[m]]
    if not models:
        log("stage Σ: no captions yet — nothing to synthesize"); return None
    fp = samples_fingerprint(df)

    # pass 0 (no GPU): per-archetype metadata + per-model caption texts
    meta = {}                                   # aid -> {kind, isolation_fraction?}
    per_model_text = {m: {} for m in models}    # m -> aid -> [captions]
    for aid, g in df.groupby("archetype_id"):
        rec = {"kind": g.kind.iloc[0]}
        if "is_isolated" in g and rec["kind"] == "axis_pole":
            rec["isolation_fraction"] = float(g.is_isolated.mean())
        meta[aid] = rec
        for m in models:
            caps = caps_by_model[m]
            per_model_text[m][aid] = [
                caps[str(int(x))]["caption"] for x in g.global_index
                if str(int(x)) in caps and _is_good_caption(caps[str(int(x))])]

    # pass 1 (ONE model resident at a time): per-model syntheses + axis contrasts.
    # RESUMABLE: seed from a prior characterization.json and only (re)generate the
    # entries that are missing or were left "[unavailable]" (e.g. Gemma's OOM'd
    # syntheses) — so a re-run skips the model whose work is already good.
    synth = {m: {} for m in models}             # m -> aid -> synthesis text
    contrast = {m: {} for m in models}          # m -> axisNN/icaNN -> text
    prior_path = os.path.join(OUTDIR, "characterization.json")
    partial_path = os.path.join(OUTDIR, "characterization_partial.json")
    for pp in (prior_path, partial_path):       # final first, partial refines
        if not os.path.exists(pp):
            continue
        try:
            prior = json.load(open(pp))
            if prior.get("samples_fingerprint") != fp:
                log(f"resume: {os.path.basename(pp)} fingerprint mismatch "
                    f"(sample sets changed) — NOT seeding from it")
                continue
            for aid, rec in (prior.get("archetypes") or {}).items():
                for m, pm in (rec.get("per_model") or {}).items():
                    if m in synth and isinstance(pm, dict) and _good_synth(pm.get("synthesis")):
                        synth[m][aid] = pm["synthesis"]
            for m, mm in (prior.get("synth") or {}).items():   # partial layout
                for aid, txt in mm.items():
                    if m in synth and _good_synth(txt):
                        synth[m][aid] = txt
            for block in ("axis_contrast", "ica_contrast"):
                for ax, entry in (prior.get(block) or {}).items():
                    for m, txt in entry.items():
                        if m in contrast and _good_synth(txt):
                            contrast[m][ax] = txt
            for m, mm in (prior.get("contrast") or {}).items():  # partial layout
                for ax, txt in mm.items():
                    if m in contrast and _good_synth(txt):
                        contrast[m][ax] = txt
            log(f"resume: seeded from {os.path.basename(pp)} — " + ", ".join(
                f"{m}: {len(synth[m])} synth/{len(contrast[m])} contrast"
                for m in models))
        except Exception as e:
            log(f"resume: could not read {os.path.basename(pp)} ({e})")

    # contrast pairs are derived FROM the samples (32 MCCA axisNN± +
    # 32 ICA icaNN± after the 2026-07 refresh; any count works)
    def _pole_axes(kind, prefix):
        ids = df.loc[df.kind == kind, "archetype_id"] if "kind" in df else []
        return sorted({int(a[len(prefix):len(prefix) + 2]) for a in ids
                       if str(a).startswith(prefix)})
    mcca_axes = _pole_axes("axis_pole", "axis")
    ica_axes = _pole_axes("ica_pole", "ica")
    pairs = ([("axis", ai) for ai in mcca_axes]
             + [("ica", ai) for ai in ica_axes])

    def _ckpt():
        json.dump({"samples_fingerprint": fp, "synth": synth,
                   "contrast": contrast},
                  open(partial_path, "w"))

    SYNTH_CAPS = [80, 50, 25, 12]                # shrink on OOM (Gemma headroom)
    CONTRAST_CAPS = [60, 35, 18, 9]
    for m in models:
        need_s = [aid for aid, t in per_model_text[m].items()
                  if t and not _good_synth(synth[m].get(aid))]
        need_c = [(pfx, ai) for pfx, ai in pairs
                  if per_model_text[m].get(f"{pfx}{ai:02d}+")
                  and per_model_text[m].get(f"{pfx}{ai:02d}-")
                  and not _good_synth(contrast[m].get(f"{pfx}{ai:02d}"))]
        if not need_s and not need_c:
            log(f"[{m}] stage Σ: already complete "
                f"({len(synth[m])} synth, {len(contrast[m])} contrast) — skip model load")
            continue
        log(f"[{m}] stage Σ: regenerating {len(need_s)} synth + {len(need_c)} contrast")
        vlm = load_model(m)
        for i, aid in enumerate(need_s):
            texts = per_model_text[m][aid]
            synth[m][aid] = _safe_text_retry(
                vlm, lambda cap, tx=texts: SYNTH_PROMPT.format(n=len(tx)) + "\n\n"
                + "\n".join(f"- {t}" for t in tx[:cap]), SYNTH_CAPS, f"synth {m}/{aid}")
            if (i + 1) % 25 == 0:
                _ckpt()
        for i, (pfx, ai) in enumerate(need_c):
            P = per_model_text[m][f"{pfx}{ai:02d}+"]
            Mn = per_model_text[m][f"{pfx}{ai:02d}-"]
            contrast[m][f"{pfx}{ai:02d}"] = _safe_text_retry(
                vlm, lambda cap, P=P, Mn=Mn: CONTRAST_PROMPT.format(
                    plus="\n".join(f"- {t}" for t in P[:cap]),
                    minus="\n".join(f"- {t}" for t in Mn[:cap])),
                CONTRAST_CAPS, f"contrast {m}/{pfx}{ai:02d}")
            if (i + 1) % 10 == 0:
                _ckpt()
        log(f"[{m}] stage Σ: now {len(synth[m])} syntheses, "
            f"{len(contrast[m])} contrasts")
        _ckpt()
        _free(vlm)

    # assemble + pass 2 (judge resident ONCE): cross-model agreement
    out = {"models": [{"name": m, **MODELS[m]} for m in models],
           "samples_fingerprint": fp, "archetypes": {}}
    agree_rows = []
    for aid in meta:
        rec = dict(meta[aid]); rec["per_model"] = {}
        for m in models:
            if aid in synth[m]:
                rec["per_model"][m] = {"n_captioned": len(per_model_text[m][aid]),
                                       "synthesis": synth[m][aid]}
        out["archetypes"][aid] = rec
        if len(rec["per_model"]) >= 2:
            agree_rows.append(aid)
    if agree_rows:
        judge = load_model(models[0])           # designated agreement model
        for aid in agree_rows:
            pm = out["archetypes"][aid]["per_model"]
            a, b = list(pm)[:2]
            out["archetypes"][aid]["agreement"] = _safe_text(judge, AGREE_PROMPT.format(
                a=a, ca=pm[a]["synthesis"], b=b, cb=pm[b]["synthesis"]), f"agree {aid}")
        log(f"agreement pass: {len(agree_rows)} archetypes")
        _free(judge)
    out["axis_contrast"] = {}
    for ai in mcca_axes:
        ax = f"axis{ai:02d}"
        entry = {m: contrast[m][ax] for m in models if ax in contrast[m]}
        if entry:
            out["axis_contrast"][ax] = entry
    out["ica_contrast"] = {}
    for ai in ica_axes:
        ax = f"ica{ai:02d}"
        entry = {m: contrast[m][ax] for m in models if ax in contrast[m]}
        if entry:
            out["ica_contrast"][ax] = entry
    json.dump(out, open(os.path.join(OUTDIR, "characterization.json"), "w"), indent=2)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    log(f"wrote {OUTDIR}/characterization.json "
        f"({len(out['archetypes'])} archetypes, "
        f"{len(out['axis_contrast'])} axis + {len(out['ica_contrast'])} ica "
        f"contrasts, {len(models)} models)")
    return out


def _stage_a_complete(cap_path, df, limit=None):
    """True if every captionable gid (one whose jpg exists) is already in the
    caption json — lets a resume skip reloading an already-finished model."""
    if not os.path.exists(cap_path):
        return False
    caps = json.load(open(cap_path))
    todo = df.drop_duplicates("global_index")
    if limit:
        todo = todo.head(limit)
    for r in todo.itertuples():
        gid = str(int(r.global_index))
        # CUDA-faulted or still-retriable-garbage entries are NOT done -> force a re-attempt
        if gid in caps and _is_done(caps[gid]):
            continue
        if os.path.exists(os.path.join(IMG_DIR, f"{gid}.jpg")):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3.5,gemma4-e4b",
                    help="comma list of independent-lab VLMs (>=2 for robustness)")
    ap.add_argument("--patch", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--synth-only", action="store_true")
    ap.add_argument("--no-synth", action="store_true",
                    help="skip stage Σ (e.g. the Stage B region-captioning pass only)")
    a = ap.parse_args()
    if not os.path.exists(SAMPLES):
        log("archetype_samples.parquet missing — run build_archetype_samples.py")
        sys.exit(1)
    df_all = pd.read_parquet(SAMPLES)
    # finalize columns (2026-07 refresh): caption only the QC-passed top-n
    # per part; Stage B only the budgeted subset. Absent columns = legacy.
    if "caption_set" in df_all.columns:
        df = df_all[df_all.caption_set]
        log(f"caption_set filter: {df.global_index.nunique():,}"
            f"/{df_all.global_index.nunique():,} distinct gids")
    else:
        df = df_all
    if "stage_b_set" in df_all.columns:
        df_sb = df_all[df_all.stage_b_set]
        log(f"stage_b_set budget: {df_sb.global_index.nunique():,} gids")
    else:
        df_sb = df
    model_names = [m.strip() for m in a.models.split(",") if m.strip()]
    if len(model_names) < 2:
        log("WARNING: <2 models — robustness/agreement disabled (spec wants >=2)")
    os.makedirs(OUTDIR, exist_ok=True)

    # reconcile WANTED (pipeline) vs RECOVERED (shards): the run captions whatever
    # images exist and skips the rest — a count mismatch is logged, never fatal.
    _gids = [str(int(x)) for x in df["global_index"].drop_duplicates()]
    _have = ({f[:-4] for f in os.listdir(IMG_DIR) if f.endswith(".jpg") and "_pair" not in f}
             if os.path.isdir(IMG_DIR) else set())
    _rec = sum(1 for g in _gids if g in _have)
    log(f"archetype images: pipeline wants {len(_gids)} distinct, recovered {_rec} "
        f"({len(_gids) - _rec} missing -> skipped, not fatal)")

    # Stage A — per-image captions, ONE model resident at a time (VRAM-safe).
    # Resumable: skip a model whose captions are already complete; stage_a itself
    # checkpoints every 50 and skips done gids.
    if not a.synth_only:
        for mn in model_names:
            cap_path = os.path.join(OUTDIR, f"image_captions_{mn}.json")
            a_done = _stage_a_complete(cap_path, df, a.limit)
            if a_done and not a.patch:
                log(f"[{mn}] stage A already complete — skip (resume)"); continue
            vlm = load_model(mn)            # loaded for stage A and/or the --patch region pass
            if not a_done:
                stage_a(df, mn, vlm, a.limit)
            else:
                log(f"[{mn}] stage A complete — model loaded for stage B (--patch) only")
            if a.patch:
                stage_b(df_sb, mn, vlm, a.limit)
            _free(vlm)

    # Stage Σ — synthesis + cross-model agreement, ONE model resident at a time.
    if not a.no_synth:
        stage_synth(df, model_names, a.limit)
    else:
        log("--no-synth: skipping stage Σ (region-captioning pass only)")


if __name__ == "__main__":
    main()
