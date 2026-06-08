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

GPU-gated, runs in the EXISTING `baukultur_vpr` env (transformers 5.3 + cu128
torch already present; both VLM weights pre-cached) — NO separate env. DO NOT
launch without an OK + a GPU window. Model imports are lazy so this file compiles
without touching the GPU. VRAM-safe: ONE model resident at a time (19+15 GB > 32).
    conda run -n baukultur_vpr python caption_archetypes.py \
        --models qwen3.5,gemma4-e4b [--patch] [--limit N]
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

OUT7 = os.path.join(BASE, "outputs")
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
                    "lab": "Alibaba", "llm": "Qwen3.5"},
    # Google DeepMind — Gemma 4 (Apr 2026, Apache-2, multimodal). Most-current +
    # a maximally independent lab. E4B = small/single-GPU; 26B-A4B = MoE (4B
    # active) higher quality if VRAM allows.
    "gemma4-e4b":  {"id": "google/gemma-4-E4B-it", "family": "itt",
                    "lab": "Google", "llm": "Gemma4"},
    "gemma4":      {"id": "google/gemma-4-26B-A4B-it", "family": "itt",
                    "lab": "Google", "llm": "Gemma4"},
    # AI2 Molmo2 (Jan 2026) — fully open DATA + SOTA grounding; -O on AI2's OWN
    # OLMo LLM ⇒ backbone-independent. Best pick for reproducibility.
    "molmo2-o":    {"id": "allenai/Molmo2-O-7B", "family": "itt",
                    "lab": "AI2", "llm": "OLMo"},
    # Alibaba dedicated-VL, prev gen (Oct 2025) — purpose-built vision/grounding;
    # keep as an option (its grounding may beat the natively-mm models for the
    # patch work — validate at run time).
    "qwen3-vl":    {"id": "Qwen/Qwen3-VL-8B-Instruct", "family": "itt",
                    "lab": "Alibaba", "llm": "Qwen3"},
    # Shanghai AI Lab — tiebreaker. Needs transformers>=4.52.1.
    "internvl3.5": {"id": "OpenGVLab/InternVL3_5-8B-HF", "family": "itt",
                    "lab": "Shanghai AI Lab", "llm": "InternLM/Qwen"},
}

CAPTION_PROMPT = (
    "You are describing a Swiss outdoor street-level scene for a landscape "
    "typology study. Describe in detail and in plain terms ONLY what is visibly "
    "present: land cover and vegetation, terrain and relief, built form and its "
    "density/age, roads and infrastructure, water, sky/openness, and overall "
    "landscape character and condition. Do not guess location or names. If the "
    "image is too blurry, dark, or low-quality to identify the scene, say "
    "exactly: 'ILLEGIBLE' and nothing else."
)
REGION_PROMPT = (
    "A region of this scene is outlined by the red box. Describe ONLY what is "
    "inside the box, using the rest of the scene as context. Same rules: visible "
    "content only, no location guesses; if the boxed region is unclear say "
    "'ILLEGIBLE'."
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
class Adapter:
    def caption(self, pil, prompt, max_new=256): raise NotImplementedError
    def text(self, prompt, max_new=320): raise NotImplementedError


class ImageTextToTextAdapter(Adapter):
    def __init__(self, hf_id):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            hf_id, torch_dtype="auto", device_map="cuda",
            trust_remote_code=True).eval()

    def _gen(self, content, max_new):
        msgs = [{"role": "user", "content": content}]
        inp = self.proc.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new,
                                      do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0].strip()

    def caption(self, pil, prompt, max_new=256):
        return self._gen([{"type": "image", "image": pil},
                          {"type": "text", "text": prompt}], max_new)

    def text(self, prompt, max_new=320):
        return self._gen([{"type": "text", "text": prompt}], max_new)


def load_model(name):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}' — registered: {list(MODELS)}")
    spec = MODELS[name]
    log(f"loading {name} ({spec['id']}, {spec['lab']}/{spec.get('llm','?')})...")
    if spec["family"] == "itt":
        return ImageTextToTextAdapter(spec["id"])
    raise ValueError(f"unknown family {spec['family']}")


# ---- Stage A: per-image captions (per model) --------------------------------
def stage_a(df, model_name, vlm, limit=None):
    from PIL import Image
    os.makedirs(OUTDIR, exist_ok=True)
    cap_path = os.path.join(OUTDIR, f"image_captions_{model_name}.json")
    caps = json.load(open(cap_path)) if os.path.exists(cap_path) else {}
    todo = df.drop_duplicates("global_index")
    if limit:
        todo = todo.head(limit)
    for i, r in enumerate(todo.itertuples()):
        gid = str(int(r.global_index))
        if gid in caps:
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
        try:
            cap = vlm.caption(crop, CAPTION_PROMPT)
        except Exception as e:
            # a single failed generate() must not take down the whole pass.
            log(f"{gid}: caption error {e}")
            caps[gid] = {"caption": "ILLEGIBLE", "detail": detail_covariate(crop),
                         "error": f"caption:{e}"}
            continue
        caps[gid] = {"caption": cap, "detail": detail_covariate(crop)}
        if (i + 1) % 50 == 0:
            json.dump(caps, open(cap_path, "w"))
            log(f"[{model_name}] stage A: {i+1}/{len(todo)}")
    json.dump(caps, open(cap_path, "w"))
    log(f"[{model_name}] stage A done: {len(caps)} captions")
    return caps


# ---- Stage B: patch grounding (scaffold; spec Mechanism B) -------------------
def stage_b(df, model_name, vlm, limit=None):
    pj = os.path.join(ATLAS, "axis_projectors.npz")
    if not os.path.exists(pj):
        log("stage B: axis_projectors.npz missing (re-run make_axis_atlas) — skip")
        return
    log("stage B: projector present; DINOv3 patch-token extraction not wired "
        "here yet — implement per spec Mechanism B before enabling --patch")


# ---- Stage Σ: per-model synthesis + cross-model agreement -------------------
# VRAM-safe: ONE model resident at a time (Qwen 19 GB + Gemma 15 GB > 32 GB). We
# gather caption texts per archetype first (no GPU), then load each model ONCE to
# write its syntheses/contrasts, then load the judge ONCE for the agreement pass.
def _free(vlm):
    """Drop a model + clear the CUDA cache so the next model fits."""
    try:
        import gc
        import torch
        del vlm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _safe_text(vlm, prompt, what):
    """A failed text generate() must not crash the synthesis pass — log + sentinel."""
    try:
        return vlm.text(prompt)
    except Exception as e:
        log(f"text-gen error ({what}): {e}")
        return f"[unavailable: {e}]"


def stage_synth(df, model_names, limit=None):
    caps_by_model = {}
    for m in model_names:
        cp = os.path.join(OUTDIR, f"image_captions_{m}.json")
        caps_by_model[m] = json.load(open(cp)) if os.path.exists(cp) else {}
    models = [m for m in model_names if caps_by_model[m]]
    if not models:
        log("stage Σ: no captions yet — nothing to synthesize"); return None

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
                if str(int(x)) in caps and caps[str(int(x))]["caption"] != "ILLEGIBLE"]

    # pass 1 (ONE model resident at a time): per-model syntheses + axis contrasts
    synth = {m: {} for m in models}             # m -> aid -> synthesis text
    contrast = {m: {} for m in models}          # m -> axisNN -> contrast text
    for m in models:
        vlm = load_model(m)
        for aid, texts in per_model_text[m].items():
            if not texts:
                continue
            joined = "\n".join(f"- {t}" for t in texts[:100])
            synth[m][aid] = _safe_text(vlm, SYNTH_PROMPT.format(n=len(texts)) + "\n\n" + joined,
                                       f"synth {m}/{aid}")
        for ai in range(1, 17):
            p, mn = f"axis{ai:02d}+", f"axis{ai:02d}-"
            if per_model_text[m].get(p) and per_model_text[m].get(mn):
                contrast[m][f"axis{ai:02d}"] = _safe_text(vlm, CONTRAST_PROMPT.format(
                    plus="\n".join(f"- {t}" for t in per_model_text[m][p][:60]),
                    minus="\n".join(f"- {t}" for t in per_model_text[m][mn][:60])),
                    f"contrast {m}/axis{ai:02d}")
        log(f"[{m}] stage Σ: {len(synth[m])} syntheses, {len(contrast[m])} axis contrasts")
        _free(vlm)

    # assemble + pass 2 (judge resident ONCE): cross-model agreement
    out = {"models": [{"name": m, **MODELS[m]} for m in models], "archetypes": {}}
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
    for ai in range(1, 17):
        ax = f"axis{ai:02d}"
        entry = {m: contrast[m][ax] for m in models if ax in contrast[m]}
        if entry:
            out["axis_contrast"][ax] = entry
    json.dump(out, open(os.path.join(OUTDIR, "characterization.json"), "w"), indent=2)
    log(f"wrote {OUTDIR}/characterization.json "
        f"({len(out['archetypes'])} archetypes, {len(models)} models)")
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
        if gid in caps:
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
    a = ap.parse_args()
    if not os.path.exists(SAMPLES):
        log("archetype_samples.parquet missing — run build_archetype_samples.py")
        sys.exit(1)
    df = pd.read_parquet(SAMPLES)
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
            if _stage_a_complete(cap_path, df, a.limit):
                log(f"[{mn}] stage A already complete — skip (resume)"); continue
            vlm = load_model(mn)
            stage_a(df, mn, vlm, a.limit)
            if a.patch:
                stage_b(df, mn, vlm, a.limit)
            _free(vlm)

    # Stage Σ — synthesis + cross-model agreement, ONE model resident at a time.
    stage_synth(df, model_names, a.limit)


if __name__ == "__main__":
    main()
