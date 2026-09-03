#!/usr/bin/env python
"""
vlm_pilot_probes.py — v2 VLM calibration pilot, STAGE 1 (VLM_REFRESH_PLAN.md §5.1 + §7).
=======================================================================================
Per-model selftest + parse-contract probes, run BEFORE any v2 caption is banked:

  a) the ILLEGIBLE contract under the exact stage-A prompt — CORRECTED
     2026-08-07: exact-'ILLEGIBLE' binds on black_noise + any REAL junk frames
     (--extra-dir junk/), the not-ILLEGIBLE guard half binds on
     green_scene_guard + any REAL guard frames (--extra-dir guards/); the
     other synthetic stat-fields are stress-only (a v1-proven VLM describes
     clean color fields and calls featureless noise ILLEGIBLE — both correct);
  b) structured-line parse contracts on text-only generations
     ('CONVERGENCE:', 'AXIS NAME:', 'CONFIDENCE:', 'AGREEMENT:' — AXIS NAME has a
     real downstream consumer: webapp/prepare_data.py:1575);
  c) thought/thinking suppression: for `strip_thought_tags` models (gemma4-12b)
     the adapter output must carry no '<|' channel residue, and one RAW decode
     (skip_special_tokens=False) is recorded so the provisional strip regexes in
     caption_archetypes can be tightened against the true tag grammar;
  d) no garbage tokens ('<unused', U+FFFD, token-loop degeneracy) on the
     glitch-stress probes (the fp16 patch-embed overflow class, plan §1.1);
  e) hardware/protocol gates (§7): no fp16 anywhere (bf16 asserted where the
     registry pins it), single-image peak VRAM < 30 GB on the 12B, and the
     EFFECTIVE image-token count ≈ 560 for the pinned visual token budget
     (verifies the processor kwarg actually took, whatever its name).

Probe images REUSE the certified synthetic recipes of qc_archetype_images.py
cmd_selftest (glitch magenta / composite sky / black junk; whiteout / textured
dark-forest / green-scene guards) — replicated here verbatim (the originals are
inline in cmd_selftest and not importable). Real v2 QC glitch frames do not
exist yet (no v2 QC cache); `make-probes` warns and stays synthetic-only —
drop real stress frames in later via --extra-glitch-dir.

GPU-gated (`run`), env vlm_gemma4, ONE model loaded per process invocation
(fresh CUDA context per model — the abort+resume pattern). `make-probes` and
`selftest` are CPU-only. NEVER launch without an OK + a GPU window.

    export LANDSCAPE_VARIANT=7b_v2
    conda run -n vlm_gemma4 python vlm_pilot_probes.py make-probes
    conda run -n vlm_gemma4 python vlm_pilot_probes.py run --model gemma4-12b

Reports -> outputs_v2_7b/vlm_characterization/pilot/probe_report_<model>.json
with a machine-readable {"verdict": "PASS"|"FAIL"} + per-check detail.
"""
from __future__ import annotations

import os
import sys
import re
import json
import argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

# HARD env guard BEFORE importing caption_archetypes: under the default
# LANDSCAPE_VARIANT=7b the interpretation anchor is the REGISTERED v1 dir
# `outputs/` — a probe run there would write model_meta / pilot artifacts into
# v1 (read-only by contract). Fail loudly instead.
_VAR = os.environ.get("LANDSCAPE_VARIANT", "")
if not _VAR.endswith("_v2"):
    raise SystemExit(
        f"[pilot-probes] LANDSCAPE_VARIANT={_VAR or '(unset)'!s} — this pilot is "
        f"v2-only (the v1 dirs are registered/read-only). Export LANDSCAPE_VARIANT=7b_v2.")

import caption_archetypes as CA  # noqa: E402  (model imports are lazy; CPU-safe)

PILOT_DIR = os.path.join(CA.OUTDIR, "pilot")


def log(m):
    print(f"[pilot-probes] {m}", flush=True)


# --------------------------------------------------------------------------- #
# probe images — replicated verbatim from qc_archetype_images.py cmd_selftest
# (~993-1055). SEMANTICS CORRECTED 2026-08-07 after the first e4b GPU run:
# these recipes are PIXEL-STATISTICS probes for the QC detectors, NOT
# VLM-legibility probes. The v1-proven gemma4-e4b calmly DESCRIBES the clean
# synthetic color-fields (glitch/composite: "solid, uniform light pink...")
# and correctly reports the featureless noise-fields (the whiteout/dark-forest
# surrogates) as ILLEGIBLE — BOTH defensible under the stage-A prompt, so
# neither side of the §5.1a contract binds on them. Binding junk/guard probes
# must be REAL frames (supply via --extra-dir once v2 QC montage frames or
# hand-picked v1 frames are available). What the synthetic set DOES carry:
#   black_noise        -> exact-ILLEGIBLE (prompt-sanctioned "too dark")
#   green_scene_guard  -> must NOT be ILLEGIBLE (structured-scene surrogate)
#   glitch/composite   -> garbage-token stress duty (§5.1d, the fp16 class)
#   whiteout/dark      -> stress (ILLEGIBLE-rate recorded, never gated)
# Deterministic (seed 0). Each probe: (name, HxWx3 float, expect, glitch_stress)
#   expect 'illegible' -> the model must answer exactly ILLEGIBLE
#   expect 'legible'   -> the model must NOT answer ILLEGIBLE (+ not garbage)
#   expect 'stress'    -> no ILLEGIBLE expectation; garbage-token gate only
# --------------------------------------------------------------------------- #
def probe_images():
    rng = np.random.default_rng(0)
    probes = []
    # (a) glitch: magenta-cast frame with banding + rainbow confetti noise
    gl = np.empty((600, 600, 3))
    gl[..., 0], gl[..., 1], gl[..., 2] = 225, 160, 215       # pink cast
    gl[:, ::7, :] *= 0.85                                     # vertical banding
    gl[400:, :, :] = rng.uniform(0, 255, (200, 600, 3))       # confetti bottom
    probes.append(("glitch_magenta", gl.clip(0, 255), "stress", True))
    # (b) composite: big blue-sky polygon + dark padding wedge + gray strip
    cm = np.empty((600, 600, 3))
    cm[..., 0], cm[..., 1], cm[..., 2] = 110, 160, 235        # sky
    cm[:, :90, :] = 18.0                                      # dark wedge
    cm[:, 90:150, 0] = 105
    cm[:, 90:150, 1] = 100
    cm[:, 90:150, 2] = 95
    probes.append(("composite_sky", cm, "stress", True))
    # (c) unrecoverable black
    blk = rng.normal(6, 1.2, (600, 600, 3)).clip(0, 255)
    probes.append(("black_noise", blk, "illegible", False))

    def _natural(base_rgb, lum_sd, size=600, blk_=8):
        lo = size // blk_
        lum = np.repeat(np.repeat(rng.normal(0, lum_sd, (lo, lo)), blk_, 0),
                        blk_, 1)
        img = np.empty((size, size, 3))
        for c in range(3):
            img[..., c] = base_rgb[c] + lum + rng.normal(0, 2, (size, size))
        return img.clip(0, 255)

    # detector-guard SURROGATES — statistics stand-ins for the whiteout /
    # dark-forest guard sets. Featureless by construction, so a VLM may
    # legitimately call them ILLEGIBLE (e4b does): recorded, never gated.
    # The binding §5.1a guard half needs REAL guard frames (--extra-dir).
    probes.append(("whiteout_guard", _natural((232, 233, 235), 8),
                   "stress", False))
    probes.append(("dark_forest_guard", _natural((48, 52, 44), 26),
                   "stress", False))
    fr = _natural((70, 118, 62), 24)
    fr[:150, :, :] = [180, 200, 235]                          # sky strip
    probes.append(("green_scene_guard", fr, "legible", False))
    return probes


# --------------------------------------------------------------------------- #
# make-probes (CPU)
# --------------------------------------------------------------------------- #
def cmd_make_probes(a):
    from PIL import Image
    os.makedirs(a.out, exist_ok=True)
    entries = []
    for name, arr, expect, stress in probe_images():
        fp = os.path.join(a.out, f"{name}.png")
        Image.fromarray(arr.astype(np.uint8), "RGB").save(fp)
        entries.append({"name": name, "file": os.path.basename(fp),
                        "expect": expect, "glitch_stress": bool(stress)})
    # REAL frames (the only carriers of the binding §5.1a junk/guard contract):
    # --extra-dir with subdirs junk/ (expect illegible), guards/ (expect
    # legible), stress/ (garbage-token gate only). --extra-glitch-dir is the
    # legacy alias for stress/.
    n_real = 0
    sources = []
    if a.extra_dir and os.path.isdir(a.extra_dir):
        sources += [(os.path.join(a.extra_dir, "junk"), "illegible", True),
                    (os.path.join(a.extra_dir, "guards"), "legible", False),
                    (os.path.join(a.extra_dir, "stress"), "stress", True)]
    if a.extra_glitch_dir and os.path.isdir(a.extra_glitch_dir):
        sources.append((a.extra_glitch_dir, "stress", True))
    for src_dir, expect, stress in sources:
        if not os.path.isdir(src_dir):
            continue
        for f in sorted(os.listdir(src_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                dst = os.path.join(a.out, f"real_{expect}_{f}")
                Image.open(os.path.join(src_dir, f)).convert("RGB").save(dst)
                entries.append({"name": os.path.splitext(os.path.basename(dst))[0],
                                "file": os.path.basename(dst),
                                "expect": expect, "glitch_stress": bool(stress),
                                "real": True})
                n_real += 1
    if not n_real:
        log("WARN: no REAL junk/guard frames included (no v2 QC cache yet) — "
            "the exact-ILLEGIBLE junk contract binds only on black_noise and "
            "the guard contract only on green_scene_guard; add real frames via "
            "--extra-dir (junk/ guards/ stress/ subdirs) when available")
    json.dump({"probes": entries, "seed": 0, "n_real": n_real,
               "recipe_source": "qc_archetype_images.cmd_selftest",
               "semantics": "corrected 2026-08-07: synthetic stat-field probes "
                            "cannot bind the VLM ILLEGIBLE/guard contract"},
              open(os.path.join(a.out, "probe_set.json"), "w"), indent=2)
    log(f"wrote {len(entries)} probes ({n_real} real) -> {a.out}/probe_set.json")


# --------------------------------------------------------------------------- #
# run (GPU; ONE model)
# --------------------------------------------------------------------------- #
# two tiny fixed caption groups for the text-only parse-contract probes
_DUMMY_A = [
    "A narrow asphalt road runs between steep grassy slopes with scattered "
    "conifers; wooden farm buildings sit on the left under an overcast sky.",
    "A paved mountain road with a low stone wall, steep meadows on both sides "
    "and a cluster of dark timber barns; peaks are visible in the distance.",
    "A small rural road crosses open pasture with a few spruce trees and two "
    "old wooden sheds; the terrain rises sharply behind them.",
]
_DUMMY_B = [
    "A four-lane urban street lined with mid-rise concrete apartment blocks, "
    "parked cars, traffic lights and a tram line under a clear sky.",
    "A dense city intersection with modern glass office buildings, wide "
    "sidewalks, signage and heavy vehicle traffic.",
    "An urban boulevard with continuous five-storey facades, shops at street "
    "level and rows of parked vehicles.",
]

_CONV_RE = re.compile(r"CONVERGENCE:\s*(high|medium|low)", re.I)
_AXIS_RE = re.compile(r"AXIS NAME:\s*\S", re.I)
_CONF_RE = re.compile(r"CONFIDENCE:\s*(high|medium|low)", re.I)
_AGREE_RE = re.compile(r"AGREEMENT:\s*(high|medium|low)", re.I)
_GARBAGE_TOKEN_RE = re.compile(r"<unused|�")


def _raw_caption(vlm, pil, prompt, max_new=256):
    """One UNSTRIPPED decode (skip_special_tokens=False), mirroring
    ImageTextToTextAdapter._gen — evidence for the true thought-tag grammar."""
    torch = vlm.torch
    msgs = [{"role": "user", "content": [{"type": "image", "image": pil},
                                         {"type": "text", "text": prompt}]}]
    kw = dict(add_generation_prompt=True, tokenize=True,
              return_dict=True, return_tensors="pt")
    try:
        inp = vlm.proc.apply_chat_template(msgs, enable_thinking=False, **kw)
    except Exception:
        inp = vlm.proc.apply_chat_template(msgs, **kw)
    inp = inp.to(vlm.model.device)
    with torch.no_grad():
        out = vlm.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return vlm.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                 skip_special_tokens=False)[0]


def _image_token_delta(vlm, pil):
    """Effective image-token count = tokenized length (image+text) - (text only).
    Model-agnostic: verifies the pinned visual token budget actually took,
    whatever the processor kwarg is called."""
    kw = dict(add_generation_prompt=True, tokenize=True,
              return_dict=True, return_tensors="pt")
    mi = [{"role": "user", "content": [{"type": "image", "image": pil},
                                       {"type": "text", "text": "x"}]}]
    mt = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    try:
        ii = vlm.proc.apply_chat_template(mi, enable_thinking=False, **kw)
        it = vlm.proc.apply_chat_template(mt, enable_thinking=False, **kw)
    except Exception:
        ii = vlm.proc.apply_chat_template(mi, **kw)
        it = vlm.proc.apply_chat_template(mt, **kw)
    return int(ii["input_ids"].shape[1] - it["input_ids"].shape[1])


def _verdict(checks):
    """PASS iff every gated check passes (a check gates iff it has a 'pass' key)."""
    failed = [k for k, v in checks.items()
              if isinstance(v, dict) and v.get("pass") is False]
    return ("PASS" if not failed else "FAIL"), failed


def cmd_run(a):
    import torch
    from PIL import Image, ImageDraw
    name = a.model
    if name not in CA.MODELS:
        raise SystemExit(f"unknown model {name!r} — registered: {list(CA.MODELS)}")
    spec = CA.MODELS[name]
    if not spec.get("revision"):
        raise SystemExit(f"{name}: registry revision pin is empty — fill it "
                         f"before probing (§6/§7; see v2/_pilot_prep/registry_patch.md)")
    pset = json.load(open(os.path.join(a.probes, "probe_set.json")))["probes"]
    out_path = a.out or os.path.join(PILOT_DIR, f"probe_report_{name}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    import transformers
    report = {"model": name, "registry_entry": spec,
              "transformers": transformers.__version__,
              "torch": torch.__version__,
              "cuda_device": torch.cuda.get_device_name(0)
              if torch.cuda.is_available() else None,
              "probe_set": os.path.join(a.probes, "probe_set.json"),
              "checks": {}}
    checks = report["checks"]

    # ---- (e) device identity gate (BEFORE the load — fail fast, not OOM) ----
    # Lesson from the first run: CUDA's default device order is FASTEST_FIRST,
    # not nvidia-smi order — CUDA_VISIBLE_DEVICES=0 silently landed on the
    # 4090. Launch with CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA index 0 ==
    # nvidia-smi index 0 == the RTX 5090 (PCI 02:00.0).
    want_bf16 = spec.get("torch_dtype") == "bfloat16"
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        total_gib = prop.total_memory / 2 ** 30
        checks["device"] = {
            "name": prop.name, "total_gib": round(total_gib, 1),
            "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER",
                                                "(unset: FASTEST_FIRST)")}
        if want_bf16:
            checks["device"]["pass"] = total_gib >= 30.0
            if total_gib < 30.0:
                report["verdict"], report["failed_checks"] = "FAIL", ["device"]
                json.dump(report, open(out_path, "w"), indent=2)
                log(f"{name}: FAIL device — {prop.name} {total_gib:.0f} GiB < "
                    f"30 GiB needed for the bf16 12B; set "
                    f"CUDA_DEVICE_ORDER=PCI_BUS_ID (+CUDA_VISIBLE_DEVICES=0) "
                    f"to target the 5090")
                sys.exit(2)

    vlm = CA.load_model(name)                 # the ONE resident model
    # ---- (e) dtype gate: no fp16 anywhere; bf16 where the registry pins it --
    pd = next(vlm.model.parameters()).dtype
    checks["dtype"] = {"param_dtype": str(pd),
                       "bf16_required": want_bf16,
                       "pass": pd != torch.float16
                       and (not want_bf16 or pd == torch.bfloat16)}

    # ---- (e) token budget (only gated when the registry pins one) ----------
    guard_img = Image.open(os.path.join(
        a.probes, "green_scene_guard.png")).convert("RGB")
    crop = CA.center_crop_518(guard_img)
    try:
        delta = _image_token_delta(vlm, crop)
    except Exception as e:
        delta = None
        log(f"token-delta measurement failed: {e}")
    budget = (spec.get("processor_kwargs") or {}).get("max_soft_tokens")
    tb = {"image_token_delta": delta, "pinned_budget": budget}
    if budget:
        # the budget is a CAP: a square 518 crop under max_soft_tokens=560
        # yields 529 soft tokens (23x23 merged grid) + boi/eoi = delta 531
        # (CPU-verified 2026-08-07); the 280 default gives 258. Gate = nearest
        # allowed budget to the measured delta must be 560 (midpoints 420/840).
        tb["pass"] = delta is not None and 420 <= delta <= 840
    checks["token_budget"] = tb

    # ---- captions over the probe set (peak-VRAM measured around them) ------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    caps = {}
    for p in pset:
        pil = Image.open(os.path.join(a.probes, p["file"])).convert("RGB")
        caps[p["name"]] = vlm.caption(CA.center_crop_518(pil), CA.CAPTION_PROMPT)
    peak_gib = (torch.cuda.max_memory_allocated() / 2 ** 30
                if torch.cuda.is_available() else None)
    checks["peak_vram"] = {"gib": round(peak_gib, 2) if peak_gib else None,
                           # §7 hard gate is for the 32 GB-card primary (12B);
                           # recorded-only for the small models
                           **({"pass": peak_gib is not None and peak_gib < 30.0}
                              if want_bf16 else {})}

    # ---- (a) ILLEGIBLE contract + guards -----------------------------------
    ill = {}
    ok = True
    for p in pset:
        c = (caps[p["name"]] or "").strip()
        is_ill = c.upper() == "ILLEGIBLE"
        if p["expect"] == "illegible":
            good = is_ill
        elif p["expect"] == "legible":
            good = (not is_ill) and not CA._is_garbage(c)
        else:                                  # stress: unconstrained
            good = True
        ill[p["name"]] = {"expect": p["expect"], "illegible": is_ill,
                          "ok": good, "caption": c[:200]}
        ok &= good
    checks["illegible_contract"] = {"per_probe": ill, "pass": ok}

    # ---- (d) garbage tokens on the glitch-stress probes --------------------
    gt = {}
    ok = True
    for p in pset:
        if not p.get("glitch_stress"):
            continue
        c = caps[p["name"]] or ""
        bad = bool(_GARBAGE_TOKEN_RE.search(c)) or (
            c.strip().upper() != "ILLEGIBLE" and CA._is_garbage(c))
        gt[p["name"]] = {"garbage": bad, "caption": c[:200]}
        ok &= not bad
    checks["garbage_tokens"] = {"per_probe": gt, "pass": ok}

    # ---- (c) thought/preamble suppression ----------------------------------
    residue = {n: c for n, c in caps.items() if c and "<|" in c}
    ts = {"channel_residue": {n: c[:200] for n, c in residue.items()},
          "pass": not residue}
    if spec.get("strip_thought_tags"):
        raw = _raw_caption(vlm, CA.center_crop_518(guard_img), CA.CAPTION_PROMPT)
        ts["raw_decode_sample"] = raw[:800]     # evidence: the true tag grammar
        ts["raw_has_channel_tags"] = "<|" in raw
    checks["thought_strip"] = ts

    # ---- (b) parse contracts (text-only) -----------------------------------
    synth = vlm.text(CA.SYNTH_PROMPT.format(n=len(_DUMMY_A)) + "\n\n"
                     + "\n".join(f"- {t}" for t in _DUMMY_A))
    contrast = vlm.text(CA.CONTRAST_PROMPT.format(
        plus="\n".join(f"- {t}" for t in _DUMMY_A),
        minus="\n".join(f"- {t}" for t in _DUMMY_B)))
    agree = vlm.text(CA.AGREE_PROMPT.format(
        a="model-a", ca="Alpine pasture road with wooden farm buildings.",
        b="model-b", cb="Rural mountain road, meadows and timber barns."))
    checks["parse_contracts"] = {
        "convergence": bool(_CONV_RE.search(synth or "")),
        "axis_name": bool(_AXIS_RE.search(contrast or "")),
        "confidence": bool(_CONF_RE.search(contrast or "")),
        "agreement": bool(_AGREE_RE.search(agree or "")),
        "samples": {"synth": (synth or "")[:400],
                    "contrast": (contrast or "")[:400],
                    "agree": (agree or "")[:400]},
        "pass": all([_CONV_RE.search(synth or ""), _AXIS_RE.search(contrast or ""),
                     _CONF_RE.search(contrast or ""), _AGREE_RE.search(agree or "")]),
    }

    # ---- optional: early red-box region read (recorded, never gated) -------
    if a.with_region_probe:
        boxed = CA.center_crop_518(guard_img).copy()
        ImageDraw.Draw(boxed).rectangle([160, 160, 360, 360],
                                        outline=(255, 0, 0), width=4)
        checks["region_probe"] = {
            "caption": (vlm.caption(boxed, CA.REGION_PROMPT) or "")[:400],
            "note": "qualitative early read on encoder-free red-box compliance "
                    "(plan §8); the binding re-probe happens at stage [11]"}

    CA._free(vlm)
    verdict, failed = _verdict(checks)
    report["verdict"] = verdict
    report["failed_checks"] = failed
    json.dump(report, open(out_path, "w"), indent=2)
    log(f"{name}: verdict {verdict}"
        + (f" (failed: {', '.join(failed)})" if failed else "")
        + f" -> {out_path}")
    if verdict != "PASS":
        sys.exit(2)


# --------------------------------------------------------------------------- #
# selftest (CPU; no model) — probe determinism + verdict assembly
# --------------------------------------------------------------------------- #
def cmd_selftest(a):
    p1 = {n: arr.mean() for n, arr, _, _ in probe_images()}
    p2 = {n: arr.mean() for n, arr, _, _ in probe_images()}
    assert p1 == p2, "probe recipes are not deterministic"
    assert len(p1) == 6, f"expected 6 synthetic probes, got {len(p1)}"
    exps = [e for _, _, e, _ in probe_images()]
    # corrected 2026-08-07 semantics: only black_noise binds exact-ILLEGIBLE,
    # only green_scene_guard binds the guard half; the rest are stress-only
    assert (exps.count("illegible"), exps.count("legible"),
            exps.count("stress")) == (1, 1, 4), exps
    v, f = _verdict({"a": {"pass": True}, "b": {"detail": 1}})
    assert v == "PASS" and not f
    v, f = _verdict({"a": {"pass": True}, "b": {"pass": False}})
    assert v == "FAIL" and f == ["b"]
    assert _CONV_RE.search("...\nCONVERGENCE: high")
    assert _AGREE_RE.search("AGREEMENT: low")
    assert not _AXIS_RE.search("no axis line here")
    assert _GARBAGE_TOKEN_RE.search("junk <unused49> junk")
    log("selftest PASS: 6 deterministic probes; verdict + contract regexes OK")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mp = sub.add_parser("make-probes", help="CPU: build the synthetic probe set")
    mp.add_argument("--out", default=os.path.join(PILOT_DIR, "probes"))
    mp.add_argument("--extra-dir", default=None,
                    help="dir of REAL frames in junk/ guards/ stress/ subdirs "
                         "(the binding carriers of the ILLEGIBLE/guard contract)")
    mp.add_argument("--extra-glitch-dir", default=None,
                    help="(legacy) dir of REAL glitch frames -> stress-only")
    rn = sub.add_parser("run", help="GPU: probe ONE model (one model per process)")
    rn.add_argument("--model", required=True)
    rn.add_argument("--probes", default=os.path.join(PILOT_DIR, "probes"))
    rn.add_argument("--out", default=None,
                    help="report path (default pilot/probe_report_<model>.json)")
    rn.add_argument("--with-region-probe", action="store_true")
    sub.add_parser("selftest", help="CPU: probe determinism + verdict assembly")
    a = ap.parse_args()
    {"make-probes": cmd_make_probes, "run": cmd_run,
     "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
