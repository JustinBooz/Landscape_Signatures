# Registry patch — `graph_pipeline/caption_archetypes.py` (v2 pilot prep)

**Status: APPLIED 2026-08-07** (coordinator go), with all four revision pins filled —
the `"revision": None` TODOs shown in the diff below became:
`qwen3.5 = c202236235762e1c871ad0ccb60c8ee5ba337b9a` (vlm_weights_download.log:3),
`gemma4-e4b = fee6332c1abaafb77f6f9624236c63aa2f1d0187` (vlm_weights_download.log:6 —
the v1-campaign snapshot; the other cached snapshot `ee0ef60…` is a 2026-08-04 refs/main
re-resolve, post-campaign), `gemma4-12b = 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7` and
`molmo2-o = 784410650d12be9bc086118fdefa32d2c3bced86` (both v2_data/logs/vlm_prefetch.log).
Verified: py_compile OK; CPU registry/strip-helper assertions OK. The diff below is kept
as the review record. Prepared per VLM_REFRESH_PLAN.md §§2/3/6; line numbers reference
the pre-patch file (933 lines).

**AMENDMENT 2026-08-07 (token-budget mechanism, supersedes the `processor_kwargs` shown
in the diff below):** the first 12B probe run measured `image_token_delta=258` — the
guessed kwarg `visual_token_budget` was **silently swallowed** by the composite
processor's `**kwargs` and the model ran at the class default (`max_soft_tokens=280` →
256 soft tokens + boi/eoi for a square crop). The correct, CPU-verified mechanism
(installed transformers 5.10.2, `gemma4_unified`): the kwarg is
**`max_soft_tokens`** (`Gemma4UnifiedImageProcessorKwargs`, allowed {70,140,280,560,1120});
`AutoProcessor.from_pretrained(..., max_soft_tokens=560)` propagates it to the image
processor (attribute-set works identically). Applied: registry entry now pins
`"processor_kwargs": {"max_soft_tokens": 560}`, and the adapter force-sets every pinned
kwarg onto the matching sub-processor attribute after load (belt and braces against
silent swallowing). NB the budget is a **cap**: a square 518 crop yields 529 soft tokens
(23×23 merged patch grid) + boi/eoi = **delta 531**, which is the expected probe reading
at budget 560 (the probe gate 420–840 encodes "nearest allowed budget = 560").

Design constraints honored:

- `gemma4-e4b` and `qwen3.5` keep their key, `id`, `family`, `lab`, `llm` byte-identical
  (caption caches are keyed by model name — plan §2: never rename/reuse a key). The ONLY
  addition to existing entries is the §6 provenance key `"revision"` (additive; `None` =
  today's unpinned behavior, so the adapter change below is a no-op for them until pinned).
- New key `gemma4-12b` (never reusing `gemma4-e4b`): bf16 pinned, visual token budget 560
  pinned in processor kwargs, empty thought-channel tag stripping gated per-model.
- `main()`'s `--models` default is **deliberately NOT changed** (stays
  `qwen3.5,gemma4-e4b`): the swap to `qwen3.5,gemma4-12b` is a post-pilot GO decision, and
  the campaign driver pins `--models` explicitly anyway (`_run_vlm_v2.sh:219,235`). The
  only selection-path change needed is `load_model` passing the spec into the adapter.
- Side effect (free provenance win): `stage_synth` already serializes the registry entry
  into `characterization.json` (`out["models"] = [{"name": m, **MODELS[m]}]`,
  caption_archetypes.py:804), so the pinned revision lands in the §6 record automatically.

Revision hashes: left as `None` + TODO per the task contract. NB the prefetch has already
run — `v2_data/logs/vlm_prefetch.log` records `google/gemma-4-12B-it @
707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7` and `allenai/Molmo2-O-7B @
784410650d12be9bc086118fdefa32d2c3bced86`; qwen3.5/e4b pins must come from the hub cache
refs instead (see NOTES.md B2). Fill all four before the pilot launches (the draft driver's
preflight refuses to run on a `None` pin for a pilot model).

---

## Unified diff

```diff
--- a/graph_pipeline/caption_archetypes.py
+++ b/graph_pipeline/caption_archetypes.py
@@ -73,13 +73,42 @@
 MODELS = {
     # Alibaba — Qwen3.5 is NATIVELY multimodal (in HF transformers 2026-02-09);
     # the current Qwen vision model (supersedes the dedicated Qwen3-VL line).
     "qwen3.5":     {"id": "Qwen/Qwen3.5-9B", "family": "itt",
-                    "lab": "Alibaba", "llm": "Qwen3.5"},
+                    "lab": "Alibaba", "llm": "Qwen3.5",
+                    # §6 provenance: pinned hub revision (None = unpinned/legacy).
+                    # TODO(pin): hub-cache refs/main = c202236235762e1c871ad0ccb60c8ee5ba337b9a
+                    #            (not in vlm_prefetch.log — cached pre-log; verify = v1 instrument)
+                    "revision": None},
     # Google DeepMind — Gemma 4 (Apr 2026, Apache-2, multimodal). Most-current +
     # a maximally independent lab. E4B = small/single-GPU; 26B-A4B = MoE (4B
     # active) higher quality if VRAM allows.
     "gemma4-e4b":  {"id": "google/gemma-4-E4B-it", "family": "itt",
-                    "lab": "Google", "llm": "Gemma4"},
+                    "lab": "Google", "llm": "Gemma4",
+                    # TODO(pin): TWO snapshots cached (ee0ef60… = refs/main, fee6332…);
+                    #            pin the one the v1 campaign loaded (NOTES.md B2)
+                    "revision": None},
+    # Google DeepMind — Gemma-4-12B "Unified" (2026-06-03; encoder-free,
+    # model_type: gemma4_unified — present in installed transformers 5.10.2).
+    # v2 PRIMARY leg (VLM_REFRESH_PLAN §2): newest open Gemma that fits the
+    # 5090 at bf16 (~24 GB weights). NEW key on purpose — caption caches are
+    # keyed by model name; reusing "gemma4-e4b" would silently mix models in
+    # one cache. Loads via AutoProcessor -> Gemma4UnifiedProcessor.
+    "gemma4-12b":  {"id": "google/gemma-4-12B-it", "family": "itt",
+                    "lab": "Google", "llm": "Gemma4",
+                    # §1.1 fp16 patch-embed overflow class (llama.cpp #24146,
+                    # cf. the vjepa2 RoPE lesson): bf16 ALWAYS, never fp16/auto.
+                    "torch_dtype": "bfloat16",
+                    # §3: pin the visual token budget (∈{70,140,280,560,1120})
+                    # so a library default change can never move the protocol.
+                    # NB the exact kwarg NAME must be verified against
+                    # Gemma4UnifiedProcessor in transformers 5.10.2 at the
+                    # stage-1 probe (NOTES.md C1) — adjust here if it differs.
+                    "processor_kwargs": {"visual_token_budget": 560},
+                    # §1.1: the 12B emits EMPTY thought-channel tags even with
+                    # thinking disabled (E4B does not) — strip on decode only
+                    # for this model (flag-gated: other models' decode is
+                    # byte-identical to today).
+                    "strip_thought_tags": True,
+                    # TODO(pin): 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7
+                    #            per v2_data/logs/vlm_prefetch.log
+                    "revision": None},
     "gemma4":      {"id": "google/gemma-4-26B-A4B-it", "family": "itt",
                     "lab": "Google", "llm": "Gemma4"},
     # AI2 Molmo2 (Jan 2026) — fully open DATA + SOTA grounding; -O on AI2's OWN
     # OLMo LLM ⇒ backbone-independent. Best pick for reproducibility.
     "molmo2-o":    {"id": "allenai/Molmo2-O-7B", "family": "itt",
-                    "lab": "AI2", "llm": "OLMo"},
+                    "lab": "AI2", "llm": "OLMo",
+                    # registered v2 third-leg tiebreaker (plan header).
+                    # TODO(pin): 784410650d12be9bc086118fdefa32d2c3bced86
+                    #            per v2_data/logs/vlm_prefetch.log
+                    "revision": None},
     # Alibaba dedicated-VL, prev gen (Oct 2025) — purpose-built vision/grounding;
```

```diff
@@ -187,10 +216,37 @@
 def _clean_caption(t):
     if not t:
         return t
     prev = None
     while t and t != prev:      # iterate: a model may stack two preamble sentences
         prev = t
         t = _PREAMBLE_RE.sub("", t, count=1).lstrip()
     return t.strip()
+
+
+# Gemma-4-12B (encoder-free Unified) emits EMPTY thought-channel tags even with
+# thinking disabled (model card; E2B/E4B do not). When those channel markers are
+# plain-text markup rather than registered special tokens, skip_special_tokens
+# leaves them in the decode. Strip (a) thought-channel blocks whose content is
+# empty/whitespace, (b) bare channel/framing markers around the final answer.
+# PROVISIONAL grammar: the model card writes the tag as "<|channel>thought…" —
+# the stage-1 probe re-decodes a sample with skip_special_tokens=False to pin
+# the real tag forms before the pilot is trusted (NOTES.md C2); tighten these
+# regexes then. Per-model gated by the registry flag `strip_thought_tags`, so
+# qwen3.5 / gemma4-e4b decoding is byte-identical to today.
+_THOUGHT_EMPTY_RE = _re.compile(
+    r"<\|channel\|?>\s*thought\s*(?:<\|message\|?>)?\s*(?:<\|end\|?>)?\s*",
+    _re.IGNORECASE)
+_CHANNEL_FRAME_RE = _re.compile(
+    r"<\|channel\|?>\s*(?:final|answer)?\s*(?:<\|message\|?>)?|<\|end\|?>",
+    _re.IGNORECASE)
+
+
+def _strip_thought_tags(t):
+    if not t or "<|" not in t:
+        return t
+    t = _THOUGHT_EMPTY_RE.sub("", t)
+    t = _CHANNEL_FRAME_RE.sub("", t)
+    return t.strip()
```

```diff
@@ -204,21 +260,31 @@
 class ImageTextToTextAdapter(Adapter):
-    def __init__(self, hf_id):
+    def __init__(self, hf_id, spec=None):
         import torch
         from transformers import AutoProcessor, AutoModelForImageTextToText
         self.torch = torch
-        self.proc = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
+        spec = dict(spec or {})            # registry entry (empty = legacy behavior)
+        self.spec = spec
+        self._strip_thought = bool(spec.get("strip_thought_tags"))
+        rev = spec.get("revision")         # §6 pinned instrument identity (None = unpinned)
+        pk = dict(spec.get("processor_kwargs") or {})
+        self.proc = AutoProcessor.from_pretrained(
+            hf_id, trust_remote_code=True, revision=rev, **pk)
         # attn_implementation="sdpa": avoid the flash-attention kernel that threw
         # `cudaErrorIllegalAddress` for Qwen3.5 (corrupted the CUDA context → 94% of
         # captions failed). sdpa is PyTorch-native + stable. Fall back if unsupported.
         try:
             self.model = AutoModelForImageTextToText.from_pretrained(
-                hf_id, torch_dtype="auto", device_map="cuda",
+                hf_id, torch_dtype=spec.get("torch_dtype", "auto"),
+                device_map="cuda", revision=rev,
                 attn_implementation="sdpa", trust_remote_code=True).eval()
         except (ValueError, TypeError):
             self.model = AutoModelForImageTextToText.from_pretrained(
-                hf_id, torch_dtype="auto", device_map="cuda",
+                hf_id, torch_dtype=spec.get("torch_dtype", "auto"),
+                device_map="cuda", revision=rev,
                 trust_remote_code=True).eval()
```

```diff
@@ -231,7 +297,9 @@   (in `_gen`)
         with self.torch.no_grad():
             out = self.model.generate(**inp, max_new_tokens=max_new,
                                       do_sample=False)
         txt = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0].strip()
+        if self._strip_thought:
+            txt = _strip_thought_tags(txt)
         return _clean_caption(txt)
```

```diff
@@ -272,7 +340,9 @@   (in `_gen_batch`)
         plen = inp["input_ids"].shape[1]      # left-padded: shared offset
         outs = self.proc.batch_decode(out[:, plen:], skip_special_tokens=True)
+        if self._strip_thought:
+            outs = [_strip_thought_tags(t) for t in outs]
         return [_clean_caption(t.strip()) for t in outs]
```

```diff
@@ -299,9 +369,45 @@
+def _write_model_meta(name, spec):
+    """§6 provenance (VLM_REFRESH_PLAN.md) — a machine-readable instrument
+    identity record written into OUTDIR every time the model is loaded for a
+    caption run: repo id + pinned revision, exact lib versions + env, the
+    prompt-set hash, decode params, and the registry snapshot used. Non-fatal
+    on failure (provenance must never block captioning)."""
+    try:
+        import hashlib
+        import datetime
+        import torch
+        import transformers
+        prompts = "\n---\n".join([CAPTION_PROMPT, REGION_PROMPT, SYNTH_PROMPT,
+                                  CONTRAST_PROMPT, AGREE_PROMPT])
+        meta = {"name": name,
+                "registry_entry": spec,          # incl. id/revision/dtype/proc kwargs
+                "prompt_set_sha1": hashlib.sha1(prompts.encode()).hexdigest(),
+                "decode_params": {"do_sample": False,
+                                  "max_new_tokens": {"caption": 256, "text": 320}},
+                "transformers": transformers.__version__,
+                "torch": torch.__version__,
+                "conda_env": os.environ.get("CONDA_DEFAULT_ENV", ""),
+                "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
+                "generation_anchor": os.environ.get("LANDSCAPE_VARIANT", ""),
+                "loaded_utc": datetime.datetime.utcnow().isoformat() + "Z"}
+        try:
+            import torchvision
+            meta["torchvision"] = torchvision.__version__
+        except Exception:
+            pass
+        os.makedirs(OUTDIR, exist_ok=True)
+        json.dump(meta, open(os.path.join(
+            OUTDIR, f"model_meta_{name}.json"), "w"), indent=2)
+    except Exception as e:
+        log(f"model meta write failed (non-fatal): {e}")
+
+
 def load_model(name):
     if name not in MODELS:
         raise ValueError(f"unknown model '{name}' — registered: {list(MODELS)}")
     spec = MODELS[name]
     log(f"loading {name} ({spec['id']}, {spec['lab']}/{spec.get('llm','?')})...")
     if spec["family"] == "itt":
-        return ImageTextToTextAdapter(spec["id"])
+        _write_model_meta(name, spec)
+        return ImageTextToTextAdapter(spec["id"], spec)
     raise ValueError(f"unknown family {spec['family']}")
```

---

## What the patch deliberately does NOT do

1. **No `--models` default change** (caption_archetypes.py:868) and **no edit to
   `_run_vlm_v2.sh` [10]/[11]** (`--models qwen3.5,gemma4-e4b` at lines 219/235): both flip
   to `qwen3.5,gemma4-12b` only on a GO pilot verdict — a separate one-line follow-up.
2. **No `pole_terms.py` change** — but note it hardcodes `MODELS = ("gemma4-e4b",
   "qwen3.5")` at pole_terms.py:64 and must be updated in the same post-GO follow-up
   (NOTES.md A2), or stage [12] reads the wrong caption caches.
3. **No processor-kwarg fallback logic** — if `visual_token_budget` is not the real kwarg
   name, `from_pretrained` may raise or silently ignore it depending on the processor's
   kwargs handling; the stage-1 probe verifies the *effective* image-token count (~560) in
   an actual encoding, which is the check that matters (NOTES.md C1).
4. **No `HF_HUB_OFFLINE` handling in code** — that stays a driver-level env (plan §4), as
   today.

## §7 checklist items this patch satisfies

- registry key added without touching cached-key semantics;
- bf16 pinned in-registry (never fp16, never "auto" for the 12B);
- token budget pinned in-registry;
- revision-pin field exists per entry + flows into `characterization.json` and the new
  `model_meta_<name>.json` (§6);
- thought-tag strip is per-model gated and probe-verifiable.
