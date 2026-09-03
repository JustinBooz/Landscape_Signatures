# v2 VLM pilot prep — conflicts, missing prerequisites, open questions

Prepared 2026-08-07. Companion to `registry_patch.md` (proposed diff) and
`pilot_driver_draft.sh` (draft driver, not launchable without PILOT_ACK + the fresh
helpers). All read-only findings; nothing in existing code was modified.

---

## A. Conflicts between the existing captioner and the plan

- **A1 — the registry cannot express a revision pin today.** `MODELS` entries are flat
  dicts (`caption_archetypes.py:73-97`) and the adapter takes only the repo id:
  `ImageTextToTextAdapter.__init__(self, hf_id)` (`caption_archetypes.py:205`), with
  `load_model` calling `ImageTextToTextAdapter(spec["id"])` (`caption_archetypes.py:305`).
  There is no path for `revision`, processor kwargs, dtype pinning, or per-model decode
  post-processing — the registry patch is *required*, not optional, before §6/§7 can be
  satisfied. Additive keys are safe for the one other consumer that serializes entries
  (`stage_synth`: `out["models"] = [{"name": m, **MODELS[m]}]`, `caption_archetypes.py:804`
  — the pin lands in `characterization.json` for free).
- **A2 — `pole_terms.py` hardcodes the model pair.** `MODELS = ("gemma4-e4b", "qwen3.5")`
  at `pole_terms.py:64`. A GO verdict for the 12B means campaign stage [12] would read the
  WRONG caption caches unless `pole_terms.py` is updated in the same post-GO follow-up as
  the `_run_vlm_v2.sh` `--models` flips (lines 219 and 235). Not part of the pilot patch;
  must be on the GO checklist.
- **A3 — "entries untouched" vs "revision field per entry".** The task requires both
  preserving `gemma4-e4b`/`qwen3.5` untouched AND adding a per-entry provenance field.
  Resolution taken in `registry_patch.md`: key/id/family/lab/llm lines stay byte-identical
  and the ONLY addition is `"revision": None` (+ TODO comment), which is behavior-neutral
  until pinned (the adapter passes `revision=None` → today's default). Flag for review in
  case a stricter reading (zero edits to those entries, revision only on new entries) was
  intended.
- **A4 — thought-tag grammar is unverified.** The plan (§1.1) quotes the tag as
  `<|channel>thought…` from the model card, but the exact emitted grammar (registered
  special tokens vs plain text? `<|message|>`/`<|end|>` framing?) is unknown until a raw
  decode. The patch's `_strip_thought_tags` regexes are explicitly PROVISIONAL and the
  probe stage re-decodes with `skip_special_tokens=False` to pin them (driver stage [1]c).
  Risk if launched unprobed: an over-eager `_CHANNEL_FRAME_RE` could clip legitimate text
  containing `<|`; mitigated by the `"<|" not in t` fast path and the per-model gate.
- **A5 — `visual_token_budget` kwarg name is a guess.** Plan §3 says "pin the visual token
  budget in the processor kwargs" but does not give the parameter name, and I could not
  verify `Gemma4UnifiedProcessor`'s signature without importing transformers (not done —
  read-only/no-GPU constraint; env inspection deferred to preflight). If the name differs,
  `AutoProcessor.from_pretrained(..., **pk)` may raise OR silently swallow it depending on
  kwargs handling. The driver therefore verifies the *effective* image-token count ≈ 560
  in a real encoding (stage [1]e) rather than trusting the kwarg — that check is the
  protocol pin that matters.
- **A6 — pilot captions must not pre-seed the campaign caches.** Stage A banks to
  `OUTDIR/image_captions_<model>.json` keyed by bare gid with skip-if-done
  (`caption_archetypes.py:440-441,498-499`). Running the pilot through `caption_archetypes.py
  --limit` would permanently seed the instrument-of-record cache with pre-GO captions
  (harmless if the model is later confirmed, wrong if the pilot fails and decode/strip
  params change). Hence the fresh `vlm_pilot_caption.py` reuses the stage-A machinery as a
  library but banks to `outputs_v2_7b/vlm_pilot/captions_<model>.json` instead (driver
  stage [2] comment).

## B. Missing prerequisites

- **B1 — there is no v2 probe-image or caption-set cache yet (the biggest blocker).**
  `graph_pipeline/outputs_v2_7b/` contains no `archetype_samples.parquet`, no
  `archetype_images/`, no `axis_atlas/`, and `qc/` is empty; `gates/` holds only
  `validation/` — **no `PHASE4_GO.ok`, no `QC_APPROVED.ok`**. The §5.2 pilot wants
  "~300-500 *caption-set* images", but the v2 caption set is produced by `_run_vlm_v2.sh`
  stages [5]-[9] (build samples → extract → QC human gates 1+2 → finalize), which sit
  behind the PHASE4 GO gate. Options, decision needed:
  1. run the pilot only after v2 stages [5]-[9] (clean; the draft driver assumes this), or
  2. pilot on v1 caption-set frames (147,708 v1 archetype images exist under
     `graph_pipeline/outputs/archetype_images/`) as a pure model-calibration read — but
     v1 crops carry the geometric distortion v2 exists to fix (~77% of corpus), which
     could bias the length/vocab-drift and lens-term reads the §5.2 pilot is supposed to
     measure, and interp_common anchors `IMG_DIR` to v2 under `LANDSCAPE_VARIANT=7b_v2`,
     so it needs an explicit override path (`PILOT_FRAMES_PARQUET` in the draft) plus a
     v1-read annotation in the report. The driver refuses to invent frames silently.
  The stage-[1] probes (synthetic + parse contracts) have NO such dependency and could run
  as soon as a GPU window opens.
- **B2 — RESOLVED 2026-08-07: all four pins filled in the applied registry.**
  Evidence: `graph_pipeline/vlm_weights_download.log:3` (qwen3.5 →
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, the single cached snapshot) and
  `vlm_weights_download.log:6` (gemma4-e4b → `fee6332c1abaafb77f6f9624236c63aa2f1d0187`,
  resolved 2026-06-08 = the v1 instrument; the second cached snapshot `ee0ef60…` is a
  2026-08-04 refs/main re-resolve — post-v1-campaign, differing only in a newer
  `chat_template.jinja` — and was NOT pinned). 12B `707f0a3b…` and Molmo2 `78441065…`
  from `v2_data/logs/vlm_prefetch.log`.
- **B3 — no real glitch/guard probe *frames* for v2.** §5.1 wants probes on "the
  synthetic/QC probe images" including the glitch class and the whiteout/dark-forest
  guards. The synthetic recipes exist and are certified (`qc_archetype_images.py`
  `cmd_selftest`, lines ~993-1055), but the *real* v1 probe frames are v1-crop artifacts
  and the v2 QC caches that would supply v2 equivalents don't exist yet (B1). The draft's
  `make-probes` degrades to synthetic-only with a WARN; the garbage-token probe (§5.1d,
  the fp16-overflow class) is weaker without real high-contrast glitch frames — consider
  pulling a handful of known-glitch gids from the v1 QC parquet purely as *stress inputs*
  (their captions are discarded; only "no garbage tokens" is asserted), which does not
  suffer the B1-option-2 bias problem.
- **B4 — pilot helper scripts (updated 2026-08-07): `vlm_pilot_probes.py` is WRITTEN**
  (stage-1; selftest PASS, py_compile OK; reports →
  `outputs_v2_7b/vlm_characterization/pilot/`). `vlm_pilot_caption.py` and
  `vlm_pilot_agreement.py` remain FRESH work, specified in the driver stage comments. Everything they need to reuse is importable today
  (`caption_archetypes.load_model/center_crop_518/_bank_caption/caption_status`,
  `pole_terms.caption_terms/LENS_VOCAB`), and importing `caption_archetypes` as a library
  under `LANDSCAPE_VARIANT=7b_v2` is side-effect-safe: `require_anchor_variant` +
  `assert_v2_write_dir` pass (outputs_v2_7b exists), and `SAMPLES` existence is only
  checked in `main()`.
- **B5 — `packaging` in vlm_gemma4.** The preflight's transformers-version compare uses
  `packaging.version` (ships with pip/transformers deps, so almost certainly present in
  the clone env, but unverified — no-install constraint). Trivial to rewrite as a tuple
  compare if absent.

## C. Open questions for review

- **C1 — token-budget kwarg name + call site** (see A5): also unresolved whether the
  budget belongs at `from_pretrained` (processor default) or per-call; if per-call, the
  patch must instead thread `processor_kwargs` into `_gen`/`_gen_batch`'s
  `apply_chat_template`/`self.proc(...)` invocations — a slightly larger diff. Decide
  after the preflight introspection prints the signature.
- **C2 — thought-strip regex acceptance** (see A4): sign off on the strip being
  decode-side only (raw model output is never cached, so a too-loose regex is not
  auditable after the fact). Option: have `vlm_pilot_caption.py` additionally store the
  pre-strip raw text for the 400 pilot frames only, as evidence.
- **C3 — which "agreement" is the v2 baseline?** The plan §5.3 cites "the v1 agreement
  figure (0.430)" — but 0.430 is the **cross-BACKBONE region-saliency agreement** over the
  136,215 region captions (`FINAL_ANALYSIS.md:313` "Mean cross-backbone region agreement";
  the per-region `agreement` field comes from `stage_b_patch.py`, not from VLM captions),
  while §5.3's quantity is **cross-VLM caption agreement**. The v1 categorical
  `AGREEMENT: high|medium|low` judge lines (stage Σ) are the closest v1 cross-VLM number.
  The draft's `vlm_pilot_agreement.py` therefore computes its own well-defined caption-level
  metrics (MiniLM cosine + content-term Jaccard + ILLEGIBLE concordance per model pair)
  and records them as the v2 baseline *without* claiming comparability to 0.430. Confirm
  this framing, or specify a different baseline quantity before the pilot.
- **C4 — should e4b pilot captions seed the campaign cache after a NO-GO?** If the 12B
  fails and v2 ships on `gemma4-e4b` (plan §5.2 fallback), the 400 isolated pilot captions
  for e4b/qwen were produced under the identical protocol and could be merged into
  `image_captions_{gemma4-e4b,qwen3.5}.json` to save GPU time. Cheap either way; decide at
  GO/NO-GO time (a tiny merge script, gid-keyed, `caption_status=='good'` only).
- **C5 — probe roster.** The draft probes `gemma4-e4b gemma4-12b qwen3.5`. Should
  `molmo2-o` (registered third-leg tiebreaker, already prefetched) get its stage-[1]
  probes in the same window while the harness is warm? Zero marginal code; adds one model
  of GPU time.
- **C6 — Stage-B needs (recorded for later, per task; `stage_b_patch.py` untouched).**
  The `--patch` region pass needs, in order: patch caches from `stage_b_patch.py extract`
  for all THREE v2 backbones (7b_v2/aim_v2/vjepa2_v2) → `regions` →
  `outputs_v2_7b/archetype_regions/<gid>.json` (`stage_b_patch.py:64` REGION_DIR;
  consumed at `caption_archetypes.py:528-599`, red box width 4 on the 518 crop,
  `REGION_PROMPT`). The §5 item-4 re-probe (red-box compliance on the encoder-free 12B —
  plan §8 flags it as unknown) belongs at campaign stage [11] time; the draft's optional
  `--with-region-probe` in stage [1] gives an early qualitative read only.
- **C7 — 5090 is the display GPU.** CUDA_VISIBLE_DEVICES=0 is required (the 12B's 24 GB
  bf16 weights don't fit the 4090), but GPU 0 is display-active — long kernels can be
  watchdog-killed (the FAISS error-702 class). The v1 captioner ran there successfully
  (generate is short-kernel), and the CUDA-fault abort+resume machinery is reused, so this
  is accepted risk, not a blocker; noting it for completeness.

## C-bis. 2026-08-07 amendment — first GPU probe run: two instrument corrections

The first stage-1 run FAILED on `gemma4-e4b` (`outputs_v2_7b/vlm_characterization/pilot/
probe_report_gemma4-e4b.json`). Post-mortem, both coordinator hypotheses checked:

- **H1 (wrong prompt) — RULED OUT.** The probe captions with the exact stage-A prompt
  (`vlm_pilot_probes.py` `cmd_run`: `vlm.caption(CA.center_crop_518(pil),
  CA.CAPTION_PROMPT)`), identical to `caption_archetypes.stage_a`. The ILLEGIBLE escape
  hatch was present.
- **H2 (probe semantics) — CONFIRMED, in BOTH directions.** The qc `cmd_selftest` recipes
  were replicated faithfully, but they are pixel-STATISTICS probes for the QC detectors,
  not VLM-legibility probes: e4b (v1-proven) *described* the clean synthetic color fields
  (`glitch_magenta` → "solid, uniform light pink...", `composite_sky` → two rectangles)
  AND called the featureless noise surrogates (`whiteout_guard`, `dark_forest_guard`)
  ILLEGIBLE — every one of those behaviors is defensible under the prompt. Note the
  coordinator's summary caught the junk half; the report shows the guard half also failed.
  **Fix (applied):** only `black_noise` binds exact-ILLEGIBLE and only
  `green_scene_guard` binds the guard half; the four stat-fields are stress-only
  (garbage-token duty kept). The BINDING junk/guard contract now rides on REAL frames via
  `make-probes --extra-dir` (junk/ guards/ stress/ subdirs) — supply from v2 QC montages
  (stage [7]) or hand-picked v1 frames; ties into B3. Selftest updated (expect counts
  1/1/4) and PASSING. With the corrected semantics, e4b's observed captions would PASS
  end-to-end (parse/dtype/thought/garbage all passed already).
- **GPU ordering bug (coordinator finding, instrumented):** the report's `cuda_device`
  showed the RTX 4090 despite `CUDA_VISIBLE_DEVICES=0` — CUDA's default enumeration is
  FASTEST_FIRST, not nvidia-smi/PCI order. `nvidia-smi`: index 0 = RTX 5090 @ PCI
  02:00.0 (32 GB), index 1 = RTX 4090 @ 04:00.0 (24 GB). Fix: launch with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`, under which CUDA index 0 maps to the **RTX 5090**.
  `cmd_run` now records device name/VRAM/order in every report and FAILS FAST (before
  load) when a bf16-pinned model (the 12B) sees < 30 GiB — the silent-4090 case would
  otherwise OOM mid-load. The e4b FAIL report on disk is superseded by these fixes and
  will be overwritten on relaunch.

## C-ter. 2026-08-07 amendment 2 — second probe run: budget mechanism resolved (A5/C1 CLOSED)

Second run: **e4b PASS end-to-end** (C-bis fixes validated). **gemma4-12b FAIL** on
exactly the flagged caveat: `image_token_delta=258` vs pinned 560 — `visual_token_budget`
was silently swallowed (composite `**kwargs`), the model ran at the image processor's
class default `max_soft_tokens=280` (square crop → 256 soft tokens + boi/eoi = 258).

**Verified mechanism (closes A5/C1):** the kwarg is **`max_soft_tokens`**
(`Gemma4UnifiedImageProcessorKwargs`; allowed {70,140,280,560,1120};
`transformers/models/gemma4_unified/image_processing_gemma4_unified.py`, class default at
~line 225). CPU test matrix: default → delta 258; `from_pretrained(max_soft_tokens=560)`
→ propagates to `proc.image_processor.max_soft_tokens=560`, delta **531**; direct
attribute set → 531; per-call kwarg → not reliable (None). 531 = 529 soft tokens
(23×23 merged grid — the budget is a CAP, not an exact count) + boi/eoi. Applied:
registry pins `{"max_soft_tokens": 560}`; the adapter force-sets pinned kwargs onto the
image processor post-load; the probe reads `pinned_budget` from the new key. Adapter-path
CPU check with the real registry entry: delta 531, inside the 420–840 gate.

**12B second fail — guard half (OPEN, re-probe pending):** the 12B answered exact-
ILLEGIBLE on `green_scene_guard` (clearly structured; junk/stress probes all fine) —
over-refusal at the starved 258-token budget is the plausible cause (coordinator's
hypothesis); the relaunch at 560 tests it. If the 12B still refuses the guard at 560,
that is a REAL guard-half failure for the primary leg → plan §7 fallback discussion
(`gemma4-e4b` remains the documented fallback), not a probe bug. e4b's PASS report
remains valid (it has no `processor_kwargs`; the adapter change is a no-op for it).

## D. State snapshot backing the above (2026-08-07)

- `outputs_v2_7b/`: embeddings/graphs/knn present; `gates/` = `validation/` only; `qc/`
  empty; no samples/images/atlas/vlm_characterization.
- Prefetch log: `v2_data/logs/vlm_prefetch.log` (gemma-4-12B + Molmo2 hashes above).
- HF cache: all four roster models present; e4b has two snapshots (B2).
- Env (per plan §3, re-verified 2026-08-05 by the plan itself, not re-checked here —
  no-install/no-GPU constraint): transformers 5.10.2 with `gemma4_unified` present;
  nightly cu128 torch. Launch-day §7 re-verification still applies.
