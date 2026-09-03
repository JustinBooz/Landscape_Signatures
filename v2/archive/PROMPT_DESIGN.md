> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Stage-A Elicitation Prompt Design (v2)

**Date:** 2026-08-07
**Status:** PROPOSAL — nothing in this document is deployed. Final choice is made by the pre-registered ablation arm (§4), not by taste.
**Scope:** Stage-A description elicitation for the v2 VLM concept-derivation campaign (google/gemma-4-12B-it · Qwen/Qwen3.5-9B vision · allenai/Molmo2-O-7B) over the random spatial sample of the 16.6M-image corpus. Downstream consumers: linguistic-unit extraction → cross-model consensus → coverage estimation → test against 31 expert landscape indicators → geographic mapping/region naming.
**Inputs:** five research lanes (gemma4, qwen35, molmo2, bias-literature, elicitation-methods), synthesized below. Evidence marks are carried from the lanes: **VERIFIED** = source fetched and confirmed by the lane; **REPORTED** = from abstracts/secondary summaries only.

---

## 1. Verdict on the over-prompting hypothesis

**The hypothesis is substantially supported, with one honest split.** The burden of proof was placed on the long-prompt design, and no lane — across three model-specific investigations and two literature sweeps — found *any* published evidence that verbose, category-enumerating prompts improve description quality or concept yield. What the lanes found instead:

1. **All three models' official guidance models caption elicitation as a short, task-shaped sentence.** Gemma 4's docs recommend 1–2-sentence specific prompts and never an ontology list (VERIFIED, [Google vision docs](https://ai.google.dev/gemma/docs/capabilities/vision)); Qwen's canonical elicitation across all official cookbooks is the bare "Describe this image in detail." (REPORTED, [Qwen3-VL cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks); VERIFIED model-card usage); Molmo2's training elicitations are minimal templates ("Describe this image", "Write a long caption") with output density baked into the *data*, not the prompt (VERIFIED, Molmo2 tech report §3.2 + appendix). For Molmo2 specifically, an enumerated category prompt is **out-of-distribution** — its training prompts never enumerate content categories (VERIFIED, tech report), so the v1 prompt can only steer, not improve.
2. **Each of the v1 prompt's three framing defects is a documented contamination mechanism, not a hypothetical one.** (a) *Country naming*: presupposed content overrides visual evidence — HalluScope measures 25–85% accuracy collapse under presuppositional prompts, tested on Qwen-VL and Molmo families (VERIFIED, arXiv:2604.21911); leading framings feed measured sycophancy in Qwen-VL, and the 9B tier is the least robust (REPORTED, PENDULUM arXiv:2512.19350); VLMs carry activatable country-specific descriptive registers (REPORTED, arXiv:2604.16248, GIVL). (b) *Purpose statement* ("for a landscape typology study"): elaborate scaffolds manufacture apparent content that vanishes under neutral prompts (VERIFIED, Scaffold Effect, arXiv:2603.28387). (c) *Ontology enumeration*: patterns enumerated in instructions propagate into and dominate the collected data — the annotation-science result closest to our design (REPORTED, Parmar et al., EACL 2023, arXiv:2205.00415). For a pipeline whose entire premise is that concepts must EMERGE, (c) is disqualifying on its own: it pre-seeds the vocabulary we intend to derive, and it **overwrites list-order salience**, a validated signal in both humans and VLMs (REPORTED, Clarke et al. 2015; OpenReview 2026 intervention study), forcing template order instead.
3. **Model-specific verbosity evidence points the same way.** Long instruction blocks measurably degrade Gemma-4-12B-it instruction adherence (VERIFIED, google-deepmind/gemma#727 — pathology direction, threshold ~10k tokens); long exhaustive elicitation is the trigger surface for Qwen's canonical repetition-loop failure (REPORTED, Qwen3-VL#1611, ollama#10767); the exact-string "ILLEGIBLE" hatch misfires on Qwen because IFEval-91.5-grade literal compliance rides a strongly-trained, weakly-discriminating-at-9B abstain path (VERIFIED IFEval score; REPORTED VirtueBench) — an *observed* failure in our own v1 runs, now explained.
4. **The split — and it must be stated exactly.** The hypothesis bundles two claims. *Long prompts are harmful*: supported essentially unanimously. *Long captions are harmful*: supported **with qualification**. Groundedness genuinely degrades along the caption: hallucination probability rises with token position (REPORTED, LURE), attention detaches from image tokens as generation lengthens (REPORTED, OPERA), and hallucinations past ~token 192 evade standard QC (VERIFIED, arXiv:2412.15484). But part of the classic detail→hallucination association is a length-sensitive-metric artifact — >55% of CHAIR-flagged "hallucinations" in detailed captions were unjustified on manual inspection (VERIFIED, arXiv:2406.12663) — and Molmo2 emits dense ~200-word captions as its *trained default* regardless of prompt length (VERIFIED, PixMo lineage). So caption length is a measured knob, not an assumed harm.
5. **The one place the evidence pushes back: coverage.** Any single short pass under-covers — question-driven multi-round elicitation surfaced 53% more objects than a VLM's own single-pass caption (REPORTED, ChatCaptioner, arXiv:2303.06594), and hyper-detailed-captioning work shows minimal elicitation under-reports rarer scene content (REPORTED, DeCapBench, ImageInWords). The long v1 prompt does **not** fix this (enumerating six categories is not coverage; it is a different, biased under-coverage). Completeness is recovered *structurally* — cross-model consensus, many frames per location, saturation-curve coverage estimation, and an optional second labeled sweep pass — never through a single exhaustive instruction.

**Net:** long exhaustive prompts are unnecessary and actively harmful for unbiased concept derivation; the defensible v2 default is short, neutral, non-presuppositional elicitation with coverage engineered structurally, and the residual empirical questions (list vs prose primary instrument; hatch vs post-hoc filtering; caption-length knob) are exactly what the ablation arm (§4) decides. No published head-to-head exists on tag-style vs paragraph elicitation for downstream concept-induction stability (REPORTED gap, elicit lane) — so we run it ourselves rather than assume.

---

## 2. Evidence map (condensed, by lane)

### 2.1 gemma4 lane (google/gemma-4-12B-it)
- VERIFIED: official guidance = short task-shaped prompts; no ontology enumeration anywhere in docs/model card/tech report ([vision docs](https://ai.google.dev/gemma/docs/capabilities/vision), [model card](https://ai.google.dev/gemma/docs/core/model_card_4), [arXiv 2607.02770](https://arxiv.org/abs/2607.02770)).
- VERIFIED: image content **before** text (HF-card mandate — "place image content before the text"; the prompt-formatting docs example is text-first but non-normative — re-verified 2026-08-07); sampling T=1.0/top_p=0.95/top_k=64; visual token budget {70…1120}, "lower for captioning" but 560–1120 defensible for fine landscape detail; captioning in **non-thinking** mode, strip `<|channel>thought…` frames always ([prompt formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4), [HF card](https://huggingface.co/google/gemma-4-12B-it)).
- VERIFIED: long instruction blocks degrade 12B-it instruction adherence ([gemma#727](https://github.com/google-deepmind/gemma/issues/727)). REPORTED: family-level long-system-prompt fragility (ollama#15428, 26B).
- REPORTED: simple prompts caption well; observed hallucinated *location-name* transcriptions → a no-location rule is the one constraint with model-specific support (PyImageSearch review).
- No published prompt-verbosity→caption-quality study exists for this family: empirically open.

### 2.2 qwen35 lane (Qwen/Qwen3.5-9B vision)
- VERIFIED: canonical usage = image-first + one-line query, no system prompt ([model card](https://huggingface.co/Qwen/Qwen3.5-9B)). REPORTED: official caption elicitation everywhere = "Describe this image in detail." (cookbooks; prompt book requested, never provided — Qwen3-VL#1470).
- VERIFIED: non-thinking sampling T=0.7/top_p=0.8/top_k=20/presence_penalty=1.5 (there *because of* repetition loops); thinking is ON by default, disable ONLY via `chat_template_kwargs={"enable_thinking": false}`.
- VERIFIED: `enable_thinking:false` is IGNORED in several engine builds → reasoning eats max_tokens, `content` returns EMPTY = silent caption loss ([vllm#35574](https://github.com/vllm-project/vllm/issues/35574); REPORTED llama.cpp#20409, LM Studio#1990). **Probe-batch validation that captions are non-empty and think-free is mandatory before scale-up.** Single-turn stateless calls sidestep the multi-turn template contracts (VERIFIED/REPORTED, unsloth page, Qwen3#1826).
- VERIFIED: IFEval 91.5 → exact-string conditionals over-honored. REPORTED: family has high trained abstention with weak discrimination at 9B (VirtueBench) → explains v1's ILLEGIBLE-on-readable misfires. REPORTED: leading premises feed sycophancy, 9B least robust (PENDULUM).
- REPORTED: long exhaustive elicitation is the repetition-loop trigger surface (#1611, ollama#10767); more requested detail → more hallucination unless grounding rises with it (arXiv:2406.12663, 2607.19257).

### 2.3 molmo2 lane (allenai/Molmo2-O-7B)
- VERIFIED: PixMo dense-captioning lineage; ~196-word captions are the trained default, elicited in training by minimal prompts; output length is controlled by data-side length hints and style tags, **not** verbose instructions (tech report §3.2 + appendix; arXiv 2409.17146).
- VERIFIED: official HF examples are one-liners; "Describe this image in one sentence." works as a natural-language length down-regulator; AllenAI evals use greedy decoding; no prompt-length sensitivity study published.
- VERIFIED: ontology-enumerating instructions are out-of-distribution for this family — expect compliance/ordering artifacts, not better recall (tech report §3.2 + appendix).
- VERIFIED: native pointing — "Point to the X" → `<points coords="…">label</points>`, x,y normalized 0–1000, persistent per-object IDs (counting free); SOTA Point-Bench. **Unique asset: grounded presence verification of claimed concepts + patch-level localization for the Leg-C bridge**; the other two models cannot do this natively.
- REPORTED: English-only caption output regardless of prompt language; pointing-specialized checkpoints exist in the release collection.

### 2.4 bias lane (literature)
- Framing/presupposition: HalluScope 25–85% collapse incl. Qwen-VL + Molmo (VERIFIED, arXiv:2604.21911); MAD-Bench 9–50% under deceptive framing (REPORTED); VLM sycophancy ~40-pt swings (REPORTED); Scaffold Effect — neutral-prompt protocols recommended (VERIFIED, arXiv:2603.28387); instruction-pattern propagation into collected data (REPORTED, Parmar et al. EACL 2023); activatable geographic/cultural registers (REPORTED, arXiv:2604.16248, GIVL, arXiv:2406.11665).
- Verbosity/length: positional hallucination growth (REPORTED, LURE); attention detachment with length (REPORTED, OPERA); >~192-token content evades QC (VERIFIED, arXiv:2412.15484); EOS-decision impairment under exhaustive elicitation (REPORTED, ACL 2024); granularity beyond visual grounding → confabulation (VERIFIED, HallE-Control). Counter-evidence: CHAIR length-artifact — detail without hallucination achievable (VERIFIED, arXiv:2406.12663); short outputs under-cover (REPORTED, DeCapBench/ImageInWords/DOCCI). Input-side: degradation past ~500 tokens of partially-irrelevant instruction (REPORTED, ACL 2024 "Same Task, More Tokens").
- Method: POPE-style neutral probes as the canonical de-biasing move (REPORTED); prompt-variant variance reporting as standard practice (REPORTED, POSIX arXiv:2410.02185).

### 2.5 elicit lane (alternative elicitation designs)
- Free-listing = the established no-preseed instrument for domain vocabulary; Smith's S / Sutrop salience indices, now with bootstrap/Bayesian uncertainty (REPORTED, Smith 1993; Sutrop 2001; Major-Smith & Purzycki 2026).
- **Direct Swiss precedent:** Wartmann & Purves 2018 applied free-listing + Sutrop salience to landscape vocabulary at five Swiss sites — concrete features (Berg, Fluss, See, Wald) salient, abstract terms in the tail — the exact vocabulary structure this pipeline targets (REPORTED). A human baseline our VLM vocabulary can be compared against.
- No published study uses free-listing on VLMs-as-informants (REPORTED gap) — the design below is novel but the statistics transfer directly.
- List order is a valid salience channel in humans AND VLMs (REPORTED, Clarke et al. 2015; OpenReview 2026) — the v1 ontology destroys it: a concrete mechanism of active harm.
- The evaluation community itself decomposes long captions into atomic units to make them measurable (REPORTED, DCSCORE/DECAPBENCH; Davidsonian Scene Graph) — eliciting atomic units directly removes a lossy decomposition stage.
- Strict output schemas (JSON) degrade quality; loose formats degrade less → newline lists, no JSON (REPORTED, "Let Me Speak Freely?", EMNLP 2024).
- Lists under-express relational/configurational concepts ("village clustered around a church") → retain one open-caption channel (lane recommendation).
- Multi-round elicitation = coverage instrument, not emergence instrument (questions presuppose vocabulary); Molmo2 pointing = grounded presence gate (REPORTED, ChatCaptioner; DSG).

---

## 3. Candidate elicitation designs

Campaign contract for **all** designs: identical user-visible prompt text across all three models; image content **first**, then text (Gemma HF-card mandate — "place image content before the text"; the ai.google.dev prompt-formatting example is text-first but non-normative, re-verified 2026-08-07; Qwen safest constant order; Molmo2 inserts image tokens first by construction); **single-turn stateless** calls (sidesteps Qwen template contracts and Gemma multi-turn context loss); Gemma non-thinking with thought-tags stripped; Qwen `chat_template_kwargs={"enable_thinking": false}` + probe-batch validation of non-empty think-free output; Molmo2 greedy; per-model published sampler configs (§2.1–2.3), fixed for the whole campaign. No system prompt on any model (none of the three requires one for captioning; omitting it removes a cross-model degree of freedom). No country, no study purpose, no category ontology, no scene-type presupposition, no JSON.

**Escape hatch, all designs:** one trailing sentence with a single token, `UNREADABLE` (deliberately NOT v1's `ILLEGIBLE` — a new token cleanly separates v2 outputs from v1's contaminated misfire statistics). The condition is narrowed to total illegibility ("cannot make out anything") — v1's "readable but not an outdoor street-level scene" clause presupposed the scene type and is deleted; a neutral prompt naturally describes whatever is shown. The exact-string construct remains a known Qwen risk (§2.2 #8–9), so the ablation measures false-UNREADABLE rate and includes a no-hatch variant with post-hoc QC filtering as backstop (the repo already has probe-calibrated glitch/blank/composite detectors from the v1 QC layer — `graph_pipeline/qc_archetype_images.py` precedent).

### Design A — FREELIST (minimal free-listing; primary-instrument candidate)

Verbatim prompt text:

```
List the distinct things and qualities you can see in this image, one per line, in the order you notice them. If you cannot make out anything in the image, reply with only: UNREADABLE
```

- **Rationale:** direct transplant of the free-listing method (elicit lane); preserves order-of-mention salience; elicits the atomic units the analysis consumes; "qualities" admits character/condition terms bottom-up without naming any category; newline format, no JSON.
- **Downstream implications:**
  - *Linguistic-unit extraction:* near-free — lines ARE candidate units; remaining work is lemmatization, multiword-term handling, and embedding-based synonym collapse (existing MiniLM machinery from `pole_terms.py` transfers).
  - *Cross-model consensus:* list overlap after synonym collapse; Smith's S / Sutrop cognitive-salience index per concept per model, cross-model rank correlation — 40 years of ready statistics, plus the Wartmann & Purves 2018 Swiss human baseline for external comparison.
  - *Coverage estimation:* marginal-new-concept saturation curves over frames; **within-model** incidence-based richness (Chao2, quoted as a lower bound) + Chao–Jost sample coverage with frames as sampling units. Cross-model overlap is reported as descriptive consensus tiers only — the three models are NOT independent informants (shared training data violates the capture–recapture independence assumption; LITERATURE VERIFICATION V5), so no cross-model richness estimator is ever quoted.
  - *Risks:* under-expresses relational/configurational concepts (mitigated by Design B/C channel); Molmo2 may need the list format enforced more firmly (its default register is dense prose) — measured in the ablation, not patched by prompt inflation.

### Design B — OPEN (neutral open description)

Verbatim prompt text:

```
Describe what is visible in this image. If you cannot make out anything in the image, reply with only: UNREADABLE
```

- **Rationale:** the closest neutral form of all three models' own canonical elicitation; "visible" is minimal grounding pressure without presupposing any content class; captures relational/configurational structure lists cannot. Caption length floats to each model's trained default (Molmo2 ~200 words; Gemma/Qwen shorter) — length becomes a measured property, not an instruction.
- **Ablation-variant suffixes (verbatim, tested as factors in §4, not defaults):**
  - Length knob: `Describe what is visible in this image in detail.` (up-regulates Gemma/Qwen toward Molmo's density) and `Describe what is visible in this image in one or two sentences.` (down-regulates Molmo).
  - No-location rule (the one constraint with model-specific support — gemma lane #8): appended sentence `Do not state or guess where the image was taken.` Default is OFF with post-hoc NER stripping of toponyms, because any mention of location in the prompt is itself mild priming; the ablation decides.
- **Downstream implications:**
  - *Linguistic-unit extraction:* requires a decomposition stage — dependency-parse/DSG-style atomic proposition extraction from prose; lossier and costlier than A, but yields relational units A cannot.
  - *Cross-model consensus:* computed on extracted units; prose order still carries (weaker) salience signal.
  - *Coverage estimation:* same saturation logic on extracted units; positional grounding decay must be tracked (tail units past ~192 tokens are the least grounded and hardest to QC — VERIFIED, arXiv:2412.15484 — so unit weight by token position is available as an analysis-side control).

### Design C — HYBRID (open pass + separate labeled sweep channel)

Two stateless single-turn calls per frame; outputs stored as **distinct labeled channels** that are never merged into one corpus.

Pass 1 — channel `open` (feeds concept EMERGENCE): Design B text verbatim (or Design A, if A wins the primary-instrument comparison):

```
Describe what is visible in this image. If you cannot make out anything in the image, reply with only: UNREADABLE
```

Pass 2 — channel `sweep` (feeds COVERAGE ESTIMATION ONLY; never the emergence vocabulary), a fresh single-turn call carrying the image again plus the pass-1 text inline (`{PASS1_TEXT}` substituted verbatim):

```
Here is a description of this image:

"{PASS1_TEXT}"

List anything you can see in the image that this description does not mention, one item per line. If there is nothing to add, reply with only: NOTHING TO ADD
```

Optional Pass 3 — channel `ground` (Molmo2 ONLY; VERIFICATION, not emergence): for sampled (frame, concept) claims from any channel, verbatim `Point to the {CONCEPT}.` — parsed from `<points …>` tags (0–1000 normalized coords, HF parser). Grounded-presence rate is the hallucination gate; coordinates feed the patch-level Leg-C bridge.

- **Rationale:** ChatCaptioner-style second rounds surface ~53% more objects (REPORTED) — but the follow-up injects the pass-1 text as a prior, so it is quarantined to coverage estimation by construction. This resolves the coverage-vs-neutrality tension structurally instead of by prompt inflation.
- **Downstream implications:** doubles (with Pass 3, ~2.2×) per-frame cost; `open` alone defines the emerged vocabulary and consensus statistics; `sweep`'s marginal-new-unit rate is a per-frame coverage estimator (how much a single pass misses); `ground` gives a hallucination proxy no text-only metric provides. Channel labels are a hard schema contract in the caption store.

---

## 4. Prompt-ablation arm (decides the final design with data)

Pre-registered at `config/prompt_ablation_preregistration.yaml` (drafted 2026-08-07, alongside the existing prereg YAMLs; all verbatim prompt texts, constants, null spec, and the decision rule are pinned there). Nothing below runs without explicit go-ahead (standing no-heavy-jobs rule).

**Arms (final slate per AMENDMENT 2; prompt text exactly as in §3):**
| Arm | Prompt |
|---|---|
| Ø | empty prompt — each model's literal chat-template rendering with the image and no user text. Undocumented behavior for ALL three models (LITERATURE VERIFICATION V6): the rendering is captured verbatim + hashed per model at preflight, and the arm is hard-gated by a non-degenerate-output probe batch |
| A | FREELIST |
| B | OPEN |
| B-det | OPEN + "in detail" length knob (sits on Qwen's documented, unfixed repetition-loop surface — Qwen3-VL#1611; per-arm loop rate is named sub-metric 5b) |
| C | HYBRID (B + sweep pass; sweep analyzed as coverage channel only) |

Factors on the winner (second, cheaper round): ±UNREADABLE hatch (vs pure post-hoc QC filtering); ±no-location suffix; 2–3 semantically-equivalent neutral paraphrases (POSIX-style prompt-sensitivity variance — report, don't hide).

**Sample:** ~3,000 frames, spatially stratified random from the campaign sample frame (all sources/lens types proportionally), identical frame set across arms and models; plus a ~150-frame adversarial set (known corrupt/blank/black + off-domain: interiors, vehicle cockpits, close-ups) and a ~200-frame hand-audit subset. All 3 models × all 5 arms, fixed decode configs, single-turn. Rough scale: ~57k generations (+ ~2.5k Molmo2 pointing calls) — pilot-sized.

**Metrics (all pre-registered):**
1. **Concept coverage:** emerged-vocabulary size after unit extraction + synonym collapse; saturation slope (new concepts per 100 frames at N=3k); **within-model** Chao2 richness over frames (always quoted as a lower bound) + Chao–Jost incidence-based sample coverage Ĉ per arm × model, with first-order jackknife/ICE as heterogeneity sensitivity. NO cross-model capture–recapture (V5 — the models are not independent informants); cross-model overlap appears only as descriptive consensus tiers.
2. **Downstream stability (primary):** chance-adjusted split-half bootstrap stability. S_raw = mean Jaccard overlap of concept inventories derived from disjoint frame halves through the full extraction + collapse pipeline (200 bootstrap splits); S_chance = expected overlap of size-matched inventories drawn from the arm's pooled concept-frequency marginal (Monte Carlo); **S_norm = (S_raw − S_chance)/(1 − S_chance)** — the von-Luxburg triviality normalization: a small generic vocabulary has high chance overlap and is deflated, not rewarded (V1).
3. **Cross-model consensus (GATE):** geometric, per AMENDMENT 3 — consensus_rate = fraction of the arm's emerged concepts with ≥2-of-3 model support above the fixed-fixed permutation null (frame-level co-mention within the calibrated match radius; within-model image-label permutations of the actually-emitted unit-sets, preserving per-model per-image unit counts AND per-model term marginals, K=1000; acceptance above the null 95th percentile with BH-FDR q=0.05; uniform unit-identity resampling is prohibited — counts-only nulls are Type-I-unsafe, V3). 3-of-3 reported as the strongest tier; Smith's-S rank correlation across models reported descriptively. A hard gate, not a multiplied factor (V1/V4); UNREADABLE/empty outputs enter as missing data, never as absent-evidence.
4. **Prompt-echo / pre-seeding contamination (gate):** rate of v1 ontology head-terms ("land cover", "built form", "terrain", "relief", "infrastructure", "openness", "landscape character", "condition", "density") per caption; template-order correlation (does mention order track v1's category order or vary per image — order entropy). Measured against the STATIC v1-ontology wordlist (AMENDMENT 1) — no generation under the v1 prompt, ever.
5. **Boilerplate rate:** fraction of frames whose output shares an identical 5-gram with >1% of other same-model outputs; type-token ratio. Sub-metric 5b: **Qwen repetition-loop rate** per arm (any 5-gram repeated ≥5× within one output) — B-det sits on the documented loop surface (V6).
6. **Hallucination proxy (gate):** (a) Molmo2 pointing verification of ~500 sampled (frame, concept) claims per arm → grounded-presence %; (b) cross-model presence agreement per claim; (c) positional grounding decay (agreement by token-position tercile — LURE prediction); (d) invented-scene rate on the off-domain adversarial frames.
7. **Escape-hatch calibration:** false-UNREADABLE rate on the verified-readable set (target ≤1%); miss rate on the corrupt set; compared against post-hoc QC-detector filtering alone.
8. **Expert-indicator reachability (validity check, reported not optimized):** fraction of the 31 expert landscape indicators with ≥1 mapped emerged concept.
9. **Cost:** mean output tokens/frame/model; GPU-seconds per 1k frames; projected full-campaign wall-clock per arm.
10. **Consensus-space validation battery (verdict-qualifying — V2):** (a) second-embedder check — concepts re-derived under an architecturally distinct text embedder (gtr-t5-large, T5-encoder, vs the MiniLM primary); concept-survival fraction + arm-ranking stability reported; (b) match-radius calibration on ~200 human-judged unit pairs (100 equivalent / 100 close-negative) by balanced accuracy, with all verdicts re-computed at radius ±20%; (c) hubness diagnostic (skewness of k-occurrence N₁₀ over unit embeddings, always reported) with CSLS correction before region formation when skewness > 1.0; top-1% hub units flagged.

**Decision rule (pre-stated):** primary score = **chance-adjusted split-half stability S_norm** (metric 2) on the emergence channel only — a single component; stability and consensus are always reported separately, and their product is reported descriptively but decides nothing (margins on composites are contra-indicated — V4). **Hard gates** (failing any excludes the arm regardless of score): consensus_rate ≥ 0.9× the top arm's (metric 3); emerged-vocabulary size ≥ 0.5× the across-arm median (anti-degeneracy floor — stability alone is maximized by trivial vocabularies, V1); prompt-echo head-term rate ≤ 3× the FREELIST-arm base rate; grounded-presence not below the Ø arm's (one-sided 95% CI); false-UNREADABLE ≤ 1%. **Margins with uncertainty (CONSORT-style — V4):** all margin judgments use 95% stratified-bootstrap CIs over frames (B=1000) of the relative S_norm difference. Equivalence: arms whose CI lies entirely within ±5% of the top passing arm are equivalent — cheapest wins. Burden: a longer design (B-det, C) is adopted over the shortest passing arm only if the CI of its relative advantage lies entirely above +10%; likewise any instruction beats Ø (no instruction) only under the same criterion, else Ø wins (AMENDMENT 2). A CI straddling a margin resolves to the shorter/cheaper arm (the burden of proof is on length and cost). Margin rationale (pre-stated per CONSORT): 5% ≈ the split-half resampling noise floor at n=1,500-frame halves — differences inside it are not reliably estimable at pilot scale; 10% = the minimum stability gain judged worth doubling per-frame cost (C) or output length (B-det) at 16.6M-frame campaign scale. Engine-correctness preflight (Qwen non-empty/think-free probe batch; Gemma thought-tag stripping; Molmo template; Ø non-degenerate-output probe per model) is a hard precondition, not a metric.

---

## 5. Open questions and risks

- **Qwen silent-empty-caption bug** is the single largest operational risk (VERIFIED vllm#35574) — a template/engine issue, not a prompt issue; must be probe-validated per engine build.
- **Molmo2 list compliance** under Design A is unmeasured (dense prose is its trained register); if it pads lists into prose, unit extraction falls back to the Design-B path for that model — measured in the ablation.
- **Gemma 12B vs E4B are not prompt-equivalent** (encoder-free vs ViT front-ends, VERIFIED model card); this campaign pins 12B-it — do not swap variants mid-campaign without re-validating.
- **English-only output** (Molmo2 VERIFIED; others expected) — the emerged vocabulary is English; the Wartmann & Purves German-term baseline needs a translation layer before comparison.
- **No-location rule tension:** model-specific support for keeping it (Gemma location-name transcription hallucinations) vs priming-minimalism for dropping it (bias lane); resolved empirically in the factor round, with post-hoc NER toponym stripping as the invariant backstop.
- **Novelty — two labeled methods contributions:** (1) free-listing with VLMs as informants, including the Ø no-instruction arm (no published precedent, elicit lane + V6); (2) geometric cross-model concept consensus — embedding-space regions + marginal-preserving permutation null (novel assembly of precedented parts, V2/V3). Treat their statistics (Smith's S with bootstrap CIs; fixed-fixed nulls) as the tested, transferable part.

## 6. Sources

Lane evidence lists (gemma4 · qwen35 · molmo2 · bias · elicit) with all URLs are archived in the synthesis-session record; key primary sources: [Gemma 4 vision docs](https://ai.google.dev/gemma/docs/capabilities/vision) · [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4) · [gemma#727](https://github.com/google-deepmind/gemma/issues/727) · [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B) · [vllm#35574](https://github.com/vllm-project/vllm/issues/35574) · [Molmo2 tech report](https://www.datocms-assets.com/64837/1766008501-molmo2-tech-report.pdf) · [Molmo & PixMo](https://arxiv.org/abs/2409.17146) · HalluScope [arXiv:2604.21911](https://arxiv.org/html/2604.21911v1) · Scaffold Effect [arXiv:2603.28387](https://arxiv.org/pdf/2603.28387) · Parmar et al. [EACL 2023](https://aclanthology.org/2023.eacl-main.130/) · [arXiv:2406.12663](https://arxiv.org/abs/2406.12663) · [arXiv:2412.15484](https://arxiv.org/html/2412.15484v3) · LURE [ICLR 2024](https://openreview.net/forum?id=oZDJKTlOUe) · OPERA [arXiv:2311.17911](https://arxiv.org/html/2311.17911v2) · POSIX [arXiv:2410.02185](https://arxiv.org/pdf/2410.02185) · Wartmann & Purves 2018 [LUP](https://www.sciencedirect.com/science/article/pii/S0169204618300963) · Smith's S [Field Methods 1993](https://journals.sagepub.com/doi/10.1177/1525822X9300500301) · Sutrop 2001 [Field Methods](https://journals.sagepub.com/doi/10.1177/1525822X0101300303) · ChatCaptioner [arXiv:2303.06594](https://arxiv.org/abs/2303.06594) · DSG [ICLR 2024](https://arxiv.org/abs/2310.18235) · "Let Me Speak Freely?" [EMNLP 2024](https://arxiv.org/abs/2408.02442).

## AMENDMENTS (user rulings, 2026-08-07 evening)
1. **V1 prompt DELETED, permanently.** Not a candidate, not a control — removed from the
   code (CAPTION_PROMPT = None sentinel; any use fails loudly) and from the ablation slate.
   The contamination gate uses a STATIC wordlist of the v1 ontology terms instead of running
   the v1 prompt (no generation under the flawed instrument, ever).
2. **Final slate:** Ø (empty prompt — each model's literal chat-template rendering,
   registered verbatim per model) · A (free-list) · B (open) · B-det ("in detail" variant) ·
   C (hybrid two-pass). Decision rule unchanged, extended: any instruction must beat NO
   instruction by ≥10% relative on the primary metric or Ø wins.
3. **Concept requirements (user):** concepts must be PARSIMONIOUS and TRIANGULATED across
   all three models. Adopted direction: cross-model consensus computed GEOMETRICALLY in a
   joint text-embedding space — every model's output units embedded into one shared space;
   a concept = a compact region supported by ≥2 of 3 models above a permutation null
   (3-of-3 reported as the strongest tier); parsimony from the region granularity +
   coverage-saturation criterion, not from post-hoc pruning. This replaces string-match
   tiers as the consensus mechanism and is ALSO the ablation's cross-model agreement
   metric, so the prompt is selected under the same consensus definition the campaign uses.
   Patch-level and group-level concepts triangulate the same way (SAE atoms across
   backbones; group descriptions across models).

---

## LITERATURE VERIFICATION (2026-08-07)

Methods check of §4 + AMENDMENTS against published literature (three web-verification lanes:
stability/non-inferiority · embedding-consensus/null-design · coverage/model-docs). Marks
follow the document convention: **VERIFIED** = source fetched and read by the lane;
**REPORTED** = abstract/secondary only. This section verifies METHODS; it changes no design
text above — required changes are listed at the end.

### V1. Split-half/bootstrap stability as a selection criterion — SUPPORTED, with a verified degeneracy critique

- **Precedent is strong and nearly exact.** Greene, O'Callaghan & Cunningham 2014 (ECML/PKDD,
  [arXiv:1404.4606](https://arxiv.org/abs/1404.4606) — VERIFIED) select topic-model K by
  term-centric stability of the induced *term vocabulary* (top-weighted Average Jaccard across
  data resamples; "select … values for k based upon the highest mean agreement scores") — the
  same instrument as our split-half vocabulary-overlap score. The clustering-stability lineage
  (Ben-Hur/Elisseeff/Guyon 2002 PSB; Lange et al. 2004 Neural Computation — REPORTED) is
  surveyed in von Luxburg 2010, *Clustering Stability: An Overview*, FnT ML
  ([arXiv:1007.1075](https://arxiv.org/abs/1007.1075) — VERIFIED).
- **Verified critique: stability rewards coarse/trivial solutions.** Ben-David, von Luxburg &
  Pál 2006 (COLT, [PDF](https://www.tml.cs.uni-tuebingen.de/team/luxburg/publications/BenLuxPal06.pdf)
  — VERIFIED): "stability is … determined by the symmetries of the data which may be unrelated
  to clustering parameters"; von Luxburg 2010 (VERIFIED): too-small K is stable in
  non-symmetric data, and raw instability must be normalized against a triviality baseline
  before taking a minimum. Mapped to our rule: a degenerate prompt eliciting few generic
  concepts scores maximally on BOTH primary factors (stability AND cross-model consensus),
  and coverage — the anti-degeneracy term — is currently outside the decision rule. This is
  the one place the verified literature demands a change (REQUIRED CHANGE 1).
- **The product composite:** product and min are both canonical conjunctive aggregators of
  bounded [0,1] criteria (Bellman & Zadeh 1970, *Management Science*
  ([DOI](https://pubsonline.informs.org/doi/10.1287/mnsc.17.4.B141) — VERIFIED): decision =
  intersection of criteria via Min or "algebraic product"). Product is everywhere-sensitive to
  both factors (any degradation lowers the score); min is the strictly non-compensatory
  weakest-link choice. Both are defensible; **no published precedent exists for
  stability × cross-model-consensus specifically** — it is a novel composite and should be
  labeled as such, with both components always reported separately (see V4).

### V2. Geometric cross-model consensus in a joint embedding space — SUPPORTED as an assembly of precedented parts; validation battery demanded

- **Precedents.** BERTScore (Zhang et al., ICLR 2020,
  [arXiv:1904.09675](https://arxiv.org/abs/1904.09675) — VERIFIED) establishes embedding soft
  matching as the standard replacement for string overlap. SemDeDup (Abbas et al. 2023,
  [arXiv:2303.09540](https://arxiv.org/abs/2303.09540) — VERIFIED) defines semantic identity by
  a cosine radius ε in a frozen space, tunes ε on a sample, and ran a **second-embedder
  robustness check** (OpenAI vs LAION CLIP, "negligible impact"). Closest precedent to our
  exact use: Wullschleger et al. 2026 ([arXiv:2608.03529](https://arxiv.org/abs/2608.03529) —
  VERIFIED) compute **multi-annotator agreement over free-text annotations in embedding space**
  (soft Cohen's/Fleiss' κ; Hungarian matching for variable-count annotation sets).
- **Verified pitfalls.** (i) *Matcher priors:* embeddings carry cultural/ontological priors
  (Caliskan, Bryson & Narayanan, Science 2017 WEAT,
  [arXiv:1608.07187](https://arxiv.org/abs/1608.07187) — VERIFIED-abstract); BERTScore itself
  finds "no one configuration … clearly outperforms all others" and its baseline rescaling
  explicitly does NOT validate a threshold (VERIFIED) — so the consensus space must be shown
  robust to the embedder choice, not assumed. (ii) *Close negatives:* embedding measures "fail
  when close negatives are sampled" (Wullschleger et al., VERIFIED) — a compact region can merge
  similar-but-distinct concepts; NLI adjudication was their most robust equivalence judge.
  (iii) *Hubness:* high-dimensional neighbor counts are heavily skewed; hubs dominate neighbor
  lists (Radovanović, Nanopoulos & Ivanović, JMLR 2010,
  [PDF](https://www.jmlr.org/papers/v11/radovanovic10a.html) — VERIFIED) — hub terms would join
  many consensus regions spuriously. Standard correction: CSLS (Conneau et al. 2018,
  [arXiv:1710.04087](https://arxiv.org/abs/1710.04087) — VERIFIED) or local scaling.
- **Verdict:** defensible replacement for string matching, but only WITH the validation battery
  (REQUIRED CHANGE 3). MiniLM is a reasonable worker; concept identity must not depend on it alone.

### V3. ≥2-of-3 support above a permutation null — SUPPORTED; the null's required invariants are known

- **Precedents.** k-of-n agreement: Fleiss 1971 κ; Krippendorff's α (handles variable/missing
  units — REPORTED); consensus clustering (Monti et al. 2003; Strehl & Ghosh 2002 — REPORTED).
  Null construction: the ecological null-model lineage is directly on point — Gotelli 2000,
  *Ecology* 81:2606
  ([DOI](https://esajournals.onlinelibrary.wiley.com/doi/10.1890/0012-9658(2000)081%5B2606:NMAOSC%5D2.0.CO;2)
  — VERIFIED): "the three models that maintain fixed row sums are invulnerable to Type I
  errors"; fixed-fixed (SIM9) preserves both per-site counts and per-species frequencies.
  Mapping: images = sites, units = species, per model. **A null preserving only per-image unit
  counts while drawing unit identities uniformly is exactly the class Gotelli shows is
  Type-I-unsafe.** The defensible null permutes each model's *actually emitted* unit-sets
  across images — preserving per-model per-image counts AND per-model term/embedding marginals.
- **Verified-adjacent caveat.** Consensus/stability machinery can manufacture apparently stable
  structure on pure-null data (Şenbabaoğlu, Michailidis & Li 2014, Sci. Rep.
  ([DOI](https://www.nature.com/articles/srep06207) — REPORTED)) — the region-granularity and
  saturation criteria must themselves be calibrated on the null, not only the concept list.
- Chance correction must be per-model-marginal (Cohen-style, not pooled Fleiss-style —
  REPORTED): a model that says "trees" on every frame inflates chance co-occurrence.
  UNREADABLE/empty outputs should enter agreement as missing data (Krippendorff's α treatment).

### V4. Non-inferiority framing — PARTIAL; point-estimate-only margins contradict the verified core of NI methodology

- **The analogy is real but incomplete.** Canonical methodology: CONSORT NI/equivalence
  extension (Piaggio et al., JAMA 2012,
  [full text](https://jamanetwork.com/journals/jama/fullarticle/1487502) — VERIFIED): margins
  must be pre-specified **with rationale**, the relative-vs-absolute scale declared, and
  conclusions drawn from **confidence intervals relative to the margin** — never point
  estimates. Lakens 2017 (SPPS, [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/) —
  VERIFIED; TOST per Schuirmann 1987 — REPORTED) and Walker & Nowacki 2011 (JGIM,
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3019319/) — VERIFIED: ~80% of published NI
  reports fail to justify the margin; equivalence holds only if the CI lies within (−δ,+δ)).
  Our §4 rule pre-specifies margins (good) but compares POINT ESTIMATES of the primary score
  with no variability analysis and no stated margin rationale — as written it is a
  **descriptive cost tiebreak borrowing NI vocabulary**, not NI testing (REQUIRED CHANGE 2).
- **Margin on a composite:** the composite-endpoint literature (Cordoba et al. 2010, BMJ,
  [PubMed](https://pubmed.ncbi.nlm.nih.gov/20719825/) — VERIFIED-abstract; Freemantle et al.
  2003, JAMA — REPORTED) is uniformly critical of margins on composites and requires components
  reported separately; established practice would put the margin on ONE primary component
  (stability) with consensus as a gate — at minimum, both components must be reported alongside
  the product. Relative margins are allowed (CONSORT: declare the scale — VERIFIED), but no
  literature treats a relative margin on a [0,1]-bounded product; honest gap (OPEN RISK).

### V5. Chao-style richness/saturation over concept types — SUPPORTED within-model; the 3-models-as-independent-informants estimator is NOT

- **Precedents.** Vocabulary is a founding application of unseen-species estimation: Efron &
  Thisted 1976, *Biometrika* ("How many words did Shakespeare know?",
  [OUP](https://academic.oup.com/biomet/article-abstract/63/3/435/270845) —
  VERIFIED-abstract). Chao1/Chao2 are **lower bounds**, near-unbiased only under homogeneous
  detection of rare types (Gotelli, Chao & Colwell 2024, Encyclopedia of Biodiversity,
  [PDF](https://www.uvm.edu/~ngotelli/manuscriptpdfs/ChaoEncyclopediaChapter.PDF) — VERIFIED).
  Chao & Jost 2012, *Ecology* 93:2533 (coverage-based rarefaction,
  [PDF](https://www.davidzeleny.net/wiki/lib/exe/fetch.php/vegecol:materials:chao-jost2012_ecology.pdf)
  — VERIFIED) supplies an **adaptive coverage-based stopping rule** — a pre-registerable
  saturation criterion superior to an eyeballed slope. Free-listing sample-size rules
  (Weller & Romney 1988: 20–30 informants; Guest et al. 2006: saturation ≈12 interviews —
  both REPORTED) concern *human informant counts* and transfer to frames-as-lists only loosely.
- **The independence violation is real and directional.** Incidence estimators assume
  independent sampling units (VERIFIED, encyclopedia chapter); the multiple-systems-estimation
  literature shows positively dependent lists (the shared-training-data case) inflate overlap →
  **richness biased down, completeness biased up** (REPORTED, epidemiological MSE studies;
  Silverman et al. JASA 2019, [arXiv:1902.05156](https://arxiv.org/abs/1902.05156) — REPORTED,
  on 3-list identifiability requiring an assumed-zero three-way interaction). Chao2 with R=3
  sampling units is the extreme low end and seriously negatively biased (Chiu 2023, *MEE* —
  REPORTED). **Capture–recapture across the three models as "independent informants" (§3
  Design A downstream + §4 metric 1) contradicts the estimator's assumptions** (REQUIRED
  CHANGE 5).

### V6. The five arms vs model-specific published guidance — no outright contradiction; one contract flag

- **Ø (empty prompt) is undocumented for all three models** (VERIFIED: Gemma prompt-formatting
  docs + HF card; Qwen3.5-9B card; Molmo2 card + tech report — no image-only-turn usage
  anywhere; Gemma's shipped chat template needed a community fix for empty-content crashes,
  [HF discussion #35](https://huggingface.co/google/gemma-4-12B-it/discussions/35) —
  VERIFIED). Not a reason to drop the arm — but Ø must be registered as out-of-documentation
  for every model and hard-gated by the same non-degenerate probe batch as Qwen's think-free
  check (REQUIRED CHANGE 6).
- **B-det on Qwen sits on a documented, unfixed failure surface** — the repetition-loop issue
  ([Qwen3-VL#1611](https://github.com/QwenLM/Qwen3-VL/issues/1611) — VERIFIED, maintainers:
  raising repetition penalty is not an acceptable fix); presence_penalty=1.5 is the card's own
  mitigation. The ablation should track per-arm loop rate explicitly (fits under §4 metric 5
  boilerplate; make it a named sub-metric for Qwen).
- **Molmo2 length knobs predicted weak:** length is data-conditioned (length hints + style
  tags; VERIFIED, tech report) — "in detail"/"one or two sentences" are outside its trained
  caption-template distribution; consistent with §5's stated risk. Also: Molmo2 "greedy
  decoding" is documented only in eval context, not as user guidance (VERIFIED) — soften §2.3
  wording if quoted externally.
- **RESOLVED (2026-08-07) — Gemma image-first contract:** both sources re-fetched. The HF
  model card MANDATES image-before-text ("For optimal performance with multimodal inputs,
  place: Image content before the text in your prompt" — VERIFIED); the ai.google.dev
  prompt-formatting example (`"Describe this image: <|image|>"`) is text-first but carries
  no normative language (VERIFIED). The §3 image-first contract stands, with the HF card
  as its source; recorded in the pre-registration YAML.
- Abstention/exact-string: no official doc for any model; secondary evidence that VLM
  abstention is miscalibrated (MM-AQA, [arXiv:2604.14799](https://arxiv.org/html/2604.14799)
  — REPORTED) supports the existing false-UNREADABLE calibration metric as designed.

### REQUIRED CHANGES (literature-demanded; everything else above is confirmation or open risk)

**Status (2026-08-07): all six APPLIED — §3/§4 amended in place; constants, verbatim prompt
texts, null spec, and the decision rule are pinned in
`config/prompt_ablation_preregistration.yaml`; the change-6 Gemma ordering question is
resolved above (HF card mandates image-first).**

1. **Add a degeneracy guard to the §4 decision rule itself** (not just a reported metric): a
   hard gate on minimum emerged-vocabulary size / coverage floor, or triviality-normalized
   stability — both primary factors are maximized by a prompt eliciting few generic concepts
   (Ben-David et al. 2006; von Luxburg 2010, both VERIFIED).
2. **Put uncertainty under the margins or drop the NI language:** bootstrap CIs of the primary
   score (frames resampled) tested against the 5%/10% margins, plus a one-line justification
   of both margin values; and report the two components separately alongside the product,
   with the burden margin preferentially on ONE component (stability) and consensus as a gate
   (Piaggio 2012; Walker & Nowacki 2011; Cordoba 2010).
3. **Pre-register a consensus-space validation battery:** (a) second, architecturally distinct
   text embedder — report concept survival (SemDeDup precedent); (b) match-radius sweep +
   calibration against a small human-judged equivalence/close-negative pair set (BERTScore's
   rescaling is NOT a threshold validation); (c) hubness diagnostic (N_k skewness) with
   CSLS/local scaling before region formation.
4. **Fix the null's invariants:** permute each model's actually-emitted unit-sets across images
   (preserving per-model per-image unit counts AND per-model term marginals — fixed-fixed
   analogue, Gotelli 2000); never resample unit identities uniformly; calibrate the region
   granularity/saturation criteria on this null too (Şenbabaoğlu 2014).
5. **Demote cross-model capture–recapture from estimator to description:** keep Chao/coverage/
   saturation within-model over frames (fully precedented); do NOT quote a 3-informant Chao2
   richness estimate across models (independence violated, R=3 far below defensible incidence
   designs); report all richness numbers as lower bounds; prefer the Chao–Jost coverage-based
   stopping rule over an eyeballed saturation slope.
6. **Ø-arm and ordering hygiene:** register Ø's literal per-model template renderings as
   out-of-documentation behavior and hard-gate it with the non-degenerate probe batch; and
   re-verify the Gemma image-before-text contract against the current official prompt-formatting
   docs (their example is text-first) before freezing the campaign order.

### OPEN RISKS (flagged, no change demanded)

- The two labeled methods contributions — VLM free-listing (incl. Ø no-instruction
  elicitation) and geometric embedding-space consensus — lack published precedent; novel by
  design, not established instruments. (The product stability×consensus composite was demoted
  to a descriptive report by REQUIRED CHANGE 2; the primary score is single-component
  stability.)
- A *relative* margin on a [0,1]-bounded score has no direct literature treatment (the margin
  shrinks with the score's magnitude); an absolute band would be the conservative fallback.
- Embedding measures conflate close negatives (Wullschleger et al., VERIFIED) — NLI
  adjudication of borderline region merges is the literature's most robust upgrade if regions
  look over-merged.
- Qwen B-det repetition loops and Molmo2's data-conditioned length register are documented
  model-side risks the ablation will measure but cannot fix.

## ABLATION FINDING #1 — MOLMO2 FALSE-REFUSAL UNDER INSTRUCTION (2026-08-10, pre-scoring)

Measured on the full 3,127-frame ablation set, all five arms, all three models
(`prompt_ablation/captions/`). UNREADABLE rate per (arm, model):

| arm | gemma4 | qwen35 | molmo2 |
|---|---|---|---|
| Ø empty | 0.0% | 0.0% | **0.0%** |
| A freelist | 0.1% | 0.0% | **65.1%** |
| B open | 0.1% | 0.1% | **25.7%** |
| B-det open_detailed | 0.1% | 0.1% | **70.4%** (median output length: 1 word) |
| C hybrid (pass 1) | 0.1% | 0.1% | **25.7%** (identical to B — greedy determinism confirmed) |

**The refusals are provably FALSE, by the model's own behaviour on the same images:
803/803 (100%) of the frames Molmo2 refused under the B instruction were captioned
richly (≥20 words) by the SAME model on the SAME image in the Ø arm; likewise 2,202
frames under B-det.** Example: Ø → "a residential street scene… two-lane road with a
yellow center line…"; B → "UNREADABLE".

**Not an invocation bug:** identical code path, identical preflight-passed engine; the
response is prompt-GRADED (0% → 25.7% → 65.1% → 70.4%), which a wiring fault would not
produce; and the 18-image probe set passed — this failure mode is only visible at scale.
Mechanism (consistent with the §5 literature lanes): Molmo2's trained register is
unconditioned dense captioning; an appended instruction — especially one carrying an
abstention clause — is out-of-distribution and latches the abstention token.

**Consequences.** (i) This is the ablation's first result and it is direct evidence for
the over-prompting hypothesis in its strongest form: *the only arm where all three
instruments behave is the one with no instruction.* (ii) The registered
`false-UNREADABLE ≤ 1%` gate now needs its SCOPE stated — per (arm, model) cell or per
arm pooled across models — because the two readings give different winners for different
reasons. Registered decision pending (user); no scoring is run until it is fixed.
(iii) Molmo2's Ø-arm data is unaffected and fully usable.

## ABLATION FINDING #2 — THE MATCHER'S CEILING (2026-08-10, registered second-embedder battery)

The match radius was calibrated on 200 human-judged unit pairs (user, 2026-08-10;
102 equivalent / 98 not — a well-balanced judgment set). Result and the registered
architecturally-distinct second-embedder check, all evaluated on the SAME judgments:

| embedder | family | best radius | balanced accuracy |
|---|---|---|---|
| all-MiniLM-L6-v2 (registered primary) | BERT bi-encoder | 0.210 | **0.7246** |
| gtr-t5-large (registered 2nd battery) | T5 encoder | 0.190 | **0.7246** |
| multilingual-e5-large | XLM-R | 0.090 | 0.7216 |

**Three architecturally distinct embedding families converge on BA ≈ 0.72.** The ceiling is
therefore NOT a property of the chosen embedder — it is the ceiling of phrase-level cosine
similarity as a proxy for human concept-equivalence judgment. This corroborates the
LITERATURE VERIFICATION warning (V2/Yin et al.: cosine fails as a final judge) on our own
data, and it is why geometry was already demoted to proposer-and-badge in the Rodewald
linkage design (`v2/RODEWALD_LINKAGE_UPGRADE.md`).

**Consequences, stated rather than hidden.** (i) Absolute concept counts, coverage figures
and consensus rates carry matcher noise at this level and must be reported as
matcher-dependent. (ii) The ARM COMPARISON — the ablation's actual purpose — is unaffected
in rank: one identical matcher is applied to every arm, so its error is common-mode.
(iii) The second-embedder survival check registered in m10 is satisfied in the strongest
possible way (identical BA, near-identical implied radius), and the radius sweep's ±20%
band is comfortably inside the region where all three families agree. (iv) Any future
sharpening (cross-encoder / NLI adjudication) is a matcher upgrade, NOT a re-definition of
concepts — user declined NLI escalation for the Rodewald channel (U10) and the same
reasoning applies here.
