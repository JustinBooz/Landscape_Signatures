# Swiss national flow model: reuse and research objectives

Date: 2026-10-20  
Status: **SUPERSEDED DISCUSSION DRAFT,2026-10-20.** The user subsequently adopted the goal and authorized engineering/review followed by training. The authoritative consolidated plan is [Swiss national flow](swiss_national_flow_engineering_plan_20261020.md). This draft is preserved as design history, not the execution contract.  
Implementer: existing Claude “Georgraphic Predictor” session `960de786-4808-4374-a5e6-33e11e1074a4`  
Workflow: `/home/jubooz/landscape_signatures/v2_data/geographic_predictor_engineering_20261020/`

## User direction

The user wants the Swiss national flow model to build on the expensive completed work, become more detailed and accurate, and provide a substantive research instrument beyond the initial PLONK experiments. Treat the single-descriptor flow prototype as a starting control, not the full intended design.

This addendum supplements the preserved [original engineering plan](geographic_predictor_engineering_plan_20261020.md) and [PLONK amendment](geographic_predictor_plonk_amendment_20261020.md). It refines the condition supplied to the geographic model and the questions its evaluation must answer. It does not discard current implementation or authorize a new national representation fit, corpus extraction, paid compute, pre-emption of occupied GPUs or live promotion.

## Proposed conditioning structure

The provisional candidate is a conditional geographic flow with separate, modest input adapters for:

1. **Global appearance:** raw pre-axis DINO descriptors. Assess native DINOv3-7B (4,096 dimensions) as a substantive input candidate, rather than automatically relegating it to an offline teacher. ViT-L (1,024 dimensions) is the already compatible lower-cost comparison. "Raw" here means before our dictionary/axis reduction, not necessarily before L2 normalization; exact archive normalization and preprocessing stay bound.
2. **Landscape content:** the frozen national model's original content coordinates for that same photograph.
3. **Landscape configuration:** its original configuration coordinates, kept distinguishable from content.

Fuse these image-derived inputs to condition one geographic model. The native global descriptor may retain geographic cues omitted by the landscape basis; the landscape branches supply structured regional information that a pooled global descriptor may not preserve. Both are hypotheses to test. Their inputs are not statistically independent. Learn any normalization, dimension reduction or adapter only on the permitted fit population. Keep parameter counts and training/serving costs explicit. Start with a simple fusion mechanism; attention, region-specific experts or a cascade are not required merely because more inputs exist.

Original content/configuration coordinates must use the published inverse rotation and centering convention; slicing the rotated 2,112 scores is incorrect. The model's 2,048 content and 64 configuration dimensions describe the frozen representation, not a claim that every coordinate is geographically useful. Preserve their distinct numerical scales and report normalization choices.

An unseen photograph already has a path to the national visual profile in `scripts/landscape_index/unseen.py`. Reuse common visual encoding wherever exact output/preprocessing compatibility is established. The measured global-descriptor parity does not automatically certify the sparse-code/profile path; validate the added channels across original photos, sources and support levels. Never supply a capture-mean bank profile in place of a missing per-photo measurement.

The geographic head is a new consumer of the existing landscape representation. It must not alter the frozen axes, photographs' pattern memberships, measured vocabulary or observed atlas counts.

## Reuse ledger

Create `SWISS_REUSE_DESIGN.json` with an accompanying explanation. For each asset bind its exact generation, identity joins, population, missingness, prior exposure, cost and one of these roles: deployable image-derived input, training-only teacher, explanatory evidence, evaluation metadata, or unavailable/inapplicable.

| Existing work | Proposed use and qualification |
|---|---|
| Compatible global ViT-L/DINO.txt descriptors | Appearance input and retrieval comparison; use exact weights, pooling and preprocessing. |
| Per-photo national score tiles | Content/configuration inputs derived through the registered transform, aligned by image identity. Source population: `/media/jubooz/EXTERNAL_2/national_image_structure_20261014/`. |
| Frozen regional tokens, sparse atoms and retained-support records | Source of the landscape profiles and possible later compact regional summary. Keep image positions and missing support explicit. Measure incremental value and query cost before adding another regional encoder. |
| Measured axis terms and discovered pattern combinations | Link predictions to existing photographic evidence and observed distributions. Combinations derived from the same scores are not independent evidence, and their selected geographic frequencies must not leak query locations into the predictor. |
| Dense coordinates, repeated captures and acquisition metadata | Training labels, geographic coverage, dependence-aware weighting, splitting and robustness evaluation. They are not covert query inputs. |
| Native DINOv3-7B global archive | A primary raw-feature candidate, with trainable conditioning adapter and the same geographic head. Stored feature training avoids corpus re-encoding. Direct unseen-photo deployment requires a separately measured 7B encoding path; no local feasibility or accuracy ranking is established by archive availability alone. |
| AIM/V-JEPA2 and other backbone archives | Possible later complementary inputs or teachers only if the core DINO/landscape comparison exposes a justified need. Do not initiate an all-backbone sweep. |
| Prior local-extension, reconstruction and stability work | Characterize where the representation has evidence or limitations. Incomplete development findings are not final claims and are not a reason to restart the paused local-axis campaign. |

“Use all the expensive work” means account for and reuse its useful information. It does not mean concatenate every artifact, treat dependent measurements as independent, or add computational cost without evidence.

## Finite input comparison

The proposed initial input comparison, to be reconciled with existing work before any new registration or handoff, is:

- the ViT-L global flow already being engineered;
- native DINOv3-7B global flow;
- the national per-photo landscape profile alone;
- native DINOv3-7B plus separately adapted content and configuration.

Use common permitted training and evaluation identities, comparable head capacity, the same declared training/stopping policy and the same point/probability evaluation. State added adapter capacity so a larger network is not silently mistaken for an input effect. Reuse the initial single-descriptor flow fit and caches where the identities and protocol match. The matched simple density baseline from the preceding amendment remains the architecture control; this is not a full cross-product of every head and every input. If the fusion adds value, a subsequent small predefined content/configuration omission comparison can identify that gain more precisely.

Do not decide that the 7B route is unusable merely because the current web service has a 20 GiB limit. Distinguish an operational limit of today's service from a fundamental local-machine limit. Measure faithful single-photo encoding under available local hardware when authorized and unoccupied. If direct 7B encoding is too slow or memory-intensive, compare a ViT-L-based student against the 7B teacher's actual geographic benefit. Distillation is a possible later remedy, not guaranteed recovery of information absent from the smaller features and not an automatic extra training campaign.

Register this finite comparison before its outcomes, including actual input availability, per-fit resource limits and cumulative costs. Representative timing must itself fit a declared small allowance. If the added profile path exceeds the engineering allowance, present measured cost and a concrete reduced pilot or staged plan rather than silently omitting it or launching a large job. No GPU eviction or new extraction follows from this instruction.

Use the relevant acquisition-independent and buffered-territory regimes from the original plan. Audit the national representation's own fitting and geography exposure as well as the new head's labels. If a held-out territory contributed to the frozen representation, describe that result as generalization of the new geographic head under a fixed, previously exposed representation; do not claim the complete pipeline never saw that territory. Preserve protected tests instead of refitting the representation to manufacture a stronger claim.

## What the instrument should let us learn

The comparison should establish, at the scope its data support:

- whether landscape content/configuration adds predictive information or a useful inductive bias beyond the global descriptor;
- whether any gain survives different acquisitions, sources and held-out territories;
- which photographs support narrow location estimates, and which genuinely retain several plausible regions;
- whether increased detail improves error and calibrated coverage at useful region areas, rather than merely sharpening the map;
- how much improvement comes from a learned national relationship versus nearby reference imagery and sampling density.

Use acquisition-balanced training/evaluation and inspect geographic sampling density. Distinguish an estimate for the sampled photographic population from uniform land-area coverage. Predeclare the target weighting and any sensitivity; do not select a convenient geographic prior after seeing results.

Compare input channels through the matched refits above. Optional within-image occlusion or channel removal is a model-sensitivity diagnostic, not causal attribution or verified landscape semantics. Labels remain measured terms with provenance. The distribution of predicted locations and the observed distribution of a landscape pattern stay separate.

## Detail and computational scaling

Predict continuous locations and preserve geographically distinct alternatives. Evaluate errors and regional coverage across useful distances; choose display tessellation separately. More map cells, more samples, more solver steps or a narrower distribution do not by themselves establish finer geographic accuracy. Numerical map resolution must expose insufficient sample support and boundary integration error.

Engineering subsets are for correctness, timings and an initial scientific comparison. They are not a permanent ceiling on the intended Swiss model. The production plan must specify how to use the full eligible national training population, with protected partitions excluded: sequential reusable feature-cache preparation, bounded minibatch training, resumable state, finite stopping and cumulative cost. It must also identify the evidence needed to justify larger data or capacity, rather than grow either automatically.

The first scaling decision concerns additional eligible training examples and the demonstrated usefulness of input channels, not another corpus encoding or an arbitrary new latent-model campaign. Retain multiple views as individual-photo examples while respecting capture/acquisition dependence. Include profile extraction, feature I/O, training, sampling, uncertainty construction and application latency in the end-to-end forecast.

## Delivery and review

Bind this addendum in `SWISS_REUSE_ACK.json` and in the next immutable ready generation. Include the reuse ledger, versioned finite comparison registration, measurements or evidenced obstacles, and the updated production execution plan. Do not rewrite the already acknowledged PLONK amendment or prior registrations.

Independent review will check that the Swiss model actually assesses the existing landscape measurements, that information and exposure are correctly attributed, and that the intended national scaling is concrete and locally costed. A gain is an empirical result, not a requirement for accepting sound engineering. The new user direction raises the design objective; it does not turn unfinished work into a validated finding.
