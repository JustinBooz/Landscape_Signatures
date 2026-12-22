# Biel field: subsequent training formulation

**Status: proposed design, not implemented or fitted (14 October 2026).** The user asks to formulate training toward a unified spatial, visual and conceptual representation of Biel, including its geography. Scope is the existing 15 km square. This is a new proposed learning stage, not a reinterpretation of completed v3 results or an integration of the national model. The formulation below specifies the scientific objective and recommended first implementation; numerical settings still need a bound execution recipe and measured local runtime.

## 1. Research objective

**Learn a geographically situated, compositional representation of Biel in which visible elements, their spatial relationships, recurring configurations and grounded linguistic concepts are jointly represented across observations and scales, while preserving distinctive observations and uncertainty.**

The research hypothesis is that some combinations of elements and relations recur across independent observations, organize geographically, and support descriptions and comparisons that matter to people. A continuous, mixed or weakly interpretable result is admissible. Discrete landscape types, positive design value and homogenization are not required outcomes.

This is the computational measurement component of the landscape-signatures programme. The broader construct concerns how configurations are attended to, recognized, remembered and made meaningful through experience and practice. Human evidence tests that connection. Text alignment supplies linguistic access; it does not establish human conceptual equivalence, affect or memory. Systematic generalization to new combinations is a separate test of a spatial grammar.

## 2. Meaning of unified

Use one learned hierarchy linking patches, content-bearing parts, directed relations, views and distributions of views. The same scene/configuration coordinates must support visual reconstruction, relational prediction, linguistic access and geographic prediction. Separate input routes and output heads are necessary because a word, a photograph and a location provide different amounts and kinds of information.

- A photograph identifies a particular observed configuration, with patch and relation evidence.
- A measured term or description identifies a set of compatible configurations; a word need not identify one scene or one point.
- A location identifies a distribution over possible observed configurations, including support and variation.
- A region summarizes these distributions at an explicit spatial scale, retaining mixtures and residuals.

Keep protected content and contextual arrangement accessible, as v3 demonstrated that their simple concatenation can degrade content readout. Unified does not require an identical metric for every query. It requires shared learned factors, connected evidence and demonstrated cross-modal predictions. The exact atom record and fine visual detail remain available even where the shared representation or vocabulary explains them poorly.

## 3. Starting evidence and missing audits

Reuse the selected full v3 checkpoint (`v2_data/biel_full_local_20261013_r2/fit/full_model.pt`, SHA256 `fcb413cecbf4c929a00a567ba0d6865435e10dd2b36573109c631bdf4004c622`), original native33/all64 teacher evidence, original partitions and the existing image-processing chain. Preserve all frozen sources and outputs.

Read-only audit for this formulation: the bound partition has finite `camera_e`/`camera_n` pairs for all178,684 training and41,421 validation observations. Their ranges span the existing15km footprint. These are recorded camera positions in EPSG:2056. This check establishes availability, not survey accuracy or the world coordinates of every visible object. No outer-test feature or outcome was read.

Available supervision includes sparse Biel atoms, DINO.txt-aligned visual features, per-part raw visual features, patch positions, qualified estimated depth/orientation/horizon and part relations. Existing DINO.txt features provide a language-compatible starting point. Their preservation is teacher distillation, not new independent semantic evidence.

Before implementation, inventory exact image-linked Biel captions, measured vocabulary, language, caption provenance and term support. Do not assume full caption coverage. Use only valid image identities and distinguish generated captions from independent human descriptions. Caption terms are image-level evidence unless their localization is established; do not assign every caption word to every patch. Audit capture/view/sequence identities and any existing correspondence receipts. Unknown capture independence stays unknown.

## 4. Recommended model

Start from the frozen v3 content and arrangement outputs. Add a trainable relational aggregation module over parts and their constituent patches, producing local relationship codes and a scene code `z_i`. Preserve the association between what an element is, where it appears and its relation to other elements. Qualified relations supervise prediction; their target labels are withheld on the paths that predict them.

The first implementation should use256 scene coordinates to match the existing scene code and limit new engineering. This is a capacity starting point, not a claim that Biel has256 concepts. Retain patch-level evidence beside the scene code. A capacity comparison is warranted if information-retention tests reveal a bottleneck; it is not a new architecture sweep by default.

Attach three jointly trained interfaces to this shared hierarchy:

1. **Visual and relational decoder:** recover held-out patch content, geometry and directed relationships from the appropriate local/scene codes. Scene-level reconstruction must use the shared scene code, with no patch-latent bypass.
2. **Language interface:** map the shared local and scene codes to the frozen DINO.txt semantic space, and project measured text embeddings into the compatible scene/configuration space. Preserve region-level evidence and allow several valid terms. The text route represents partial information; it must not erase features that words fail to describe.
3. **Geographic distribution head:** from the recorded position `x_i`, predict `p_phi(z | x_i)`, a multimodal distribution in those same scene coordinates. A small conditional mixture with constrained variances is the initial candidate. A single Gaussian is the required simpler comparator. Mixture components are density components, not automatically named landscape types.

The image route receives image-derived content/geometry and permitted physical camera information, **not GPS**. Coordinates enter the geographic head. During joint training the geographic and language terms also update the new shared aggregation/adapters, subject to retention constraints. This makes geography relevant to representation learning without letting the image encoder answer a visual question by reading its location.

Start with the original v3 weights frozen and train the new adapters/heads together. Limited arrangement-path fine-tuning is a subsequent, separately measured option if adapters demonstrably limit the target tasks. Keep the protected content path frozen initially. This reuses the expensive fit while allowing a genuinely new shared representation to learn.

## 5. Training tasks and objective

For observation `i`, let `Y_i` be the measured visual/spatial evidence, `x_i` its camera position, `m_i` its availability/reliability masks and `W_i` any verified paired text. The image encoder builds `z_i = E_theta(Y_i_visible, m_i)` without location or words.

The proposed objective is:

`L = lambda_vis L_visual + lambda_rel L_relations + lambda_geo L_geographic + lambda_lang L_language + lambda_repeat L_correspondence + L_retention`.

These are target families, not equal unnormalized scalar weights. Normalize by supported observations/targets and report each task separately. Weights are engineering trade-offs to be frozen after a development comparison; a lower summed loss alone cannot select a model. Geography or language gain must not silently purchase loss of visual detail or relational discrimination.

### Visual and relational terms

Retain v3 content preservation and masked content/position/geometry prediction with its reliability treatment. Add prediction of masked relationships from their constituent content/arrangement, and train scene-level reconstruction of measured relational structure. The shared scene code must explain combinations, not only marginal object/content counts.

Use existing unmodified targets where possible. Missing geometry/relations do not become negative examples. Keep attention as an auxiliary measured attribute distinct from geometry and from human gaze. Quantify residual reconstruction error by image, patch and relation; rare configurations stay in the record even if they are poorly compressed.

### Geographic term

`L_geographic = - sum_i w_i log p_phi(z_i | x_i)` on training observations, with equal total weight per verified capture group and normalized weights among that capture's views. Report image-weighted sensitivity; do not claim equal-area representation of the whole landscape from a road-biased corpus.

Learn the conditional distribution rather than penalizing all nearby scene-code differences. Two views from one position can depict different configurations; the distribution should represent both. Distant analogous configurations may remain close in scene space. A multiscale coordinate basis supplies candidate short- and long-range variation, with complexity selected on spatial development splits. Grid resolution in the display must not become the learned scientific scale.

A joint density loss can collapse or rescale the latent space. Bound the density variances, anchor the latent metric through fixed visual/relational targets and v3 retention, and test latent variance and decoder dependence explicitly. Include a diagnostic in which the geography loss cannot update the image route; any benefit of joint learning must exceed this separate-head baseline.

Field inference must distinguish a missing observation from a demonstrated absence. Show capture support, coverage gaps, boundaries and calibration. Geographic predictability describes association, not the causal determination of landscape by coordinates. Nearby/within-observed-territory prediction and prediction into withheld territories are different evaluation tasks.

### Language term

The immediately supported term distils the existing aligned visual target from the new shared codes at patch/part/scene levels. This preserves language access while new spatial and geographic learning occurs.

Where valid Biel image-caption pairs exist, add multi-positive image/text alignment using actual measured descriptions/terms. Retain language and provenance; handle repeated/overlapping descriptions as potential additional positives, not automatic negatives. An unmentioned term is not a verified absence. Caption membership supervision belongs at image level; localization requires region evidence or a separately tested multiple-instance mechanism.

Use geometry/relations for compositional meaning that a bag of nouns cannot express. Relational phrases become supervised language targets only when observed in paired text or explicitly independently annotated. Do not invent prompt templates or fabricated caption examples to fill this gap. Text-only access to a spatial relation is unvalidated until tested against its photographic support.

If independent paired language is too sparse, report that the first trained semantic connection is inherited DINO.txt alignment. Teacher-word agreement cannot certify a new conceptual field; retain unsupported concepts and unexplained visual dimensions explicitly.

### Cross-observation term

Use only established overlapping/corresponding image regions to encourage consistent shared content/relations across captures. Position alone is insufficient to establish that correspondence. Preserve viewpoint differences and legitimate temporal change. If correspondence is unavailable, omit this training term and mark the corresponding invariance claim unsupported; it must not delay the other well-defined tasks or be replaced by indiscriminate nearest-GPS positives.

### Retention and recurrence

The frozen v3 model and original teacher evidence supply retention targets. Restrict residual/detail paths so they cannot bypass the shared scene code on its required reconstruction tasks. Track whether new geographic/linguistic terms degrade content identity, arrangement discrimination, rare configurations or scene reconstruction.

Recurrence is learned through shared parameters explaining repeated element-relation configurations across observations. An interpretable sparse pattern readout may then describe those configurations using overlapping activations and residuals. Its dictionary size and support are measured; it is neither a forced partition into types nor a substitute for the shared training above. Report reproducibility across independent training groups before treating a pattern as stable.

## 6. Evidence that would establish progress

Use the existing train/validation identities, with group-safe development splits and all reference statistics fitted on their training side. Original validation has already informed v3 selection: subsequent development on it is not new confirmation. Likewise, an internal downstream holdout drawn from v3 training is not unseen to the frozen backbone. Audit dictionary/pretraining exposure before any claim of a fully unseen pipeline.

Keep the existing55,321-row outer test sealed during formulation, engineering and model selection. A final frozen evaluation is a separate execution step. User-supplied photos are valuable exploratory checks; they become a confirmatory test only under a prospectively fixed protocol.

| Question | Comparison and evidence |
| --- | --- |
| Does the representation encode relationships beyond content? | Same content/different arrangement and analogous relations/different content; content-only and geometry-only controls; realistic photographic contrasts alongside synthetic perturbations. |
| Does geography add information? | Conditional distribution scores and calibration versus an unconditional distribution and a spatial-kernel/nearest-location baseline; separate capture-held-out interpolation from contiguous-territory holdout. |
| Does joint learning help? | Frozen v3 with separately fitted heads versus new joint adapters; remove geography and remove language one at a time; matched training budget and identities. |
| Are spatially distinctive observations retained? | Rare-configuration retrieval/reconstruction and residuals, stratified by support, provider and capture; no evaluation solely on common views. |
| Are words grounded? | Held-out paired image/text retrieval, actual region evidence and blinded assessment; compare inherited DINO.txt alone; report vocabulary omissions and weak localization. |
| Are patterns reproducible and compositional? | Independent-group stability and held-out combinations, with original visual marginals controlled; recurrence alone does not prove a grammar. |
| Do results extend beyond acquisition artifacts? | Capture-disjoint and provider-conditional checks; unknown sequences reported separately; within-source coordinate/word reassignments as diagnostic controls. |
| Does it support the landscape-signatures construct? | Independent human similarity, recognition, attention and interpretation measurements; model-derived quantities remain explanatory candidates, not ground truth for human response. |

Report block/capture uncertainty and practical effects per task, not a single universal score. A failed component stays visible. No threshold for a successful conceptual/landscape signature follows from the present formulation.

## 7. Execution sequence and first deliverable

1. Bind the pilot-only observation/coordinate/capture inventory, language coverage and existing correspondence evidence. Preserve the original split and source hashes.
2. Build the new aggregation, shared language interface and geographic density head; certify target withholding, no GPS leakage into the image route, no shared-code bypass, stable density behavior, correct capture weights and exact recovery. Use synthetic known-answer fields with overlapping configurations, sharp boundaries and capture imbalance before interpreting real geography.
3. Run a bounded development fit through the shared memory gate, measuring actual local time, memory and I/O. Fit the frozen-v3 separate-head comparator on identical identities. Determine numeric loss scales and whether the candidate gains cross-modal information without unacceptable retention loss. Any sample used here is an engineering cohort, not the pilot population or a discovery eligibility limit.
4. Freeze the chosen implementation/settings and fit on all eligible training observations, with validation under the stated stopping rule. Report the actual resource projection before execution. No arbitrary wall-clock cap is inferred from this document.
5. Extend the local tool with a continuous chain: selected image part/relationship → shared configuration → other supported Biel observations → geographic distribution → measured terms, plus uncertainty and observation-specific differences.

The first complete trained deliverable must support three entry points into the same representation: a photograph, an in-footprint location and a supported linguistic query. Each must return the connected visual/spatial evidence; a geographic query returns a distribution, and a word query may return several configurations. All three paths need measured checks. Existing separate patch inspection remains available as a diagnostic.

No national model, new corpus harvest, teacher extraction, paid resource or paused geography service is required by this formulation. No fit has been started. The current design does not establish a runtime or adopt unspecified numerical settings.

## 8. Methodological precedents and limits

[CLIP (Radford et al., 2021)](https://proceedings.mlr.press/v139/radford21a.html) demonstrates learning transferable image-language associations from paired examples. [ImageBind (Girdhar et al., 2023)](https://arxiv.org/abs/2305.05665) demonstrates a common embedding across several modalities using image-paired evidence. [SatCLIP (Klemmer et al.)](https://arxiv.org/abs/2311.17179) learns location embeddings from satellite-image/coordinate pairs and evaluates geographic generalization. These support the feasibility of linking modalities; none validates this proposed Biel architecture, street-level geographic distribution, spatial grammar or human landscape meaning.

The distribution-valued geography, preservation of per-view detail, shared relational training and validation design above are recommendations for this research problem, not results copied from those papers. Historical v3 specification: [Addendum12](place_representation_experiment2_registration_20260930.md#addendum-12--recipe-v3-place_v3_20261012-registered-before-it-is-built-or-fitted-2026-10-12-1538-users-six-decisions-same-day). Research/evaluation context: [place representation contract](place_representation_contract_20260930.md) and [Biel retrieval contract](biel_retrieval_evaluation_contract_20260930.md); their old generation-specific numbers and outer-test instructions are not automatically carried into a new execution.
