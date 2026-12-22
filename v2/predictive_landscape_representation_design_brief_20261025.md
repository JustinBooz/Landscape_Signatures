# Learning landscape signatures through prediction

**Design brief · 25 October 2026 · Revised after Claude’s review · Proposal for research and engineering discussion**

Learn a representation of a setting by predicting an independently recorded encounter with it. Begin with the visual organization already present in DINO features and the spatial evidence assembled for Biel. A small shared model should combine observations into a compact setting state, then predict the configuration visible in another capture. Repeated observations supply the evidence for testing what carries across viewpoint, acquisition conditions and time.

**Decisive question: what information about a setting can a compact representation carry from one encounter to another, beyond general scene appearance and acquisition conventions?**

Independent captures are the principal experiment. Completing another direction of the same panorama is a useful, bounded mechanism check; it cannot establish persistence across visits and need not delay the main experiment. This revision defines the proposed direction and data strategy. It does not register or launch a training campaign.

## 1. Research ambition

The theoretical landscape signature is the patterned subset of landscape structure selected by attention, stabilized through repeated experience, and made socially meaningful through memory, use and practice. The computational ambition is to represent the visual and spatial organization through which a setting becomes recognizable and intelligible across encounters.

Two statements organize the proposal:

> Given what has been encountered in a place, predict what could be encountered from another position, at another scale, or at a later time.

> The landscape signature would then be the information about a setting that the model must retain to predict its possible encounters.

For the main experiment, an encounter is an independently recorded observation of a setting. Several crops of one panorama are several views of one acquisition event. They provide spatial evidence, but not repeated experience in the temporal sense.

“Must retain” becomes an empirical question about compression: what prediction deteriorates when the setting representation’s capacity is reduced or particular context information is removed? This does not identify a unique minimal code. The computational candidate is **the organization of information that remains useful across independently recorded encounters**. Its correspondence with human attention, recognition, memory and use requires separate evidence.

Persistence does not mean that a place never changes. A tree’s seasonal cycle, a new building and a changing public use can all belong to its history. The aim is to investigate what recurs, what changes and what cannot be predicted from the available encounter, rather than designate every difference as noise.

## 2. Build on the existing evidence

DINO features already encode contextual visual organization. DINOv3 combines image-level self-distillation, patch-level latent reconstruction and Gram anchoring; original DINO demonstrated emergent segmentation information without segmentation supervision. This motivates reusing learned visual structure, without claiming that the backbone contains an explicit spatial grammar. [DINOv3](https://arxiv.org/html/2508.10104v1), [DINO](https://arxiv.org/abs/2104.14294)

| Existing foundation | Consequence for this proposal |
|---|---|
| National content/configuration instrument and Biel arrangement controls | Within-image organization already adds measurable information. The open question is what a representation carries across encounters. |
| Biel visual regions, attention, depth, normals and attribute decoder | Reuse the observations and queryable prediction interface. Depth and attention must demonstrate incremental value on the new task. |
| Completed shared/campaign field | Held-out-campaign prediction has already improved under its registered comparison. Reuse its overlap inventory and acquisition controls; the new contribution would be an observation-conditioned setting state. |
| Completed joint-field comparison | Joint training did not establish incremental benefit over the frozen adapter. A different objective needs a direct comparison against frozen features and existing models. |

Accepted evidence remains in [RESULTS](RESULTS.md), including the [shared/campaign comparison](RESULTS.md#2026-10-20--biel-sharedcampaign-extension-production-run-complete-and-verified-frozen-rule-accepted). Architecture and measurement references: [v3 model](../graph_pipeline/attention_lane/place_model/eval3/model3.py), [shared/campaign recipe](biel_field_shared_campaign_recipe_20261020.md), [joint recipe](biel_joint_field_recipe_20261021.md). These precedents do not establish human meaning or a consistent physical field.

## 3. Representation and training objective

Let C contain the context capture’s frozen visual features, image positions, support and qualified camera information. A shared encoder infers a compact setting state Z. A decoder uses Z and a query q to predict the withheld capture’s feature configuration Y:

```text
Independent capture A → context encoder → compact setting state Z
                                                 ↓ + query for capture B
                                   predicted configuration of capture B
```

Formally, `Z = Eφ(C_A)` and `Ŷ_B = Dθ(Z, q_B)`. Initially train with a fixed-feature prediction loss. Neither the encoder nor a bypass to the decoder sees B’s features, its sibling crops, or aggregates containing them. All observation content must pass through Z. Capture, campaign and place IDs are bookkeeping, never learned lookup codes. Begin with relative camera queries; absolute geographic coordinates are unnecessary for the main comparison.

The query describes a qualified relative viewing direction, target image positions and field of view. Translation enters when supported by reliable pose. Camera conditions must be available under the intended use, with the same information supplied to every comparator. Target-image-derived correspondence is evaluation or registration evidence, not a hidden route for target appearance into the predictor. Known provider or elapsed-time conditioning is an explicit comparison, not an assumed separation of acquisition effects and landscape change.

Compare three prespecified latent capacities and one generous reference, with controlled decoder capacity and training effort. Record prediction loss, configuration fidelity and errors on uncommon structures as capacity changes. A smaller code can discard useful detail as well as nuisance; compression alone does not certify meaning. Do not impose separate persistent/transient branches before the data show that such a division is useful and identifiable.

## 4. Principal experiment: predict an independent encounter

**Use one capture of a setting as context and predict a view recorded in another capture.** Extend to several context visits where available, always withholding the entire target capture. Begin with corresponding viewing directions and small, qualified camera displacements. Retain a separate stratum for non-overlapping views: reproducing a previously visible facade across dates and predicting unseen surroundings are different achievements.

The observation design should support the following comparisons:

| Capture relationship | What the comparison can establish |
|---|---|
| Same provider, different dates | Transfer across visits with less variation in the acquisition system. |
| Different providers, similar dates | Transfer across acquisition systems with less temporal separation. |
| Different providers and dates | Combined transfer; source and time effects are not separately identifiable from that pair alone. |
| Several dates/providers at selected settings | Whether recurrence survives more than one particular pairing, and where it breaks down. |

A fully crossed dataset everywhere is unnecessary. Seek a connected subset of settings and campaigns with these comparisons represented. More crops or more consecutive frames from one drive cannot substitute for independent visits. Pair on physical setting and visibility, not merely matching coordinates or similar embeddings. Camera proximity proposes a match; photographs, pose and visible support qualify it.

Separate two evaluation regimes: new captures of represented settings, and settings excluded from model fitting. Construct versioned development groups around matched settings and acquisition campaigns without changing existing protected partitions or reading the sealed outer test. If an existing split divides a matched setting, exclude the necessary fitting observations or omit that pair from the unseen-setting comparison; do not relabel it as independent transfer.

Bidirectional A→B and B→A training can test correspondence across dates. Calling an experiment forecasting requires earlier-only context and a temporal holdout. Cross-year predictability by itself neither identifies a permanent latent factor nor demonstrates forecasting of genuine change.

## 5. Data strategy: recover repeats, then acquire the gaps

**Additional panoramas are an appropriate way to supply the missing observations.** The useful unit is an independently recorded visit to a selected setting. Prioritize coverage of the comparisons above over undirected growth in image count.

The September 30 Biel generation deliberately admitted only Apple’s 2021 captures. The existing acquisition inventory also contains 2025/2026 candidates, and some excluded later crops remain on disk. Thus the old correspondence audit’s small number of established pairs is not a census of available recaptures. The [new metadata feasibility record](RESULTS.md#2026-10-25--biel-apple-repeat-capture-metadata-feasibility) distinguishes proximity candidates, unique earlier anchors and cached crops. None is yet a qualified temporal training pair, and teacher-feature availability for excluded images is unestablished.

Use the cached later Apple crops to inspect a bounded set of candidate matches. Then target missing visits around existing 2021 anchors. For this new experiment, later-year Apple imagery would enter a separately versioned dataset; the original 2021 generation remains intact. Include both recurring configurations and genuine changes, recording failures and exclusions instead of selecting only easy, unchanged matches.

Add other providers where they supply missing source/date comparisons. The repository already has Google historical-candidate and exact-panorama recovery workflows, alongside checkpointed Biel acquisition tooling. Mapillary supports date and panorama filters, and its comparison interface uses position and heading to identify candidate repeat views. These establish discovery routes, not guaranteed Biel coverage or qualified training access. [Mapillary SDK](https://mapillary.github.io/mapillary-python-sdk/docs/mapillary/mapillary.interface/), [repeat-view comparison](https://help.mapillary.com/hc/en-us/articles/115001778685-Mapillary-Time-Travel-feature-view-changing-scenes-over-time)

Freeze the setting/campaign grouping before teacher extraction and fitting. Query positions are chosen independently of target content. Target-derived exterior, availability and overlap masks select scored cells only; they do not enter the predictor or select its queries. Retain camera provenance, date precision, provider, original panorama identity and crop transforms. Do not infer a sequence identity from proximity alone.

## 6. Comparisons that distinguish the mechanisms

| Comparator or intervention | Purpose |
|---|---|
| Query/acquisition prior without scene context | Measure prediction from camera conventions and source alone. |
| Pooled visual context | Measure what scene content supplies without retained spatial arrangement. |
| Positioned context through compact Z | Test the additional value of organized observations. |
| Non-learned continuation/copy reference | Test whether simple continuation or reuse of visible context explains the learned advantage. Use qualified geometry only, with the prior for unsupported cells. |
| Wrong-place context matched on content and acquisition conditions | Test dependence on this setting rather than generic street or provider appearance. |
| Reassigned context directions/positions | Test dependence on correct relationships while preserving context content and membership. |

For within-panorama diagnostics, score adjacent and opposing-only context separately with matched context counts. Include edge-copy prediction and overlap-excluded scoring derived from crop geometry. Opposing views usually provide less shared information: a vanished margin there is not, by itself, proof that the model learned only edge continuation. Interpret it together with the copy reference, overlap and wrong-place controls.

For independent captures, distinguish surfaces visible in both visits from target content not visible in context. Simple correspondence is a useful baseline for the former; the latter tests broader predictive organization. Include camera displacement, time gap, source pairing and real change in the error breakdowns. Never use target appearance to improve a baseline’s alignment without explicitly classifying it as a privileged diagnostic.

Depth/normals and attention/graph measurements are subsequent controlled additions. Existing null increments justify testing them selectively; they do not settle their usefulness for this different objective. A conditional flow decoder is similarly optional, warranted by evidence that several plausible outcomes matter.

## 7. Primary outcome and interpretation

**Prediction of spatial configuration is central; overall feature reconstruction is a companion outcome.** The initial decoder predicts the existing frozen DINO.txt-aligned cell features. Use Euclidean error between predicted and observed 2 × 2 band configurations as the primary score: the [existing measurement](../graph_pipeline/attention_lane/biel_field/targets.py) concatenates the four means of unit cell features, and the point prediction’s energy score is this distance. This measures content and arrangement together, not isolated configuration. Report pooled-content and within-view centered band errors separately; require evidence from the correct-arrangement intervention before claiming an arrangement contribution. Score detailed feature fidelity alongside these, with a prespecified non-degradation tolerance, so a narrow configuration gain cannot silently discard the rest of the observation.

Reuse the band operator, not the existing target-exterior-selected query sampler: query the predictor at positions fixed independently of target content, then apply the scoring mask to both predicted and observed features. Before fitting, verify this interface and the handling of empty bands. The current Biel band measurement and the national sparse-atom configuration instrument are not interchangeable; sampled Q64 tokens are not a regular 8 × 8 grid. The primary measure is deliberately coarse, so inspect finer configuration errors and photographed successes/failures without treating those secondary outcomes as alternative selection criteria. A native-feature comparison requires matched available targets and does not silently substitute for this aligned-feature endpoint.

The main comparison is the spatial model against pooled context, with the prior and copy references also reported. A useful finding requires improvement across independent encounters, evidence that the correct setting and arrangement contribute, and retention of content. Predefine the comparison rule and practical effect tolerance. Estimate paired uncertainty over settings and acquisition campaigns; do not count patches, sibling crops or repeated pair combinations as independent observations. Inventory size alone is not a power analysis.

Interpret outcomes proportionately:

- A within-panorama gain establishes a working directional mechanism and motivates the independent-capture comparison.
- An independent-capture gain supports a computational candidate for information carried across encounters. Transfer to excluded settings strengthens the case for a shared representation.
- A pooled or copy baseline that performs similarly argues for a simpler mechanism or a more discriminating task before increasing model size.
- A failure does not establish that spatial organization is absent; it locates a limitation in this task, data, representation or model.

A probabilistic extension must improve a proper predictive score and calibration on the same fixed targets. Best-of-many predictions cannot establish uncertainty quality. Human recognition, similarity and significance remain subsequent empirical tests.

## 8. From encounters to a spatial field

A queryable setting state can precede complete 3D reconstruction. A physically consistent field additionally needs reliable relative poses, reconciled depth/scale, visibility and shared-surface correspondence. Preserve region extent and measurement uncertainty. The [existing correspondence code](../graph_pipeline/attention_lane/place_model/eval2/correspondence.py) is a starting point, with joint methods such as [VGGT](https://arxiv.org/abs/2503.11651) possible comparators.

Same-position repeat captures test recurrence across visits; translated views test organization across camera positions. Four fixed headings establish only sampled directional prediction. Continuous angles require their own held-out queries. Physical-scale prediction requires observed extents and resolutions, and temporal dynamics require a time-aware evaluation. None follows automatically from a continuous decoder.

The geometry and appropriate physical attributes of corresponding visible surfaces should agree within uncertainty, while genuine change remains representable. Contextual DINO features and attention need not be identical across views. Non-overlapping views are conditionally related without asserting that their patches depict the same surface. This permits persistent structure and changing encounters to coexist.

## 9. Route to implementation and national transfer

The immediate deliverable is one bounded experiment specification, built around a qualified recapture manifest and targeted acquisition shortlist. It should bind the frozen features and camera conventions; the compact encoder/decoder, finite capacity comparison and baselines; the primary measurement and grouped evaluation; and a measured storage/runtime budget with resumable execution that preserves public services.

Existing Google and Apple multi-view populations can support a short mechanism check while recapture qualification proceeds. They are not substitutes for independent visits. Additional geometry, graph inputs, backbone adaptation and distributional decoding follow only where the results identify a need.

National scaling then tests one shared model across new settings, regions and acquisition campaigns, with coverage reported. Current geographic prediction remains a comparator and potential downstream use. Predicting where an image resembles recorded conditions is distinct from learning what information carries across encounters with a setting. Latent distances and clusters acquire landscape interpretation through photographs, transfer and human evidence, not merely predictive performance.

## 10. Research positioning

[Distilled Feature Fields](https://pfnet-research.github.io/distilled-feature-fields/) provides a precedent for queryable features distilled from image encoders; [AlphaEarth Foundations](https://arxiv.org/abs/2507.22291) supplies a geographic precedent for embedding fields with temporal and measurement context. The proposed contribution begins with a shared, compact representation learned from independent street-level encounters, and tests which spatial information it preserves across them. Its connection to the richer theoretical landscape signature remains a research question.
