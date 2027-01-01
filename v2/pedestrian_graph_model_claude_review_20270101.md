# Claude review of the pedestrian graph-model design

1 January 2027 · spatial mapping lane · actual Claude Fable review of design v0.1.

The user restored workstation sign-in and the existing lane session was resumed for one bounded, no-tools review. Requested and reported model: `claude-fable-5-2`; medium effort; one turn; 1,182 response words; 80.26 seconds wall time. This is a methodological critique, not numerical validation. The coordinator's dispositions below are separate from Claude's response. Claude has not reviewed the revised v0.2.

Inputs and raw receipts are in `codex/pedestrian_graph_model_20270101/design/claude_review/` under `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/`: `request.txt`, `response.json`, `process.json`, `review_verbatim.md` and `request_receipt.json`. The input design SHA-256 was `3f62f844f51ea7ebd1fd85e87a662389cc9b70b31d55fd43148038303111fa55`.

The opening sentence below refers to prior catalogue discussion inherited through the saved session; the current request was solely the graph-design critique. Catalogue work was not resumed. The resumed context was substantially larger than the new 19,951-byte packet: current-turn usage reports 112,304 cache-creation input tokens, 649 cache-read input tokens and 4 uncached input tokens. This is an overhead of resuming the old discussion, not new dataset access. Future review packaging should avoid carrying obsolete catalogue history. The CLI's monetary total is cumulative session list-price accounting; it is not a measured charge or an isolated cost for this review.

## Verbatim response

<!-- BEGIN VERBATIM CLAUDE RESPONSE -->
This answers the graph-model design review. The acceleration question in the first part of your message is not answered, because that catalogue production is now stopped.

Everything below is design reasoning from the supplied text. Nothing was checked empirically, and the cited literature is taken as supplied.

## 1. Verdict

Not ready to freeze as a learning design. The scientific question and the discriminating example are right, but the preferred objective does not serve them. Four issues block it.

- **No stated role for the learned model.** The population is observed structure on supported segments. For those places the ordered profile is already observed, and it separates the three example arrangements without learning. The design then compares decoded predictions, which are a smoothed substitute for data it already holds.
- **The selection criterion is the wrong one.** "Prefer the simpler model if it performs as well" is judged on masked-prediction score. That reinstates neighbour prediction as the arbiter, which the user ruled out.
- **Acquisition structure will be learned as landscape structure.** Adjacent captures from different runs, dates or providers differ for non-landscape reasons. Excluding provider labels from the inputs does not remove provider signal from the vectors, so run boundaries become "transitions".
- **The apparatus is far larger than the evidence can carry.** It specifies a joint probabilistic decoder over 2,112 coordinates times several positions, scored by energy and variogram terms, with territory blocks as replication units. Collapse toward a mean predictor is the likely outcome.

## 2. Does masked joint prediction learn the intended representation?

Mostly it repackages interpolation.

- The optimum of any proper score is the conditional distribution of hidden given visible vectors and geometry. That is learned kriging with a place-dependent covariance.
- The bottleneck keeps whatever aids prediction. Where a place is not predictable, it keeps little. That is acceptable for forecasting and wrong for description.
- It would capture persistence lengths and typical transition shapes. Those are directly estimable from the observed profiles.
- Learning earns a place only if it yields a comparison between places that is more stable than the raw profile comparison. The design never tests that.

## 3. A more appropriate objective

Make the observed relational profile the primary object, with no learning. If anything is learned, it should be the comparison, not a predictor.

- **Learned comparison:** estimate which profile differences survive a change of acquisition and which do not. Down-weight the unstable directions when comparing places.
- **Simplest form:** a fixed linear reweighting fitted from replicate profiles of the same chain. No decoder and no latent space.
- **Why it fits:** it does not require predictability, it answers the provider problem directly, and it is falsifiable.
- **Masked prediction:** it can remain an optional later diagnostic for gaps, not the representation.

## 4. The comparison object

For a rooted position, the object is the arm-indexed path signal: the visual vector as a function of walking distance along each outgoing arm, with a support mask and run identity at every sample. Three readings of it, kept separate:

- **Local:** the anchor vector, unchanged.
- **Content-bearing arrangement:** displacement from the anchor in native axes as a function of distance, per arm. Two places match when the same qualities change in the same way along the walk.
- **Structure-only arrangement:** the self-similarity of the path, meaning how alike positions at distances s and t are, within and across arms. This ignores what the content is and keeps the organisation: long run then break, alternation, or divergent arms.

**Fine-scale mapping** uses edge-level quantities from the same object: change per metre within a run, persistence length, and arm divergence at junctions, drawn on the network segments.

**Distant analogues** compare two such objects over their common supported distance range, minimised over arm matchings (few arms, so enumerable), in native feature space. No latent distance is involved.

## 5. Distance, order, branches, scale, invariances

- **Continuous distance:** correct in intent. But bandwidth "selected on development evidence" means selected by prediction. Tie resolution to observed spacing instead: thin to a common spacing, then compare on arc length.
- **Noise floor:** missing, and required. Estimate the difference between adjacent same-run captures and between same-location cross-run captures. Report change relative to those floors, or fine-scale rates are noise.
- **Order and reversal:** handled correctly. For a rooted place, reversal is arm relabelling.
- **Branches and loops:** the refusal of an arbitrary shortest-path tree is right, but a concrete unfolding rule is still needed. Start with chains and the first junction only, and report loops as excluded.
- **Missing arms:** an uncaptured arm is unknown, not absent. Most captures follow driven streets, so arm coverage is partial.
- **Blocks:** the 64 configuration coordinates are view-relative and street heading changes along a path. Use the content block for path profiles and keep configuration separate.
- **Scale:** persistence lengths should be outputs with support, never selected characteristic scales. The design agrees.

## 6. Decisive validation and hazards

**Primary falsifier, replicate stability.** Take chains with two independent acquisitions.
- **The test:** the ordered profile must agree more between replicates of the same chain than with other chains matched on anchor similarity and unordered composition.
- **If it fails:** order carries no stable information at this resolution. The relational layer stops there, learned or not.

**Controls:**
- **Order beyond autocorrelation:** use surrogates that preserve each chain's distance-decay but scramble order. Simple permutation is too easy to beat.
- **Arm-swap:** real junctions against arm-exchanged versions.
- **Run boundaries:** within-run analysis is primary. Cross-run is the replication. Flag every transition coinciding with a run, date or provider change.
- **Density:** thin to common spacing first. Weight by supported arc length, and report by provider pair.
- **Any learned comparison:** it must beat the plain profile comparison on replicate stability in held-out territories, at matched inputs.

**Leakage:**
- Same-run neighbours are near-copies, so mask by group.
- The descriptive context fields are not split-safe, as the design states.
- Protected scores stay sealed.

**Honest limit.** If replicate support is thin, only sampling stability (split-half thinning within a run) is testable. That cannot separate place from acquisition, and the write-up must say so.

## 7. Freeze list and smallest next package

**Freeze before implementation:**
- root rule, reach and unfolding rule, with loops excluded;
- thinning spacing;
- block treatment;
- noise-floor estimator;
- the two comparison functionals;
- replicate definition;
- territories and group splits;
- the primary falsifier, its direction and its matched-comparison rule.

**Smallest informative package:**
1. Metadata-only census: supported chains and junctions by length, spacing and run composition, and how many chains have independent replicate acquisitions, by provider pair and region.
2. Synthetic battery with the three arrangements, checking that the comparison object separates them and respects relabelling and reversal.
3. Nonlearned profiles on frozen development territories, the noise floors, and the replicate-stability test.

**Decision after step 3:** if ordered profiles are reproducible, map them and consider the learned comparison. If not, report that and do not build a model. The masked joint decoder should not be the next thing built in either case.
<!-- END VERBATIM CLAUDE RESPONSE -->

## Coordinator dispositions

| Review point | Disposition for the current design |
|---|---|
| Masked prediction can optimize the wrong target. | **Accepted.** Withdraw the joint decoder as the preferred objective. Its loss cannot establish useful relationships across places and scales. Calling every possible joint predictor “kriging” or predicting its collapse is stronger than the supplied evidence; neither claim is adopted. |
| Observed ordered/branch profiles should define the reference comparison. | **Accepted.** Preserve the local vector, measured changes along supported paths and within/cross-arm relations. These provide a challenger for a learned graph layer and do not restart exhaustive catalogue production. |
| Learn a comparison rather than require neighbour predictability. | **Accepted as a candidate role, not an approved implementation.** The next protocol must state exactly what learning adds to the ordered reference. A compact graph encoder must preserve registered relations; a learned comparison must demonstrate structural benefit and acquisition robustness. Neither is admitted by this review alone. |
| Repeat stability should be the primary falsifier for the entire project. | **Modified to preserve the user's target.** The primary target remains relationships across places and scales. Independent acquisition is a qualification tier. Insufficient repeat support or a failed repeat endpoint limits persistence claims at that resolution; it does not establish that all descriptive network structure is absent. |
| Acquisition boundaries, density and missing arms require controls. | **Accepted.** Carry available campaign/run/provider/date provenance, distinguish within-run structure and cross-acquisition evidence, flag boundary-coincident transitions, compare observation spacing and retain unknown arms as unknown. No automatic deletion of dense observations. |
| All configuration coordinates should be omitted. | **Not established.** No representation provenance was inspected in this no-tools review. Keep content and configuration separate; use the existing qualification record to determine admissible comparisons. No new heading-invariance claim is made. |
| Adjacent and repeated photographs provide a noise floor. | **Qualified.** Adjacent views include real spatial change; repeated captures can include temporal change. Report the identified acquisition/change reference and its limitations rather than label either a pure measurement-error floor. |
| Self-similarity is independent of content; all arm swaps should be detectable. | **Qualified.** Self-similarity still depends on the features and metric. Harmless graph symmetries must remain invariant; arm-swap controls must alter a non-equivalent relation. Do not erase actual access geometry when matching arms. |
| Start with chains/first junctions and define comparison rules before fitting. | **Accepted as the bounded next design package, conditional on metadata support.** Freeze roots, support, reach, query geometry, eligible block treatment, comparison operators, split manifests and structural endpoints. Declare loop coverage explicitly. Do not start the review's suggested numerical profile experiment inside this completed design-review task. |

The [revised design](pedestrian_graph_model_objective_validation_20270101.md) incorporates these dispositions. **The actual-review requirement is fulfilled; the learning objective remains unfrozen.** The next user-managed package is a metadata-only support/split census plus concrete comparison rules and a synthetic structural/invariance battery leading to an execution-ready protocol. No fitting, protected-score access, imagery extraction, new backbone/SAE, national graph inference, catalogue restart or heartbeat was launched.
