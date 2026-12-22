# Experiment 1: does the encoder hold the observed arrangement, and do relational patterns recur beyond content? (registered 2026-09-30 00:49, before any model exists; user authorisation of the same time: design and bounded tests, no training launch)

Contract: `place_representation_contract_20260930.md`. Population: the Biel/Bienne 15-km substrate (37,824 U ≤ 8 rows, 167 places,
677 half-km blocks, 14,283 badges / 304 Mapillary sequences) as the diagnostic case, then the same on Zürich 5 km (205,693 rows)
with the Biel-trained dictionary frozen (transfer), and the reverse where Zürich's support allows. Small enough to diagnose
failure: the first run is the smallest configuration of §10 of the contract (d = 64, K = 16, cells as tokens, 2 encoder layers)
and grows only if a registered test fails for capacity reasons.

## Questions and estimands

Q1 Observed arrangement: after training, do identical-content scenes in different arrangements have distinguishable codes, and
is the masked-reconstruction accuracy of positions / geometry / relations above the content-only prior head? Estimands: the
code distance under the content–geometry swap relative to inter-scene distance; reconstruction accuracy of withheld positions
(mean absolute error in grid units), depth (tier-weighted abs-rel), relation labels (balanced accuracy with denominators) on
held-out blocks, each paired against the prior head on the same scenes.
Q2 Recurrence beyond content: do pattern expressions recur across independent observations (different sequences / badges, other
blocks) more than a composition-only dictionary predicts? Estimand: held-out reconstruction of the relational summary from
the pattern dictionary vs from a composition-only dictionary of equal K, and the same-block agreement of expressions.
Q3 Transfer: does the Biel-trained encoder + dictionary raise held-out spatial prediction (positions, relations, cell-band
recovery) in Zürich over a Zürich-trained composition-only baseline, and the reverse?
Q4 Distance organisation: does depth plus soft ranges beat continuous depth alone on Q1–Q3, and how sensitive are the results
to the range centres?
Q5 Cross-capture persistence: on sequence-adjacent frames (independently supported correspondence, not co-location), is the
pattern expression more persistent than the cell codes, without demanding viewpoint invariance?

## Registered tests (each with its control, decision statistic and support rule)

| test | statistic | control / baseline | reading rule |
|---|---|---|---|
| arrangement sensitivity | code distance original vs content–geometry-swapped scene, over inter-scene median | composition-only encoder | swapped distance above the inter-scene median for the majority of scenes at both cities |
| content sensitivity | code distance under content swap with geometry fixed | same | above inter-scene median for the majority |
| invariance | renumbering, record order | — | change < 10⁻⁶ |
| observed vs typical | masked-head accuracy minus prior-head accuracy on identical-content pairs (pilot pairs and synthetic) | prior head | interval above 0 on both |
| local retention | held-out recovery of cell-band shares, cell log-depth (33 × 33) and qualified relations from the image latent, the pattern mixture alone, and the residual | eight-part features (instrument) | reported as curves; a pattern-only code must lose a stated share, the full code must not lose more than the eight-part features |
| recurrence | Q2 estimands with block bootstrap | composition-only dictionary; provider / missingness-regressed variants | interval above 0 |
| cross-city transfer | Q3 with the dictionary frozen | Zürich-only composition baseline | interval above 0; reverse direction reported with its support |
| cross-capture persistence | expression and code similarity on sequence-adjacent pairs vs non-adjacent pairs of the same block | same-block non-adjacent pairs | ratio with interval; no invariance requirement |
| distance organisation | Q1–Q3 with continuous depth only vs plus ranges; centres (1.5, 20) / (2, 30) / (3, 45) m | — | differences with intervals; no centre selected on held-out outcomes |
| negative controls | content–geometry, relation and attention reassignment; missingness / capture-only encoder input | — | recurrence and retention gains collapse to the null band |
| compression | retention at d ∈ {64, 128, 256}, K ∈ {16, 32, 64, 128}, pooled vs set area codes | — | curves |
| synthetic | planted arrangement signal recovered; composition-only synthetic shows no positive gain | existing generators | as in the instrument |

Groups: 500 m blocks (5 folds, 3 seeds), sequence-adjacent frames never split, provider held out where ≥ 20 % of the city's
rows; uncertainty at the block level (500 resamples). Everything (normalisers, range centres, dictionary, probes, references)
is fitted on training folds.

## Outcomes and what they can and cannot show

Teacher reconstruction shows retention; geographic consistency shows stability; synthetic success shows engineering; none shows
human relevance (`human_validation: not_run`). Camera-location covariates are diagnostics only. Retrieval is judged on evidence
outside the optimised distance (cell-level depth structure, aligned cell vectors, sequence adjacency).

## Failure diagnostics built into the first run

Per-scheme reconstruction curves during training; the prior-head gap over epochs; pattern usage histograms (collapse = one
pattern dominating; over-fragmentation = uniform usage with no recurrence); residual norm distribution; provider / missingness
regression shares per pattern.

## Costs to measure before the run is called anything

Images per second and memory per batch at the smallest configuration on one card; total time for the Biel substrate; then the
Zürich projection from measurement, not extrapolation from the gallery.

## Not authorised by this registration

Starting the training run, any extraction beyond the running city substrate, any harvest, any change to the website.

## Implementation status (2026-09-30 01:35; code `graph_pipeline/attention_lane/place_model/`, battery 6 / 6)

Implemented and exercised on the pilot generation: token dataset (`dataset.py`), encoder with the four schemes, prior mode,
composition-only control and access-rule battery (`model.py`, `tests_place_model.py`), capture-safe 500 m folds with Mapillary
sequence identities (`train.py`), arrangement / content sensitivity, token-order invariance, observed-vs-typical under the
trained schemes, local retention, compression, recurrence with the remainder, cross-capture persistence (support-gated), the
frozen-model transfer mode (`--frozen-from`), the scrambled-training and composition-only controls, the range variants
(`run_experiment1.py`, `evaluate.py`, `patterns.py`). Added 01:45 and smoke-tested on the pilot: qualified-relation recovery from the image latent (relational summary R² 0.67,
determined-depth-order share 0.59 at 8 epochs), provider hold-out (any provider with ≥ 20 % of the rows), and the token-level
relation- and attention-reassignment training controls: with relation labels permuted among eligible pairs the relation heads
fall to chance (depth-order loss 0.89 vs 0.45, touch 0.67 vs 0.43) and no other head moves; with teacher attention permuted the
attention loss doubles (0.23 vs 0.12) and nothing else moves. All registered tests now exist in code; the city runs are armed
(`_run_city_experiments_20260930.sh`). Measured cost on CPU (four threads,
pilot cache): 25–53 s per 30-epoch run at 800 training images; the city cost is measured on the first Biel run, not
extrapolated.

City-scale review (02:40, before any city run started; pilot checks unchanged): the sensitivity tests took the inter-scene median from
an all-pairs distance matrix, which cannot exist at Zürich's validation size (41 k scenes); it now comes from a random sample of at
most 1,000 scenes (the swap distances of every scene are still compared to it). The token cache is built once per generation with a
process pool and shared by every run (four separate builds and 4 × 15 GB avoided); the loader filters per shard so memory follows
the city, not the generation. The relation tables are vectorised (identical to the loop on the pilot). The transfer mode skips
folds without a source model and applies the source's saved dictionaries unchanged (`*_frozen` entries), and the nuisance matrix
uses fixed provider columns so it is comparable across cities. The composition-only comparator for recurrence now reconstructs
the relational summary itself (K-pattern code and the full 512 shares), and the pattern-mixture-only and residual-only retention
curves are recorded. `report_experiment1.py` renders the registered tables and applies the reading rules from the receipts.

Device certification (02:25): the encoder had only ever run on CPU; on a card the first step failed on a CPU-resident constant
in the range weights (and two index tensors), which would have killed every city run at its first batch. Fixed (`model.py`),
then the full driver (nine variants, provider hold-out path, transfer with frozen dictionaries, reader) was run end to end on
the 4090 with the pilot generation. Measured throughput on the 4090 with the pilot tensors replicated to 20,000 images (the
real training loop, batch 32 as configured): 1,276 images / s (25 ms per step), peak 0.14 GB on the card, host peak 4.7 GB;
batch 128 gives 2,549 images / s. Projection from that measurement, to be replaced by the first Biel run's own receipt:
≈ 30 s per epoch at Biel (30 k training rows), ≈ 160 s per epoch at Zürich (164 k), i.e. ≈ 12 min and ≈ 50 min per run.

## Amendment 1 (2026-09-30 12:31, before any city result was read): fold groups

The registered grouping (500 m blocks merged whenever a capture spans two of them) is degenerate on the actual capture
structure of the city substrates, measured on the token caches: Zürich has 5,158 captures (197,581 of 205,693 rows with a
Mapillary sequence id) and the merge leaves **2 groups, the larger holding every row but four**; Biel (5,233 captures, 12,541
sequence rows) keeps 85 groups but **one holds 99 %** of the rows. Long drives and same-day provider badges chain the blocks.
A five-fold design cannot be built from that, so the first Zürich run (started 12:29 under the registered rule) was stopped
unread and discarded.

Replacement, applied to both cities: **groups are the 500 m blocks themselves** (Zürich 119, largest 2.9 %; Biel 677, largest
0.8 %), and the rule "sequence-adjacent frames never split" is realised at evaluation: every validation frame that has a
same-sequence frame within 15 m in the training folds is **excluded from all validation statistics** of that fold (a
border buffer), and the excluded count is recorded in the run receipt. Measured before the change, same-sequence pairs
within 15 m that straddle a block border are 0.73 % (Zürich, 5,645 of 768,823 sampled pairs) and 1.9 % (Biel, 210 of
11,139) of such pairs, so the buffer removes a small share of validation rows. Training rows are unchanged; the provider
hold-out is unaffected (a sequence belongs to one provider). Everything else in the registration stands.
