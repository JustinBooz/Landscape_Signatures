# Biel field: shared geography and campaign variation (generation 2026-10-20)

**Status: registered engineering recipe; implemented and certified on synthetic known answers, failure injection and bounded real-row
checks; the substantive 24-hour production run is NOT launched (left for review).** Requested by the user on 2026-10-20 ("ok, hand this off
to claude to engineer please ..."; DECISIONS 2026-10-20) through the handoff `v2_data/biel_shared_campaign_engineering_20261020/task_prompt.txt`
(sha256 675fb9b0...). Configuration `config/biel_field_sc_recipe_20261020.json`; code `graph_pipeline/attention_lane/biel_field_sc/` and
`scripts/biel_field_sc/`; engineering generation `v2_data/biel_field_shared_campaign_20261020_r2/` (iteration 2, after the independent review
r1 of 2026-10-20: residual diagnostics over the all-row centred objective with uncertainty withheld, decomposition within one overlap
component, forecast work from the registration, authenticated final bundle; iteration 1's generation `..._20261020/` is kept unchanged). The completed r3 generation is the baseline
and is read, never changed: its receipt, report, recipe, source manifest and comparison are checked against the digests acknowledged in
the handoff before anything is reused, and every r3 payload consumed is authenticated through its completion record.

## 1. Question and scope

r3 found, on the same 178,684 development photographs, that the neighbour field's advantage over the location-blind law comes from the
photograph's own capture campaign (band energy score -0.1231 in capture folds, +0.0266 in campaign folds), while the atom-mixture field kept
a modest advantage in all five campaign folds (-0.0132 to -0.0340). This generation asks one question: **can a shared geographic component
of observed Biel, with campaign-associated variation separately accessible, predict a wholly unseen campaign's photographs better than the
r3 atom field, without flattening between-place variation and without losing content or relations?** It works over the EXISTING fixed
visual measurements; prototypes (atoms) stay fixed; nothing new is learned about images, words or relations. Within the 15 km Biel frame.
Support distance is not landscape-pattern size, and no universal "geography is only campaign" claim is made either way.

## 2. Inputs and reuse

- Measurement space: the r3 fixed teacher targets of cache `prod_geo_detached` (2 x 2 band configurations, image means, presence, 42-d
  relation profiles); the table identity must equal r3's.
- Capture-time sidecar: copied from the r3 production generation after its payload digest is verified; on every load it is verified by
  its own digest and the partition's, and against the images ledger's recorded size / mtime when that drive is mounted (an unmounted ledger
  is recorded, not ignored). A production run therefore needs no EXTERNAL_1 access.
- View sidecar (disclosure only): per row the provider view, image type and whether an absolute heading is recorded. Absolute heading
  exists for 92 % of Apple rows (panorama orientation + face) and 393 Mapillary rows (compass angle); Google records only the face
  relative to its panorama; Commons and Flickr record none. Orientation is therefore disclosed and never modelled.
- Protocols: the five r3 campaign folds unchanged (fit / stop / scored rows must equal the r3 inputs identity), plus `descriptive_campaign`
  (all frozen training rows, a campaign-grouped 10 % stop slice drawn by the campaign-fold rule; used for the description and the export,
  never to initialise a fold).
- Atoms: the authenticated r3 atoms of each campaign fold (real fit rows, identical fit rows); new atoms by the r3 rule for
  `descriptive_campaign`. Baselines: the authenticated r3 row panels (atom field, location-blind field, 16-nearest reference, empirical
  marginal) of the identical rows, and the authenticated r3 atom and blind models for area-level and in-sample computations.
- The sealed outer test is never opened: the cache holds only frozen train / validation rows and every table load refuses any other split.

## 3. Support-aware overlap inventory and identifiability

Built per protocol from FIT campaigns and captures only, with bounded memory (chunked KD-tree ball queries, sparse campaign pairs), at 25,
50, 100, 200 and 400 m: per capture, the distinct campaigns and providers nearby; per campaign, its overlap share and degree; the campaign
overlap graph (two campaigns joined when a capture of one has a capture of the other within the radius; 'robust' when this holds for at
least three captures in both directions) and its connected components; provider x provider overlap; single-campaign places; undated
captures (each its own campaign key). Overlap is repeated local DISTRIBUTIONS, never an assumption that nearby views show the same object or
heading. Views mix differently by provider and campaign; that mismatch is reported.

Support, not proof (the analogue of worker / firm effects within connected sets): a campaign's code is modelled as location-independent,
so its level relative to other campaigns can only be tied through places both photographed. Overlap is NECESSARY support, not a proof of
identification: even within one connected overlap component the split between the shared field and the codes holds only under the model's
assumptions (a location-independent tilt over shared local distributions, comparable local view distributions where campaigns meet), and
numerical centring alone identifies nothing. **Imposed conventions:** the common shift of every code (removed by the centring; the reference
shared law is the size-biased central campaign, section 4); the relative level of DIFFERENT components, and of a campaign without any
overlap, which only the code prior and the centring decide. Hence every neighbourhood is decomposed within ONE overlap component (review
r1, R1-2): the MAIN component (the one holding most fit captures) whenever it is present, the captures of other components staying observed
only (`main_other_excluded`); a neighbourhood of one non-main component gets a component-specific decomposition that is NOT comparable with
the main component and never ranked against it (`other_component`); a neighbourhood of several non-main components is withheld
(`mixed_other_components`); decomposed campaigns that meet only through non-robust overlap are labelled a `weak` bridge. Flags on the
decomposed captures at the 50 m flag radius: `unsupported`, `thin` (one capture), `single_campaign_isolated` (WITHHELD), `single_campaign`
(the shared law rests on the location-independence of its code), `multi_campaign`, `multi_provider`, `mixed_components` (WITHHELD). The
observed description of every capture is always kept. The separation stability along the prior path (section 6) is reported per row and per
node, and nodes where the shared law moves with the prior are flagged `prior_sensitive`, in the node files and in every query route.

## 4. The shared / campaign field

    logits(x, campaign k of provider p) = s(x) + U (a_k - c),     a_k = mu_p + e_k,     c = sum_k omega_k a_k

- `s(x)`: the r3 atom field unchanged (multiresolution grids 3,750 m to 29.3 m, 4 features per level, MLP 256, bias), over the r3 atoms
  (4,096 real fit configurations). It is the shared geographic component.
- `U` (4,096 x q, q = 8): appearance directions in atom-logit space, columns normalised to unit RMS (the scale of the residual lives in the
  codes, where the prior acts). `mu_p`: provider code; `e_k`: campaign code (provider x capture day; Google: month; an undated capture is
  its own key). A sparse campaign shrinks towards its provider and a provider towards zero (two-level partial pooling).
- **Objective (fit rows only):** the r3 atom-field objective in the band configuration space, i.e. the weighted mean energy score
  `sum_i w_i ES(softmax(logits_i over atoms NOT of row i's own campaign unit), y_i) / sum_i w_i` plus `lam = 1` x the r3 neighbourhood term
  (for 16 sampled lattice nodes per rung over 8 rungs from 25 m to 3.2 km, the energy distance between the aggregate of up to 16 member
  captures' laws and those members' observed configurations, each member law under the same mask and its own code), plus the prior
  `(lambda_e |e|^2 + lambda_mu |mu|^2) / W`. Every variant, the control included, carries the r3 neighbourhood term with the r3 settings,
  so the control differs from the r3 baseline only in balancing (certified: with `tau = infinity` it trains identically to the r3 field).
  **Own-campaign masking** (an atom of the row's own campaign unit never explains the row) makes every atom's weight at a place learned from
  OTHER campaigns' photographs there: the shared component is defined as configurations that recur across campaigns, and training mirrors
  the held-out-campaign task.
- **Balancing:** campaign-capped capture weights: a capture weighs `min(1, tau / n)` (split over its views), `n` the captures of its own
  campaign unit within 50 m, `tau = 4`; the same factors weight the members of every neighbourhood node. Dense consecutive captures of
  one drive count as at most four looks per neighbourhood; sparse and single-photograph campaigns keep their capture weights and are never
  inflated. On campaign fold 0's fit set, Apple captures have a median
  of 37 same-campaign captures within 50 m and Google / Mapillary 8, so the cap mainly reweights the dense Apple drives. Training only;
  every evaluation uses the original capture weights.
- **Prior:** `lambda = kappa x W0` with `kappa = h / 2` and `h` the capture-weighted mean of the exact (analytic, float64) second
  directional derivative of a fit row's energy score along the CURRENT appearance directions at the rows' CURRENT laws (own campaign code
  and mask), on the same seeded 16,384 fit rows, re-measured before the first batch of every epoch. A campaign of `W_k` capture-equivalents
  is then shrunk by about `W0 / (W0 + W_k)` or more in average directions; `W0` = 8 for campaigns, 1 for providers. The prior in force is
  part of the model state (the best state carries its own; an exact resume needs no re-measurement mid-epoch). At the first epoch a mean
  curvature that is not finite and positive fails closed; later, the previous epoch's prior is kept and the event recorded. Why per epoch:
  calibrated once at the starting law, the bounded real-row fits under-shrank single-capture campaigns (median 0.27 in average directions
  instead of about 0.89), because the learned directions at the fitted laws carry far more curvature than random directions at the
  location-blind start. The prior is applied as an EXACT proximal step after every optimiser step with Adam's per-coordinate step
  size: its fixed points are the stationary points of the penalised objective, and an infinite prior sets every code exactly to zero.
  Gradients of the shared field and of the residual parameters are clipped separately, so with zero codes the shared field's training is
  identical to the residual-free field's (certified).
- **Initialisation:** fresh for every fit (never from the descriptive fit): the r3 rule (grids zero, last layer zero, bias at the
  log capped-weight atom marginal: every field starts location-blind), `U` from its own seeded generator, codes zero.
- **Unseen campaign of provider p** (no code is ever fitted from a held-out or stop campaign's photographs):
  `predictive_p(x) = sum_{k fit campaign of p} omega_k|p softmax(s(x) + U (a_k - c))` with `omega_k|p` the shares of fit captures (a held-out
  capture's campaign is drawn in proportion to campaign size, matching the capture-weighted evaluation of randomly held-out campaigns);
  `predictive_any(x) = sum_p omega_p predictive_p(x)` when the provider is unknown. Probabilities are averaged, never logits.
- **Centring in the forward pass:** every code enters the logits as `a_k - c`, `c = sum_k omega_k a_k` the size-biased central code
  (`omega_k` the campaign's share of fit captures). The one direction the data cannot identify (a common shift of every code) is thereby
  removed from the codes, and a global change of composition can only be learned by `s`: the codes cannot act as a second, faster global
  bias (found and removed during engineering with permuted campaign labels; tested).
- **Reference shared law:** `softmax(s(x))`, the law of the capture-weighted central campaign. It is a convention, reported but never
  presented as a prediction; it can concentrate where the averaged law keeps a mixture (synthetic view-mix world: about 4 % against about
  20 %).
- **Stop rule:** capture-weighted energy score of the unseen-campaign law of the stop campaigns (their codes do not exist), original weights;
  patience 8, min-delta 1e-4, cap 60 epochs (the r3 settings). Exact resume; a complete fit is immutable.
- **Residual diagnostics (review r1, R1-1):** per fit campaign and provider, conditional on `s`, `U` and the other codes, the exact Hessian
  of the POINTWISE energy-score term over ALL fit rows: the centring makes a raw campaign code act on every row with derivative
  `(1[k_i = k] - omega_k) U` and a raw provider code with `(1[p_i = p] - omega_p) U`, so `H_k = (1 - omega_k)^2 A_k + omega_k^2 (A - A_k)`
  and `H_p = (1 - omega_p)^2 B_p + omega_p^2 (A - B_p)` (A the summed row Hessians `U' d2ES U`); the neighbourhood term is NOT included.
  From them, local curvature shrinkage PROXIES of the raw parameters the prior acts on: `2 lambda / (lambda_max(H) + 2 lambda)` in the
  best-informed direction and `tr(2 lambda (H + 2 lambda I)^-1) / q` on average. They are local quadratic approximations at the fitted
  state, not measured fractions removed. No sampling uncertainty is estimated: no calibrated estimator is certified, so it is withheld as
  unavailable everywhere (residual payloads, evaluation summaries, export, query, reports). The reported appearance codes are the centred
  (reference) codes.

## 5. Comparators, control and identifiability sensitivity (four fits per campaign fold, three for `descriptive_campaign`)

| variant | role |
|---|---|
| r3 atom field (`r3_multires`, reused) | the baseline of the primary endpoint |
| r3 location-blind field (`r3_blind`, reused) | the location-free comparator |
| `control` | the ONE matched control: the r3 atom field with the same campaign-capped balancing, own-capture masking, no residual |
| `sc` | the shared / campaign field (registered prior W0 = 8 / 1) |
| `sc_free` | identifiability sensitivity: the residual-free limit (W0 -> infinity) of the same field (own-campaign masking + balancing) |
| `sc_weak` | identifiability sensitivity: an 8 x weaker prior (W0 = 1 / 0.125) |
| `blind_provider` (model-free) | the provider-conditional, location-free empirical law of the fit rows |

The two sensitivity fits are justified for identifiability (the prior decides the split where overlap is weak; the path residual-free /
registered / weak shows how much it decides), are declared here, and are priced in the forecast. They are never used to choose anything.

## 6. Evaluation (per campaign fold; descriptive_campaign scores its stop campaigns)

All scores are energy scores of distributions over real configurations against each row's own fixed targets, in the original spaces: 2 x 2
band configuration (the training space), image mean (content) and relation profile; plus presence / supported co-occurrence Brier and
exchangeable ensemble ranks. Original row identities and capture weights; row-unweighted summaries are displayed beside them. Laws:
`r3_multires`, `r3_blind`, `ref_k16`, `marginal_empirical` (authenticated r3 panels), `blind_provider`, `control`, `sc_pp` (the primary:
`sc`'s unseen-campaign law given the row's provider), `sc_any` (marginalised over providers: location-only information like the
baseline), `sc_shared` (reference), `free`, `weak_pp`, `weak_shared`. Diagnostics, all computed and written before any reading: declared
paired differences with the 500 m row-block bootstrap; strata as columns (provider; fit campaigns / providers within 50 m; a same-provider
fit capture within 50 m; membership of the largest overlap component; the r3 support, nearest-fit-distance and provider-match strata);
calibration rank histograms; separation stability (exact energy distances between the atom laws of the prior path, by support stratum);
the in-sample description of the FIT rows with and without the campaign component (shared + own code with own-campaign or own-capture
masking, shared only, the unseen-campaign law excluding the row's own campaign, the control, the r3 atom and blind fields); the residual
diagnostics; area-level fidelity and node-pair contrasts at 50 to 1,600 m with the r2 interval certification (bound by sha256; intervals
only where certified, otherwise withheld). Fold comparisons and metrics are not independent replicates; no interval is formed from fold
means or overlapping map nodes; pooled intervals are conditional on the five fitted models.

## 7. Frozen acceptance rule (registered before any full execution)

Pooled over every campaign-fold evaluated row (each development row is scored once in the campaign family), capture-weighted:

- **E1 (primary):** `ES_bands(sc_pp) - ES_bands(r3_multires)`: 95 % upper bound below zero.
- **U1:** no fold whose own E1 interval lies entirely above zero.
- **P0 (beyond the provider):** `ES_bands(sc_pp) - ES_bands(blind_provider)`: upper bound below zero (a provider-aware law that only predicts
  the provider's typical photograph fails).
- **P1 / P2 (content, relations):** `sc_pp - r3_multires` in image and relation-profile spaces: upper bound at most
  `max(0.25 x |pooled r3_multires - r3_blind|, 0.001)` in that space.
- **P3 (between-place variation, descriptive):** at every area radius with at least 100 node-pair contrasts in every fold, the mean over folds
  of Spearman(held-out contrasts, `sc_pp` contrasts) is at least that of `r3_multires` minus 0.05, and the mean over folds of the `sc_pp` /
  held-out mean-contrast ratio is at least 0.8 x that of `r3_multires`. No evaluable radius: not accepted (fails closed).
- **D1 (description not erased):** in-sample on the fit rows, the shared + own-campaign law beats the location-blind law in bands, image and
  relations (upper bounds below zero).

Accepted only if all hold. Declared secondary readings (never gates): `sc_pp - control` (beyond balancing), `sc_pp - free` (beyond the
residual-free limit), `sc_any - r3_multires` (location-only information), `control - r3_multires`, `free - control`, `sc_shared -
r3_multires`, `weak_pp - sc_pp`. Reading: accepted with A1 and A2 below zero = an improvement attributable to the campaign residuals beyond
balancing and masking; accepted without A2 = cross-campaign fitting with balancing explains it; accepted without A1 = balancing explains it.
A negative result is reported in full and never weakens the criteria; the campaign folds are development comparisons already inspected in
r3, not an untouched confirmatory test.

## 8. Export and query (descriptive_campaign)

`fields.pt` (registered field and both sensitivity fields with the campaign index), the atoms and the fit photographs with LV95 positions,
providers, campaigns and fixed targets, `campaigns.parquet` (appearance profiles: code, its norm, the curvature shrinkage proxies, the
uncertainty status `withheld: unavailable`, overlap components (any and robust), component size and main-component membership, the most up-
and down-weighted configurations against the central campaign and the campaign's own part against its provider, with inherited words),
`providers.json`, `overall.npz` (the overall shared law) and per scale (50, 200, 800 m; lattice centres inside the 15 km frame) node files
with support, flag, comparability, bridge, the decomposed and other-component captures, withheld status, prior sensitivity and the observed
(every capture), reference shared and unseen-campaign laws (decomposed captures; top 64 configurations + remaining mass; exact laws
recomputed by the query). Query routes: place (observed description always; the decomposition over one component, with its comparability,
bridge and prior sensitivity; withheld where unsupported), campaign, word (inherited DINO.txt alignment only, tied to photographs, reported
separately) and photo; word and photo rank places only over reported nodes of the main component and count the rest. The node files and
every route use one support rule, so their flags agree. Every file is digest-bound; a changed file is refused.

## 9. Release semantics and runtime

One plan in the recipe, executed by `scripts/biel_field_sc/_run_sc.sh` (lane A on the 4090: inputs and campaign folds 0, 1, 3; lane B on the
5090: campaign folds 2, 4 and descriptive_campaign with export and examples) and checked by the verifier from the artefacts themselves:
required versus optional stages, three attempts with resume, the stall watchdog, card ownership by the shared flock and a read-only busy
check, the shared memory gate, ONE persisted 24-hour budget covering retries, both lanes and finalisation (fits stop at a checkpoint and
evaluations before a new part when it passes; exit 3, never marked successful), stale markers retired, the pooled verdict and the
production receipt once both lanes verify (the deadline is checked again before the pooled verdict and before the receipt: a run that
reaches it there stops with the verdict written and no receipt, exit 3). `final.done` is only a hint (review r1, R1-4): completion is decided
by verifying the whole final bundle (the pooled verdict bound to the planned fold set, recipe, code and inputs identity, every consumed
payload with all its recorded hashes, and the verdict equal to its deterministic recomputation field by field; the production receipt bound
to that verdict, the recipe and the code with verified lanes and unchanged certification references; the marker's digests). A bundle that
does not verify retires the marker and is refinalised without retraining under the same persisted deadline. Evaluations write a completion record last; verification, pooling
and the receipt authenticate every payload (rows, scores, description panel, atoms, fits, residual diagnostics, consumed r3 payloads).
Engineering cohorts are labelled and refused in production: an evaluation of a row subsample, and a fit run under an epoch cap other than
the registered one (its status AND its sha-bound model file record the cap and `bounded`; a call under another cap refuses both the
complete fit and its checkpoint; an evaluation or export that consumed such a fit is bounded; production checks read the label inside the
model and export field files, so a relabelled status cannot pass). The receipt writer binds this
generation's battery file and every certification reference (populated, or explicitly not applicable with a reason), fixing the r3
writer's defect. The forecast derives every required timing AND the work each protocol requires from this plan and the registration (review
r1, R1-3: campaign folds are held out, descriptive_campaign is the one declared descriptive protocol; fit / stop / scored counts must be
integer counts equal to the authenticated inputs identity), fails closed on any missing, non-finite, non-positive or unregistered value,
prices fits at their epoch cap, and labels each cost measured, transferred or assumed.

## 10. Defaults (registered; costs and limits)

| default | value | why | cost / limit |
|---|---|---|---|
| balancing radius, cap | 50 m, 4 captures | r3: cross-campaign information within about 50 m; equalises dense drives without inflating sparse campaigns | one ball query per fit capture; a coverage-based proxy for near-duplicates |
| residual rank q | 8 | modest capacity (32,768 direction parameters, 8 per campaign) | appearance effects outside an 8-dimensional tilt stay in the shared field |
| W0 campaign / provider | 8 / 1 capture-equivalents | singletons mostly shrunk to their provider, large campaigns free | the prior decides weakly overlapping splits (hence the sensitivity path) |
| weak prior | 1 / 0.125 | 8 x weaker | one fit per protocol |
| prior calibration | 16,384 fit rows, re-measured before every epoch | the prior tracks the curvature of the fitted laws | one exact float64 curvature pass per epoch (inside the measured epoch time) |
| mixture weights | fit capture shares | matches the capture-weighted evaluation of held-out campaigns | a size-biased prior over campaigns |
| residual uncertainty | withheld (unavailable) | no calibrated estimator is certified | curvature shrinkage proxies only, labelled as such |
| flag radius, prior-sensitivity threshold | 50 m, 0.25 | identification at the balancing scale; a move of a quarter of the place's distance from the overall shared law | descriptive flags |
| export scales, top configurations | 50 / 200 / 800 m, 64 | multi-scale summaries | exact laws via the query |
| field, stop rule, evaluation, intervals | the r3 settings | comparability with the baseline | as r3 |

## 11. Claim limits

The campaign is a proxy unit (provider x capture day). Shared means "recurs across campaigns in the fixed teacher space", not a causal
separation of geography from capture conditions; season, light, camera, mounting height and genuine change are not separated by the design.
The reference shared law is a convention. Codes are appearance tilts over fixed configurations, not newly learned visual features.
Relations are teacher estimates; words are inherited DINO.txt associations. Descriptive fidelity is in-sample. The campaign folds were
inspected in r3. No landscape type, meaning or human validity follows.
