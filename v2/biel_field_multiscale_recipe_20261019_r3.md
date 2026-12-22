# Biel field: observed-territory multiscale extension, repair generation r3 (2026-10-19)

**Status: registered engineering recipe (repair generation r3); implemented and certified on synthetic known answers, failure injection and
bounded real-row checks; the substantive launch is NOT executed (left for review).** r3 differs from r2
(`v2/biel_field_multiscale_recipe_20261018_r2.md`, kept unchanged as reviewed and receipted) only in its source / output identity and in the
two repairs of review r4 (`v2_data/biel_field_multiscale_review_20261019_r4/review.json`): release verification authenticates every
pooled payload (§6), and the runtime forecast fails closed on every required timing and prices every planned workload (§6). The user asked
for both on 2026-10-19 ("yes, fix them"); acknowledged in `v2_data/biel_field_multiscale_20261019_r3/handoff_ack.json`. Configuration:
`config/biel_field_ms_recipe_20261019_r3.json`. Code: `graph_pipeline/attention_lane/biel_field_ms_r3/`, `scripts/biel_field_ms_r3/`. The
interval certification table of r2 (`v2_data/biel_field_multiscale_20261018_r2/certify/f3_interval_certification.json`) is bound by path
and sha256; the interval code is byte-identical. Measured numbers are in the engineering reports (r2 for F1-F6, r3 for the r4 items).

Objective (DECISIONS 2026-10-18, user): describe the observed 15 km Biel frame faithfully at several scales, then establish which patterns
persist across independent captures; whole-district extrapolation is a separate stress test. **Scope of this generation (F5): a first field
stage.** It delivers location-conditioned distributions of fixed teacher measurements (2 x 2 band configurations, image means, presence,
relation profiles) with photograph-linked queries and inherited DINO.txt language access. It does not deliver new conceptual learning,
explicit object-level spatial relations between places, or the ultimate unified visual-spatial-conceptual space.

## 1. Inputs and the fixed measurement space

As registered in the reviewed recipe (220,105 frozen train/validation rows of the campaign-2 cache `prod_geo_detached`; outer test never
read; exact LV95 camera positions from the frozen partition; capture = recorded capture group; provider; 500 m block; provider x capture-day
campaign from the images ledger), with these changes:

- **Relation profiles (F5).** The cache's per-row relation labels (directed depth order 3 classes, occlusion 4, touch 2, per part pair; -1 =
  unsupported) and part geometry (centroid row / column, share) are summarised per photograph as a 42-dimensional profile: the class
  distribution of each relation type over its supported pairs, the same split by vertical arrangement of the pair (part a above b, level
  within 0.1 of the image height, below), the supported share per type and the arrangement shares. A location cannot fix one future
  photograph's relations, but it can condition the distribution of arrangement and relation configurations, so every law is scored on the
  profile (energy score) beside the band configuration. Class indices are reported verbatim; no class name is invented. The labels are
  teacher estimates (estimated depth and segmentation), not surveyed geometry. The inputs stage verifies that labels, pairs and part geometry
  are byte-identical across the production caches.
- **Capture-time sidecar (F4).** Immutable once written: on reuse its payload must match its recorded sha256, the partition its recorded
  hash and the images ledger its recorded size and modification time; any mismatch is refused (never silently rebuilt). A rebuild requires
  deleting both files. Each generation folder holds and verifies its own sidecar.

## 2. Observation-based reference (model-free)

As registered, with two repairs:

- **Subsampled neighbourhoods (F2).** Above 32 captures a neighbourhood is subsampled capture-uniformly without replacement and its pair term
  is estimated for the FULL capture-weighted law by the capture-cluster finite-population estimator: between-capture pairs scaled by
  C(C - 1) / (m(m - 1)) and within-capture blocks (zero self pairs included) by C / m, for m sampled of C captures. It is exact when every
  capture is used, unbiased otherwise, and invariant to duplicated views (a capture of four identical headings is the same law as one view).
  The reviewed view-level correction moved with view counts; it is retired. The empirical marginal uses the same estimator.
- **Matched controls (F1).** At fixed radii 50, 100 and 200 m, on rows with at least two other-campaign captures: the other-campaign law
  against (a) a **support-matched** law of the same number of captures drawn at random inside the radius, and (b) a **distance-matched** law
  in which every other-campaign member is paired with the closest-in-distance capture of the query's own campaign in the radius (same count,
  approximately the same distance distribution; the achieved mismatch is reported). Both are repeated within the query's provider (other
  days of the same provider vs that provider's captures). Same count within one radius does not equalise distances by itself, so the
  member distances (median, mean) and the distance mismatch are carried with every contrast; differences are read as associations under a
  proxy unit, never as proof of persistence.

## 3. Field stage

As registered (neighbour field primary; atom field as global vocabulary and comparator), with:

- **Multi-neighbourhood ablation (F5).** `neighbour_nbr` adds lam = 1 x a node energy distance to the neighbour field's pointwise loss: for
  sampled lattice nodes (radii 50 to 800 m, 4 nodes per rung, up to 8 member captures each), the energy distance between the field's
  aggregate law over the members and the members' own views, with the neighbour rows of every member capture masked (a node cannot be
  explained by itself; the aggregate is the law the field gives when the node is unobserved). Same stop rule (pointwise teacher-space
  energy score on the stop captures) for comparability. Whether explicit multiscale supervision is needed is decided by the area-level
  comparison of `neighbour` and `neighbour_nbr`, not assumed.
- **Roles.** Primary law: `neighbour`. Location controls: `blind` (no location) and `neighbour_reassigned` (within-provider coordinate
  reassignment). Atom-field comparators: `multires`, `fourier`. Ablation: `neighbour_nbr`. Diagnostics: `multires_obs`,
  `multires_reassigned`, `multires_zgeom_detached`, `multires_zgeom_control`.

## 4. Evaluation

As registered, with:

- **Campaign-disjoint protocol (F1).** `campaign_fold:k` (k = 0..4): independence units are provider x capture-day campaigns (Google:
  provider x month, the date precision it publishes), merged when a capture spans two of them; units are assigned to five folds balanced by
  capture count (the largest unit may form a fold of its own); fit, stop and scored rows are disjoint at the unit and the stop set is
  campaign-grouped. Development rows only. This is a proxy, not proven independence: the same operator on another day stays possible, and
  photographs of the same places by other campaigns remain on the fit side by design (that transfer is what is tested). The capture folds
  are retained as the observed-territory persistence test. Restricted-context deterioration alone is never read as failure to learn places.
- **Matched comparisons (F1).** Covariates per scored row: distance to the nearest fit capture, whether that capture shares the provider,
  same-campaign fit captures within 100 m, fit support within 100 m. Paired differences (neighbour vs blind, vs k = 16 / 32 references, vs
  its reassigned control; k = 16 vs blind; the ablation vs neighbour; multires vs blind) are reported per cell of distance bin (12.5, 25,
  50, 100, 200, 400 m edges) x provider match, with the 500 m row-block bootstrap where a cell holds at least 200 rows and 20 blocks
  (descriptive otherwise). Across families, capture folds and campaign folds are pooled (each development row is scored once per family):
  per-row paired differences on the same photographs, and the capture family re-weighted to the campaign family's cell shares.
- **Area-level uncertainty (F3, amended after r3).** Overlapping lattice neighbourhoods share captures and landscape, so nodes are not
  independent. Blocks of side max(2 km, 4 x radius, 2 x the estimated dependence range of the node values) are formed; the node mean is a
  block ratio estimator with a spatial HAC variance (residual covariance of adjacent blocks added; never below the independent-block
  variance) and a Student t quantile with (blocks - 1) degrees of freedom. The procedure was chosen on development seeds and certified on
  separate, pre-registered seeds by observable regime (block count x dependence range / block side), under a rule fixed before
  certification: a regime is certified when >= 100 intervals cover the truth at >= 0.925 with an upper Wilson bound >= 0.95. An interval
  is emitted ONLY in certified regimes and carries the achieved synthetic coverage and its Monte Carlo interval; everywhere else it is
  withheld with the reason, and without a bound certification table every interval is withheld (fail closed). Means, medians,
  persistence shares and contrast rank correlations are descriptive and always reported. The certified coverage is near, not exactly,
  nominal, and sharing across block edges remains: the intervals are approximate and labelled so.
- **Relation profiles** are scored for every law (energy score) beside the band configurations.

## 5. Language and the connected interface

`place`, `word`, `photo` as registered, with explicit roles and provenance (F5): every export and answer states what is FITTED (the
neighbour field's weights; the atom field's mixture weights), what is MEASURED (teacher targets, relation profiles, empirical
neighbourhoods) and what is INHERITED (DINO.txt word similarities), and what is not claimed (a jointly trained visual-spatial-conceptual
representation, learned relations between photographs or places, conceptual learning). Roles: when an export holds a neighbour field it is the **primary** law of every
route (place: its law at the point and its aggregate over the neighbourhood's member captures, each leave-own-capture-out; word: the
field-expected term score per neighbourhood; photo: the field weight on the photograph's 50 nearest observed configurations per
neighbourhood). The atom field is reported beside it as a labelled comparator and never mixed into the primary answer. Place answers carry
the relation profile of the empirical and the primary law. Language access remains inherited DINO.txt alignment, not conceptual learning.

## 6. Release semantics (F6), acceptance and claim limits

- One plan (recipe `plan`) is executed by the driver and checked by the verifier. Every attempt is logged; a failed required stage skips the
  rest of its protocol; optional stages are attempted and reported, never counted as required. A lane is done only if no required stage
  failed, the deadline was not reached and verification passes on the artefacts themselves: complete status, recorded sha256, the code
  identity that wrote them, unbounded panels, and a panel for every required fit. Stale markers are retired at start; nothing reads markers;
  the receipt re-verifies every lane and refuses otherwise.
- Payload authentication (review r4, R4-2): an evaluation writes a completion record LAST, holding the sha256 of its row-score payload and
  summary, the identity of the rows it scored, the protocol's row identities, and the binding and digest of the atoms and of every fit it
  consumed. Release verification accepts an evaluation only if all of these still hold (and, in production, if it is unbounded and scored
  the protocol's full set); the atoms check includes the archive digest. The cross-family comparison pools a fold only after it
  authenticates, records the digests it consumed, and the production receipt re-checks them (a payload changed after comparison fails).
- Code identity: every executed module of the package, the whole read-only `biel_field` package and the entry script are bound; a missing
  required module refuses the identity. Complete fits are verified by their recorded model sha256 and binding on load; cached evaluation
  parts by their recorded sha256 (a mismatch recomputes the part).
- Execution: atoms and fits take the lane's card (shared UUID lock, busy check); evaluation-type stages (inputs, ladder, evaluate, export,
  examples, compare) run on CPU and take no card (measured: an evaluation is as fast on 4 CPU threads as on the 5090). A stall watchdog stops
  a stage whose output stays silent for 30 min (the silent display-GPU stall of campaign 2) and counts it as a failed attempt; the retry
  resumes from checkpoints / completed parts. Supported co-occurrence pairs are selected exactly as campaign 2 does, with bounded memory
  (counts among the most frequent atoms until the selection provably cannot change); reference neighbourhoods are built and reduced per
  chunk of query captures (bounded memory at 6.4 km).
- Deadline: one generation budget (`budget.json`), written once at the first lane start and read by every invocation, retry and lane; fits
  stop at a checkpoint and evaluations before a new part when it passes (resumable, not complete). Extending it is an explicit edit, an
  authorisation decision.
- Forecast (review r4, R4-1): the required timing list is derived from the executable plan and recipe (every fit variant's epoch, every
  evaluation part and area radius each protocol produces, setup, atoms, ladder, export, examples, pair selection, comparison, its
  verification, receipt, hashing); every value must be present, finite and positive, otherwise the forecast is incomplete and reports no
  total. Unmeasured variants are priced by declared measured proxies; area cost scales up with the number of field laws; fault and stall
  allowances follow the driver's settings. It is a forecast with stated uncertainty, not a wall-clock bound.
- Certified before launch: the reviewed battery plus repair known answers (duplicated / unequal / dispersed views under subsampling, full
  limit; complete and fail-closed code identity; sidecar mutation; tampered model and part; block-bootstrap coverage and withholding;
  campaign-unit disjointness and partition; support matching; matched standardisation; relation profiles; node-term masking; ablation exact
  resume) and driver failure injection (all atoms failing, required and optional failures, transient retry, deadline stop and explicit
  extension, stale marker, success reported without artefact).
- **Claim limits.** Descriptive fidelity is in-sample. Capture-fold persistence is persistence among recorded captures of the same streets.
  Campaign-fold transfer rests on a proxy unit. Geographic predictability is association, not causation. A capped fit is not converged.
  Relation profiles summarise teacher estimates. No landscape type, meaning or human validity follows.
