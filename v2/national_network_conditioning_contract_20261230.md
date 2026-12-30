# Full national-model conditioning with pedestrian relationships

Selected by the user on 30 December 2026: “Continue. The goal is to condition the
full national model.” This supersedes the previous Biel-only next-deliverable
boundary. The spatial lane owns this implementation; panorama measurement and
qualification stay with their separate lane. The heartbeat remains paused.

## Deliverable

One reusable, nationwide conditioning layer around the frozen October national
visual model, retaining all 2,112 scene axes and its original decoder. Given a
capture or an LV95 observer position and walking distance scales, return the
local observed visual score where available, the visual context reached through
the pedestrian network, its variation, local/context contrasts and support.
Relative network position changes the context; the observed score is immutable.
No new SAE, visual encoder, learned regional model or replacement local score is
part of this implementation. This is deterministic conditioning, not a newly
trained neural adapter. The latter remains optional and is not silently claimed.

## Bound inputs and population

- October model `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`.
  Visual-only capture means are frozen rotated scene scores `z`, stored float32
  after the original float16 view-score release. Read them in place through the
  256 observed shards; do not substitute geographic `.place.npz` predictions.
- National `capture_locations.parquet` and its source enums identify 2,172,447
  panorama captures: Google, Apple, Mapillary pano and Mapillary pano CH.
  Perspective-only sources are not silently promoted to panoramas. The metadata
  census covers the entire release, not a geographic sample.
- The original capture tracks remain unchanged. Test metadata may be attached
  geometrically, but test scores are closed. Context defaults to fit-track
  observations. Selection/calibration queries are labelled as such and never
  become an untouched validation population merely by querying them.
- Partial supported panoramas remain in the catalog with both original and
  supported view counts. A complete-four-view sensitivity is available. This
  does not establish continuous-yaw invariance of the older H/Q representation;
  within-view Q is not world-oriented panorama configuration. Separate existing
  panorama-native family channels keep their own measurement identities.
- Retained `switzerland-261229.osm.pbf`, 554,469,515 bytes, supplies the national
  network. Reuse the checked access/direction/barrier policies and original OSM
  node identities. No geometric crossing, sidewalk or barrier passage is
  invented. Foot turn restrictions and area routing retain their explicit
  implementation limits. Mapped walkability is not measured pedestrian flow.

## National implementation

1. Build the complete compact pedestrian graph in float64 LV95 geometry. Store
   original way/node identities, segment attributes, barrier decisions, sparse
   routing arrays and an attachment lookup. Avoid national GeoJSON and dense
   pairwise distance matrices.
2. Attach every catalog panorama in checkpointed batches, with the existing
   10 m maximum offset and explicit unmatched/ambiguous statuses. Preserve
   original coordinates, projected position and offset. Strict/public access
   alternatives remain distinguishable. Do not call uncomputed or radius-limited
   routes disconnected.
3. Index observations by attached edge and position. For a query, perform one
   bounded shortest-path traversal to the largest requested radius, then gather
   only the eligible donor score rows. A target never contributes to its own
   context. Original acquisition group/source/time information accompanies
   support accounting; no guessed campaign identity is treated as known.
4. Return full-axis means, dispersion, signed local/context differences and
   denominators for walking-distance contexts. Distance is an explicit input,
   not a universal natural landscape scale. Uniform balls/shells and a continuous
   compact distance weighting can be inspected separately. All reductions use
   float64; original score storage is unchanged. Exact repeated capture counts
   and sampling-density limitations remain visible.
5. Expose conversion of conditioned scene coordinates to the original coefficient
   space through the saved mean/rotation. The existing model's optional `f`
   interface accepts that spatial prior, but any fusion is a separate estimate,
   never a relabelled observed visual score. No numerical equivalence is claimed
   until the conversion/interface path is checked.

## Execution, checks and completion

Use existing disks and measured workstation capacity. Current observation:
95 GiB available RAM; EXTERNAL_2 about737 GiB free. The score bank remains in place.
Initial compact-graph forecast is below20 GiB peak RAM and15 GB derived storage;
the shared gate requests28 GiB available. These are coordinator forecasts, not
user monetary limits. No paid compute, original deletion, permanent score-bank
copy or giant capture × scale × axis tensor is authorized by this implementation.

Acceptance requires the complete national graph/catalog/attachment accounting,
one functioning all-axis conditioned-query interface, exact untouched local-score
parity, independent checks of changed topology/distance/aggregation paths, and
real queries distributed across the national coverage. Such queries exercise the
implementation; they are not a representative scientific effect estimate.
Measure actual runtime, memory, output bytes and failures. Report every unsupported
position and remaining geometric limitation. Show mapped contextual differences
and support, without asserting that the network predicts visual similarity or
that a chosen radius is a discovered bodily scale.

This national implementation and measured output is the selected checkpoint.
Do not finish at another Biel pilot or a plan. If a physical resource limit blocks
a stage, retain its checkpoint and complete other runnable stages; report the
specific remaining work. Any learned-adapter experiment needs a separate fixed
loss, deployment/holdout definition and model comparison. It does not gate the
value of added spatial relationships or justify endless local-prediction tests.

Execution evidence:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230`.
The existing orchestration ledger owns live state and worker/resource accounting.
