# ViT-L-led adaptive region discovery

Registered 2026-09-22, before this arm's real-data outputs. User: “add a separate vit-l discovery arm,
using other backbones to assess agreement after discovery and queue it after this”. Production is
conditional on this arm's fingerprinted battery passing; no automatic adoption or website change.

## Question and representation

What regions arise from ViT-L alone, including information absent from the shared FD axes?
Use all 1,024 coordinates of L2-normalised native ViT-L CLS vectors, with no dimension selection,
whitening or per-coordinate variance standardisation. Existing uid-aligned gather is the input; no
new extraction, caption, attention or GPU dependency. Regional means describe scene content, not
patch arrangement. The existing selected corpus/adaptive partition limits the domain: “ViT-L alone”
means the discovery representation and admission rule, not a newly independent corpus selection.

Use the same seeded capped draw (120 per adaptive cell), restricted to present ViT-L rows. Record
missing coverage. Capture design and F19 key are unchanged; month-only/undated images still use row
keys and cannot establish drive-independent replication. Compute native raw/residual means and
ViT-L capture halves with s44 minimum counts (8 full, 4 each half). Process coordinate blocks to bound
RAM; fixed-effects fits separate by output coordinate, so this is algebraically the same estimator.

Before testing, apply one full 1,024-by-1,024 orthogonal rotation fitted to the residual cell field,
to raw, residual and both half fields alike. All coordinates are retained; Euclidean distances and
Ward partitions are preserved. This is not dimension reduction or a promoted PCA representation.
It diagonalises zero-lag residual covariance for the existing per-coordinate GRF null. It does not
model all cross-coordinate lagged covariance; report that limitation. Save the rotation and verify
orthogonality and distance preservation. Null generation keeps all coordinates.

## Discovery and admission

Reuse s44 adjacency, smoothing, largest-component policy, K={6,8,12,16,24,32,48,64,96}, seed 0,
200 fitted smooth-field null draws, size-bin q95, half Jaccard >=0.5, raw/residual Jaccard >=0.5,
and exclusion when one capture key carries >50% of drawn frames. No peer fields enter discovery.
Admission uses these within-ViT-L tests followed by unchanged s49 neighbouring-rung persistence.
Call results **ViT-L-supported regions**, not cross-model signatures. Remove vacuous cross-backbone
pass flags from released region tables. Endpoint and ceiling limitations of s49 remain explicit.

## Agreement after discovery

After persistence, independently regionalise the saved corrected-baseline fields: 7B on FD,
AIM and V-JEPA2 on F3. These are shared-axis comparison views, not native-backbone discovery arms;
report that asymmetry and the frame used. Reuse their own valid support and count weights, smoothing,
contiguity and ladder. Save peer partitions. Join by cell id; report common-support coverage, same-K
ARI/AMI and each ViT-L region's best Jaccard across peer rungs, with the best matching rung/region.
Missing coverage is not disagreement. Agreement never modifies admission, persistence or the map.
Disagreements are findings; same-family 7B agreement is distinct from cross-family agreement.

## Certification and execution

1. Lightweight checks: coordinate-block field estimates equal a whole-matrix fit; full rotation
   preserves distances; mixed-format date parsing; best-match metrics exclude missing peer cells.
2. Re-run s44's planted/smooth/capture battery with peer inputs removed, using exactly its existing
   recovery bars (>=10/12 recovered, >=8 valid; pooled smooth rejection <=10%; capture-only exclusion).
3. Full-width checks: six smooth 1,024-coordinate synthetic fields on a small spatial lattice,
   with 16 correlated latent factors plus coordinate noise, full rotation and no peer inputs.
   Pooled sharper-than-smooth rate <=10%; 30 null draws per field, K=6/8/12, seeds 100..105.
   This is a stress test, not proof of calibration for every real covariance structure.
4. Only after all pass: fields → regions → persistence → peer agreement. Failed certification
   stops the arm. Do not loosen bars after seeing results. Separate checkpoint receipts, pinned
   code/spec and input identities; no reuse of partial outputs as completed stages.

Queue after corrected adaptive F3/FD/RAW persistence receipt and successful predecessor service exit.
Every heavy stage enters the shared memory gate, CPU only, four-thread budget. Separate output root
`graph_pipeline/outputs_v2_vitl/content_regions_native_P_20260922/`. Registration changes require a
new fingerprint and re-certification. Predecessor inputs/code are not modified by this arm.
