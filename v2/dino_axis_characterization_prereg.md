# DINO axis characterization: delivery instrument, 2026-09-23

User authority: a set of robust, named and characterized axes this week. Target delivery:
Friday 2026-09-25. This additive characterization uses the completed registered K64 frame,
its unchanged axes and measured terms. It does not refit/select the full-data frame or
require a new global representation. Counts and coverage remain measured properties.

## Products

A browsable internal dossier for all 64 axes: stable identifiers, bipolar names composed
of measured caption terms verbatim, test photograph exemplars, per-axis native variance,
training/test term evidence, independent-half stability, geographic between/within shares,
and available AIM/V-JEPA2/ViT-L score-prediction panels. Every axis remains visible.
Names are working internal labels with explicit visual-review standing; no publication
or restoration of withdrawn element-naming claims is implied.

## Full half-refit stability, specified before this measurement

For each existing spatial training half (0,1), eigendecompose its stored FP64 native
covariance. Fit its own top-64 PCA span and caption-informed orthogonal rotation using
only that half's captioned rows, the existing min_count=50 and four-start varimax rule.
Match the resulting 64 native directions one-to-one to the frozen full-training K64
frame by maximum summed absolute cosine (Hungarian assignment); retain matched indices,
signed cosines and sign alignment. Report both halves separately and the smaller
absolute cosine per full-frame axis. This tests geometry plus orientation together;
the existing conditional rotation-half report remains a different diagnostic.

A minimum cosine of 0.8 in BOTH halves is a declared practical stability screen, inherited
from the project's axis reporting convention, not a significance threshold. Report the
complete curve and all failures. This operational screen was specified after inspection
of the first global spectrum and pole sheets; do not describe the entire exercise as an
untouched confirmatory discovery. Peer agreement never vetoes a DINO axis.

## Interpretation and review

Working names come from training-pole top terms; held-out terms, contrast magnitudes,
support and images are shown beside them. Inspect photographic consistency at both poles,
mixed qualities, and source/view/weather context. A stable direction with an incoherent
label remains an axis awaiting a better measured-term label. A readable unstable direction
remains exploratory. No arbitrary small axis count, 90% reconstruction target, completed
caption backfill, new regional map, attention pass or patch pass gates this week's dossier.
Later completed captions provide replication/refinement and do not silently rewrite the
frozen generation. Full source/capture sensitivity is reported as incomplete until tested.

## Certification and provenance

Reuse the certified covariance, eigensystem, term-loading and varimax primitives unchanged.
Before the new refit measurement, test matching against exact sign/permutation answers,
changed subspaces, deterministic identity, and independent planted-factor half refits.
Pin the delivery script and this specification plus the existing instrument identity.
Write an all-pass marker only after the tests pass. Full refits require that marker and
verified fit/snapshot/semantic receipts. Atomic outputs and a completion receipt permit
safe stage resume; already completed half fits skip only with matching identities.
The dossier is a descriptive renderer of those artifacts, not a new naming-validity test.
