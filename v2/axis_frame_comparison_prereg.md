# Existing axis frames: common-pool comparison and dictionary evidence

Registered 2026-09-23 after the user adopted F3 as the initial interpretive frame.
Status: DESIGNED / REGISTERED; implementation and known-answer certification pending.
This is a bounded retrospective comparison, not a new discovery of axes. Geometry owns
the shared pool and scores. Other tasks consume its frozen UID joins.

## Objective and scope

Deliver useful named landscape axes this week. Start from F3, compare the older DINO-pair
FD and the new DINO variance-first frames, retain native DINO as the coverage reference,
and identify useful additions. Compare photographic coherence, capture/scope problems and
coverage separately; do not collapse them into one score or reinstate a cross-family veto.
No fresh backbone training, dictionary fitting, clustering or regionalization is required.

## Frozen inputs and first output

Use the 35,825 selected caption UIDs pinned in
`graph_pipeline/outputs_v2_7b/explanatory_axes_20260923/captions.npz`, the matching input bundle,
its spatial folds and scene weights. Verify joins and content identities; do not replace this
with a changing live caption store. Retain explicit coverage/exclusions. Pin native 7B
embeddings, F3/FD `axes_7b_v2.npy`, their means, discovery reports and historical characterization,
and the new `axes_k{16,32,64,128}.npz`/`geometry.npz` plus upstream receipts. Use completed,
separately pinned caption generations only as a later replication.

First deliverable: manifest of these input identities, one UID/row/fold/source table and
frame-specific score tables. F3 and FD use their existing signed 7B score maps and means;
do not rotate or reorder their named directions. New DINO coordinates retain their saved
orientation. Preserve zero-based native indices and provide explicit F3-01/FD-01/D64-01
display-ID mappings. Never infer an atom's identity from a numeric id alone.

Old F3/FD discovery/naming inputs can overlap these folds. The common pool supports a fairer
retrospective comparison, not independent held-out validation of the old axes. Existing
registered half-refit evidence remains separately identified.

## Coverage in native DINO

Reuse the certified weighted moment and coverage primitives with the existing whole-selector
moments. For each frame, use a rank-revealing orthonormal basis of its 7B score-map span to
measure native reconstruction; orthonormalization is for accounting, not a relabeling of
the original axes. Use the new DINO training mean as a common reconstruction intercept.
Report centered variance and training-mean-baseline reconstruction separately, with scene
weighting and all fold identities explicit. Do not sum marginal variances of correlated axes.

Show existing reported ranks: F3 30/35, FD 51/76, DINO 16/32/64/128. Also show ordered-prefix
spans of F3 and FD at common ranks 16/30/32, and the native PCA reference at every reported
rank. The PCA reference is a linear variance benchmark. A truncated prefix of the rotated
DINO64 frame is not the optimal rank-30 PCA and must not be presented as such.
Measure unions/residual increments directly, never add overlapping frame percentages.
Old-basis coverage on a newer fold remains descriptive because discovery can overlap.
No new landscape-only coverage claim is possible without a separately pinned eligible set.

## One language and photographic comparison

Apply the same frozen caption vocabulary and certified pole-contrast reader to each score
map, with thresholds fixed on folds 0/1 and descriptive readings on folds 2/3. Preserve the
historical names beside these new common-pool rankings; differing vocabulary generations
must not be compared as if their ranks were aligned. Verbatim words are candidates, not
validated meanings: format/rhetorical words and guessed locations are flagged explicitly.

For every reported direction show equal budgets: four score extremes per pole, four
deterministically sampled non-extreme images per pole, and four middle-score examples.
Where support permits, draw the non-extreme set across sources and distinct capture groups;
report missing/unknown capture identities and fallback draws. These illustrative sets are
not prevalence estimators. Preserve UIDs, scores, thresholds, sources and selection reasons.
Representative quantitative rates require a separately declared probability sample.

Use explicit qualitative review for landscape content, appearance (weather/snow/season),
capture apparatus/framing, low visibility/enclosed roads, mixed meanings and label failure.
Do not admit an axis merely because the examples or cross-model predictions look stable.
Attach historical attribution/extent results with their original scope; do not recompute
or translate old badges into new statistical claims without a registered comparison.

## Converged dictionaries: a bounded companion, not a dependency

Start with the converged 7B scene dictionary and its exact codes/decoder generation.
On the same UID pool, summarize atom activations over candidate axis poles and intermediate
bins. Inspect reproducible, sufficiently supported atoms and combinations using existing
exemplars, caption/DINO.txt rankings and capture badges. Association is descriptive because
axes and atoms share native DINO inputs. A scene atom is a latent scene feature, not
automatically a physical object or a localized image patch.

For a score map a and existing sparse reconstruction x_hat = b + sum_j z_j d_j,
the reconstructed score has contributions z_j (d_j dot a) plus the intercept. This is an
exact decoder attribution, not a causal decomposition of visible objects. Atom directions
are not orthogonal; do not assign additive explained-variance percentages to them.

A later bounded residual panel may project the existing dictionary reconstruction into
the complement of the accepted global span, preserving the global component and accounting
for the decoder mean separately. Compare the resulting reconstruction directly on the same
rows/weights, report negative gains, and measure unknown/error remainder. This does not
constitute fitting a new residual dictionary. Reconstructing well is not proof of good names.

The converged ViT-L 8x8 patch dictionary provides a separate within-image evidence channel,
using its own coordinates and measured scene/patch links; 4096-D scene axes cannot be applied
directly to its tokens. Prioritize existing seed-stable atoms and their actual heatmaps before
inventing object labels. Existing region term rankings have no accepted naming-validity count.
Do not make broad atom naming, attention production, or the held AIM/V-JEPA2 dictionary refits
prerequisites for the first axis delivery.

## Checks, outputs and execution

Before new quantitative output, certify: native span accounting against direct reconstruction;
invariance to invertible rescaling/mixing of a score map; rank-deficiency handling; correct
mean shifts; no double-counted union/residual gain; signed score/UID permutations; common
vocabulary joins; deterministic illustrative draws and explicit small-stratum fallbacks;
stale input refusal. Dictionary panels additionally need exact decoder-score identity and
direct reconstruction checks with nonorthogonal planted atoms and nonzero bias.

Stages checkpoint by pinned identities and write atomic completion receipts. Heavy work uses
the common memory gate and the existing conda environment, CPU first, without changing active
GPU priorities. Stage A pool/coverage, stage B common cards, and optional stage C dictionary
appendix are independently resumable. A failing optional dictionary join does not delay cards.
No original scientific frame, selector, dictionary or public site is overwritten.
