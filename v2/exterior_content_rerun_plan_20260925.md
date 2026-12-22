# Exterior-content rerun: analysis generations and a road-surface control

Registered 25 September 2026 in response to the request for a coherent
rerun on non-confounded images and image parts. This is a design for the
next *generation*, not a certification of the current region masks or a
claim that any clean-exterior corpus already exists. The user has raised
paved-road suppression as a possible confound control. Roads remain valid
exterior content under the 24 September scope ruling, so the road arm is
a matched sensitivity analysis, never an automatic exclusion from the
primary exterior generation.

## Unit and population

Keep all 16,576,564 original rows in the provenance ledger. For every
decodable image store one 8×8 lattice with explicit `exterior`,
`nuisance`, and `uncertain` evidence, plus an intact-image indicator,
source, original UID, code-shard row, archived-image hash, retained-region
count and reason for every suppressed or uncertain cell. The 8×8 cell is
the first filtering unit; an image with a dashboard or cabin foreground
but a visible street, field or mountain is mixed, not rejected wholesale.
Zero existing capture/tunnel bits alone cannot mean exterior: the fresh
160-photo and prospective 192-photo audits found missed interiors and
non-environmental images. Keep a review queue for those cases. No geodata,
caption words, source, or screen position alone determines the cell label.

Keep **appearance** as an orthogonal annotation, not a fourth mutually
exclusive content class. Snow, clouds, rain, darkness and glare can sit
over a real exterior; only a cell with no recoverable environmental
content is a candidate for suppression. For each retained cell, record
continuous appearance evidence separately so axes can be characterized
and tested conditional on season/light/weather. Record capture apparatus,
enclosure and non-environmental content as distinct nuisance reasons;
their mechanisms and source distributions differ. The road-surface
flag is another orthogonal overlay, confined to the sensitivity arm.

The mixed-atom localization review of 25 September gives a concrete
boundary case: atom 1404 covers painted exterior asphalt in one
selected photograph, while atom 1109 concentrates on visible vehicle
bonnets in two motorway photographs. Consequently, neither global
mixed-atom deletion nor global restoration is eligible as the clean
primary generation by itself. The evidence ledger must resolve
atom response in the context of an actual image cell. Candidate
rules may prioritize review, but should not equate a bottom row,
source, atom name, DINO.txt term or caption with a semantic mask.
The exact-part attribution of the frozen 192-photo panel supplies a
bounded review queue: inspect the largest mixed-atom contributions
and their response overlays, then sample independent photos and cells
across sources, places and seasons before promoting any context rule.
Atom 1109's lower-edge recurrence and atom 1404's pavement examples
are challenge cases for that audit, not target labels or frozen cutoffs.

The immediate primary numerical arm retains high-confidence exterior
cells, passes through genuinely intact exteriors, and marks ambiguous
cells rather than silently calling them clean. The existing region-first
reconstruction is the checkpointed mechanical prototype, not the
semantic certification of that arm. Its 8×8 tokens were encoded in the
context of the full photograph: subtracting a nuisance cell does not
remove all contextual influence on neighboring tokens. Quantify this
limit with photographic and perturbation checks, then describe the arm
as *region-suppressed* rather than literally re-encoded clean scenery.
Keep the raw scene and currently available part-suppressed vector as
comparators, and report excluded-row and retained-area distributions by
source and place block.

## Paired road-surface sensitivity

Within the same certified exterior cells, identify **paved carriageway
surface** separately from curbs, sidewalks, buildings, vehicles, street
furniture, adjacent vegetation, terrain, bridges and road geometry.
Road-surface evidence must be checked on exact photographs across
urban/rural, dry/wet, snow-covered and different capture sources. Existing
capture bits or global road-associated atoms are not pavement masks;
both may fire on useful streetscape or image artifacts. Broad regions
and context-dependent atoms should remain uncertain unless finer
localization supports them. Pair each image's standard retained-part
vector with a road-surface-suppressed vector, preserving the exact UID,
source, place, fit population and downstream settings. Report the share
of retained cell/code mass removed and the fraction of photos for which
road surface cannot be separated from useful surroundings. Do not infer
that removing roads improves geography merely because a geographic
score changes.

## Downstream dependency order

1. Freeze and certify the part-evidence generation: exact UID/code/bitmap
   alignment, held-out cell photographs including mixed images, source
   balance, missed interiors, and preservation of valid exterior.
   Publish uncertainty and failure rates at the reviewed scale.
2. Reconstruct checkpointed ViT-L vectors from the same region codes,
   decoder and explicit retained-cell lattice. Build a dense, original-row
   variant with zero/unusable rows recorded, never silently dropped.
   Keep all per-row masks and receipts so a frame or part can be traced
   into every downstream result.
3. Rerun full-data native geometry and all co-equal clustering paradigms
   on that variant, then national/city regionalization and global/local
   axes. Compare on matched rows to raw ViT-L and the existing filtered
   controls, with source-balanced and geographic-blocked stability.
   Check that explanatory gain is not purchased by disproportionate
   removal of rare, urban or winter exteriors. Run the road arm with the
   same rows and settings; changes in axes or geographic structure are
   sensitivity findings, not an automatic preference for that arm.
4. Fit cross-backbone F3 on a separately certified **intact-photo**
   population, where DINO, AIM and V-JEPA vectors refer to the same
   pixels. Mixed-image ViT-L part vectors may be projected into that
   frame, but whole-scene AIM/V-JEPA scores are not matched part-level
   witnesses. A true all-image part-level cross-backbone refit would
   require equivalent peer part encodings and a new alignment check.
5. Draw axis/cluster/region photographic exemplars from the actual
   retained content. Whole-photo captions can be reused as evidence only
   for intact images. For mixed images, caption the retained regions or
   localized exterior parts under the registered prompt-free route;
   report which region and mask each caption describes. Derive measured
   terms and names afresh, verbatim, with precision and counterexamples.
   Never transfer an old whole-photo label onto a masked part.

The first numerical comparison should be a matched-row pilot using the
existing region-first variant and reviewed photographic controls. Do not
launch a costly full geometry or caption rerun as if the prototype were
already a certified clean-exterior population. After the cell-level
adequacy check, promote a frozen mask generation, then run the existing
resumable instruments under a new variant. No webapp release follows
until the v2 programme concludes.

## Executable generation contract

Freeze a `mask_generation_id` before any fitting. The original-row ledger has
one entry per corpus row and a 64-cell keep/uncertain/nuisance bitmap, with
reason bits, evidence source, original-image identity, and a content hash.
Store the road bitmap separately under the same generation ID. Each embedding
receipt records its parent mask ID, region-code shard hash, decoder hash,
normalization rule, retained-cell count, and output-vector hash. The primary
and road-suppressed arms use the **same eligible row set**; rows whose road arm
has too little retained content are explicitly unusable in both paired
comparisons, not silently replaced by zero vectors. Keep the full 16,576,564
row index and an explicit reason for every unusable row.

Downstream stages consume only the frozen embedding-generation manifest:
native geometry, co-equal clustering, geographic regions, global and
conditional axes, photographic exemplars, localized captions, and finally
measured labels. Every product records the manifest ID and its exact fit or
scored row set. This makes the chain reproducible and prevents an axis fitted
on one mask from being named using photographs or captions from another.
Checkpoint each shard; rerun only descendants whose input hash changes.

At the current 8×8 resolution, a road pixel mask is not automatically a road
**cell** mask. In an exploratory count on the 96 disjoint apparatus-holdout
photos, the pinned imported segmenter assigned at least 20% road pixels to
1,032/6,144 cells, but only 596 cells were at least 80% road. The remaining
436 cells in the 20–80% band mix road and other visible content at this scale.
These are model outputs on a source-balanced review set, not validated corpus
fractions or adopted mask cutoffs. A road sensitivity should suppress only
photographically verified road-dominant cells, hold mixed cells as uncertain,
and report the amount of non-road exterior lost. If that loss is substantial,
the appropriate road control needs finer localized parts or a different
representation; an 8×8 deletion cannot claim to isolate pavement.

The subsequent independent apparatus transfer also exposes a limit of the
primary 8×8 mask, not just the optional road arm: some proposed
camera-vehicle cells visibly contain roadside/road content even when the
imported component covers almost the entire cell and the apparatus atom
responds there. See
`review_2026-09-25/apparatus_gate_cell_boundary_review.md`. Such cells
must remain uncertain in the first conservative generation. Where they
carry substantial explanatory mass, use a finer pixel/part segmentation
and re-encoding audit rather than asserting that a whole 8×8 code can
separate its internal contents. Report retained exterior loss explicitly
before claiming adequate isolation.

Part-suppressed vectors reconstructed from existing ViT-L region codes are
the quickest comparable generation. Those tokens saw the full original image,
so this is an *ablation of pooled regional response*, not an independent
re-encoding of the cropped exterior. A smaller exact-pixel re-encoding audit
must measure contextual leakage before the result is called clean. The
cross-backbone F3 intact-photo fit may anchor interpretation, but AIM and
V-JEPA whole-photo vectors do not become part-level peers just because a
ViT-L vector was masked. Full part-level cross-backbone refitting is a later
generation requiring corresponding part encoders and identity checks.

**Adequate isolation for this purpose** means an independent,
source-stratified part audit supports preservation of visibly exterior
content and measured reduction of interiors/apparatus, while tightening
or relaxing plausible mask boundaries does not change the interpreted
axes, regions or clusters beyond their source/place split-half
uncertainty. Record both error directions and unresolved cells. This
criterion is tied to the stability of the scientific conclusions,
rather than a claim of perfect segmentation or one arbitrary national
accuracy percentage. If a confound still defines a leading axis pole,
that axis remains a confound coordinate even if aggregate error is low.

## Evidence update after blind all-source cell validation

The 96-photo source- and bit-stratified panel completed after this
generation contract was drafted. Relative **within-image** ViT-L region
atom evidence transfers strongly: landscape-consistent mass ranks E
above C with mean per-photo AUC 0.951 over 43 mixed photographs;
capture-consistent mass points toward C with exterior AUC 0.056.
This passes the predeclared *ranking* gates, but the existing hard bits
still miss 154 of 338 nuisance cells in those mixed photographs and
1,010 of 1,426 nuisance cells across the full challenge. The sample
was deliberately enriched for old-bit positives and is not a national
error-rate estimate. Full results and counterexamples are in
`review_2026-09-25/within_image_atom_validation_result.md`.

Therefore the next candidate must explicitly separate **scene
sufficiency** (is any readable exterior present?) from **part ranking**
(which regions of a mixed image are exterior-like?). A relative rank
cannot rescue a wholly enclosed tunnel or a blur-only image. The
scene-sufficiency instrument should use frozen scene/region-atom
distributions and cross-backbone whole-view evidence, with exact-photo
controls; caption and geodata may characterize or challenge it but
cannot decide the visible-content label. For mixed images, report a
curve of exterior loss versus nuisance reduction under a family of
within-image rank rules, keep ambiguous boundary cells uncertain,
and test a frozen operating point on another independent panel before
building the primary embedding generation. No already available
model-class bit or arbitrary cutoff is promoted by the AUC result.

A post-label exploratory sum of capture and tunnel role shares improves
within-mixed-photo nuisance ranking on the 96-photo panel (AUC 0.975),
but a part-only cutoff damages wholly exterior photographs and cannot
remove an entirely non-exterior scene. It remains a *candidate score*
for prospective evaluation, not a mask. See RESULTS §3m and its
checkpointed `joint_nuisance_audit` curve. Freeze a new all-source
challenge before reading its score or labels, then certify both the
scene-sufficiency decision and the E/C/U part rule on that panel. Only
then should a full-corpus generation enter the expensive geometry and
caption chain.

The prospective all-source test passed the predeclared **rank** gate,
but its threshold curves demonstrated that a hard role-score mask
deletes valid exterior pavement. For the next primary numerical
generation, **keep all atom dimensions in retained E cells**; the
dictionary's global `capture-consistent` role nominates review, not
global atom deletion. The existing globally filtered reconstructions
remain comparators. The exact 96-photo all-atom E-cell pilot and its
decoder-gap measurement are reported in RESULTS §3m and
`review_2026-09-25/within_image_joint_nuisance_result.md`. A separate
road-surface arm remains useful because road can dominate axes, but it
must not redefine the primary target as scenery without roads.
