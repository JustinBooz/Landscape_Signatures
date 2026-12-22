# Fixed, auditable evaluation of compositional precedent retrieval and local contextual comparison for the Biel tool (contract, 2026-09-30; user directive 16:30 §5; nothing run)

The Biel tool's purpose is to return observed environments that are compositional precedents for a query view and to
compare a place's arrangement with its surroundings. A retrieval is not successful because it optimises its own
distance; it is successful when independent judges, or independently established structural correspondence, say the
returned views are precedents. This contract fixes the query set, the candidate pool, the compared methods, the judgment
protocol and the statistics before any retrieval is read. `human_validation: not_run` until real judgments exist.
Recurring patterns are descriptions of what was observed, never prescriptions for good design.

## 1. Query set and candidate pool (fixed once, hashed)

- Candidate pool: the outer-test rows of the corrected evaluation generation (`place_eval_v2`, seed 20260930) at Biel,
  buffer applied; later generations add the expanded collection under the same rule (outer test only).
- Queries: 120 rows drawn from the pool stratified by 500 m block (≤ 2 per block), provider, capture year and exterior
  share, plus 30 rows drawn from the least-common arrangement decile (the 10 % of pool rows with the largest code
  distance to their block's median under the full model) so that unusual arrangements are tested, not only typical ones.
  The list is written once (`queries.parquet` with the sha of the pool) and never re-drawn.
- Excluded from every candidate list: the query itself, frames of the query's sequence within 50 m, and exact pixel
  duplicates (sidecar `pixel_sha256`).

## 2. Compared retrieval methods (the same queries and pool for all)

| method | distance |
|---|---|
| full place code | cosine on the full model's 64-d image code |
| content + nuisance code | cosine on the fair-prior model's image code (content-at-a-position, no arrangement) |
| composition only | cosine on the 512-atom activation shares (no encoder) |
| geometry only | cosine on the geometry-only model's image code |
| random | uniformly drawn from the pool (floor) |
| location | nearest by camera position (what a map would return; the tool must beat it on composition, not on distance) |

Each method returns its top 5 for every query. Judgments are collected on pairs (query, candidate) drawn from all
methods' lists, blinded to the method; a candidate returned by several methods is judged once.

## 3. Judgment protocol (independent assessors)

- Assessors: at least three people who did not build the model, given the query image, one candidate image, and the
  written question "Is this a compositional precedent for the query: the same kind of arrangement of the same kinds of
  elements at the same ranges, allowing a different place, season, camera and viewpoint?" with answers
  yes / partly / no / cannot judge, and a free-text reason. No map, no provider, no date, no method shown.
- Every assessor sees every pair in an independently shuffled order; 10 % of pairs are repeated for within-assessor
  consistency; 10 % are control pairs (random candidates) for floor calibration.
- Interface: the existing judgment contract (`downstream/human_interface.py`, v1: `import_judgments` → `not_run` until a
  file with the registered columns exists); the judgment file records assessor id, pair id, answer, reason, seconds.
- Agreement: Krippendorff's alpha over assessors; a method's score is the share of its top-5 pairs judged yes or partly,
  averaged over queries, with a block bootstrap over query blocks; differences between methods are paired over queries.
- Reading rules, fixed now: the full code must exceed the content + nuisance code and the composition-only code with
  paired intervals excluding 0 to claim arrangement-aware retrieval; it must exceed the random floor by more than the
  within-assessor inconsistency; a method that does not exceed location is a map, not a retrieval tool. Assessors'
  reasons are kept verbatim as evidence, never as names.

## 4. Independently established structural correspondence (the non-human check)

The Biel acquisition ledger records Apple Look Around, Google Street View and Bing Streetside panoramas with positions,
headings and dates, and Apple captured the square twice (2021 and 2025). Pairs from different providers, or different
dates of one provider, within 5 m with headings within 15° are **candidate** corresponding views: location and heading
make correspondence plausible, they do not establish that the two photographs show the same structures (a lorry, a
rebuilt facade, a grown hedge, a different lane). A pair becomes an **established** correspondence only after independent
verification on the images themselves: sparse feature matching with a geometric check (matched keypoints consistent with
one fundamental matrix or homography under RANSAC, inlier count ≥ 40 and inlier share ≥ 0.3) and, where MoGe depth exists
for both, depth-consistent reprojection of the shared exterior region (median relative depth error ≤ 0.15 after the
relative pose). Pairs that fail verification are kept as candidates with their failure reason; they never enter the
statistic. This distinction is the same distinction the whole programme draws between place and location: a shared
position is not a shared arrangement.

With established pairs: the independent-capture persistence test that the corrected evaluation reports as unsupported
(registration §3 Q7), and a retrieval check without judges: for a query drawn from one side of an established pair,
the method's rank of the corresponding view among the pool, against the rank of same-block non-corresponding views.
Rules: ≥ 200 established pairs before the statistic is reported; ranks with block bootstrap; no viewpoint invariance is
demanded (the corresponding view may legitimately rank below a closer arrangement), so the statistic is a description,
not a pass / fail; the verification receipts (inlier counts, depth errors) are published with it.

## 5. Local contextual comparison

For each query, the tool also returns the distribution of codes in its 500 m block and in the 5 km surroundings (image-
weighted and capture-balanced, with support counts) and the query's position in that distribution (percentile of code
distance to the block median). The evaluation checks only that these are computed on outer-test rows, carry support
counts, and never collapse a block to one vector; there is no correctness target for a distribution.

## 6. What is preserved and what is never claimed

Unusual arrangements enter the query set by construction (§1); fine detail is judged from the full-resolution images,
not from the 8 × 8 substrate; viewpoint variation is allowed by the question's wording; uncertainty is carried by the
cannot-judge answer and the bootstrap. Nothing here measures aesthetic quality, design quality or human experience of
the place; a frequently returned configuration is a frequent observation, not a recommendation.

## 7. Status

Contract only. Requires: the corrected evaluation generation's outer test (running), the acquisition ledger's panorama
positions (running), three assessors (not recruited), and the user's approval of the question wording (§3) before any
judgment is collected (instrument text needs approval).


## 8. Implementation of §4, registered before any verification is read (2026-10-02 14:40; Goal 13 priorities 2 and 5)

- **Candidates.** Among the 30,000 matched rows, capture points (panoramas or single photographs) within 5 m of each other from
  different providers, or from one provider in different months. Headings are not used to propose candidates (the user's ruling
  of 2026-08-27: heading metadata is unreliable); every view of one capture point is tried against every view of the other.
  Sized at 14:37: 1,640 capture-point pairs (1,359 Apple–Google), 11,867 view pairs.
- **Geometric verification.** On the 518 × 518 crops the extractor sees (shortest edge 518, centre crop): SIFT (1,000 features),
  ratio test 0.75, RANSAC for a fundamental matrix and for a homography (1.5 px, confidence 0.999); established geometrically when
  the better model has ≥ 40 inliers and an inlier share ≥ 0.3 of the ratio-test matches. Per capture-point pair the view pair
  with the most inliers is its corresponding view pair (one correspondence per capture-point pair).
- **Depth consistency** (where both views have a known field of view and MoGe 33 × 33 depth): relative pose from the essential
  matrix of the inliers in normalised coordinates; depths read at the inliers' cells (validity ≥ 0.5); the translation scale fitted
  by least squares; established when the median relative depth error ≤ 0.15 over ≥ 15 points. MoGe cell depth is taken as depth
  along the optical axis. Pairs without the depth check are reported as *geometric only*; only *established* pairs (both checks)
  enter the statistics, as §4 requires; the counts of each status and every failure reason are published.
- **Statistics (≥ 200 established pairs, else reported as insufficient).** For each corresponding view pair: (i) *persistence*:
  cosine of the two views' codes against the cosines of each view to the other capture's non-corresponding views in the same 500 m
  block, per method; (ii) *retrieval without judges*: rank of the corresponding view among all views of the other capture point's
  block. Block bootstrap over blocks. Methods available now: the full place code of S1b arms B and D, the content profile
  (pinned-atom shares, no encoder), the arrangement-reassigned pattern profile, the location baseline (camera distance); the
  content + nuisance and geometry-only codes are added when their corrected-generation models exist.
- **Cross-capture stability is not temporal continuity (priority 5).** Every statistic is reported separately for pairs captured
  in the same year and pairs captured years apart; neither is read as recognisable change, which needs longitudinal evidence and
  judgments (not collected).
