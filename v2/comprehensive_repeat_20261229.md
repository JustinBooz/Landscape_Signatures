# Repeated visual relationships within landscape categories

29 December 2026. The larger calculation finds recurring relationships among
within-category place differences across visits and three image encoders. It
also exposes a substantial dependence on the largest acquisition group. This
is a descriptive extension of the accepted repeat evidence, not national
validation or proof of landscape meaning. Claude Fable independently replayed the calculation: **101 checks passed, zero failures**.

The user’s maximum repeat offset is **10 m**. All results below use the frozen
335-place cohort, 670 panoramas and 2,680 matched views. The prepared additional
10–20 m panel was excluded before numerical execution following that ruling.
The [protocol](comprehensive_repeat_protocol_20261229.md) and
[amendment](comprehensive_repeat_amendment_20261229.md) retain the sequence of
decisions, including failed attempts and unchanged controls.

## What this adds

The previous test asked whether the difference between two places recurred on
another visit. This extension asks whether **relationships among different place
differences** also recur. For example, if two within-type contrasts point in
similar visual directions on visit A, do they still do so on visit B, including
when the two visits are described by different encoders? That is more directly
relevant to a shared visual gradient than fitting a high-dimensional geographic
predictor to a small cohort.

Each underlying contrast remains within an exact STL/acquisition stratum. The
1,000 selected pairs of contrasts share no place, capture or recorded sequence
within a pair. They were selected from 7,870 eligible pairs by a fixed hash rule
before outcomes. Different pair products reuse contrasts and are dependent;
they are not 1,000 independent observations. Only three conservative acquisition
components underlie the original 135 contrasts.

## Recurrence across visits and encoders

Values are normalized agreement between the two visits’ contrast relationships.
They are not percentages of explained variance. Rows use visit A, columns visit B.

| Encoder | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|
| DINOv3-7B | 0.523 | 0.209 | 0.254 |
| AIM-7B | 0.214 | 0.375 | 0.230 |
| V-JEPA2 | 0.299 | 0.272 | 0.359 |

Every observed cell exceeds all 199 fixed within-stratum visit-identity shuffles.
Their medians are near zero; their central 95% ranges have upper endpoints
between 0.051 and 0.065. These are conditional descriptive controls, not national
p-values or confidence intervals. Cross-encoder agreement is smaller than most
same-encoder agreement and does not imply interchangeable representations.

| Same-encoder comparison | All components | Excluding largest component | Cross-component pairs only |
|---|---:|---:|---:|
| DINOv3-7B | 0.523 | 0.377 | 0.396 |
| AIM-7B | 0.375 | **0.038** | 0.277 |
| V-JEPA2 | 0.359 | 0.230 | 0.333 |

The exclusion retains only 66 selected pair products, versus 1,000 overall;
534 products join contrasts from different components. AIM’s loss is a material
qualification. Larger geographic and acquisition support is necessary before
claiming this is a broadly stable property of Swiss landscapes.

## Geographic scale and positional sensitivity

The following is the original signed repeat contrast divided by contrast energy,
recomputed on separately frozen disjoint graphs. Scale refers to separation
between **different places**, not the allowed displacement between repeat visits.

| Place separation | Contrasts | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|---:|
| 100–250 m | 126 | 0.478 | 0.376 | 0.423 |
| 250–500 m | 69 | 0.444 | 0.423 | 0.432 |
| 500–1,000 m | 49 | 0.436 | 0.407 | 0.382 |
| 1,000–2,000 m | 22 | 0.279 | 0.328 | 0.194 |

These are correlated comparisons with changing support, not a fitted spatial
decay curve. The relational test at 1–2 km has only 21 eligible pair products;
its V-JEPA2 correspondence is weak (0.075). All such rows remain in the outputs.

| Maximum repeat offset in a fixed contrast | Contrasts | DINOv3-7B | AIM-7B | V-JEPA2 |
|---|---:|---:|---:|---:|
| ≤2 m | 3 | 0.520 | 0.230 | 0.521 |
| 2–5 m | 37 | 0.423 | 0.318 | 0.307 |
| 5–10 m | 95 | 0.483 | 0.398 | 0.462 |

These strata cannot estimate the causal effect of displacement: different places
and acquisitions occupy them. The closest stratum is particularly underpowered.
Recorded coordinates do not establish pixel-equivalent viewpoints or certified
camera-position accuracy. New harvesting prioritizes close matches.

## Configuration arm and new acquisition

The direct regional-position experiment was implemented but produced **no accepted
ablation result**. Its original-score replay reached all 2,680 views but exceeded
the frozen numerical tolerance (1.34763 versus a limit of 1.1 half-FP16-ULPs).
It stopped before computing permutation outcomes. This small discrepancy could
reflect numerical implementation details; it does not itself prove a different
scientific model. The tolerance was not widened after observing it. Earlier
accepted Step 4 results and the mixed prediction extension remain unchanged.

The user subsequently authorized Apple and Google panorama harvesting and a
search across all available years and sources. A separate metadata-first harvest
will broaden types, geographic blocks, acquisition histories and provider
comparisons. Google temporal repeats and Apple–Google matches are separate arms;
missing Apple coverage does not disqualify a useful Google repeat. All observed
same-place pairs must satisfy the 10 m limit. The acquisition status is recorded
separately from these completed calculations.

## Reproducibility and measured work

Numerical output:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/comprehensive_repeat_geometry_le10m_20261229_r2/`.
It contains frozen graphs, 199 permutation maps, complete numerical tables, all
null vectors, operation receipts and the standalone PNG/SVG figure.
[Implementation](../scripts/landscape_qualification/national/comprehensive_repeat_geometry.py)
and [figure source](../scripts/landscape_qualification/national/comprehensive_repeat_figure.py).

The completed calculation took 18.95 seconds wall / 19.05 CPU seconds, read
105,657,088 logical feature bytes and used 309,276,672 bytes peak RSS. A prior
attempt exposed a wrong hard-coded V-JEPA2 dimension before any contrasts were
computed; the corrected preflight now reads the accepted 1,664-dimensional
header. Its 105,657,088 input bytes are retained in cumulative costs. The shared
memory gate adds about 90 seconds per admitted launch. The arrangement attempt
took 3.85 seconds numerical wall / 3.20 CPU seconds and 2,672,120 KiB peak RSS;
its failed launch/import and subsequent replay failure are both preserved.

Three actual Fable 5.2 design consultations cost $1.0118526 at the CLI’s reported
list-price estimate, not measured account credits. The independent numerical review used a further $2.0137078 list-price estimate and has its own receipt. Source fixes did not change selection, endpoints, stored observations
or scientific thresholds. No old data were deleted or precision reduced.

## Independent review

Actual Claude Fable 5.2 used independently written code, importing no production functions. It reproduced graph selection, all nine primary cells, all 1,791 shuffled values, scale results, offset summaries and component masks. Maximum discrepancy in primary geometry was 9.44e-16. The review inherited previously accepted panorama pooling, coordinate/protection labels and image-UID lineage; it did not reread the native banks. Its one numerical launch took 7.87 seconds, read 56,223,694 logical bytes and used 287,660 KiB peak RSS. No retry was needed. The [checkpoint](qualification_comprehensive_repeat_checkpoint_20261229.json) binds the outputs and review. The separate [all-years acquisition contract](panorama_all_years_acquisition_20261229.md) governs the new collection.
