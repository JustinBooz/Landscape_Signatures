# Visual rarity and distant recurrence, 2026-09-29

The user's target is whether a visual form is repeated across distant places,
as in visually similar suburbs around Geneva and Zürich, or remains unusual,
as may be true of a particular historic village. The previously published
geographic-predictability score answers a different question: whether the
nearest visual neighbours lie near the query's own location. It must retain
that name and cannot serve as a standalone homogenization index.

Use the same 40,570 accepted exterior place profiles, full 1,024-direction
Euclidean metric and exact FAISS nearest-neighbour search. For every place and
geographic separation r, measure the visual distance to its 1st, 5th and 20th
closest *distant* profile. Display the full distance-by-separation curve.
The primary visual display may use a 50-km separation and the 20th analogue
to avoid an isolated accidental match, but these are display choices; 20,
100 and 150 km and the 1st/5th ranks must accompany it. Where the candidate
search is insufficient, expand it or mark that cell unsupported.

High distance means the visual profile is uncommon among geographically
separated measured places. Low distance means visual recurrence. Convert a
raw distance to its corpus percentile only as a relative visual key; a
percentile is not a probability of uniqueness or a semantic match threshold.
Retain the previous geographic-predictability curve as an independent field.
Their joint view distinguishes a regionally recurring character, a nationally
repeated form, and a visually rare form. No single scalar silently combines
them.

Checks: source-mixed and different-source donors, repeated-camera exclusions,
spatially balanced query summaries, known-answer synthetic profiles,
photographic review of low/high and cross-city nearest pairs, and sensitivity
to separation and analogue rank. This is a measured exploratory display,
not a certified homogenization claim until photo and source-split checks pass.
