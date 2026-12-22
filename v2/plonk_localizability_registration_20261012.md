# Conditional geographic localizability in the frozen landscape representation

User authorized implementation on 2026-10-12. This first fit estimates a continuous,
potentially multimodal `p(location | observed capture profile)` and produces
probability maps before a national website replacement. Geographic entropy is
the target, following [PLONK Eq. 19](https://arxiv.org/html/2412.06781v1).
The existing distant-resemblance products remain comparisons.

## Representation and population

Use model `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`.
All 2,112 frozen, observed, unwhitened capture coordinates enter the predictor.
No current geographic prediction, query coordinates, provider, caption, region
label or reference-image selection is an input. Subtract a training mean and
divide by one training scalar RMS for optimization; no per-image normalization,
per-axis whitening or dimension truncation. Panorama views already share one
recorded capture in the supplied arrays.

The first fit is a reproducible computational cohort, not the whole-corpus final
fit: 262,144 hash-selected fit captures, 16,384 tuning captures and 16,384
confirmation captures. Every source remains eligible. Original capture track 0
supplies training; whole-group hashing divides track 1 into tuning and confirmation.
Tracks 2 and 3 remain unread as feature values. Within the tuning cohort, another
whole-group hash separates architecture selection from temperature fitting.
Confirmation is inspected only after those choices are frozen. These counts are
cache/runtime budgets, not claims about adequate data or landscape dimensions.
Report realized counts, geographic/source coverage and learning trajectory.

All selected rows retain authoritative IDs, float64 coordinates, group IDs,
support and source columns, score-shard identities and original model binding.
Only Mapillary currently has verified acquisition-group eligibility; other
providers' nominal held-out groups cannot certify independent acquisition.
Report verified-acquisition and all-capture outcomes separately. The frozen visual
basis has seen fit captures; this measures a new geographic head conditional on
that basis, not independent validation of the whole representation. This initial
experiment measures new captures in sampled geography; extrapolation to entirely
withheld territories remains a separate comparison, not an implied result.

## Continuous density and geographic support

Fit a small conditional full-covariance Gaussian mixture in continuous LV95.
Coordinates are centered at (2,660,000, 1,190,000) m and divided by 100,000 m
before float32 conversion. Mixture counts 8, 32 and 128 are an initial numerical
capacity ladder, not geographic classes. Hidden width 128 is an engineering
starting capacity. Every component's weight, centre and covariance can vary with
the observed visual vector. A 1 m Cholesky-diagonal floor is numerical protection,
not a spatial-resolution claim. Capacity-bound winners remain flagged for a
larger fit; no natural number of modes follows from this ladder.

Train by continuous negative log likelihood. Select epoch snapshots, stopping
and numerical capacity by Swiss-conditioned tuning likelihood on a fixed
1,024-capture computational panel from the architecture groups; record full raw
tuning likelihood as well. Record every epoch and checkpoint/resume. Initial maximum 30 epochs and patience
5 are operational limits; hitting a limit is not convergence evidence. Fit an
image-free mixture to the same training coordinates as the geographic-prior
baseline. This establishes whether visual conditioning improves prediction over
the photographed-location distribution. Neither caption meaning nor attractive
posterior maps select the model.

Let `q(s|z)` denote the fitted density on the plane and `D` Switzerland. The
reported national distribution is `q_D = 1_D q / Z_D`. Use the held official
BFS Country G1 2025 EPSG:2056 polygon, with its source archive and member hash.
Report boundary exclusions and raw outside-domain mass. Do not silently buffer
the border or report zero loss for an outside-domain observation. A finite
mixture is a numerical density family; it does not turn the country into bins.

Apply the same conditioning and coordinate Jacobian to model selection,
temperature comparison, final likelihood, entropy, credible-region coverage and
maps. Train on the unbounded proper likelihood; select the fitted density using
the Swiss-conditioned tuning likelihood. Scale covariance with a positive
temperature fitted only on its reserved tuning groups, retaining the unscaled
comparison. No sharpness-increasing guidance or per-image adjustment is used.

## Scores and checks

Sample the conditional density and evaluate its log density. Polygon rejection
gives samples from `q_D`; an independent pilot chooses a bounded Monte Carlo
budget, and the measurement draw estimates normalization and uncertainty.
Entropy in declared km² units is `H_D = log Z_D - E_D log q_km2`.
Report localizability `-H_D`, effective area `exp(H_D)` km² and MC error. Also
report `log(area(D)) - H_D`, concentration relative to a uniform national area;
this is not a removal of capture-prior effects. Retain the image-free prior's
entropy and per-query held-out log-density improvement.

Two narrow, distant modes may have the same entropy as adjacent modes. Preserve
the probability map and `P(distance(S,S') > r | z)` for independently sampled
location pairs, with r=1/5/20/50/100 km as readable scale diagnostics, not a single
adopted boundary of sameness. Never use all-pairs geographic matrices. Area-level
summaries later aggregate per-capture scores; multiplying correlated panorama
views into artificial confidence is prohibited.

Acceptance for this first delivery means reproducible numerical density/sampling
checks, sealed confirmation results for density gain and probability-region
coverage, explicit MC precision and a model-derived photographic gallery. It does
not require every model to succeed. Report group-aggregated uncertainty and
provider results; do not choose a pleasing score sign or anticipated place ranking.
Cross-provider transfer, spatial-prior standardization, larger training/capacity
fits and national scoring remain explicit subsequent work if not completed here.

## Engineering and artifacts

Output `/media/jubooz/DISK_4/plonk_localizability_20261012/`, isolated from the
released model. Preparation reads only selected mmap rows rather than copying
the full 80 GB scores. CPU work uses the shared gate, 12 CPU equivalents and
24 GiB cap; occupied GPUs and unrelated jobs are preserved. Register input/code
hashes, selectors, chosen parameters, training curves and all failure states.
No cloud spending. Resume only matching identities, never silently accept a
stale checkpoint. Gallery examples come from held exact-photo IDs in the new
confirmation group half and keep their prior illustration-selection caveat.
Full photographs are context illustrations, not claims that masked pixels
entered the representation. Public release follows the first-fit review.

## Numerical repair, 2026-10-13

The first run stopped before confirmation: one of 1,024 selection captures yielded
62 country-interior draws against the former 64-draw numerical check, although
its density was finite. The complete partial fit and source are archived under
`failed_run_20261012/`. Refit using an independent 128-draw pilot to allocate
1,024–65,536 fresh normalization draws per query, targeting at least 128 accepted
draws using a conservative pilot bound. At least 32 accepted draws make the
log-normalizer evaluable, with Monte Carlo error retained. These are integration
budgets, never image-admission or landscape thresholds. An unevaluable epoch
is recorded and excluded in full from snapshot selection; it cannot terminate
an otherwise finite fit or improve results by dropping individual queries.
Original calibration/test feature values remain unopened.
