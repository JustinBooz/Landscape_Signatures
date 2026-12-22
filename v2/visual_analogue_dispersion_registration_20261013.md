# Direct visual analogue dispersion

The user requests a useful mapped homogeneity heuristic from the existing landscape
model, without another trained geographic predictor. This instrument delivers that
index and its photographic support, rather than treating perceptual validation as a
prerequisite to a clearly described heuristic.

Each original supported capture retains its frozen 2,112-coordinate observed
profile. Squared Euclidean distance uses every coordinate without whitening or
renormalization. References and queries must have the same number of supported
views. The query itself and its known acquisition group are excluded before nearest
neighbours are selected. Unknown acquisition groups remain explicitly unresolved.

For each query, retrieve the closest 64 reference captures. The operating map uses
32; 16 and 64 are calculated concurrently as sensitivity diagnostics. Within each
set, each known acquisition group has equal total weight, divided among its member
captures. Unknown groups receive distinct capture keys, without a claim that they
are independent. Normalize these weights to sum to one. The homogeneity index at
distance r is H(r) = sum(j,k) p(j)p(k) 1(distance(s(j),s(k)) > r).
It measures geographic dispersion of the nearest visual analogues, not a calibrated
probability of human-perceived sameness. The complementary index is geographic
distinctiveness within this reference population. A single remote analogue cluster
does not produce high dispersion merely because it is far from the query.

Default r is 20 km, with 1, 5, 50 and 100 km also retained. These are explicit
comparison scales, not inferred boundaries. Mean analogue-pair distance, mean
visual match distance, group count, unknown-group weight, reference/query retained
patch fractions, and the maximum K16/K64 change from K32 at 20 km accompany H.
Relative match gain is max(0, 1 - weighted mean neighbour squared distance /
mean squared distance to the same-format reference population). It is a diagnostic
of relative match strength, not an empirically calibrated confidence probability.
Neither missing nor weak photographic support is assigned a uniqueness score.

The fixed bank contains original Swiss captures: the lowest seeded ID hash in
each 250 m geographic sampling stratum and supported-view-count stratum, capped
at 262,144 original records. Small two/three-view strata are retained; the remaining
budget is proportional to one/four-view representative counts. This controls
reference density and computation. No profiles are averaged, no geographic cells
define the query score, and every supported query is scored at its own location.
The bank is an approximation to exhaustive full-corpus retrieval, not a claim that
250 m is the landscape's resolution. A fixed query panel measures bank-half and
K sensitivity; photographs illustrate the actual retrieved identities.

Float32 GPU screening retains extra candidates before float64 selected-pair
distance refinement. A focused independent NumPy comparison checks selection,
exclusions and aggregation, with known concentrated/dispersed cases. Results are
resumable by original source shard and bind source, code, configuration and bank
identities. The production GPU is the otherwise idle RTX4090; unrelated jobs remain.

Publication requires complete source accounting, finite bounded monotone curves,
exact-ID photographic inspection, support diagnostics and a usable national map.
No urban/suburban ordering is imposed. Existing scientific results and the v1 site
are preserved. The map describes geographic repetition of these visual profiles;
it neither measures temporal homogenization nor establishes universal perceptual
sameness.
