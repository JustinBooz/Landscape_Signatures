# Section 6.3 field evaluation: landscape-driven vs coverage-driven

- rows=7,215,142  ref=200,000  query=5,000
- bandwidth=5000 m  k=50  elapsed=8.9s
- split=spatial_block  exclude_radius=0 m  prior_floor_eps=0.05

## joint space — LANDSCAPE-DRIVEN ✅
- conditional−prior gain: **1.914 nats** (2.761 bits), median 2.347
- queries with positive gain: 83.0%
- neighbor vs random distance: 26.1 km vs 114.9 km (ratio 0.227)
- cluster agreement lift: 24.38×
- LABES |Δ| neighbor/random: 0.621 (<1 ⇒ neighbors more alike; 12 indicators)

> Interpretation: a positive, well-separated conditional−prior gain means the image carries location information beyond the Mapillary coverage prior — the field is landscape-driven. A gain near zero means the smooth field is mostly reproducing where vehicles drove.
