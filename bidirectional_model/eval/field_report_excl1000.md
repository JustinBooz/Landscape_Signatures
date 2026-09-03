# Section 6.3 field evaluation: landscape-driven vs coverage-driven

- rows=7,215,142  ref=200,000  query=5,000
- bandwidth=5000 m  k=50  elapsed=8.8s
- split=spatial_block  exclude_radius=1000 m  prior_floor_eps=0.05

## raw space — LANDSCAPE-DRIVEN ✅
- conditional−prior gain: **1.142 nats** (1.647 bits), median 1.467
- queries with positive gain: 73.5%
- neighbor vs random distance: 54.1 km vs 116.4 km (ratio 0.465)
- cluster agreement lift: 22.61×
- LABES |Δ| neighbor/random: 0.645 (<1 ⇒ neighbors more alike; 12 indicators)

> Interpretation: a positive, well-separated conditional−prior gain means the image carries location information beyond the Mapillary coverage prior — the field is landscape-driven. A gain near zero means the smooth field is mostly reproducing where vehicles drove.
