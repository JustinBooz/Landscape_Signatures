# Field-evaluation deliverables (trained MDN, held-out spatial blocks)

- checkpoint: `bidirectional_model/checkpoints/phase4_field/best_val_nll.pt` (step 3000, hedge=True)
- queries=5000  grid=2000 m  prior bandwidth=5000 m

## 1. MDN conditional − prior gain: **+1.733 nats** (median +1.866, 77.4% positive)
quantiles: {'p05': -2.4350664138793943, 'p25': 0.1849675178527832, 'p75': 3.442805767059326, 'p95': 5.5729463577270515}

## 2. Mode localization: median **20.2 km** (P<10 km 27.4%, P<25 km 55.7%, P<50 km 73.2%)

## 3. HPD calibration: coverage@50% = 0.269, coverage@90% = 0.700, mean |ECDF dev| = 0.175
(calibrated density ⇒ coverage@x ≈ x)

## 4. Spread vs localizability (WS2a): Spearman **-0.432** (n=5,000; expected negative)

## 5. Edge survival (WS2b, CH-wide): Spearman **+0.146** over 8,799 cells

## 6. Heatmaps
- best: `bidirectional_model/eval/deliverables/heatmap_best.png`
- median: `bidirectional_model/eval/deliverables/heatmap_median.png`
- worst: `bidirectional_model/eval/deliverables/heatmap_worst.png`
- random0: `bidirectional_model/eval/deliverables/heatmap_random0.png`
- random1: `bidirectional_model/eval/deliverables/heatmap_random1.png`
- random2: `bidirectional_model/eval/deliverables/heatmap_random2.png`
