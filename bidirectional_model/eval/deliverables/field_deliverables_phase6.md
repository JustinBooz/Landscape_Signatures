# Field-evaluation deliverables (trained MDN, held-out spatial blocks)

- checkpoint: `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt` (step 3500, hedge=True)
- queries=5000  grid=2000 m  prior bandwidth=5000 m

## 1. MDN conditional − prior gain: **+1.660 nats** (median +1.680, 75.9% positive)
quantiles: {'p05': -2.3332980155944822, 'p25': 0.07312440872192383, 'p75': 3.260119915008545, 'p95': 5.647573471069338}

## 2. Mode localization: median **20.3 km** (P<10 km 28.1%, P<25 km 56.0%, P<50 km 71.9%)

## 3. HPD calibration: coverage@50% = 0.304, coverage@90% = 0.687, mean |ECDF dev| = 0.158
(calibrated density ⇒ coverage@x ≈ x)

## 4. Spread vs localizability (WS2a): Spearman **-0.398** (n=5,000; expected negative)

## 5. Edge survival (WS2b, CH-wide): Spearman **+0.150** over 8,799 cells

## 6. Heatmaps
- best: `bidirectional_model/eval/deliverables/heatmap_best.png`
- median: `bidirectional_model/eval/deliverables/heatmap_median.png`
- worst: `bidirectional_model/eval/deliverables/heatmap_worst.png`
- random0: `bidirectional_model/eval/deliverables/heatmap_random0.png`
- random1: `bidirectional_model/eval/deliverables/heatmap_random1.png`
- random2: `bidirectional_model/eval/deliverables/heatmap_random2.png`
