# Field-evaluation deliverables (trained MDN, held-out spatial blocks)

- checkpoint: `bidirectional_model/checkpoints/phase5_arch/best_val_nll.pt` (step 8500, hedge=True)
- queries=5000  grid=2000 m  prior bandwidth=5000 m

## 1. MDN conditional − prior gain: **+1.777 nats** (median +1.925, 77.9% positive)
quantiles: {'p05': -2.391861343383789, 'p25': 0.26776981353759766, 'p75': 3.4137768745422363, 'p95': 5.515844249725342}

## 2. Mode localization: median **19.8 km** (P<10 km 28.3%, P<25 km 57.3%, P<50 km 73.3%)

## 3. HPD calibration: coverage@50% = 0.325, coverage@90% = 0.699, mean |ECDF dev| = 0.148
(calibrated density ⇒ coverage@x ≈ x)

## 4. Spread vs localizability (WS2a): Spearman **-0.420** (n=5,000; expected negative)

## 5. Edge survival (WS2b, CH-wide): Spearman **+0.175** over 8,799 cells

## 6. Heatmaps
- best: `bidirectional_model/eval/deliverables/heatmap_best.png`
- median: `bidirectional_model/eval/deliverables/heatmap_median.png`
- worst: `bidirectional_model/eval/deliverables/heatmap_worst.png`
- random0: `bidirectional_model/eval/deliverables/heatmap_random0.png`
- random1: `bidirectional_model/eval/deliverables/heatmap_random1.png`
- random2: `bidirectional_model/eval/deliverables/heatmap_random2.png`
