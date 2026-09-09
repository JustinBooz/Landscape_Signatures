# Maximum-extent test — utonia, cycle 2024

| level | R m | sites | fill (median, min) | src mix (median %) | between/within dist | ρ(site dist, geo dist) | enc s | vox |
|---|---|---|---|---|---|---|---|---|
| L5 | 1600 | 7 | 1.00, 1.00 | pts 0 / dsm 100 / dtm 0 / glo 0 | 2.83 | -0.02 | 0.22 | 258987 |
| L6 | 3200 | 7 | 1.00, 1.00 | pts 0 / dsm 99 / dtm 1 / glo 0 | 3.01 | -0.36 | 0.21 | 258428 |
| L7 | 6400 | 7 | 1.00, 1.00 | pts 0 / dsm 38 / dtm 60 / glo 2 | 3.84 | +0.06 | 0.22 | 247296 |
| L8 | 12800 | 7 | 1.00, 1.00 | pts 0 / dsm 0 / dtm 0 / glo 100 | inf | -0.06 | 0.21 | 247804 |
| L9 | 25600 | 7 | 1.00, 1.00 | pts 0 / dsm 0 / dtm 0 / glo 100 | inf | -0.19 | 0.20 | 245581 |
| L10 | 51200 | 7 | 1.00, 1.00 | pts 0 / dsm 0 / dtm 0 / glo 100 | inf | -0.08 | 0.19 | 246108 |
| L11 | 102400 | 7 | 1.00, 1.00 | pts 0 / dsm 0 / dtm 0 / glo 100 | inf | +0.22 | 0.19 | 246960 |
| L12 | 204800 | 7 | 1.00, 1.00 | pts 0 / dsm 0 / dtm 0 / glo 100 | inf | +0.31 | 0.21 | 245376 |
| L13 | 409600 | 7 | 0.99, 0.98 | pts 0 / dsm 0 / dtm 0 / glo 100 | inf | -0.01 | 0.19 | 240846 |

## Field levels (windows; nodes = 25 m field cells)

| level | R m | sites | cells | between/within dist | ρ(site dist, geo dist) | enc s | vox |
|---|---|---|---|---|---|---|---|
| W1 | 100 | 7 | 7967 | 1.14 | +0.05 | 0.99 | 349198 |
| W2 | 200 | 7 | 11891 | 1.15 | +0.28 | 2.06 | 656885 |
| W3 | 400 | 7 | 17119 | 1.13 | +0.29 | 4.06 | 811380 |
| W4 | 800 | 7 | 18515 | 1.18 | +0.05 | 0.70 | 255704 |

Reading: fill < 1 at a far level = the far-field supply does not reach (border of the national mosaic or NaN sea); between/within → 1 and ρ → flat = saturated; ρ(site distance, geographic distance) should rise with R and then flatten — that flattening radius is the measured reach of place context.

## Reading of the seven-site run (2026-09-04 23:02, wall clock)

Sites: Montreux 2559-1142, Geneva 2500-1117, Basel 2611-1266, Rorschach 2757-1260, Scuol 2817-1186, Chiasso 2719-1081, Zermatt 2623-1096. Encoder Utonia, cycle 2024 (per-tile latest survey), bf16.

- **Supply reaches everywhere.** Fill is 1.00 at every site for every level through L12 (204.8 km); L13 (409.6 km) reads 0.98–0.99 because the disc leaves the CH+410 km GLO-30 mosaic. The source hand-over happens as designed: 100 % national 2 m DSM at L5–L6, DSM/DTM 38/60 at L7 (voxel 20.7 m crosses the 30 m DSM limit), GLO-30 alone from L8. No NaN sea, no OOM (voxels 240–260 k at every far level; 0.19–0.22 s per node).
- **The far levels are computed but not yet measurable on seven sites.** From L9 each site is a single node, so between/within is undefined (∞) and ρ(site distance, geographic distance) rests on 21 pairs — it swings between −0.36 and +0.31 with no monotone trend in R. At L5–L7 the between/within ratios (2.8–3.8) are inflated by construction: nodes within a site share most of their disc. So the test certifies COVERAGE and COST of the far field; whether the far levels order places by distance needs a wide sample of sites, which the ladder makes cheap (0.2 s per node → a national L8 grid at 1.6 km spacing ≈ 16 k nodes ≈ 1 GPU-hour).
- **Field levels W1–W4 (25 m cells as nodes).** Between/within 1.13–1.18 at every level: cells within a 1 km² site are nearly as diverse as cells across Switzerland — the field varies at the scale of tens of metres, and site identity is a small part of a cell's embedding. ρ(site distance, geographic distance) +0.05 / +0.28 / +0.29 / +0.05 for W1–W4: weak, as expected for 21 pairs.
- **Cost per window** (median encode, bf16, 4090): W1 0.99 s (349 k voxels), W2 2.06 s (657 k), W3 4.06 s (811 k), W4 0.70 s (256 k, raster). W2–W3 run above the 375 k design cap without OOM in bf16 — the cap was set for fp32; the budget rule can be revisited for bf16.
- Per-site W1 instruments are in `FIELD_NOTES_utonia_<tile>_c2024_W1_r100_amp.md` (seven sites); the site-to-site spread is recorded in CAMPAIGN_STATUS (2026-09-04 21:41 and 22:51).

Measurements only; nothing here is a finding about Switzerland.
