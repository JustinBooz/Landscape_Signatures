# Field analysis — utonia_c2024_W1_r100_fp32

windows 126, cells 1124, scene reads 5406, class reads 7090, voxel 0.32 m, enc 1.33 s/window, 5.8 GB

## 1. Window-pooled (r = 100 m) vs disc-encoded (R = 100 m), same scenes

- n = 1803; cosine median 0.9008 (p10 0.8693); kNN@10 overlap 0.662; CKA 0.917
- offset 0–25 m from window centre: n 700, cosine median 0.9032, clipped median 0.32
- offset 25–50 m from window centre: n 1103, cosine median 0.8984, clipped median 0.56

## 2. Scene reads through the spike instruments

| r | scenes | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] |
|---|---|---|---|---|---|
| 25 | 1801 | 0.22 | 44 | +0.262 [+0.005] | +0.339 [+0.002] |
| 50 | 1802 | 0.26 | 28 | +0.330 [-0.006] | +0.301 [+0.003] |
| 100 | 1803 | 0.27 | 17 | +0.425 [+0.010] | +0.246 [+0.004] |

## 3. Field (cells)

- 1124 cells (1196 per km² of bbox); cell distance vs separation ρ = +0.270; d(0–30 m)/global 0.52 · d(30–60 m)/global 0.71 · d(60–120 m)/global 0.85 · d(120–250 m)/global 0.91 · d(250–600 m)/global 1.00

## 4. Class pools (element-family form embeddings, r = 50 m)

| group | n | within-group median dist | to other groups median dist |
|---|---|---|---|
| building_roof | 1746 | 32.99 | 53.12 |
| facade | 1742 | 31.66 | 51.56 |
| ground | 1801 | 27.29 | 51.20 |
| vegetation | 1801 | 35.81 | 54.36 |
