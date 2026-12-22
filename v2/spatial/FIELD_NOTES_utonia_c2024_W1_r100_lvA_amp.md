# Field analysis — utonia_c2024_W1_r100_lvA_amp

windows 129, cells 1151, scene reads 5439, class reads 7134, voxel 0.20 m, enc 2.00 s/window, 10.0 GB

## 1. Window-pooled (r = 100 m) vs disc-encoded (R = 100 m), same scenes

- n = 1814; cosine median 0.9928 (p10 0.9854); kNN@10 overlap 0.650; CKA 0.943
- offset 0–25 m from window centre: n 704, cosine median 0.9955, clipped median 0.32
- offset 25–50 m from window centre: n 1110, cosine median 0.9909, clipped median 0.56

## 2. Scene reads through the spike instruments

| r | scenes | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] |
|---|---|---|---|---|---|
| 25 | 1812 | 0.19 | 50 | +0.262 [+0.006] | +0.329 [+0.001] |
| 50 | 1813 | 0.22 | 31 | +0.350 [+0.003] | +0.319 [-0.015] |
| 100 | 1814 | 0.25 | 18 | +0.438 [+0.003] | +0.278 [+0.003] |

## 3. Field (cells)

- 1151 cells (1225 per km² of bbox); cell distance vs separation ρ = +0.269; d(0–30 m)/global 0.56 · d(30–60 m)/global 0.77 · d(60–120 m)/global 0.86 · d(120–250 m)/global 0.92 · d(250–600 m)/global 1.00

## 4. Class pools (element-family form embeddings, r = 50 m)

| group | n | within-group median dist | to other groups median dist |
|---|---|---|---|
| building_roof | 1757 | 31.53 | 51.30 |
| facade | 1753 | 30.82 | 50.78 |
| ground | 1812 | 24.57 | 49.84 |
| vegetation | 1812 | 38.76 | 55.19 |
