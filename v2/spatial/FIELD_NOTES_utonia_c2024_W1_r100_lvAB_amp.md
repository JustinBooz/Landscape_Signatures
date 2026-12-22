# Field analysis — utonia_c2024_W1_r100_lvAB_amp

windows 217, cells 1943, scene reads 5439, class reads 7134, voxel 0.20 m, enc 2.04 s/window, 10.5 GB

## 1. Window-pooled (r = 100 m) vs disc-encoded (R = 100 m), same scenes

- n = 1814; cosine median 0.9949 (p10 0.9902); kNN@10 overlap 0.640; CKA 0.967
- offset 0–25 m from window centre: n 1436, cosine median 0.9953, clipped median 0.33
- offset 25–50 m from window centre: n 378, cosine median 0.9930, clipped median 0.47

## 2. Scene reads through the spike instruments

| r | scenes | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] |
|---|---|---|---|---|---|
| 25 | 1812 | 0.20 | 51 | +0.271 [-0.013] | +0.342 [-0.014] |
| 50 | 1813 | 0.23 | 30 | +0.356 [+0.003] | +0.319 [+0.005] |
| 100 | 1814 | 0.24 | 18 | +0.454 [+0.005] | +0.279 [+0.017] |

## 3. Field (cells)

- 1943 cells (2045 per km² of bbox); cell distance vs separation ρ = +0.253; d(0–30 m)/global 0.56 · d(30–60 m)/global 0.79 · d(60–120 m)/global 0.89 · d(120–250 m)/global 0.94 · d(250–600 m)/global 1.00

## 4. Class pools (element-family form embeddings, r = 50 m)

| group | n | within-group median dist | to other groups median dist |
|---|---|---|---|
| building_roof | 1757 | 32.17 | 51.28 |
| facade | 1753 | 30.35 | 50.75 |
| ground | 1812 | 24.23 | 50.20 |
| vegetation | 1812 | 39.03 | 55.39 |
