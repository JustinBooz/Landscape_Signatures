# Field analysis — utonia_c2024_W1_r100_lvB_amp

windows 217, cells 1943, scene reads 5439, class reads 7134, voxel 0.32 m, enc 1.32 s/window, 7.2 GB

## 1. Window-pooled (r = 100 m) vs disc-encoded (R = 100 m), same scenes

- n = 1814; cosine median 0.9031 (p10 0.8707); kNN@10 overlap 0.640; CKA 0.938
- offset 0–25 m from window centre: n 1436, cosine median 0.9044, clipped median 0.33
- offset 25–50 m from window centre: n 378, cosine median 0.8994, clipped median 0.47

## 2. Scene reads through the spike instruments

| r | scenes | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] |
|---|---|---|---|---|---|
| 25 | 1812 | 0.22 | 43 | +0.273 [-0.010] | +0.338 [-0.013] |
| 50 | 1813 | 0.26 | 27 | +0.345 [+0.005] | +0.308 [+0.014] |
| 100 | 1814 | 0.27 | 17 | +0.448 [+0.002] | +0.264 [+0.014] |

## 3. Field (cells)

- 1943 cells (2045 per km² of bbox); cell distance vs separation ρ = +0.256; d(0–30 m)/global 0.50 · d(30–60 m)/global 0.74 · d(60–120 m)/global 0.87 · d(120–250 m)/global 0.93 · d(250–600 m)/global 1.01

## 4. Class pools (element-family form embeddings, r = 50 m)

| group | n | within-group median dist | to other groups median dist |
|---|---|---|---|
| building_roof | 1757 | 33.72 | 52.97 |
| facade | 1753 | 31.74 | 51.74 |
| ground | 1812 | 26.51 | 51.15 |
| vegetation | 1812 | 36.64 | 54.86 |
