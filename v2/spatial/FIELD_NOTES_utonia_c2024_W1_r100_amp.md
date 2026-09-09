# Field analysis — utonia_c2024_W1_r100_amp

windows 129, cells 1151, scene reads 5439, class reads 7134, voxel 0.32 m, enc 1.18 s/window, 6.9 GB

## 1. Window-pooled (r = 100 m) vs disc-encoded (R = 100 m), same scenes

- n = 1814; cosine median 0.9011 (p10 0.8712); kNN@10 overlap 0.661; CKA 0.917
- offset 0–25 m from window centre: n 704, cosine median 0.9035, clipped median 1.00
- offset 25–50 m from window centre: n 1110, cosine median 0.8993, clipped median 1.00

## 2. Scene reads through the spike instruments

| r | scenes | PC1 | PCs@90% | coherence ρ(sep) [null] | image partial ρ [null] |
|---|---|---|---|---|---|
| 25 | 1812 | 0.22 | 44 | +0.265 [+0.006] | +0.339 [+0.004] |
| 50 | 1813 | 0.26 | 28 | +0.336 [+0.002] | +0.312 [-0.014] |
| 100 | 1814 | 0.27 | 16 | +0.426 [+0.000] | +0.258 [+0.005] |

## 3. Field (cells)

- 1151 cells (1225 per km² of bbox); cell distance vs separation ρ = +0.274; d(0–30 m)/global 0.50 · d(30–60 m)/global 0.72 · d(60–120 m)/global 0.84 · d(120–250 m)/global 0.91 · d(250–600 m)/global 1.00

## 4. Class pools (element-family form embeddings, r = 50 m)

| group | n | within-group median dist | to other groups median dist |
|---|---|---|---|
| building_roof | 1757 | 33.14 | 52.67 |
| facade | 1753 | 31.59 | 51.64 |
| ground | 1812 | 26.93 | 51.01 |
| vegetation | 1812 | 36.30 | 54.12 |
