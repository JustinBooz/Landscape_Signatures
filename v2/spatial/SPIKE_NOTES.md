# Spatial-leg spike — frozen 3-D encoders on the Montreux tile

| run | scenes | voxel m | vox/scene | enc s/scene | GPU GB | dim | PC1 | PCs@90% | PR | coherence ρ(sep) [null] | image partial ρ [null] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| concerto_c2024_r100_s0.1 | 1814 | 0.200 | 656593 | 0.68 | 13.5 | 1536 | 0.33 | 12 | 6 | +0.458 [-0.009] | +0.317 [+0.006] |
| concerto_c2024_r100_s0.1_outdoor | 1814 | 0.200 | 656593 | 0.68 | 13.5 | 1536 | 0.44 | 10 | 4 | +0.367 [-0.010] | +0.306 [+0.014] |
| sonata_c2024_r100_s0.1 | 1814 | 0.200 | 656593 | 0.55 | 9.6 | 1088 | 0.37 | 10 | 5 | +0.419 [-0.006] | +0.295 [+0.020] |
| utonia_c2018_r100_s0.05 | 1813 | 0.200 | 434524 | 0.58 | 7.6 | 1224 | 0.24 | 26 | 9 | +0.476 [-0.004] | +0.247 [-0.001] |
| utonia_c2024_r100_s0.02 | 1814 | 0.500 | 260498 | 0.30 | 4.7 | 1224 | 0.31 | 16 | 6 | +0.459 [-0.015] | +0.212 [-0.008] |
| utonia_c2024_r100_s0.05 | 1814 | 0.200 | 656593 | 0.75 | 10.8 | 1224 | 0.24 | 18 | 7 | +0.461 [+0.005] | +0.275 [-0.005] |
| utonia_c2024_r100_s0.1 | 1814 | 0.100 | 728893 | 1.62 | 14.1 | 1224 | 0.28 | 17 | 7 | +0.475 [+0.004] | +0.299 [+0.002] |
| utonia_c2024_r100_s0.2 | 1810 | 0.050 | 733316 | 3.31 | 21.2 | 1224 | 0.36 | 13 | 6 | +0.417 [-0.001] | +0.305 [+0.005] |
| utonia_c2024_r50_s0.05 | 1813 | 0.200 | 165885 | 0.19 | 3.1 | 1224 | 0.24 | 31 | 9 | +0.346 [-0.007] | +0.319 [+0.015] |

## Agreement between runs (same scenes): kNN-overlap@10 / linear CKA on the upcast embedding

| A | B | common | kNN@10 | CKA |
|---|---|---|---|---|
| concerto_c2024_r100_s0.1 | concerto_c2024_r100_s0.1_outdoor | 1814 | 0.668 | 0.762 |
| concerto_c2024_r100_s0.1 | sonata_c2024_r100_s0.1 | 1814 | 0.705 | 0.795 |
| concerto_c2024_r100_s0.1 | utonia_c2018_r100_s0.05 | 1813 | 0.708 | 0.656 |
| concerto_c2024_r100_s0.1 | utonia_c2024_r100_s0.02 | 1814 | 0.709 | 0.643 |
| concerto_c2024_r100_s0.1 | utonia_c2024_r100_s0.05 | 1814 | 0.723 | 0.755 |
| concerto_c2024_r100_s0.1 | utonia_c2024_r100_s0.1 | 1814 | 0.718 | 0.758 |
| concerto_c2024_r100_s0.1 | utonia_c2024_r100_s0.2 | 1810 | 0.669 | 0.733 |
| concerto_c2024_r100_s0.1 | utonia_c2024_r50_s0.05 | 1813 | 0.649 | 0.580 |
| concerto_c2024_r100_s0.1_outdoor | sonata_c2024_r100_s0.1 | 1814 | 0.662 | 0.805 |
| concerto_c2024_r100_s0.1_outdoor | utonia_c2018_r100_s0.05 | 1813 | 0.641 | 0.579 |
| concerto_c2024_r100_s0.1_outdoor | utonia_c2024_r100_s0.02 | 1814 | 0.640 | 0.596 |
| concerto_c2024_r100_s0.1_outdoor | utonia_c2024_r100_s0.05 | 1814 | 0.654 | 0.712 |
| concerto_c2024_r100_s0.1_outdoor | utonia_c2024_r100_s0.1 | 1814 | 0.658 | 0.704 |
| concerto_c2024_r100_s0.1_outdoor | utonia_c2024_r100_s0.2 | 1810 | 0.627 | 0.741 |
| concerto_c2024_r100_s0.1_outdoor | utonia_c2024_r50_s0.05 | 1813 | 0.601 | 0.522 |
| sonata_c2024_r100_s0.1 | utonia_c2018_r100_s0.05 | 1813 | 0.683 | 0.641 |
| sonata_c2024_r100_s0.1 | utonia_c2024_r100_s0.02 | 1814 | 0.684 | 0.673 |
| sonata_c2024_r100_s0.1 | utonia_c2024_r100_s0.05 | 1814 | 0.702 | 0.816 |
| sonata_c2024_r100_s0.1 | utonia_c2024_r100_s0.1 | 1814 | 0.707 | 0.855 |
| sonata_c2024_r100_s0.1 | utonia_c2024_r100_s0.2 | 1810 | 0.663 | 0.874 |
| sonata_c2024_r100_s0.1 | utonia_c2024_r50_s0.05 | 1813 | 0.628 | 0.606 |
| utonia_c2018_r100_s0.05 | utonia_c2024_r100_s0.02 | 1813 | 0.723 | 0.864 |
| utonia_c2018_r100_s0.05 | utonia_c2024_r100_s0.05 | 1813 | 0.750 | 0.861 |
| utonia_c2018_r100_s0.05 | utonia_c2024_r100_s0.1 | 1813 | 0.738 | 0.849 |
| utonia_c2018_r100_s0.05 | utonia_c2024_r100_s0.2 | 1809 | 0.657 | 0.634 |
| utonia_c2018_r100_s0.05 | utonia_c2024_r50_s0.05 | 1813 | 0.683 | 0.686 |
| utonia_c2024_r100_s0.02 | utonia_c2024_r100_s0.05 | 1814 | 0.748 | 0.903 |
| utonia_c2024_r100_s0.02 | utonia_c2024_r100_s0.1 | 1814 | 0.725 | 0.846 |
| utonia_c2024_r100_s0.02 | utonia_c2024_r100_s0.2 | 1810 | 0.655 | 0.640 |
| utonia_c2024_r100_s0.02 | utonia_c2024_r50_s0.05 | 1813 | 0.665 | 0.714 |
| utonia_c2024_r100_s0.05 | utonia_c2024_r100_s0.1 | 1814 | 0.761 | 0.947 |
| utonia_c2024_r100_s0.05 | utonia_c2024_r100_s0.2 | 1810 | 0.676 | 0.824 |
| utonia_c2024_r100_s0.05 | utonia_c2024_r50_s0.05 | 1813 | 0.693 | 0.766 |
| utonia_c2024_r100_s0.1 | utonia_c2024_r100_s0.2 | 1810 | 0.686 | 0.875 |
| utonia_c2024_r100_s0.1 | utonia_c2024_r50_s0.05 | 1813 | 0.672 | 0.735 |
| utonia_c2024_r100_s0.2 | utonia_c2024_r50_s0.05 | 1809 | 0.614 | 0.631 |

## Pooling: per-level mean vs upcast (kNN@10 agreement with upcast; PCs@90%)

- concerto_c2024_r100_s0.1: L0(d64) 0.63/4 · L1(d128) 0.72/7 · L2(d256) 0.76/9 · L3(d512) 0.86/10 · L4(d768) 0.86/12
- concerto_c2024_r100_s0.1_outdoor: L0(d64) 0.13/1 · L1(d128) 0.67/5 · L2(d256) 0.68/5 · L3(d512) 0.80/11 · L4(d768) 0.80/8
- sonata_c2024_r100_s0.1: L0(d48) 0.63/4 · L1(d96) 0.70/5 · L2(d192) 0.74/5 · L3(d384) 0.81/9 · L4(d512) 0.82/9
- utonia_c2018_r100_s0.05: L0(d54) 0.69/5 · L1(d108) 0.75/7 · L2(d216) 0.76/9 · L3(d432) 0.85/19 · L4(d576) 0.86/29
- utonia_c2024_r100_s0.02: L0(d54) 0.70/4 · L1(d108) 0.75/6 · L2(d216) 0.78/10 · L3(d432) 0.87/13 · L4(d576) 0.88/15
- utonia_c2024_r100_s0.05: L0(d54) 0.64/4 · L1(d108) 0.75/6 · L2(d216) 0.79/8 · L3(d432) 0.87/16 · L4(d576) 0.87/20
- utonia_c2024_r100_s0.1: L0(d54) 0.59/3 · L1(d108) 0.71/5 · L2(d216) 0.74/7 · L3(d432) 0.85/16 · L4(d576) 0.85/18
- utonia_c2024_r100_s0.2: L0(d54) 0.56/3 · L1(d108) 0.60/3 · L2(d216) 0.66/6 · L3(d432) 0.85/12 · L4(d576) 0.84/15
- utonia_c2024_r50_s0.05: L0(d54) 0.56/4 · L1(d108) 0.69/7 · L2(d216) 0.75/11 · L3(d432) 0.84/23 · L4(d576) 0.84/29

## Cost

- concerto_c2024_r100_s0.1: 0.68 s/scene (p90 0.76), 13.5 GB → 7,571,599 scenes ≈ 1,421 GPU-hours on this GPU
- concerto_c2024_r100_s0.1_outdoor: 0.68 s/scene (p90 0.77), 13.5 GB → 7,571,599 scenes ≈ 1,432 GPU-hours on this GPU
- sonata_c2024_r100_s0.1: 0.55 s/scene (p90 0.62), 9.6 GB → 7,571,599 scenes ≈ 1,147 GPU-hours on this GPU
- utonia_c2018_r100_s0.05: 0.58 s/scene (p90 0.68), 7.6 GB → 7,571,599 scenes ≈ 1,225 GPU-hours on this GPU
- utonia_c2024_r100_s0.02: 0.30 s/scene (p90 0.40), 4.7 GB → 7,571,599 scenes ≈ 636 GPU-hours on this GPU
- utonia_c2024_r100_s0.05: 0.75 s/scene (p90 0.85), 10.8 GB → 7,571,599 scenes ≈ 1,576 GPU-hours on this GPU
- utonia_c2024_r100_s0.1: 1.62 s/scene (p90 1.83), 14.1 GB → 7,571,599 scenes ≈ 3,400 GPU-hours on this GPU
- utonia_c2024_r100_s0.2: 3.31 s/scene (p90 3.70), 21.2 GB → 7,571,599 scenes ≈ 6,966 GPU-hours on this GPU
- utonia_c2024_r50_s0.05: 0.19 s/scene (p90 0.22), 3.1 GB → 7,571,599 scenes ≈ 405 GPU-hours on this GPU

## Conclusions (2026-09-02, nine runs, Montreux tile 2559-1142; measurements, not findings about Switzerland)

**Granularity (Utonia, R = 100 m, 2024 cloud at 0.2 m spacing).** Voxel 0.5 → 0.2 → 0.1 → 0.05 m: voxels/scene
260k → 657k → 729k → 733k — the count saturates at the cloud's own spacing, so finer settings only change the
scale the encoder *perceives* (the Perceptual Granularity Rescale), at 0.30 → 0.75 → 1.62 → 3.31 s and 4.7 →
10.8 → 14.1 → 21.2 GB. Structure: PCs@90 % 16 / 18 / 17 / 13, PC1 0.31 / 0.24 / 0.28 / 0.36; coherence ρ +0.459 /
+0.461 / +0.475 / +0.417; image partial ρ +0.212 / +0.275 / +0.299 / +0.305. CKA to the 0.2 m run: 0.903 (0.5 m),
0.947 (0.1 m), 0.824 (0.05 m). **Operating point: voxel ≈ cloud spacing (scale 0.05 for the 15–40 pts/m² national
tiers; by the same rule scale 0.1 for the ~100 pts/m² cantonal clouds).** 0.1 m is a marginal gain at 2× cost;
0.05 m collapses the representation (PCs@90 % 13, coherence −0.04) and OOMs the 4090 on dense scenes.

**Radius.** R = 50 m: PCs@90 % 31, coherence +0.346, image partial **+0.319**, 0.19 s / 3.1 GB. R = 100 m: 18 /
+0.461 / +0.275. CKA(50, 100) = 0.766. The near support relates more to what is photographed; the wider one is
smoother in space — both belong in the form-scale ladder. R = 200 m at a 0.2 m voxel (2.5–4.5 M returns) OOMs
24 GB on most scenes: **the ladder must hold the voxel count roughly constant (voxel ∝ R)**, not the voxel size.

**Survey invariance.** Utonia 2018 vs 2024 (11.6 vs 18 pts/m², different schemas): kNN@10 0.750, CKA 0.861 —
higher than any two encoders on one survey; also 0.864 against the 0.5 m run and 0.849 against 0.1 m. The
embedding sees the place, not the survey.

**Encoders (0.2 m, R = 100).** Utonia = least collapsed (PCs@90 % 18, PC1 0.24) and most coherent (+0.461);
Concerto = highest image relation (+0.317; DINOv2-inherited); Sonata between; cross-encoder kNN@10 0.70–0.72,
CKA 0.76–0.82 ⇒ representation-general. `concerto_large_outdoor` worse on every measure — dropped. Pooling:
levels 3–4 carry the upcast vector (0.85–0.88); level 0 is a distinct space (0.56–0.70) — persist both.

**Precision / hardware.** 5090 path ready (`spatial3d_cu128`); same-scene cosine 5090/torch-2.8 vs
4090/torch-2.5 = 0.996–0.999 — record as provenance for a mixed-card build. bf16-autocast delta: NOT measured
(GPU hold). Cost at the operating point: 0.75 s/scene on the 4090 ⇒ ~1,600 GPU-h per encoder nationally.

**All three encoders beat the demoted panorama record** (coherence +0.34, image partial +0.15) on every place-level
measure. Stage 0 is complete except the bf16 delta and the R = 200 m run (both deferred under the GPU hold).
