# Dead-atom check — converged scene dictionaries (seed 0), 2026-09-21

Descriptive (user 2026-09-21 ~19:58: "yes" to the CPU check). Script `scripts/one_off/sae_dead_atom_check.py`; numbers `graph_pipeline/outputs_v2_7b/interrogation/sae_dead_atom_check.json`. Rows: a uniform sample of the 5-km spatial-block held-out split each fit was evaluated on. Errors are fractions of the centred variance.

| | 7b_v2 | vitl_v2 | aim_v2 | vjepa2_v2 |
|---|---|---|---|---|
| embedding width d | 4,096 | 1,024 | 4,096 | 1,664 |
| checkpoint epoch (cooled?) | 145 (yes) | 55 (yes) | 69 (no, still fitting) | 70 (yes) |
| rows | 100,000 | 100,000 | 100,000 | 100,000 |
| share of energy in the common direction | 0.170 | 0.213 | 0.996 | 0.703 |
| input participation ratio | 74.9 | 50.1 | 14.3 | 27.7 |
| directions holding 90% of the variance | 1,102 | 344 | 88 | 69 |
| directions holding 95% of the variance | 1,868 | 532 | 231 | 112 |
| directions holding 99% of the variance | 3,242 | 840 | 1,142 | 289 |
| PCA error at 64 / 256 / 1024 directions | 0.461 / 0.272 / 0.108 | 0.349 / 0.138 / -0.000 | 0.123 / 0.046 / 0.012 | 0.110 / 0.012 / 0.001 |
| live atoms (>= 1 fire / >= 10) | 29,463 / 14,624 | 29,386 / 15,741 | 1,951 / 798 | 3,502 / 1,968 |
| PCA error at as many directions as live atoms | 0.000 | -0.000 | 0.004 | 0.000 |
| dictionary error (k 64) | 0.1807 | 0.1215 | 0.1094 | 0.0383 |
| residual participation ratio | 1536.7 | 626.5 | 438.3 | 277.1 |
| residual: top-64 directions vs isotropic share | 7.88x | 3.20x | 18.02x | 9.88x |
| residual: top-256 directions vs isotropic share | 4.71x | 2.08x | 9.81x | 5.26x |
| dead atoms that never pre-activate (ReLU-dead) | 6.1% | 2.5% | 55.7% | 33.6% |
| dead atoms that pre-activate: best margin to firing, median (x median 64th pre-act) | -0.20 | 0.00 | -0.19 | -0.22 |
| dead atoms: median cosine to nearest live atom | 0.10 | 0.17 | 0.05 | 0.09 |
| dead atoms duplicating a live atom (cos >= 0.9) | 0.0% | 0.0% | 0.0% | 0.0% |

Readings stated in advance: compressibility predicts a concentrated input spectrum and a residual close to isotropic (top-64 near 1x); a training pathology predicts a structured residual (top-64 many times isotropic) left unexplained while most atoms sit dead. 7B and ViT-L are the controls.
