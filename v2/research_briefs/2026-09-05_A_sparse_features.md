# Research brief A — sparse features: recovery from DINO embeddings and binding to measured terms (2026-09-05)

State: 7B SAE (BatchTopK+Matryoshka, m=32,768, k=64) FVU 0.180, 7.9 % dead; AIM/V-JEPA2 97 %/88 % dead; three seeds; channels A (55,971 Ø-caption frames) and B (dino.txt, 11,571 terms) exist.

## 1. What SAE features are — and are not
- Not canonical: latents split as m grows and parents go silent where a child fires (absorption) [1,2]; large-SAE latents decompose into small-SAE latents, and small SAEs lack latents large ones hold [3]. Only ~30 % of 131k latents recur across seeds [5]. Random-direction dictionaries match trained SAEs; on synthetic truth SAEs recover 9 % of features at 71 % explained variance [6].
- Dark matter: ~half the error vector and >90 % of its norm are linearly predictable from the input [7].
- Not all directions: clusters of co-activating latents expose irreducible multi-dimensional features; irreducibility = separability index (min mutual information over rotations) + ε-mixture index [8]. Categorical concepts are simplices/polytopes, hierarchy is orthogonality [9]; feature manifolds make SAEs learn far fewer features than latents [10]; matching-pursuit SAEs recover conditionally orthogonal hierarchical features that flat encoders miss [11].
- Remedies: Matryoshka nesting cuts absorption and wins SAEBench disentanglement [12,13]; archetypal (data-hull) atoms stabilise dictionaries across runs [14]; each architecture finds only concepts matching its assumed geometry [4].
- Vision: CLIP latents differ in information scope (local vs global) [15]; TopK assignments are unstable across adjacent frames, and monosemanticity scores carry a backbone-alignment artifact unless computed in an independent space [16].
- Cross-model: a shared dictionary with per-model encoders/decoders aligns DINOv2/SigLIP/ViT [17]; SPARC (global TopK + cross-reconstruction, Jaccard 0.80) gives text-guided localisation in a vision-only model [18]; dedicated-feature crosscoders isolate model-specific latents across architectures [19].

## 2. Prompt-free naming with a fixed vocabulary
- SpLiCE: nonnegative ℓ1 decomposition over 15k LAION terms after mean-centering images by the image-cone mean and terms by the vocabulary mean (modality gap [20]) [21].
- TextSpan: greedy spanning of a direction by bank sentences [22]; `textbridge.py` implements it.
- DN-CBM: name = word (20k list) nearest the SAE decoder vector in text space; some atoms admittedly unnameable [23].
- FALCON: scores caption words of top- vs low-activating crops; <20 % of a representation is explained by single features, groups explain more [24] — channel A is this design.
- Constraint: dino.txt trains a text tower against frozen ViT-L [CLS ‖ mean-patch] [25], so decoder-direction naming is valid only for ViT-L/region atoms; 7B/AIM/V-JEPA2 atoms are named by frame-level term contrast, never by raw cosine.

## 3. Completeness and conjunction tests
- FVU, per-frame error norm, downstream/probe loss [26]; seed overlap [5]; random-dictionary control at equal k [6].
- Residual probing (prompt-free): linear probes per measured term on x, on codes, on x − x̂; terms still decodable from the residual are features the dictionary lacks [3,7].
- Conjunctions: co-activation graph (PMI/Jaccard) → spectral clusters → cluster-restricted reconstruction PCA + indices [8]; meta-SAE on the decoder matrix [3]; Matryoshka-prefix vs full-dictionary firing as the absorption measure [2,12]. SAEs suit discovering unknown concepts; probes beat them on known ones [27,28].

## 4. Proposals, cheapest and most rigorous first
- **P1 Completeness audit of the 7B dictionary** (hours): seed overlap (0/1/2), dark-matter ridge on the 200k eval rows, residual term-probing on 55,971 caption frames × 11,571 terms, random-dictionary control. Output: per-term residual-decodability table, per-atom stability badge; no gate.
- **P2 Naming hygiene** (hours): SpLiCE centering in channel B (image-cone and vocabulary means); nearest-term naming only for ViT-L/region atoms; information-scope badge per region atom [15]; monosemanticity in dino.txt space, not the backbone's [16].
- **P3 Co-activation → families** (GPU hours): stream code outer products over the 9.5M selector rows (32,768² = 4 GB; O(N·k²), never N×N); spectral clusters; PCA + indices [8]; meta-SAE on the 32,768×4,096 decoder (minutes) [3]; frequent-itemset motifs per place unit. Report families, multi-dimensional candidates, composites.
- **P4 Later** (≈3× one fit): shared-dictionary USAE/SPARC across 7B/AIM/V-JEPA2; an MP-SAE or archetypal fit to expose what BatchTopK's geometry hides [4,11,14].
- **Pitfalls:** AIM/V-JEPA2 hold only ~0.9k–4.4k live atoms; absorbed parents ("forest" silent where "larch forest" fires) undercount terms; capture/source atoms need badges; seed-unstable atoms are not findings.

## References
[1] Bricken et al., Transformer Circuits 2023, https://transformer-circuits.pub/2023/monosemantic-features
[2] Chanin et al., NeurIPS 2025, https://arxiv.org/abs/2409.14507
[3] Leask et al., ICLR 2025, https://arxiv.org/abs/2502.04878
[4] Hindupur, Lubana, Fel, Ba, NeurIPS 2025, https://arxiv.org/abs/2503.01822
[5] Paulo & Belrose, ICLR 2026, https://arxiv.org/abs/2501.16615
[6] Korznikov et al., arXiv 2026, https://arxiv.org/abs/2602.14111
[7] Engels, Riggs, Tegmark, arXiv 2024, https://arxiv.org/abs/2410.14670
[8] Engels et al., ICLR 2025, https://arxiv.org/abs/2405.14860
[9] Park, Choe, Jiang, Veitch, ICLR 2025, https://arxiv.org/abs/2406.01506
[10] Michaud, Gorton, McGrath, arXiv 2025, https://arxiv.org/abs/2509.02565
[11] Costa, Fel, Lubana, Tolooshams, Ba, arXiv 2025, https://arxiv.org/abs/2506.03093
[12] Bussmann et al., ICML 2025, https://arxiv.org/abs/2503.17547
[13] Karvonen et al., ICML 2025, https://arxiv.org/abs/2503.09532
[14] Fel et al., ICML 2025, https://arxiv.org/abs/2502.12892
[15] Ro, Choi, Kim, arXiv 2026, https://arxiv.org/abs/2604.05724
[16] Dokme & Vishwanath, ACM MM 2026, https://arxiv.org/abs/2604.03919
[17] Thasarathan et al., ICML 2025, https://arxiv.org/abs/2502.03714
[18] Nasiri-Sarvi, Rivaz, Hosseini, TMLR 2026, https://arxiv.org/abs/2507.06265
[19] Jiralerspong & Bricken, arXiv 2026, https://arxiv.org/abs/2602.11729
[20] Liang et al., NeurIPS 2022, https://arxiv.org/abs/2203.02053
[21] Bhalla et al., NeurIPS 2024, https://arxiv.org/abs/2402.10376
[22] Gandelsman, Efros, Steinhardt, ICLR 2024, https://arxiv.org/abs/2310.05916
[23] Rao et al., ECCV 2024, https://arxiv.org/abs/2407.14499
[24] Kalibhat et al., ICML 2023, https://arxiv.org/abs/2307.10504
[25] Jose et al., CVPR 2025, https://arxiv.org/abs/2412.16334
[26] Gao et al., ICLR 2025, https://arxiv.org/abs/2406.04093
[27] Kantamneni et al., ICML 2025, https://arxiv.org/abs/2502.16681
[28] Peng et al., ICML 2026, https://arxiv.org/abs/2506.23845
