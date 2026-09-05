# Brief B — non-linear/local structure and prompt-free language attachment

**Answer.** Region-like features are best captured by (i) local-geometry fields (local ID, local tangent bases), (ii) mixture/prototype descriptors (vMF mixtures, NMF/SAE atoms, prototypical patches), (iii) diffusion-distance neighbourhoods. Language attaches without prompts via neighbourhood-agreement statistics (mutual-kNN, localized CKA, IdCor) between image space and the caption-term/dino.txt space, plus c-TF-IDF enrichment or measured-vocabulary sparse decomposition — all characterisations on full data with spatial-block nulls.

## 1 Local / non-linear structure
- **Why regions.** Image data lies on a union of manifolds with non-constant ID [1]; SAEs find irreducibly multi-dimensional (circular) features no direction encodes [2]; conceptual-space theory treats concepts as convex regions [3]. These predict a 20–50 % local linear fit.
- **Local-ID fields.** TwoNN [4] and its multiscale form Gride [5] estimate ID from neighbour-distance ratios per cell or kNN ball; Gride returns ID versus scale, separating short-scale noise. Multiscale SVD [6] adds tangent dimension with curvature/noise diagnostics. A mixture of PPCA [7] fits per-component linear bases — the per-zone search with data-driven rather than administrative membership.
- **Geodesic neighbourhoods.** At distortion ~4 Euclidean balls cross folds; geodesic [8] and diffusion distances [9] follow them. Landmark diffusion (ROSELAND) [10] scales to 10^7 points robustly; spectral decomposition of DINO patch affinities yields nameable regions [11].
- **Per-region contrast.** Contrastive PCA [12] finds directions enriched in a cell relative to the corpus background.
- **Prototypes/mixtures.** vMF mixtures on L2-normalised embeddings [13]; prototypical parts without concept labels (ProtoPNet [14], self-supervised PIP-Net [15]); NMF of patch activations (DFF [16], CRAFT [17]): atoms are conjunctions shown by exemplars.
- **Hubness.** k-occurrence skew grows with ID, so hubs dominate kNN graphs [18]; local scaling removes them [19], but recommended reducers scale O(n²)–O(n³) [20]; CSLS [21] and QB-Norm [22] correct cross-space retrieval.

## 2 Axis-free image–text similarity
RSA [23] and CKA [24] compare kernel matrices, not coordinates; CKA is outlier-sensitive [25] (survey [26]). Huh et al. [27] measure mutual-kNN overlap between vision and language kernels on WIT captions: alignment rises with vision-model quality, yet cross-modal values stay ~0.16 — compare relatively. Maniparambil et al. [28] report CKA 0.71 between DINOv2-B and a RoBERTa encoder on COCO, and a *localized CKA* matching images to captions from a few hundred seed pairs (O(n⁴) retrieval; seeds must span semantics). IdCor [29] = (ID(X)+ID(Y)−ID(X⊕Y))/max(ID) detects non-linear cross-modal dependence with three TwoNN calls and a permutation null. vec2vec [30] aligns embedding spaces from neighbourhood geometry alone, without pairs.

## 3 Label-free concept discovery; attaching measured terms
ACE [31] (segment→cluster→importance), DFF/CRAFT, DINOv2 SAEs [32] and Universal SAEs [33] (one dictionary across backbones — the cross-model atom set needed here) find atoms without labels; RSVC [34] compares models by shared/unique concepts, not one number. Label-free CBM [35] names via GPT (breaks the Ø rule). Discover-then-Name [36] names SAE atoms by the nearest *fixed-vocabulary* text embedding; SpLiCE [37] writes an embedding as a sparse non-negative combination of vocabulary-term embeddings — prompt-free when the vocabulary is the measured caption-term list embedded by the dino.txt text tower [38]. c-TF-IDF [39] per region/prototype yields verbatim enriched terms.

## 4 Proposals (costed) and pitfalls
- **P1 Local-geometry field.** FAISS-GPU kNN (k=32) over 16.6M×4096 (checkpointed; GPU-0 watchdog): hours. Gride per cell/landmark ball: minutes. MPPCA (K≈100) on a 2M stratified sample, then full assignment: ~1 GPU-hour. Output: per-backbone local-ID/tangent/membership maps.
- **P2 Diffusion neighbourhoods.** ROSELAND, 20k landmarks, sparse frame→landmark affinities (k=50), 20k×20k eigenproblem: CPU hours. Re-run P4 with diffusion neighbours.
- **P3 Atom substrate.** vMF-mixture EM on frames (K sweep; hours/pass, thread-capped) and NMF/SAE atoms on the running patch stream; each atom gets exemplars, c-TF-IDF terms and a SpLiCE-style measured-vocabulary decomposition.
- **P4 Cross-modal agreement map.** Per 5-km cell: mutual-kNN overlap (k sweep, CSLS-corrected), localized CKA (seeds = the cell's frame–caption pairs) and IdCor between each backbone's frame space and caption-term space; cost = two kNN graphs.
- **Pitfalls.** Hubness inflates overlap [18]: report per-cell k-occurrence skew, use CSLS. Cells under ~300 frames give unstable ID/CKA — matched-n subsampling as in s34; CKA needs n ≫ d, prefer mutual-kNN/IdCor. Spatial autocorrelation makes random-split nulls over-optimistic [40, 41]: block permutations across cells. Cross-modal alignment is small in absolute terms [27]: interpret fields, not thresholds.

## References
[1] Brown+ ICLR 2023 https://arxiv.org/abs/2207.02862
[2] Engels+ ICLR 2025 https://arxiv.org/abs/2405.14860
[3] Gärdenfors MIT-Press 2000 https://direct.mit.edu/books/monograph/2532/Conceptual-SpacesThe-Geometry-of-Thought
[4] Facco+ Sci-Rep 2017 https://www.nature.com/articles/s41598-017-11873-y
[5] Denti+ Sci-Rep 2022 https://www.nature.com/articles/s41598-022-20991-1
[6] Little+ ACHA 2017 https://www.sciencedirect.com/science/article/pii/S1063520315001414
[7] Tipping-Bishop Neural-Comput 1999 https://direct.mit.edu/neco/article/11/2/443/6238
[8] Tenenbaum+ Science 2000 https://www.cns.nyu.edu/~eorhan/notes/isomap.pdf
[9] Coifman-Lafon ACHA 2006 https://sites.google.com/site/subspacelearning/reconstructive-subspace-learning/diffusion-maps
[10] Shen-Wu Inf-Inference 2022 https://arxiv.org/abs/2001.00801
[11] Melas-Kyriazi+ CVPR 2022 https://openaccess.thecvf.com/content/CVPR2022/html/Melas-Kyriazi_Deep_Spectral_Methods_A_Surprisingly_Strong_Baseline_for_Unsupervised_Semantic_CVPR_2022_paper.html
[12] Abid+ Nat-Commun 2018 https://arxiv.org/abs/1709.06716
[13] Banerjee+ JMLR 2005 https://jmlr.org/papers/v6/banerjee05a.html
[14] Chen+ NeurIPS 2019 https://proceedings.neurips.cc/paper/2019/hash/adf7ee2dcf142b0e11888e72b43fcb75-Abstract.html
[15] Nauta+ CVPR 2023 https://openaccess.thecvf.com/content/CVPR2023/html/Nauta_PIP-Net_Patch-Based_Intuitive_Prototypes_for_Interpretable_Image_Classification_CVPR_2023_paper.html
[16] Collins+ ECCV 2018 https://arxiv.org/abs/1806.10206
[17] Fel+ CVPR 2023 https://arxiv.org/abs/2211.10154
[18] Radovanović+ JMLR 2010 https://dl.acm.org/doi/10.5555/1756006.1953015
[19] Schnitzer+ JMLR 2012 https://jmlr.org/papers/v13/schnitzer12a.html
[20] Feldbauer-Flexer KAIS 2019 https://link.springer.com/article/10.1007/s10115-018-1205-y
[21] Conneau+ ICLR 2018 https://arxiv.org/abs/1710.04087
[22] Bogolin+ CVPR 2022 https://arxiv.org/abs/2112.12777
[23] Kriegeskorte+ Front-Syst-Neurosci 2008 https://www.mrc-cbu.cam.ac.uk/people/nikolaus.kriegeskorte/rsa/
[24] Kornblith+ ICML 2019 https://proceedings.mlr.press/v97/kornblith19a.html
[25] Davari+ ICLR 2023 https://arxiv.org/abs/2210.16156
[26] Klabunde+ arXiv 2023 https://arxiv.org/abs/2305.06329
[27] Huh+ ICML 2024 https://arxiv.org/abs/2405.07987
[28] Maniparambil+ CVPR 2024 https://arxiv.org/abs/2401.05224
[29] Basile+ arXiv 2024 https://arxiv.org/abs/2406.15812
[30] Jha+ arXiv 2025 https://arxiv.org/abs/2505.12540
[31] Ghorbani+ NeurIPS 2019 https://arxiv.org/abs/1902.03129
[32] Stevens+ arXiv 2025 https://arxiv.org/abs/2502.06755
[33] Thasarathan+ ICML 2025 https://arxiv.org/abs/2502.03714
[34] Kondapaneni+ ICLR 2025 https://arxiv.org/abs/2503.15699
[35] Oikarinen+ ICLR 2023 https://openreview.net/forum?id=FlCg47MNvBA
[36] Rao+ ECCV 2024 https://arxiv.org/abs/2407.14499
[37] Bhalla+ NeurIPS 2024 https://proceedings.neurips.cc/paper_files/paper/2024/hash/996bef37d8a638f37bdfcac2789e835d-Abstract-Conference.html
[38] Jose+ arXiv 2024 (dino.txt) https://arxiv.org/abs/2412.16334
[39] Grootendorst arXiv 2022 https://arxiv.org/abs/2203.05794
[40] Roberts+ Ecography 2017 https://nsojournals.onlinelibrary.wiley.com/doi/abs/10.1111/ecog.02881
[41] Ploton+ Nat-Commun 2020 https://www.nature.com/articles/s41467-020-18321-y
