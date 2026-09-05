# D — Indicator statistics for place-characteristic features (2026-09-05)

**Framing.** Frames are pseudoreplicates [1]; autocorrelation makes tests over-reject [2]; at n = 16.6M the theoretical null is wrong and the bulk of z-scores must define "no effect" (empirical null) [3]. The unit is a **place cell** (1 km; 500 m urban), never a frame. The cell × atom table is a site × species matrix, so the community-ecology toolkit applies verbatim.

## 1. Community-ecology indicators (direct mapping)
- **IndVal** [4] = A·B. De Cáceres & Legendre split **specificity A** = P(place | atom) from **fidelity B** = P(atom | place), give bootstrap CIs, and define **IndVal.g**, which equalises group sizes [5] (vignette default [6]). **Group-equalised phi** [7] was built for unequal groups.
- **Site-group combinations** [8]: an atom may characterise a *union* of zones — the statistic for a continuum, not a partition.
- **Species combinations** [9] (`indicators()`): the joint occurrence {X,Y} gets its own A, B, √IV; keep by At/Bt thresholds, prune nested combinations [6] — the reference answer for "{X,Y} in P".
- **TITAN** [10]: IndVal change-points along a gradient (altitude) with bootstrap purity/reliability, replacing arbitrary bands.
- **Null models**: fixed-fixed swap [11], curveball [12] preserve atom frequencies *and* per-cell richness (which absorbs effort).
- **Beta partitioning**: LCBD/SCBD [13] flags unusual cells and driving atoms; turnover vs nestedness [14] separates "more of everything" (effort) from real replacement.

## 2. Spatial enrichment under autocorrelation
- LISA [15] / Gi* [16] on cell-level prevalence, with FDR for local statistics [17].
- Nulls: torus shift [18] (in toolkit); **Moran spectral randomisation** [19] for irregular cells, preserving multi-scale autocorrelation; smooth-then-permute for two fields [20].
- Effective n: Dutilleul [21], Griffith [22] — report n_eff beside n.
- Unequal n: equalise by **sample coverage**, not count [23,24]; keep matched-n as a check.
- Case–control view: atom-positive frames vs all frames → **log relative-risk surface** with tolerance contours [25]; sampling intensity cancels. All-frame backgrounds correct effort, not capture covariates [26].

## 3. Co-occurrence / motifs
- Pairwise: C-score [27] under curveball; **probabilistic co-occurrence** [28] is analytic (no permutations; scales). Effect size: NPMI [29]; caption terms: shrunken log-odds [30].
- Sets: LAMP [31] and Westfall–Young light [32] give FWER-controlled itemsets; **FACS** conditions on a categorical covariate via CMH — season × camera goes here [33].
- Direct vs indirect: MRF/Ising [34], with covariates [35].
- Higher-order: validated bipartite networks [36] (atom × cell *is* bipartite), validated hypergraphs [37], h-motifs [38].

## 4. Confound control
Permute within **exchangeability blocks** (season × camera × road type) [39]; conditional permutation for continuous covariates [40]; propensity matching [41]; **negative-control features** — camera/season artefacts must show no place enrichment [42]; SVI bias inventory [43]; BY-FDR under dependence [44].

## 5. Recommended protocol (cheapest rigorous first)
1. Cells, stratified by capture covariates; per cell: atom presence + coverage-standardised prevalence; flag coverage < 0.9 [23].
2. Per atom × place: A, B, IndVal.g with bootstrap CI [5]; equalised phi cross-check [7]; log2 lift (existing floor) + NPMI.
3. Significance: torus shift + MSR on cells, within blocks; GPD tails; BY-FDR; empirical-null diagnostic [3].
4. Maps: log-RR surfaces [25]; Gi* with FDR [17]; LCBD [13].
5. Sets: Veech → curveball C-score → indicspecies combinations (At/Bt, pruned) → FACS with season × camera → validated hypergraph.
6. Altitude: TITAN.
7. Report A, B, IndVal.g, CIs, lift, NPMI, n_eff, coverage, negative-control panel, maps. Thresholds are display cut-offs, never verdicts.

## References
1. Hurlbert, Ecol Monogr 1984: https://doi.org/10.2307/1942661
2. Legendre, Ecology 1993: https://doi.org/10.2307/1939924
3. Efron, JASA 2004: https://doi.org/10.1198/016214504000000089
4. Dufrêne & Legendre, Ecol Monogr 1997: https://doi.org/10.1890/0012-9615(1997)067[0345:SAAIST]2.0.CO;2
5. De Cáceres & Legendre, Ecology 2009: https://doi.org/10.1890/08-1823.1
6. indicspecies vignette: https://emf-creaf.github.io/indicspecies/articles/IndicatorSpeciesAnalysis.html
7. Tichý & Chytrý, J Veg Sci 2006: https://doi.org/10.1111/j.1654-1103.2006.tb02504.x
8. De Cáceres, Legendre & Moretti, Oikos 2010: https://doi.org/10.1111/j.1600-0706.2010.18334.x
9. De Cáceres et al., Methods Ecol Evol 2012: https://doi.org/10.1111/j.2041-210X.2012.00246.x
10. Baker & King, Methods Ecol Evol 2010: https://doi.org/10.1111/j.2041-210X.2009.00007.x
11. Gotelli, Ecology 2000: https://doi.org/10.1890/0012-9658(2000)081[2606:NMAOSC]2.0.CO;2
12. Strona et al., Nat Commun 2014: https://doi.org/10.1038/ncomms5114
13. Legendre & De Cáceres, Ecol Lett 2013: https://doi.org/10.1111/ele.12141
14. Baselga, Glob Ecol Biogeogr 2010: https://doi.org/10.1111/j.1466-8238.2009.00490.x
15. Anselin, Geogr Anal 1995: https://doi.org/10.1111/j.1538-4632.1995.tb00338.x
16. Getis & Ord, Geogr Anal 1992: https://doi.org/10.1111/j.1538-4632.1992.tb00261.x
17. Caldas de Castro & Singer, Geogr Anal 2006: https://doi.org/10.1111/j.0016-7363.2006.00682.x
18. Lotwick & Silverman, JRSS-B 1982: https://doi.org/10.1111/j.2517-6161.1982.tb01221.x
19. Wagner & Dray, Methods Ecol Evol 2015: https://doi.org/10.1111/2041-210X.12407
20. Viladomat et al., Biometrics 2014: https://doi.org/10.1111/biom.12139
21. Dutilleul, Biometrics 1993: https://doi.org/10.2307/2532625
22. Griffith, Ann Assoc Am Geogr 2005: https://doi.org/10.1111/j.1467-8306.2005.00484.x
23. Chao & Jost, Ecology 2012: https://doi.org/10.1890/11-1952.1
24. Roswell, Dushoff & Winfree, Oikos 2021: https://doi.org/10.1111/oik.07202
25. Davies, Marshall & Hazelton, Stat Med 2018: https://doi.org/10.1002/sim.7577
26. Phillips et al., Ecol Appl 2009: https://doi.org/10.1890/07-2153.1
27. Stone & Roberts, Oecologia 1990: https://doi.org/10.1007/BF00317345
28. Veech, Glob Ecol Biogeogr 2013: https://doi.org/10.1111/j.1466-8238.2012.00789.x
29. Bouma, GSCL 2009: https://www.semanticscholar.org/paper/15218d9c029cbb903ae7c729b2c644c24994c201
30. Monroe, Colaresi & Quinn, Polit Anal 2008: https://doi.org/10.1093/pan/mpn018
31. Terada et al., PNAS 2013: https://doi.org/10.1073/pnas.1302233110
32. Llinares-López et al., KDD 2015: https://doi.org/10.1145/2783258.2783363
33. Papaxanthos et al., NeurIPS 2016: https://proceedings.neurips.cc/paper_files/paper/2016/file/0a0a0c8aaa00ade50f74a3f0ca981ed7-Paper.pdf
34. Harris, Ecology 2016: https://doi.org/10.1002/ecy.1605
35. Clark, Wells & Lindberg, Ecology 2018: https://doi.org/10.1002/ecy.2221
36. Tumminello et al., PLoS ONE 2011: https://doi.org/10.1371/journal.pone.0017994
37. Musciotto, Battiston & Mantegna, Commun Phys 2021: https://doi.org/10.1038/s42005-021-00710-4
38. Lee, Ko & Shin, PVLDB 2020: https://doi.org/10.14778/3407790.3407823
39. Winkler et al., NeuroImage 2014: https://doi.org/10.1016/j.neuroimage.2014.01.060
40. Berrett et al., JRSS-B 2020: https://doi.org/10.1111/rssb.12340
41. Rosenbaum & Rubin, Biometrika 1983: https://doi.org/10.1093/biomet/70.1.41
42. Lipsitch, Tchetgen Tchetgen & Cohen, Epidemiology 2010: https://doi.org/10.1097/EDE.0b013e3181d61eeb
43. Hou & Biljecki, Int J Appl Earth Obs Geoinf 2022: https://doi.org/10.1016/j.jag.2022.103094
44. Benjamini & Yekutieli, Ann Stat 2001: https://doi.org/10.1214/aos/1013699998
