# Graph pipeline · workflow and validation map

Internal reference: the full compute workflow and every test / validation instrument, as
currently wired. Step codes match the modules in `graph_pipeline/`. Living doc: update
when the pipeline materially changes. (This is the internal map; the public site carries
no step codes by design.)

**Graphic version:** `pipeline_flow.svg` / `pipeline_flow.png` (this diagram as a laid-out
figure). Regenerate with `python3 _make_pipeline_flow_svg.py` after editing.

## Flow diagram

```mermaid
flowchart TB

%% ---------------- ingestion ----------------
subgraph ING["INGESTION AND ENRICHMENT · per backbone ×3"]
  SCR["Mapillary scrape<br/>7,215,142 frames"]
  EXT["embedding extraction<br/>7B 4096-D · ViT-H 1280-D · V-JEPA2 1664-D"]
  SIDE["location sidecars<br/>geodata distances + LABES 36 indicators"]
  ALN["cross-variant row map<br/>exact-coords key · hub = ViT-H"]
  REP["meta-alignment repair markers<br/>gate ALL sidecar and cross-variant use"]
  SCR --> EXT
  EXT --> SIDE
  EXT --> ALN
  SIDE --> REP
  ALN --> REP
end

%% ---------------- core ----------------
subgraph CORE["CORE PIPELINE s01–s14 · canonical = raw native embeddings, zero DR"]
  S01["s01 manifest<br/>7.2M ids → LV95 coords"]
  S02["s02 L2-normalize<br/>float16 memmap"]
  S03["s03·s03b·s03c PCA tiers + UMAP·PaCMAP<br/>diagnostic baselines only, never canonical"]
  S04["s04 GPU FAISS kNN<br/>k = 50·100·200"]
  S05["s05 SNN-Jaccard graphs<br/>4 graph types, Numba"]
  S06["s06 Leiden, GPU cuGraph<br/>13-run resolution grid × seeds"]
  S07["s07·s07b·s07c stability<br/>ARI·NMI across seeds · per-cluster confidence · DR compare"]
  S08["s08 medoids"]
  S09["s09 HDBSCAN, GPU MST<br/>s09b FINCH comparator"]
  S09C["s09c soft vMF-Gaussian mixture<br/>membership probabilities + entropy"]
  S10["s10 UMAP layouts<br/>visualization only"]
  S11["s11 spatial validation<br/>sampled, no all-pairs"]
  S12["s12 STL overlay<br/>purity + entropy"]
  S13["s13 negative controls<br/>100 label permutations → empirical p · FDR q"]
  S14["s14 final assembly<br/>candidate_signature_flag"]
  S01 --> S02
  S02 --> S03
  S02 --> S04 --> S05 --> S06
  S06 --> S07
  S06 --> S08 --> S14
  S04 --> S09
  S02 --> S09C
  S06 --> S10
  S06 --> S11 --> S14
  S06 --> S12 --> S14
  S06 --> S13
end

ING --> CORE

%% ---------------- instruments ----------------
subgraph INST["CONTINUUM-VS-ARCHIPELAGO INSTRUMENTS · full 7.2M, never subsampled"]
  S07I["s07i H0 persistent homology<br/>MST of k=200 kNN · bridge-corrected"]
  S07G["s07g clusterability verdict<br/>dip · TwoNN · V2 mode-persistence gap · HDBSCAN noise"]
  S07J["s07j intrinsic-dimension cross-check<br/>Levina-Bickel gated · TwoNN upper indication"]
  S07M["s07m bias-robust ID<br/>DANCo · FisherS · PH-dim → 25 · 20 · 13"]
  S07K["s07k sensitivity sweep<br/>546 setting combos · 0 archipelago readings"]
  S07I --> S07G
end
S04 --> S07I
S04 --> S07J
S09 --> S07G

%% ---------------- paradigms ----------------
subgraph XPAR["CROSS-PARADIGM AND CONSENSUS"]
  S07H{"s07h cross-paradigm gate · REQUIRED<br/>density recovery + soft modal separation"}
  S07E["s07e cross-method consensus<br/>co-association · backbones × tags × paradigms"]
  S07F["s07f config benchmark<br/>support result · no DR ever crowned"]
end
S09 --> S07H
S09C --> S07H
S06 --> S07E
S09 --> S07E
S09C --> S07E

%% ---------------- nuisance ----------------
subgraph NUIS["NUISANCE AND EXTERNAL VALIDITY"]
  S11B["s11b nuisance control<br/>source · UGC · season artifact flags"]
  S11C["s11c frame-vs-location weighting"]
  S12B["s12b chance-aware STL enrichment + AMI"]
  S04R["s04 production-recall audit<br/>index vs exact kNN"]
end
S06 --> S11B
S04 --> S04R

%% ---------------- gate ----------------
GATE{"candidate gates into s14<br/>FDR q · nuisance exclusion · cross-paradigm"}
S13 --> GATE
S11B --> GATE
S07H --> GATE
GATE --> S14

%% ---------------- stats ----------------
subgraph STATS["STATISTICAL BOUNDS s21–s24 · pre-registered"]
  S21["s21 equivalence · MDE floor"]
  S22["s22 spatial block-bootstrap CIs"]
  S23["s23 effective-sample-size audit"]
  S24["s24 PERMANOVA<br/>geography vs capture nuisance"]
end
CORE --> STATS

%% ---------------- battery ----------------
subgraph BAT["KNOWN-ANSWER SYNTHETIC BATTERY · certifies the instruments"]
  KA["core battery, real step modules<br/>blobs · continuum · known-ID · overlap dose · bridged"]
  V2["V1 gap failed certification → retired<br/>V2 density-mode persistence CERTIFIED"]
  DRO["drowned-archipelago family<br/>7B-matched tail · detection holds at real τ≈2.1"]
  AX32["axes32 signal-subspace rerun<br/>0 of 3 instruments fire · Leiden AMI 0.59"]
  IMG["image-level known-answer control<br/>spec'd · not yet run"]
  KA --> V2
end
BAT -. certifies .-> INST
BAT -. certifies .-> S07H

%% ---------------- cross-model ----------------
subgraph XMOD["CROSS-REPRESENTATION GEOMETRY"]
  S07L["s07l geometry concordance<br/>CKA · SVCCA · Procrustes · kNN-overlap vs nulls"]
  XAMI["corrected cross-backbone partition AMI 0.68<br/>through the alignment map only"]
end
S02 --> S07L
REP --> S07L
REP --> XAMI

%% ---------------- WS1/WS2 ----------------
subgraph WS12["WS1 · WS2 STRUCTURE PROBES s15–s20"]
  S15["s15 localizability field<br/>vs coverage-matched null"]
  S16["s16 gradient · perceptual edges<br/>nugget-corrected variogram"]
  S17["s17 admin units"]
  S18["s18 global frame · rank-r ruler"]
  S19["s19 unit geometry, GPU<br/>matched-n ID · nesting angles"]
  S20["s20 STL × scale concordance<br/>cell-mosaic spatial null"]
  S17 --> S18 --> S19
end
CORE --> WS12

%% ---------------- WS3 ----------------
subgraph WS3["WS3 INTERPRETATION AND GROUNDING"]
  ATLAS["32-axis atlas, MCCA<br/>identity gate on axes 1–16"]
  PATL["persistence atlas<br/>cross-backbone community survival"]
  ARCH["48 archetypes, convex hull"]
  KSW["K-sweep 8–128<br/>no natural K → K=48 is a convention"]
  QC["image-QC gate<br/>glitch · composite detectors, precision ≥0.98"]
  CAP["two-VLM captioning + patch grounding"]
  TERMS["pole terms<br/>cross-model consensus vocabulary"]
  WS3D["WS3d causal ablation<br/>mask concept → re-embed → axis shift vs random controls"]
  ATLAS --> QC --> CAP --> TERMS --> WS3D
  ARCH --> KSW
end
CORE --> WS3

%% ---------------- downstream ----------------
DS["downstream consumers<br/>bidirectional field model · public atlas"]
CORE --> DS
WS3 --> DS

%% ---------------- styling ----------------
classDef core fill:#cfe0f5,stroke:#2e5b9f,color:#111;
classDef test fill:#ffe1bd,stroke:#b06a00,color:#111;
classDef gate fill:#ffc9c2,stroke:#a02820,color:#111;
classDef bat fill:#cdeccd,stroke:#2e7d43,color:#111;
classDef ws fill:#e4d6f2,stroke:#6b3fa0,color:#111;
classDef infra fill:#e2e2e2,stroke:#666,color:#111;
classDef plan fill:#f2f2f2,stroke:#999,color:#555,stroke-dasharray:4 3;

class SCR,EXT,SIDE,ALN,REP,DS infra
class S01,S02,S03,S04,S05,S06,S08,S09,S09C,S10,S14 core
class S07,S11,S12,S13,S07I,S07G,S07J,S07M,S07K,S07L,XAMI,S07E,S07F,S11B,S11C,S12B,S04R,S21,S22,S23,S24 test
class S07H,GATE gate
class KA,V2,DRO,AX32 bat
class IMG plan
class S15,S16,S17,S18,S19,S20,ATLAS,PATL,ARCH,KSW,QC,CAP,TERMS,WS3D ws
```

**Legend.** Blue = data/compute steps · orange = tests and validation instruments · red =
hard gates (a community that fails does not become a candidate) · green = known-answer
synthetic battery (certifies the instruments themselves) · violet = WS structure probes and
interpretation layer · gray = infrastructure and downstream · dashed = planned, not yet run.

**Canonical rigor finish order** (standalone steps, after a clustering run; s07i before
s07g so the H0 verdict feeds clusterability; s10 skipped in the canonical finish):
`s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14`.

---

## Every test and validation step, enumerated

### A · Core pipeline (s01–s14)

| Step | What it does |
|---|---|
| s01 manifest | 7,215,142 image ids → LV95 coords + shard locations |
| s02 normalize | L2-normalize (cosine ≡ Euclidean), float16 memmap |
| s03 / s03b / s03c | PCA 128/256/512/1024 + UMAP/PaCMAP · **diagnostic baselines only, never canonical** |
| s04 faiss_knn | GPU IVFFlat kNN, k ∈ {50, 100, 200}; 4096-D searched via sharded GPU passes |
| s05 graph | symmetric / mutual / snn_jaccard / mutual_snn_jaccard (Numba SNN-Jaccard) |
| s06 leiden | GPU cuGraph Leiden over a 13-run fractional resolution grid × seeds |
| s07 / s07b / s07c | seed stability (ARI/NMI), per-cluster confidence, DR-method comparison |
| s08 medoids | canonical representative image per community |
| s09 / s09b | HDBSCAN (density; GPU MST on the s04 kNN) · FINCH comparator |
| s09c soft mixture | full-data vMF + Gaussian mixture; per-image membership probabilities + entropy |
| s10 umap_viz | layouts, **visualization only, never clusters** |
| s11 spatial | per-cluster spatial coherence, sampled (≤1000 points, no all-pairs) |
| s12 external | chunked sjoin vs the Swiss Landschaftstypologie; purity + Shannon entropy |
| s13 negative controls | 100 label permutations → empirical p-values; calibrates every threshold |
| s14 final assembly | merges all gate columns → per-image parquet + `candidate_signature_flag` |

### B · Continuum-vs-archipelago instruments (full 7.2M, never subsampled)

| Instrument | Question | Real-data verdict |
|---|---|---|
| s07i H0 persistent homology | how many truly separate pieces? | one component holds 99.993%; gap-ratio ≈ 0.03 after bridge-edge correction |
| s07g dip statistic | is the similarity distribution multi-peaked? | 0.0039–0.0053 ≪ 0.01 → unimodal |
| s07g V2 density-mode persistence | how many persistent density peaks vs a flattening null? | 0 modes on all three backbones (gaps −12.49 / −14.31 / −15.61) |
| s07g HDBSCAN noise | do density valleys separate the communities? | EOM chains into mega-blobs; leaf noise 94–98% → no valleys |
| s07j ID cross-check | degrees of freedom (neighbour-MLE conventions) | Levina-Bickel gated; TwoNN reported as upper indication only (reads 40–50% hot on curved supports) |
| s07m bias-robust ID | degrees of freedom, saturation-corrected | DANCo + FisherS + PH-dim → **≈25 / 20 / 13** (7B / ViT-H / V-JEPA2); neighbour-MLE was pinned at the Eckmann-Ruelle ceiling |
| s07k sensitivity | does the verdict depend on parameters? | 546 setting combinations, **zero archipelago outcomes**; EOM/leaf reported per-regime, never blended |

### C · Cross-paradigm and consensus

| Step | Role |
|---|---|
| s07h cross-paradigm gate | **REQUIRED gate**: a community must be recovered by HDBSCAN density AND show soft-mixture modal separation; k-means-vs-null tessellation diagnostic |
| s07e cross-method consensus | co-association across backbones × representation tags × paradigms (Leiden, HDBSCAN, soft mixture are co-equal labelings) |
| s07f config benchmark | quality-pillar scoreboard; canonical config is a *support result*, no representation promoted |
| Paradigm disagreements | treated as findings: a Leiden community that HDBSCAN calls noise is a graph slice of a gradient, not a dense type |

### D · Nuisance, external validity, calibration

| Step | Role |
|---|---|
| s11b nuisance control | flags/excludes capture-artifact clusters (source, UGC, season) — a gate input |
| s11c location weighting | frame-weighted vs location-weighted size/coherence/purity robustness |
| s12b STL enrichment | chance-aware enrichment vs the coverage marginal + AMI (replaces raw purity as evidence) |
| s13 negative controls | permutation-calibrated empirical p → the FDR q gate input |
| s04 production recall | true recall of the production FAISS index vs exact kNN |

### E · The three gates into s14

1. **FDR q** from the s13 permutation nulls.
2. **Nuisance exclusion** from s11b.
3. **Cross-paradigm recovery** from s07h.
Criteria are pre-registered in the committed criteria YAML; thresholds were calibrated by
s13, and the candidate count is always reported as a threshold curve, never one integer.

### F · Statistical-bounds extension (s21–s24, pre-registered)

| Step | Statement it licenses |
|---|---|
| s21 equivalence / MDE | the smallest discrete structure the instruments could still have detected (separation ≥ 14.1 noise-sd); absence-of-gaps is a bounded claim |
| s22 block bootstrap | spatially-honest CIs on every headline agreement (50 km blocks) |
| s23 n_eff audit | effective sample size under spatial autocorrelation (data ≈ a few dozen independent regions, not 7.2M) |
| s24 PERMANOVA | geography out-explains every capture nuisance on DINOv3; V-JEPA2 is the quantified cross-family exception (source-dominated, geography still significant) |

### G · Known-answer synthetic battery (certifies the instruments)

- **Core battery**: blobs, a true continuum, exact known intrinsic dimensions, a mode-overlap
  dose-response, and bridged blobs, run through the **real step modules** at full battery scale.
  An instrument that misreads a known answer is disqualified.
- **Established instrument semantics** (battery findings, now first-class): the V1 gap measured
  concentration not multimodality → **retired and rebuilt as V2, which is certified**; soft-mixture
  calibrated ambiguity is one-directional (high ⇒ transitions, low ⇏ discrete); HDBSCAN-EOM
  collapse is continuum-specific (it recovers true blobs cleanly); H0 single-linkage chains through
  thin bridges, so it is read together with HDBSCAN.
- **Drowned-archipelago family**: a true 8-blob archipelago under a 7B-spectrum-matched nuisance
  tail, swept over tail/signal ratios. Detection frontiers: Leiden > 8× · H0 = 4× · s07g = 4× ·
  EOM = 2× the real operating point (τ ≈ 2.1) → the instruments demonstrably see through as much
  tail as the real data carries. **PASS.**
- **axes32 signal-subspace rerun**: the whole clusterability chain re-run inside the registered
  32-axis space (identity-gated). 0/3 discreteness instruments fire; H0 becomes *more* connected;
  signal-space Leiden still matches the native partition at AMI 0.59 → the ridges are in the
  signal, the gaps are not. Together with the drowned family this closes the drowning objection
  from both directions.
- **Rule**: the battery re-runs after any change to an estimator or verdict rule.
- **Planned**: the image-level known-answer control (a discrete-by-construction image corpus
  through the byte-identical embedding + graph path) is spec'd, not yet run.

### H · Cross-representation geometry

| Step | Role |
|---|---|
| s07l geometry concordance | debiased CKA, SVCCA, Procrustes, 20M-pair distance Spearman, full-data kNN-overlap, each vs permutation nulls and within-model ceilings; four-quadrant verdict (shared geometry + divergent cuts ⇒ arbitrary cuts through a shared continuum) |
| corrected cross-backbone AMI | 0.68 (through the alignment row map, confident rows only) |

### I · WS1 / WS2 structure probes (s15–s20)

| Step | Question |
|---|---|
| s15 localizability | is visual character geographically distinctive, or just where cameras drove? (vs a coverage-matched null) |
| s16 gradient field | where does the landscape change fastest? (nugget-corrected variogram edges; edges match STL boundaries ≈ 2.4–2.7× chance) |
| s17 admin units | spatial unit construction for the geometry probes |
| s18 global frame | rank-r shared "ruler" + common-mode variance |
| s19 unit geometry | per-unit matched-n intrinsic dimension + cross-scale nesting angles (GPU-only; local frames rotate, they do not nest) |
| s20 STL × scale | official-typology concordance across spatial scales (cell-mosaic spatial null) |

### J · WS3 interpretation and grounding layer

| Step | Role |
|---|---|
| 32-axis atlas | multi-set CCA across backbones; identity gate: axes 1–16 reproduce the registered set exactly; per-axis agreement always reported |
| persistence atlas | which communities survive across backbones and representations |
| 48 archetypes + K-sweep | convex-hull decomposition; pre-stated kneedle rule found **no natural K** (random anchors converge, vocabulary nested) → K=48 documented as a convention |
| image-QC gate | probe-calibrated glitch/composite/black detectors at precision ≥ 0.98; exclusion happens **only at sampling and only for constructed extremes**; communities are badged, never filtered |
| two-VLM captioning | independent captioners on QC-cleaned pole/community/archetype samples; cross-model agreement scored; disagreement is an artifact alarm |
| pole terms | contrastive salience vs the opposite pole + cross-model consensus + synonym collapse → the defining vocabulary |
| WS3d causal ablation | segment the named concept, mask it, re-embed through the canonical path, test the predicted-direction axis shift vs matched-area random-translated masks (Wilcoxon, one BH family). Result: 20/32 axes saliency-confirmed; 69/296 powered concepts causal (specificity ≈ 4×); non-causal and non-localizable words labelled as such |
| distortion audit | line-bow measurement per provider (selftest-certified): no radial lens signature; measured curvature is scene content |

### K · Infrastructure validity contracts

- **Cross-variant joins** go through the alignment row map only (exact-coords key, hub = ViT-H,
  `confident` rows); positional ids are NOT a cross-variant key.
- **Meta/sidecar validity** is gated by the repair markers; results consuming them are valid only
  if produced after the markers (post-alignment refresh).
- **Variant isolation**: every backbone writes to its own outputs tree; the synthetic battery runs
  as its own isolated variant.
- **Resumability**: every step is checkpoint-driven and skippable; full-data steps are exactly that
  (no subsampling in any verdict path; DR is never canonical).
