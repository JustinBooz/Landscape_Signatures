# Concept convergence: a traceable, photograph-grounded vocabulary from all available language evidence (Goal 7; registered 2026-09-27 18:40; user directive 18:37 in DECISIONS)

**Question.** Which measured phrases describe the same visible content for each discovered direction pole, region and
atom; where each such concept appears across signed scores and geography; whether it replicates across held-out places,
capture sources and evidence channels; and which concepts support a concise name, which only a qualified description,
and which stay unresolved. Nothing here reopens the axes, regions, captions or atom instruments; the synthesis reads
their finished stores and runs only targeted linkage, replication and photograph checks.

## Evidence types (never interchangeable votes)

| type | what it is | independence | restrictions |
|---|---|---|---|
| **V** visual description | image captions by a vision-language model on the photograph itself (arm Ø, no prompt content); the extractor's verbatim terms | direct image evidence; a second caption model on the same image is a *model replicate*, not an independent vote | none |
| **M** model-based language | DINO.txt zero-shot text scores for atoms / regions / directions | related to the vision backbone that produced the atoms; corroborates wording, never confirms photographic meaning | none |
| **P** resident perception | LABES 2020 element responses (municipal weighted shares with counts and SE) | independent of the images; municipal resolution only | none |
| **E** expert classification | legends and category names of the reference typologies | independent of the images; STL and KLEK share lineage and STL nominated review atoms in discovery (corroboration only where recorded) | Zug: preliminary, non-public, internal |
| **Y** indicator / policy language | LABES indicator names and wording (BAFU) | independent of the images; national indicator definitions | none |

## Inventory (2026-09-27 evidence inventory, two read-only agents 18:39–18:46; `concept_atlas/evidence_sources.json`)

| source | type | coverage | relation to images / geography | independence | restrictions · languages |
|---|---|---|---|---|---|
| release_image_level_gemma4 | V | 65,147 captioned retained-rectangle / whole views, one per image (p1 31,939 rectangles; existing 24,861 whole views; p2 8,347 rectangles); 256 directions; 6,377 terms ≥ 20 | direct: the photograph's own admitted pixels; per-image score from the token store | gemma4-12B, arm Ø, whole preprocess; the molmo2 parent store is a model replicate on other views of the same parents, not an independent vote | — · caption language by extractor detection: en 98.3 %, fr 0.7 %, de 0.6 %, it 0.4 % |
| release_window_atom_terms_gemma4 | V | 8,401 linked 3×3 windows (poles256 subset) → 3,336 atoms with ≥ 100 windows | direct: window of the retained cell that drives the direction; atoms from the cells' codes | same model and store as the image level (other views) | — · as above |
| channel_a_frames_4models | V | main campaign 55,971 centre-crop frames + regional_atoms 69,965; 32,727 ViT-L region atoms; 4 caption models (gemma4, gemma4-26B, molmo2, qwen3.5) | direct on centre-518 crops (include non-admitted pixels) | different images and a 4-model consensus; same caption family | — · gemma4 family ~1.5 % non-English; molmo2 / qwen English |
| exterior_v1_combined_parents (model replicate) | V | 116,496 parents with pooled term presence: gemma4 114,560, molmo2 109,545 (existing captions re-keyed to admitted views) | direct; parent-level pooled over admitted views | second caption model on the same photographs = model replicate | — · gemma4 ~1.4 % non-English; molmo2 English |
| dinotxt_channel_b (ViT-L region atoms) | M | 32,768 ViT-L region-SAE atoms × 13,460-term vocabulary (region-token DINO.txt scores); validation withdrawn (F20); ranks/z only | model-based: text-image alignment of the same backbone family; no photograph | related to the vision backbone that produced the atoms; not photographic confirmation | not yet joined in this increment (dictionary identity to be confirmed against the release atom space) · vocabulary from captions (mostly English) |
| labes_2020_elements | P | 2,090 respondents, 869 municipalities (median 1 respondent; 220 with ≥ 3); 20 items f30001–f30020 | geographic: municipality of the respondent; joined to images by municipality | independent of the images | — · German variable labels from the SPSS file; fr/it questionnaire wording not in the file |
| labes_indicators (direction atlas covariates) | Y | 36 municipal indicators (BAFU numbering, config/labes_indicators.yaml), Spearman with the per-image score over ~15 M images | geographic: municipal indicator joined to images | independent of the images | — · German official names |
| typology legends (11 layers) | E | STL 39 (+ Naturraum 5), Agroscope 55, biogeo 6/12, OPAL 5/24, Fribourg 24, KLEK 20, Zug 15/15 categories; direction z-profiles and region overlaps from external_evidence | geographic: polygon membership of cells and images | independent of the images; STL nominated review atoms in discovery (corroboration only); KLEK shares STL lineage; levels of one source are not independent | Zug: preliminary, non-public (WSL) — internal · German names with official fr (STL, Naturraum, Fribourg, KLEK) and fr/it (biogeo) forms from the files |
| geographic covariates (direction atlas) | G | 15 named geodata quantities (elevation, slope, distances, densities) | geographic per image | independent of the images | — · identifiers |

Not joined in this increment (recorded, resumable): the 7B scene-atom DINO.txt pass (a different dictionary), the F3 / FD
environment-axis term sheets (different axes), the fd_atoms caption store (no term cache on disk), the region-crop terms
(held), the 20,146 external panel and the prompt-ablation arms (arms other than Ø are excluded by rule).


## Concept index (`concept_atlas/phrases.parquet`)

One row per verbatim phrase occurrence class: `phrase` (verbatim), `norm` (lower-cased; plural → singular by a fixed
rule; documented spelling variants), `lang`, `type` (V/M/P/E/Y), `source` (store name), `source_record` (file + record
key), `unit` (image / rectangle / window / atom / region / municipality / category), links (`uid` /
`original_global_index`, `cell`, `atom`, region ids on the 1-km ladder at 5 km / K = 10 and 2 km / K = 20, biogeoregion,
canton, municipality), signed scores (d1–d256 per linked image, from the token-score store), `support` (occurrences /
images / windows), `uncertainty` (lift interval where the phrase is an association, SE where it is a share). Groupings
of variants are written to `norm_groups.json` with every original form kept.

## Convergence tests (per object: 512 direction poles; regions of the two release maps; atoms with ≥ 100 captioned windows)

1. **Same visible content.** Phrases associated with the same object (reproducible lift in the release term tables, or
   a new lift computed the same way for regions) are grouped when they share a documented normalization or head token,
   or when they are mutual top-3 neighbours in the calibrated multilingual-embedding space (the same threshold as the
   translation channel); across languages only through the translation table. Groups are candidate concepts; both
   poles of a direction are kept separate. (Amended 2026-09-27 19:10: the first run grouped by caption co-occurrence,
   which merged scene companions such as backpack / jacket / woman into one concept; co-occurrence is not synonymy.)
   Atoms: a concept is *named* when its window-term interval lies above 2 with ≥ 20 windows and a phrase of the group
   (or an embedding-equivalent) is among the atom's significant terms in the channel-A frame store (other images,
   four caption models); *qualified* with one of the two; *unresolved* otherwise.
2. **Association and replication.** For every candidate concept: lift on the object (existing tables), split-half
   agreement (5-km fold parity), per-source lift (each capture source), and replication in the model replicate where a
   second caption model covers the same images.
3. **Channel agreement.** M: the DINO.txt term profile of the object (atoms directly; directions by loading-weighted atom
   profiles; regions by cell-weighted atom profiles) — agreement reported as rank correlation and overlap of leading
   terms, never as a vote. E: the reference categories whose z-profile loads on the direction (external_evidence axis
   profiles) or which overlap the region ≥ 50 % — listed as corroboration with the layer's lineage and discovery role.
   P: LABES elements whose municipal shares correlate with the direction (existing Spearman table) or differ inside the
   region — listed as perception, municipal resolution.
4. **Photographic check.** Per concept: supporting photographs (top-pole captioned images whose caption carries a
   phrase of the concept, with the contributing cells and atoms), counterexamples (images carrying the phrase at the
   opposite pole), and the share of top-pole captions that carry no phrase of the concept (reported as *missing
   evidence*, not absence). Photographs are linked by uid to the release stores.
5. **Naming status** (a column, never a filter): *named* when ≥ 2 verbatim V phrases (or one with ≥ 100 occurrences)
   replicate in both spatial halves and in ≥ 2 capture sources, and the counterexample share is below one third of the
   supporting share; *qualified* when the association replicates but the phrases are generic (sky, tree, white, line)
   or channels disagree; *unresolved* otherwise, with the reason. The concise wording is the most frequent verbatim
   phrase of the group, never a new word.

## Languages and translation equivalence (user 2026-09-27 18:52 "account for the fact that there are multiple languages in the dataset"; 18:54 "We need translation equivalence")

The caption stores are multilingual by the extractor's own detection (gemma4 release views: about 98.3 % English, 0.6 %
German, 0.7 % French, 0.4 % Italian; molmo2 and qwen3.5 English only); the reference legends and the LABES items are
German, some files carrying official French and Italian forms (STL NAME_FR, biogeo FR/IT names, Fribourg TYPE_NOM_F,
Bern KLEK _fr); the LABES French and Italian questionnaire wording is not in the file. Every phrase row carries the
language its source recorded and, for caption terms, the language mix of the captions that carry it; normalization
applies the plural rule only to English and French; official alternative forms are stored verbatim as `alt_forms`.

**Translation equivalence is measured, never asserted** (`translation_equivalence.parquet`, one row per phrase pair with
both verbatim forms, languages, channel, statistic, support and tier):
- **Channel A, attested:** the official de / fr / it names of one category in a source file are equivalent (tier A).
- **Channel B, image-mediated:** for every non-English caption term with ≥ 5 captions, the English terms that a second
  caption model (molmo2, qwen3.5; gemma4-26B where English) used for the *same photographs*: lift of the English term's
  presence given the non-English term against its presence otherwise, on the same model pair, with the joint count;
  tier B when the joint count is ≥ 3 and the lift ≥ 3. Photographs ground the pair.
- **Channel C, multilingual text embedding:** cosine between phrase embeddings from `intfloat/multilingual-e5-large`
  (local copy; "query:" prefix, mean pooling), a model-based language channel like DINO.txt; the threshold is the 5th
  percentile of the cosines of the attested pairs (calibrated, recorded), never a hand-picked number; tier C.
- In the concept tables, phrases merge across languages on tier A or B, and on tier C only when both phrases associate
  with the same object (tier C + same object); tier-C-only equivalents are listed as *possible equivalents*. Phrases of
  the other evidence types (German legends, items, indicators) list their English caption equivalents on the same
  object through the same table, which is how a resident's "Wald", a legend's "Waldlandschaften" and a caption's
  "forest" meet without anyone typing a translation. Each concept reports its association within each caption
  language where that language has ≥ 20 views on both sides (`per_language`), otherwise "no data".

## Rules

No prompt names anything; no external class name defines a direction; missing caption mentions are missing evidence;
repeated captions of one image count once; related models and typologies with shared inputs are not independent
votes; Zug material is marked internal on every page and table. Every table row carries its source record and the
photographs it rests on.

## Computational choices (purpose · loss · consequence)

Objects limited to the 256 leading directions (both poles), the two release region maps (5 km / K = 10; 2 km / K = 20)
and atoms with ≥ 100 captioned windows (where the term tables exist; the 1,024-direction tail and finer maps are
resumable) · co-occurrence lift ≥ 2 for grouping (a computational cut; the ungrouped phrases stay listed) · naming
thresholds as stated (computational; the columns show every concept regardless) · DINO.txt profiles derived by
loadings rather than recomputed (no new GPU pass).

## Finish pass (user 19:46 "Finish goal 7")

DINO.txt terms for direction poles and regions beside the atoms: the channel-B atom × term profile is standardized per
term across atoms and weighted by the exact loadings (positive part for the + pole, negative part for the − pole) or by
the atoms' over-representation in the region's captioned windows; top-8 terms per object with the weighted z and the
term's hub rate (computational choice: a loading-weighted profile stands in for a direct DINO.txt pass over the
directions, which would need a new GPU run; it is model-based language either way). DINO.txt agreement becomes a
column for every object kind; each direction concept lists its contributing atoms (top signed loadings with the atoms'
own named wording); each concept lists the geographic distribution of its supporting views over the 5-km / K = 10 map
(share and lift against the object's views); atom concepts get photographs from the captioned windows (support,
counterexample without the atom, firing windows without a mention).

## Outputs

`graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/concept_atlas/`: `evidence_sources.parquet`,
`phrases.parquet`, `norm_groups.json`, `concepts.parquet`, `concept_phrases.parquet`, `concept_photos.parquet`,
`index.html` with per-object pages; stage receipts for resumability. Code `scripts/one_off/concept_convergence.py`
(modes inventory | index | converge | photos | render; battery first).
