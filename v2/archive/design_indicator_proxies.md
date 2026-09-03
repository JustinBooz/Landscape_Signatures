> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Indicator-proxy concordance — design (2026-08-04, user-requested)

**Question.** The Rodewald framework (`config/legc_vocabulary.yaml`, 31 indicators) contains
constructs that a ground-level photograph cannot show: familiarity, social inclusivity,
participative governance, institutional resource regime, and — partially — cultural meaning,
place-referent continuity, activity/vitality, mixed uses, accessibility, carrying capacity.
Rather than declare them out of scope, **test whether the local structure of the image
embedding space predicts external proxies for them, beyond what geography alone explains.**

**The claim this can and cannot support.** It can support *"visual structure covaries with X
beyond spatial baseline"*. It can NEVER support *"the images measure X"*. Every output states the
proxy, its provenance, and its distance from the construct. **A null result is a registered
finding**: if institutional regime is genuinely invisible in landscape appearance, that is worth
saying, and it is the honest complement to the reframe's Q4.

**Relation to the parallel human-coding study.** The same 31 indicators are that study's coding
scheme (user 2026-08-04). Three independent measurements of one construct set then exist:
(a) image-derived Leg-C probes, (b) human coding of participant statements, (c) this proxy
concordance. Agreement across independent modalities is strong evidence; divergence localizes
where the visual field and the social field come apart — itself a result.

## 1. Predictor side (already computed — no new image work)

| predictor | source | what it carries |
|---|---|---|
| local spectrum profile + shape summary | `s26_local_spectrum` | local dimensionality / complexity of variation |
| axis scores (v2-refit, count measured) | `make_axis_atlas` | the registered visual dimensions |
| multi-extremity count + signature | `s25_multi_extremity` | distinctiveness, rarity |
| localizability field | `s15` | geographic distinctiveness per frame |
| gradient / rate-of-change field | `s16` | perceptual edges |
| unit geometry (nested ID) | `s19`/`s19x` | scale-dependent structure |

All are per-place (h3 r6/r7) or aggregable to it; the proxy join happens at the spatial unit,
never at the frame.

## 2. Proxy side (pre-registered per indicator — TODO marks acquisition state)

| indicator | proxy variable(s) | source | state |
|---|---|---|---|
| ID_22 familiarity | residential duration, migration turnover | BFS STATPOP | TODO |
| ID_23 social inclusivity | population composition, age structure, income distribution | BFS STATPOP / steuerdaten | TODO |
| ID_24 activity/vitality | employment density; photo density + temporal spread (own corpus) | STATENT; own | own = READY |
| ID_25 mixed uses | sector mix per hectare (Simpson index over NOGA sections) | BFS STATENT | TODO |
| ID_28 accessibility to services | public-transport quality class; service POI density | ARE ÖV-Güteklassen; STATENT | TODO |
| ID_29 carrying capacity | building permits / construction activity vs zoning capacity | BFS Baustatistik; cantonal zoning | TODO |
| ID_30 participative governance | referendum turnout; communal voting patterns | BFS Abstimmungen (per commune) | TODO |
| ID_31 institutional resource regime | zoning class mix, protected-area status, ownership fragmentation | ARE Bauzonenstatistik; BAFU protected areas; cadastre | TODO (cadastre may be unavailable) |
| ID_18 cultural meaning | language region; heritage inventory density (ISOS) | BFS; ISOS | TODO |
| ID_21 place-referent continuity | building-age distribution (already held); heritage inventory | GWR (held); ISOS | GWR READY |

Also available and already joined per row: **36 LABES indicators** and the geodata distance
sidecars — several LABES indicators are themselves candidate proxies (they were built for
exactly this kind of question) and must be screened for overlap before new acquisition.

## 3. Test design (the part that decides whether any of this means anything)

**The trap.** At coarse spatial resolution nearly everything in Switzerland covaries —
altitude, income, language region, building type. A naive correlation would "confirm" every
indicator. Three defences, all already in the repo:

1. **Spatially-aware null** — the cell-mosaic permutation used by `s20_stl_concordance`
   (permute whole spatial blocks, preserving autocorrelation) rather than row shuffling.
2. **Effective sample size** — `s23_neff_audit`'s autocorrelation-aware n_eff, because
   neighbouring images are not independent observations; all p-values use n_eff, not n.
3. **Geography-controlled comparison** — the predictive gain must be measured ABOVE a
   baseline model using coordinates/altitude/biogeoregion alone (the §6.3 prior-floor idiom from
   the bidirectional model: beat the geographic prior or claim nothing).

**Statistic.** Cross-validated predictive skill (spatially blocked CV — never random folds) of
the structure predictors for each proxy, reported as gain over the geography-only baseline, with
BH-FDR across the full indicator × proxy grid. Effect sizes and CIs reported alongside p-values;
a small-but-significant gain is reported as small.

**Pre-registration.** The proxy table above is registered BEFORE any join is run. Adding a proxy
afterwards requires a dated amendment stating why. No proxy is swapped for a better-performing
one after seeing results.

## 4. Sequencing

CPU/download work, entirely off the GPU critical path. Acquisition can start immediately; the
test runs in the analysis phase once the geometry predictors exist (Phase G5+). Deliverable:
`s27_indicator_proxies.py` (stage-selectable: acquire | join | test | report; certification
battery with planted-signal and pure-spatial-confound cases — the confound case is the real
test, since it must produce NO significant gain).

## 5. Open questions for the user

1. Which proxies are worth the acquisition effort? (Cadastre ownership is likely the hardest;
   voting data the richest.)
2. Should the LABES-overlap screen come first — several indicators may already be covered by
   data joined per row, making new acquisition unnecessary?
3. Unit of analysis: municipality (matches most administrative data, coarse) vs h3 r6
   (matches the geometry, needs areal interpolation of commune-level variables)?
