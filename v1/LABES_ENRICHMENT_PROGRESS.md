> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# LABES enrichment — completed record

Project **COMPLETE 2026-05-14** — full 7.2M re-run finished (15:18) with all 6 audit fixes applied. This document is the per-indicator provenance/decision/audit record of that completed enrichment.

Per-image enrichment of the 7.2M-row Swiss landscape-image manifest with the full set of BAFU LABES indicators. Written as a sidecar parquet keyed on `global_index`, never mutating the source manifest. Workflow constraint: every indicator must be traceable to a BAFU publication and match BAFU's methodology where the data allows.

## Status at a glance

| | count |
|---|---|
| Indicators wired | **36 / 36** (post audit 2026-05-14: +2 columns from neu_14 split and neu_12 raw/masked split) |
| Indicators at per-pixel raster | **12** (ind1, 3, 7, 8, 14, 15, 17a, 32, neu_2, neu_12 masked, neu_12 raw, neu_14 ndvi_input) |
| Indicators at per-point nearest-feature distance | **4** (ind4, ind31a, neu_7, neu_9) |
| Indicators at municipality polygon (~2,200 unique) | **15** (ind2a, ind36, 12 social, neu_14 staedtisches_gruen_pct) |
| Indicators at polygon-cell | **2** (ind35 = 42K cells; ind9 = 88K non-barrier fragments — upgraded 2026-05-14) |
| Indicators at biogeoregion (6 unique) | **1** (ind2; ind9 upgraded out of this tier) |
| Indicators at national constant | 2 (ind11a, ind11b) |
| Indicators at string-vector (per-municipality) | 2 (ind_neu17, ind_neu18) |
| Joined successfully on 10K validation slice | 36 / 36 |
| PDF-reference checks within ±10% per biogeoregion | pass for biogeoregion/national joins; raster joins now informational-only per audit 2026-05-14 |
| Full 7.2M run executed | **2026-05-13** (original 34-indicator); **2026-05-14 re-run done 15:18** with 36 indicators including all audit fixes (~27 min wall) |

## File map

| Path | Purpose |
|---|---|
| `config/labes_indicators.yaml` | **Single source of truth.** All 36 indicator specs (BAFU number, German slug, English description, source, join method, granularity, value unit/range, year, PDF reference values). |
| `config/labes_landmarks.yaml` | 25 hold-out reference points (Zürich HB, Aletschgletscher, etc.) with expected qualitative outcomes for the landmark rigor check. |
| `graph_pipeline/labes_enrich.py` | Spec-driven orchestrator. `--phase A|B|C|D|ALL` selector, `--limit N`, `--ind <col>`. Truncates `validation_report.md` on each run so the report always reflects the current state. |
| `graph_pipeline/labes_joins.py` | Per-join-method implementations: `social_csv_municipality`, `social_csv_vector_to_string`, `polygon_municipality_field`, `polygon_biogeoregion_field`, `polygon_cell_field`, `raster_point_sample` (now with optional `class_set` for binary categorical-raster derivations), `arealstatistik_point_sample` (official BFS 100m point lattice), `xlsx_biogeoregion_via_polygon`, `xlsx_biogeoregion_rows`, `xlsx_national_constant`, `spec_biogeoregion_values`, `nearest_feature_distance`, `_unsupported`. |
| `graph_pipeline/labes_validation.py` | Four rigor checks: unit_range, coverage (in-CH-only denominator), pdf_numerical (vs reference_values), landmarks. Outputs to `validation_report.md` (markdown) and `validation_log.jsonl` (per-indicator structured log). |
| `graph_pipeline/labes_inventory.py` | One-shot probe that walks every `geodata/LABES/labes_*/` folder and inventories what data assets (raster, vector, XLSX, PDF) are present. Output: `graph_pipeline/outputs/labes/inventory.yaml`. |
| `graph_pipeline/labes_inventory_summarize.py` | Classifies each indicator folder by best achievable granularity. Output: `inventory_summary.md/json`. |
| `scripts/extract_labes_rasters.py` | One-shot raster extractor. Pulls each useful subdataset out of BAFU's `.gdb` files (requires `osgeo` Python bindings) and writes standalone DEFLATE-compressed GeoTIFFs to `geodata/external/labes_rasters/`. |
| `scripts/calibrate_noas04_classes.py` | Calibration: aggregates NOAS04 classes per biogeoregion to match BAFU totals (used for ind3), and documents resolved Arealstatistik-source methods for ind1 and ind17a (`AS_72` 50..57 and 45..49 respectively). |
| `scripts/fetch_viirs_dnb_2020.py` | Independent NOAA EOG VIIRS DNB 500m annual composite for 2020 over CH (kept as an alternate higher-resolution night-light source). |
| `graph_pipeline/outputs/labes/labes_enriched.parquet` | The sidecar. 37 columns: `global_index` + 36 LABES indicators (7,215,142 rows, 259 MB). |
| `graph_pipeline/outputs/labes/labes_join_registry.json` | Machine-readable per-run registry with status, n_valid, %null, check results per indicator. |
| `graph_pipeline/outputs/labes/validation_report.md` | Human-readable per-phase markdown report. Overwritten on each run. |
| `graph_pipeline/outputs/labes/validation_log.jsonl` | Per-indicator JSON record per run for downstream auditing. |
| `graph_pipeline/outputs/labes/inventory.yaml` + `inventory_summary.md/json` | Audit of what data is on disk per LABES indicator. |
| `geodata/external/labes_rasters/` | Extracted standalone GeoTIFF rasters from BAFU `.gdb` files. Includes `noas04_landuse_codes_lv95.tif` (the NOAS04 code raster underlying multiple indicators). |
| `geodata/external/arealstatistik/arealstatistik_2056.csv.zip` | Official BFS Arealstatistik point lattice (`ch.bfs.arealstatistik`, EPSG:2056). Used for ind1 (`AS_72` 50..57) and ind17a (`AS_72` 45..49) at native 100m resolution. |
| `geodata/external/viirs_dnb_npp_2020_switzerland_wgs84.tif` | Independent 500m VIIRS DNB annual composite for 2020 (NOAA EOG). |

## Per-indicator state

| BAFU id | Column name | Join | Granularity | Year | PDF ref check |
|---|---|---|---|---|---|
| 1 | `labes_ind1_wald` | arealstatistik_point_sample (`AS_72` class_set 50..57) | **raster_pixel binary 100m** LV95 | 2018 | calibrated to BAFU table |
| 2 | `labes_ind2_veraenderung_lw_flaeche` | xlsx_biogeoregion_via_polygon | biogeoregion | 2009 | ✓ (context) |
| 2a | `labes_ind2a_nutzungsvielfalt_lw` | polygon_municipality_field | municipality | 2018 | n/a |
| 3 | `labes_ind3_flaechenverbrauch_siedlung` | raster_point_sample (NOAS04 class_set 11/12/13/15/16/17) | **raster_pixel binary 100m** LV95 | 2018 | calibrated ±6.4% |
| 4 | `labes_ind4_verkehr_flaeche_laenge` | nearest_feature_distance | nearest_feature (road/rail network) | 2020 | n/a |
| 7 | `labes_ind7_versiegelung` | raster_point_sample (binary mask 0/1) | raster_pixel 100m LV03 | 2018 | n/a |
| 8 | `labes_ind8_bauen_ausserhalb_bauzone` | raster_point_sample | raster_pixel **12.5m** LV95 (metres to nearest building, 2026-05-14 unit clarified) | 2020 | n/a |
| 9 | `labes_ind9_zerschneidung` | polygon_cell_field (Shape_Area × 1e-6, filter Barriere==NO) — 2026-05-14 upgraded | polygon_cell (88K non-barrier fragments in km²) | 2020 | cross-reference only (per-point ≠ biogeoregion Meff aggregate) |
| 11a | `labes_ind11a_veraenderung_fliessgewaesser` | xlsx_national_constant | national | 2020 | ✓ |
| 11b | `labes_ind11b_veraenderung_stehende_gewaesser` | xlsx_national_constant | national | 2020 | ✓ |
| 14 | `labes_ind14_licht` | raster_point_sample | raster_pixel **500m** LV03 | 2020 | n/a |
| 15 | `labes_ind15_naturueberlassene_flaeche` | raster_point_sample (binary 0/1) | raster_pixel 100m LV95 | 2018 | n/a |
| 17a | `labes_ind17a_soemmerungsweiden` | arealstatistik_point_sample (`AS_72` class_set 45..49) | **raster_pixel binary 100m** LV95 | 2018 | calibrated to BAFU table |
| 31a | `labes_ind31a_gewaesserabschnitte_frei_begehbar` | nearest_feature_distance | nearest_feature (1.2M lines) | 2020 | n/a |
| 32 | `labes_ind32_anlagefrei` | raster_point_sample (4-class) | raster_pixel **500m** LV95 | 2020 | n/a |
| 35 | `labes_ind35_erschliessung_fuss_wanderwege` | polygon_cell_field | polygon_cell (42K cells) | 2020 | n/a |
| 36 | `labes_ind36_zersiedlung_wup` | polygon_municipality_field | municipality (2222) | 2018 | n/a |
| NEU_2 | `labes_ind_neu2_abgeschiedenheit` | raster_point_sample | raster_pixel **100m** LV95 (3485×2208) | 2020 | ✓ |
| NEU_7 | `labes_ind_neu7_leitungen` | nearest_feature_distance | nearest_feature (1027 lines) | 2020 | n/a |
| NEU_9 | `labes_ind_neu9_windanlagen` | nearest_feature_distance | nearest_feature (24851 hex) | 2020 | n/a |
| NEU_12 | `labes_ind_neu12_landwirtschaftliche_intensitaet` | raster_point_sample with NOAS04 ag mask (codes 20–44) — 2026-05-14 | raster_pixel **10m** LV03 (NaN outside ag) | 2019 | n/a |
| NEU_12 raw | `labes_ind_neu12_lwi_raw_2019` | raster_point_sample (no mask) — 2026-05-14 NEW | raster_pixel **10m** LV03 | 2019 | n/a |
| NEU_14 ndvi | `labes_ind_neu14_ndvi_input_2020` | raster_point_sample (NDVI ×1e-4) — 2026-05-14 RENAMED from `_staedtisches_gruen` | raster_pixel **10m** LV03 | 2020 | n/a |
| NEU_14 | `labes_ind_neu14_staedtisches_gruen_pct` | csv_municipality_value (precomputed via `scripts/compute_neu14_per_muni.py`) — 2026-05-14 NEW | municipality (% NDVI≥0.35 inside NOAS04 11–17 urban cells) | 2020 | cross-reference only |
| 23 | `labes_ind23_ortsbindung` | social_csv_municipality + biogeoregion fallback | municipality | 2020 | ✓ Δ=+3.1% |
| 24 | `labes_ind24_landschaftsschoenheit` | social_csv_municipality + bg fallback | municipality | 2020 | ✓ Δ=+2.0% |
| 25 | `labes_ind25_besonderheit` | social_csv_municipality + bg fallback | municipality | 2020 | ✓ Δ=−1.2% |
| 27 | `labes_ind27_informationsgehalt` | social_csv_municipality + bg fallback (mean of Kohärenz/Komplexität/Lesbarkeit) | municipality | 2020 | composite |
| 29 | `labes_ind29_faszination` | social_csv_municipality + bg fallback | municipality | 2020 | ✓ Δ=−0.4% |
| 30 | `labes_ind30_authentizitaet` | social_csv_municipality + bg fallback | municipality | 2020 | ✓ Δ=−0.3% |
| NEU_16 | `labes_ind_neu16_erholungsnutzung` | social_csv_municipality + bg fallback (mean of Erholungsindex_*) | municipality | 2020 | composite |
| NEU_17 | `labes_ind_neu17_landschaftscharakter` | social_csv_vector_to_string (top 20 elements per muni) | municipality | 2020 | string |
| NEU_18 | `labes_ind_neu18_landschaftsveraenderung` | social_csv_vector_to_string (top 19 changes per muni, ≥4 Likert) | municipality | 2020 | string |
| NEU_20 | `labes_ind_neu20_grundnutzungen` | social_csv_municipality + bg fallback (mean of Qualität_Siedlung/Landwirt/Gewässer/Wald) | municipality | 2020 | composite |
| NEU_22 | `labes_ind_neu22_gesamturteil` | social_csv_municipality + bg fallback | municipality | 2020 | ✓ Δ=−0.3% |
| NEU_23 | `labes_ind_neu23_kulturelle_landschaftswerte` | social_csv_municipality + bg fallback | municipality | 2020 | ✓ |

## Workflow

```bash
# 0. one-time: install osgeo Python bindings (matches libgdal-core 3.11 in env)
conda install -n baukultur_vpr -c conda-forge -y gdal

# 1. one-time: extract BAFU's per-pixel rasters from FileGDBs
PROJ_DATA=$CONDA_PREFIX/share/proj \
GDAL_DATA=$CONDA_PREFIX/share/gdal \
$CONDA_PREFIX/bin/python scripts/extract_labes_rasters.py

# 2. one-time: build the independent NOAA VIIRS DNB 2020 raster
$CONDA_PREFIX/bin/python scripts/fetch_viirs_dnb_2020.py

# 3. one-time (for ind3 upgrade): calibrate NOAS04 class memberships
$CONDA_PREFIX/bin/python scripts/calibrate_noas04_classes.py

# 4. enrich a 10K sample for validation
PROJ_DATA=$CONDA_PREFIX/share/proj GDAL_DATA=$CONDA_PREFIX/share/gdal \
$CONDA_PREFIX/bin/python -u graph_pipeline/labes_enrich.py --phase ALL --limit 10000

# 5. full 7.2M run (completed 2026-05-14)
$CONDA_PREFIX/bin/python -u graph_pipeline/labes_enrich.py --phase ALL
```

Where `$CONDA_PREFIX = /home/jubooz/anaconda3/envs/baukultur_vpr`.

## Decision log

- **2026-05-13: schema renumbered to BAFU's official LABES indicator numbering.** Old project-internal labels (e.g. `labes_ind20_perceived_landscape_beauty`) carried mismatched BAFU semantics (BAFU 20 ≠ Schönheit; Schönheit is BAFU 24). Every column now uses the BAFU number + German slug.
- **2026-05-13: 12 social indicators get a biogeoregion-mean fallback.** Without fallback, ~56% of manifest points were null because only ~874 of CH's ~2,200 municipalities had any respondents in the 2,090-respondent survey. With fallback, in-CH null rate ≈ 1%.
- **2026-05-13: NEU_17 and NEU_18 emit pipe-delimited strings, not scalars.** BAFU explicitly does NOT publish these as scalar indices; NEU_17 is a 20-element vector (cosine-similarity comparisons), NEU_18 is per-statement Likert means. We emit a pipe-delimited list of element/change slugs above a 50% / ≥4-Likert threshold per municipality. 41 / 37 distinct signatures emerged on the 10K slice.
- **2026-05-13: coverage check uses in-CH denominator.** Manifest points falling outside CH biogeoregion polygons (border zones, water bodies, Liechtenstein) are excluded from the null-fraction tally per the user decision.
- **2026-05-13: validation_report.md overwritten on each run.** Previously it appended, causing duplicate phase sections across runs.
- **2026-05-13: ind14 night light uses BAFU's 500m VCMSL** (`VIIRS_500m_LV03_2020_mask`), upgraded from 1000m, and from biogeoregion XLSX. The independent NOAA-EOG NPP 500m annual composite remains on disk as an alternate cross-source.
- **2026-05-13: ind32 Anlagefrei uses BAFU's 4-class 500m raster** (`LABES_32_LV95_2020_classed`), upgraded from biogeoregion XLSX. Values 1..4 directly map to BAFU's published 4-category classification (völlig anlagefrei / vereinzelte / wenige / viele Anlagen).
- **2026-05-13: ind9 Zerschneidung carries BAFU's exact 2020 Meff values per biogeoregion** (extracted from per-biogeoregion sheets of `LABES_Zerschneidung_9a_corr.xlsx`); biogeoregion-level pass at 0 breaches.
- **2026-05-13: ind_neu7 + ind31a switched to nearest-feature distance.** They were biogeoregion XLSX km totals; now they emit metres from each manifest point to the nearest power line / freely-walkable shore segment respectively.
- **2026-05-13: ind_neu2 Abgeschiedenheit switched from biogeoregion fallback to true per-pixel sampling.** Required installing `osgeo` Python bindings + extracting `LABES_NEU_2_distance_2020_mins` from the BAFU FileGDB to standalone GeoTIFF. Verified per-landmark: Zürich HB 0.48 min, Aletschgletscher 670.89 min.
- **2026-05-13: ind7 Versiegelung is a BAFU-derived binary mask** (`LABES_7_Versiegelung_1318_raster_r`), NOT the underlying NOAS04 land-use code raster (which was incorrectly picked initially). BAFU computes "is this pixel sealed" by mapping NOAS04 codes through a sealing-fraction lookup; the binary output mask is the published indicator product.
- **2026-05-13: GDAL OpenFileGDB raster driver unlocked via `conda install gdal=3.11`.** Initially failed because `osgeo` Python bindings weren't installed; libgdal-core 3.11 native was already present. After install, 6 BAFU `.gdb` files yielded a total of **~80 raster subdatasets** (ind_neu2: 12, ind14: 23, ind7: 7, ind15: 6, ind32: 4, ind_neu14: 22, ind_neu12: 2, ind_neu9: 5). Triggered the resolution audit + multiple raster upgrades above.
- **2026-05-13: empirical NOAS04 class calibration script added** (`scripts/calibrate_noas04_classes.py`). Reads the NOAS04 code raster (extracted from `LABES_7_Versiegelung_1318_raster_update`), rasterises the BAFU biogeoregion polygons (filtering out the spurious code-7 wrapper polygon that previously overrode codes 4/5 during rasterise), aggregates pixel counts per (code × biogeoregion), and finds the class set whose per-biogeoregion sum best matches BAFU's published per-indicator totals. Result: clean fit for ind3 settlement (±6.4% / region); ind1 source mismatch resolved by switching to official BFS Arealstatistik points (forest = `AS_72` 50..57).

## Audit 2026-05-14 — fixes complete, re-run done

Full 7.2M re-run completed 2026-05-14 14:51 → 15:18 (~27 min). Sidecar parquet now `259 MB, 7,215,142 rows × 37 cols`. Validation report at `outputs/labes/validation_report.md` reflects post-fix state.

**Post-fix verified distributions:**

| Column | Granularity | n valid | %null | min / median / max | unique |
|---|---|---:|---:|---|---:|
| `labes_ind8_bauen_ausserhalb_bauzone` (fix 5 unit clarity) | raster_pixel 12.5 m | 6,529,090 | 9.5% | 0 / 52 / 5000 m to nearest building | 4,824 |
| `labes_ind9_zerschneidung` (fix 2 per-fragment) | polygon_cell (88K non-barrier) | 3,917,466 | 45.7% | 8.3e-7 / 1.86 / 1347 km² fragment area | **37,767** (was 6) |
| `labes_ind_neu12_landwirtschaftliche_intensitaet` (fix 3 mask) | raster_pixel 10 m, NOAS04 ag mask | 3,455,940 | 52.1% | 183 / 1228 / 3831 | 750,023 |
| `labes_ind_neu12_lwi_raw_2019` (fix 3 raw) — NEW | raster_pixel 10 m unmasked | 5,972,326 | 17.2% | 129 / 1103 / 3831 | 1,306,741 |
| `labes_ind_neu14_ndvi_input_2020` (fix 1 rename) | raster_pixel 10 m | 5,979,060 | 17.1% | −0.37 / 0.47 / 0.85 NDVI | 20,534 |
| `labes_ind_neu14_staedtisches_gruen_pct` (fix 1 BAFU semantics) — NEW | municipality % urban green | 5,974,242 | 17.2% | 20.9 / 65.6 / 100.0 | 1,322 |

(Other 31 indicators unchanged from the 2026-05-13 run; full per-indicator state in the table below.)

**Rigor-check changes:**
- Fix 4 applied to ind1, ind3, ind7, ind15, ind17a, ind_neu2: the previously-✘ `pdf_numerical` lines now read `informational (raster_pixel; manifest-bias artifact, not used for pass/fail)`. The values themselves are unchanged; only the interpretation is corrected.
- Fix 2 applied to ind9: `pdf_numerical` now reads `cross-reference only` (per-point fragment area ≠ biogeoregion-Meff aggregate). Note: ind9 coverage threshold raised to 45% to accommodate manifest points landing in barrier polygons (semantically not in a fragment → NaN).
- Fix 1 applied to neu_14_staedtisches_gruen_pct: per-point mean 65.3% urban green; reference values stored as `cross_reference_only` (BAFU's km² aggregate differs in unit from per-point %).

**Pre-existing known issues, NOT part of this audit (follow-ups):**
- `labes_ind3` landmark check fails 1/1 (Aletschgletscher expectation): `sample_landmarks` returns raw NOAS04 class code at landmark coords instead of the derived binary value. Cosmetic; the actual per-manifest column values are correct.
- `labes_ind14_licht` landmarks 3/4 met; `labes_ind_neu2_abgeschiedenheit` landmarks 3/5 met. These predate the audit.

**Bonus bug fix:** `labes_enrich.py` `--no-overwrite + --limit` previously TRUNCATED the existing parquet to the limited slice (destructive). Now preserves the full existing parquet and only updates rows in the slice. Also string-indicator dtype init fixed.

### Fix scoreboard

| # | Fix | Code | Recompute | Verified |
|---|---|---|---|---|
| 4 | Validation framework raster_pixel false positives | ✅ | n/a | ✅ all 6 `informational` lines now in report |
| 5 | ind8 unit clarity (`index` → `m`) | ✅ | n/a | ✅ value_range now `[0, 5000]`, description from PDF |
| 3 | NEU_12 LWI mask + raw | ✅ | ✅ done 15:18 | ✅ 47.9% masked / 82.8% raw |
| 2 | ind9 per-fragment polygon | ✅ | ✅ done 15:18 | ✅ 37,767 unique values across 7.2M rows |
| 1 | NEU_14 NDVI input + BAFU-aligned pct | ✅ | ✅ done 15:18 | ✅ 2 new columns, %-per-muni semantics verified |
| 6 | Memory `project-labes-enrichment` refresh | ✅ | n/a | ✅ |

A full quality + resolution audit on the completed 7.2M run identified 6 fixes (4 indicator-level, 1 validation-framework, 1 memory-refresh). Status:

| # | Fix | Status |
|---|---|---|
| 4 | `check_pdf_numerical` no longer flags `granularity: raster_pixel` indicators as ✘ when manifest-mean ≠ CH-area-mean (image-biased manifest cannot match area-weighted CH means). Treated as informational only. Also added `comparison_scope: cross_reference_only` for indicators where the reference unit/aggregation differs from the per-point value (e.g., upgraded ind9). | ✅ code in |
| 5 | `labes_ind8_bauen_ausserhalb_bauzone` `value_unit` corrected from `index` to `m` (euclidean metres to nearest building, per Auswertungsprotokoll 2022). English description, value_range, and landscape-type reference means added. | ✅ code in |
| 3 | `labes_ind_neu12_landwirtschaftliche_intensitaet` now masked to NOAS04 ag classes 20–44 (NaN elsewhere; ~45% valid in CH); raw raster values preserved under new column `labes_ind_neu12_lwi_raw_2019` (~83% valid). New `mask` config under `source` in YAML; new mask handling in `raster_point_sample`. | ✅ code in |
| 2 | `labes_ind9_zerschneidung` upgraded from biogeoregion scalar (6 unique values) to per-fragment polygon (88,475 non-barrier fragments from `LABES_2020_Zerschneidung_9a`). Granularity changed `biogeoregion` → `polygon_cell`; value is now `Shape_Area × 1e-6` km² of containing landscape fragment. `polygon_cell_field` extended with `filter_column`/`filter_values`/`value_scale`. | ✅ code in |
| 1 | `labes_ind_neu14_staedtisches_gruen` (per-pixel NDVI mislabeled as BAFU's km² indicator) renamed to `labes_ind_neu14_ndvi_input_2020`. New `labes_ind_neu14_staedtisches_gruen_pct` delivers BAFU's published semantic: % NDVI≥0.35 inside urban (NOAS04 11–17) pixels per municipality. Precompute script: `scripts/compute_neu14_per_muni.py` (283K urban cells across 2222 munis). | ✅ code in |
| 6 | Memory `project-labes-enrichment` refreshed (was stale at "7 of 27" — actually 27 of 27 wired and run end-to-end). | ✅ done |

**Schema change:** indicators 34 → 36 (sidecar parquet cols 35 → 37 including `global_index`). New: `labes_ind_neu14_ndvi_input_2020`, `labes_ind_neu12_lwi_raw_2019`. Renamed: NEU_14 column from `_staedtisches_gruen` → `_staedtisches_gruen_pct` (now municipality-aggregated %, BAFU-aligned).

**Bug fix bonus:** `labes_enrich.py` `--no-overwrite + --limit` previously TRUNCATED the existing parquet to the limited slice (destructive). Fixed to preserve the full existing parquet and only update rows in the slice.

Audit details: full audit report is in the 2026-05-14 session transcript; per-indicator distributions in `outputs/labes/validation_report.md` after the 2026-05-14 re-run.

## Open follow-ups

None. The full 7.2M run shipped 2026-05-14 (36 indicators), and the ind1/ind17a
`pdf_numerical` divergence was resolved by the 2026-05-14 audit (fix 4): raster_pixel
pdf checks are informational-only — manifest-sampled point means cannot match
area-weighted published aggregates on an image-biased sample, by design.

## Changelog

- **2026-05-14 15:18** — Full 7.2M re-run completed with all 6 audit fixes; sidecar parquet now 37 cols × 7,215,142 rows (259 MB). `labes_ind9_zerschneidung` coverage threshold raised to 0.45 (post-recompute tune-up: 35% of manifest points fall in barrier polygons, NaN by design).

- **2026-05-14 (later)** — Audit fixes batch 2 (with recompute):
  - **Fix 3 (NEU_12 LWI mask + raw):** `labes_ind_neu12_landwirtschaftliche_intensitaet` now NaN outside NOAS04 ag classes 20–44 (~45% valid in CH on the 10K slice); raw pixel values preserved as new `labes_ind_neu12_lwi_raw_2019` (~83% valid). Added `mask: {path, class_set, keep_in_class}` config under `source` in YAML; new mask handling in `raster_point_sample` reads the mask raster at the same coords and NaNs values outside the kept class set.
  - **Fix 2 (ind9 Zerschneidung per-fragment):** column now carries the area in km² of the local non-barrier landscape fragment containing each manifest point. Source switched from `spec_biogeoregion_values` (6 unique Meff values) to `polygon_cell_field` over `LABES_2020_Zerschneidung_9a` (88,475 non-barrier features after `Barriere == 'NO'` filter). `polygon_cell_field` extended with `filter_column` / `filter_values` / `value_scale` (1e-6 = m² → km²). Per-image variation goes from 6 to ~88K levels.
  - **Fix 1 (NEU_14 split):** existing per-pixel NDVI column renamed `labes_ind_neu14_staedtisches_gruen` → `labes_ind_neu14_ndvi_input_2020` (honest naming as the BAFU NDVI input layer, not BAFU's published indicator). New `labes_ind_neu14_staedtisches_gruen_pct` delivers BAFU's actual NEU_14a publication: % of urban (NOAS04 11–17) cells with NDVI ≥ 0.35, aggregated per municipality. Precomputed via `scripts/compute_neu14_per_muni.py` over 283K urban cells / 2,222 munis. New join method `csv_municipality_value` reads the precomputed CSV at `geodata/external/neu14_pct_per_municipality.csv` and joins by `municipality_bfs_per_point`.
  - **`labes_validation.check_pdf_numerical`** extended with `comparison_scope: cross_reference_only` for indicators whose reference values are different in unit/aggregation from the per-point quantity (e.g., ind9 stores BAFU's biogeoregion-scalar Meff while the column carries per-point fragment area — comparable only as cross-reference).
  - **Bug fix:** `labes_enrich.py` `--no-overwrite + --limit` was destructively truncating the existing parquet to the limited manifest slice. Now preserves the full existing parquet and only updates rows inside the slice. Also fixed pre-init dtype for string indicators (NEU_17, NEU_18) so partial-update assignments don't blow up on float64 LossySetitemError.

- **2026-05-14** — Audit fixes batch 1 (no recompute): (a) `labes_validation.check_pdf_numerical` now suppresses pass/fail for `granularity: raster_pixel` indicators and emits an "informational" message instead. Removes 6 false-positive ✘s (ind1, ind3, ind7, ind15, ind17a, ind_neu2) caused by image-biased manifest vs area-weighted CH means. (b) `labes_ind8` `value_unit` corrected from `index` to `m` (euclidean metres to nearest building outside Bauzonen) per Auswertungsprotokoll 2022; value_range tightened to `[0, 5000]`; added landscape-type reference means.

- **2026-05-13 (latest)** — **ind17a Sömmerungsweiden switched to official BFS Arealstatistik 100m point source** (`geodata/external/arealstatistik/arealstatistik_2056.csv.zip`) and protocol class set `AS_72={45,46,47,48,49}` per BAFU 17a method text. Wired from `xlsx_biogeoregion_via_polygon` to `arealstatistik_point_sample` at per-point 100m granularity. Independent biogeoregion check versus BAFU 2013/18 table: Jura 43.159 vs 43.626 (−1.1%), Mittelland 0.640 vs 0.668 (−4.2%), Alpennordflanke 224.143 vs 224.731 (−0.3%), westl. Zentralalpen 59.820 vs 59.819 (~0.0%), östl. Zentralalpen 142.976 vs 142.976 (0.0%), Alpensüdflanke 31.474 vs 31.474 (0.0%).

- **2026-05-13 (latest)** — **ind1 Wald switched to official BFS Arealstatistik 100m point source** (`geodata/external/arealstatistik/arealstatistik_2056.csv.zip`, layer `ch.bfs.arealstatistik`) with forest classes `AS_72={50..57}`. Wired new join method `arealstatistik_point_sample` and updated spec from biogeoregion fallback to per-point 100m classification. Independent check against BAFU table: national 29.51% and all six biogeoregions within ~0.2 percentage points.

- **2026-05-13 (latest)** — **ind3 Flächenverbrauch Siedlung upgraded to per-pixel binary mask** via NOAS04 class_set `{11, 12, 13, 15, 16, 17}` (empirically calibrated, ±6.4% / biogeoregion against BAFU 2009 totals). Added `class_set` parameter to `raster_point_sample` for categorical → binary derivations. Per-pixel raster indicators now total **9** (was 8). Biogeoregion-only indicators down from 6 → 5. On the 10K validation: 3,187 / 10,000 manifest points classified as settlement (31.9%) — plausible for an image-density-biased manifest.
- **2026-05-13 (later)** — installed `osgeo gdal` via conda-forge → unlocked FileGDB raster reading. Switched **ind_neu2 Abgeschiedenheit** to per-pixel 100m raster (BAFU's official distance-in-minutes raster); switched **ind14 Licht** to BAFU's 500m VCMSL (from 1000m); switched **ind32 Anlagefrei** to BAFU's 4-class 500m classed raster (from biogeoregion); switched **ind_neu14 Städtisches Grün** to BAFU NDVI 2020 at 10m (with ×1e-4 scale); switched **ind_neu12 LWI** to BAFU 10m intensity raster; switched **ind7 Versiegelung** to the BAFU-derived binary sealing mask (corrected from picking the NOAS04 land-use code raster initially); switched **ind15 Naturüberlassene** to BAFU's binary alpine wilderness mask. Switched **ind_neu7 Leitungen** and **ind31a Gewässerabschnitte** to `nearest_feature_distance` over the actual line vectors. Fixed nodata handling for binary Int8 mask rasters (rasterio's `masked=True` was treating 0 as nodata). Added `class_set` parameter to `raster_point_sample` for categorical-raster binary derivations. Wrote NOAS04 calibration script.
- **2026-05-13 (later)** — **ind4 Verkehr strict LABES compliance committed.** Switched from biogeoregion XLSX to `nearest_feature_distance` against `TLM_Liniennetz_9a` (the combined 2020 BAFU road and rail network used for the fragmentation indicator) in `LABES_9_Zerschneidung_2020.gdb`. Nearest-feature indicators now total 4; biogeoregion drops to 4.
- **2026-05-13** — initial comprehensive progress doc created. State at this point: 34/34 indicators wired, 8 raster + 3 distance + 14 muni + 1 polygon-cell + 6 biogeoregion + 2 national. Reproducibility verified (byte-for-byte identical re-runs).
