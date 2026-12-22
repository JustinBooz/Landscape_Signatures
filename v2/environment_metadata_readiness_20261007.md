**National preparation verified, 2026-10-08:** every canonical capture coordinate is preserved. The completed national generation, exact column disposition and acceptance receipts are linked below. Model-derived values and study-design choices remain separate.

# Environmental metadata handoff for the human study

The initial source inventory is now supplemented by executable CPU preparation, corrected full-corpus sidecars and explicit-location neighborhood instruments. Execution and verification state lives in [CAMPAIGN_STATUS](CAMPAIGN_STATUS.md); measured counts live in [RESULTS](RESULTS.md). This page describes how to use the prepared data. No 18-site panel, predictor set, reference-population weights or study radius has been selected.

## Full canonical-capture generation

The national continuation is in `/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1`. Its acceptance is recorded in `READY.json`, `verified_bundle/DONE.json` and `final_acceptance.json`. The repository link is `outputs/human_study_20261001/environment_metadata_national_20261007`. The population is all 9,945,391 canonical capture records. The 512, 1,024 and 2,048 m radii form an engineering sensitivity stack; no primary study radius is adopted.

The national product is a keyed bundle. `captures/` supplies the coordinates, identity/provenance and previously repaired core context. `point_context/` supplies recomputed geometry distances and source-polygon values. `reference_context_v2/` contains 16 native reference schemes. `neighborhood_*/r<radius>/` stores the environmental measurements; every source must cover every candidate identity. `column_readiness.json` supersedes the prior 67-field/25-family registry for this generation, while `verified_bundle/FIELDS.json` supplies exact field names, owning source and missing-field rules.

The verified bundle contains **2,094 distinct measurement, category, support and provenance fields**, including bounds and source-group variants. These are not 2,094 independent constructs or adopted regression predictors. Verification checked 23,852 files across 68 source/radius products, every capture identity and coordinate, output hashes, compatible types, numerical-bound ordering and the building-record area partition. Independent native checks passed 433 vector comparisons, 72 raster comparisons and 36 terrain queries; the original geometry interruption also has a complete serial-tile repeat check. The final read-back checks all 9,945,391 rows of the six-field engineering projection, exact canonical coordinates, output hashes and agreement of field coverage/ranges with the verified source reports.

The original 67-column disposition is now: **50 prepared at canonical coordinates; 12 weighted survey-context replacements; one retained only at its original coordinates; four excluded as predictors.** The retained regional agricultural-area total is not a local change rate. Exclusions are the miscomputed municipal urban-green percentage, two nationally constant water-change values and unconditioned raw LWI. The old unfiltered LABES31a distance is superseded by the corrected accessible-water fields. No legacy value becomes usable merely because it remains in an immutable source file.

`context_surveys.json` binds the LABES and corrected `zh_survey_context_v2` outputs. Their dated support and uncertainty scopes remain explicit. Each `verified_bundle/<source>.json` contains field-level finite/null/absent counts and ranges; `selected_field_coverage_r1024.json` is a compact illustrative subset. A finite zero for mapped vector area or inventory count does not certify complete environmental absence. Source coverage, unmatched building periods and numerical intervals must accompany later model terms.

The national run used up to 12 CPU equivalents with GPUs disabled. After observed memory throttling, active units used 32 GiB soft/40 GiB hard memory limits and zero swap. All three final calculation services exited 0. The dense geometry stage had an observed 32 GiB peak; no OOM was recorded. These measured limits replace the earlier national 24 GiB allowance; the smaller explicit-location examples below have their own scope.

The estimator is part of the field's meaning:

- Land-use summaries use exact circle membership of native statistical points. NDVI/LWI and terrain moments use native valid pixel centres. Point distances and inventory counts are exact relative to the eligible mapped source geometry or points.
- Building/forest/water area and route-length outputs carry numerical enclosures. Building centroid counts and full-record grain are different measurements from clipped union cover. Grain quantile/IQR bins are conditional on centre allocation.
- Census intervals include disclosure classes and arbitrary locations within reported hectares. Education intervals retain both share and population-size classes. None of these encloses unreported population or source incompleteness.
- Municipal, historical survey and regional inventory fields retain their support and vintage. Survey responses do not become site-level attachment labels. Missing regional coverage is not environmental absence.

`study_metadata_bundle_20261007.py project` materializes an explicitly requested numeric view over all candidates, with coordinates, radius and missingness preserved. Its `--columns-json` argument is an array of exact names from the verified field registry. The engineering projection uses six example fields at 1,024 m solely to exercise this assembly path; it does not adopt a predictor set or radius. The consumer checks the source hashes recorded during verification.

The CPU selector is built and passes ten known-answer/synthetic tests. Its empty production configuration is `config/human_study_selector_template_20261007.json`; the explicit release attestation defaults false, and scientific settings remain unset. The eligibility receipt must account for every canonical record as either eligible or excluded with a reason. Candidate coordinates are checked against the hashed canonical population. Coincident coordinates cannot supply two selected physical sites. The instrument computes a conservative relative D-efficiency certificate and performs a resumable search; it makes no claim to a globally optimal 18-site design. See the [selection contract](human_study_preparation_completion_20261007.md) for the objective, required inputs and limits. No real selection has been run.

## Earlier source generations

The earlier core output root is `/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/`. The repository links are `outputs/human_study_20261001/environment_metadata_cpu_20261007` for `v1/` and `outputs/human_study_20261001/environment_metadata_completion_20261007` for `completion_v1/`.

`completion_v1/column_readiness.json` maps **every one of the 67 original fields** to its current replacement, coordinate scope or exclusion, and itemizes all **25 proposed families**. That earlier registry superseded the initial 24/40/3 classification; the national registry above now controls canonical-location use. Do not consume a field merely because it remains physically present in an immutable first-tranche file. In particular, the old municipal urban-green percentage is excluded because its mask and estimator were misidentified. The registry points to available NDVI and settlement measurements separately.

| Product | Join / use | Meaning |
|---|---|---|
| `v1/image_adjustments/` | `global_index`, verified `image_uid` | Renames, aspect encoding and retained measurements at their **original metadata coordinates**, stored explicitly. Values are not automatically transferred to shifted captures. |
| `v1/capture_context/` | `capture_id` | Canonical coordinates and source/group/date/view support; 2025 administrative polygons; existing-building registry attributes; source hectare keys, all 35 service distances, source disclosure/class fields and observation years. |
| `v1/sources/` | Native source keys | GWR, footprint associations, population, employment, education, accessibility and land classifications, including separate unlocated reporting records. |
| `completion_v1/capture_rasters/` | Exact aligned `capture_id` | Canonical-coordinate NDVI, LWI, radiance, remoteness, infrastructure categories and rounded building distances; corrected class/domain and raster-validity flags. |
| `completion_v1/capture_context_repairs/` | Exact aligned `capture_id` | Historical survey/2018 agriculture context, barrier/fragment status, 2017 zoning and outside-zone distance status. |
| `completion_v1/zoning_validity/` | Exact aligned `capture_id` | **Final** outside-zone distance/status: conservatively withholds exterior classification around invalid source-zone geometries. Takes precedence over the earlier context-join distance/status. |
| `completion_v1/survey/` | `(item, support, context_id)` | Weighted/unweighted item estimates, respondent/missing support, Kish n and conditional bootstrap intervals. Municipality context joins use `survey_context_bfs_2020`; regional/national summaries stay separate. |

Concatenate each stage's `part-*.parquet` in filename order. Join stages by identity, not arbitrary row order. Stage `INPUTS.json` and `DONE.json` bind sources, implementations, outputs and counts. Completed survey/raster stages preserve their original implementation under `failed_attempts/nullable_boundary_join_02/`; the context continuation fixes nullable Arrow conversion without regenerating or rebinding their accepted outputs. Earlier failures and tracebacks remain archived. `verification.json` is the final cross-stage check.

## Neighborhood measurements

`scripts/one_off/derive_environment_neighborhoods_20261007.py` takes a Parquet table with `location_id`, `easting`, `northing`, explicit radii, and optional construction cutoffs/DEM inputs. It computes:

- Building footprint union cover, intersecting-record density, full-footprint grain, construction-period record-area shares, unmatched/ambiguous support, period entropy and optional definite/possible age fractions.
- Forest/water union areas, mapped shoreline, road/rail/path lengths by source class/level/structure, and source endpoint branchpoints. These branchpoints are not independently validated traffic junctions.
- Dated land-use point composition, spectral greenness and agriculture-conditioned intensity, with actual support counts and missingness.
- Population, residence-duration/prior-residence, sex/age and household composition, and establishment/employment/sector context. Disclosure bounds and partial-hectare location bounds remain separate. Absent reporting cells are not silently certified zero.
- Education-share and imputation intervals for the reported population aged 25–64. These use class bounds and uncertain population weights; they are not means of ordinal category codes.
- Terrain relief and slope from explicitly supplied or manifest-listed 2 m tiles, with tile coverage and valid area reported against the **whole footprint**. Native raster summaries use pixel-centre inclusion; circles record their polygon and nominal areas.
- Mapped toponym records. Counted inventory entries do not measure sense of place.

`derive_environment_supplements_20261007.py` adds KGS representative-point distances/counts, separate national and regional/local IVS clipped union lengths, STL classes/areas, deduplicated geolocated Wikidata entries, and Zürich tree/botanical-label/status, crown, green-space, bench and playground inventories. Regional coverage is explicit; outside Zürich is unavailable. Crown/green polygons are unioned. Other city inventories and other landscape-reference schemes remain optional source-specific extensions.

The engineering checks use **512, 1,024 and 2,048 m radii**. The 24 canonical-capture points and two additional Zürich checks are test inputs, not candidate recommendations. The current model's 2,048 m is a minimum searched geographic kernel length, not a diameter. A 1,024 m study radius remains a proposal to evaluate. No single-scale site analysis is adopted by testing these radii.

Example execution, once an explicit location file exists:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
bash scripts/one_off/_gated_run.sh 64 human-study-neighborhoods \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/derive_environment_neighborhoods_20261007.py \
  --locations /absolute/path/locations.parquet --radii 512 1024 2048 \
  --dem-manifest geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv \
  --workers 4 --out /absolute/path/new-generation
```

Use the supplied systemd runner pattern to retain the 12-CPU/24-GiB hard limits, zero swap, low priority and shared admission gate. Jobs additionally guard available RAM and free disk. Changing code, source identity or parameters requires a new output generation. Run the matching `test_environment_*.py` checks before a new production generation.

## What model delivery and the study still need

The bounded `derive_study_profile_context_20261007.py` consumer is known-answer tested. It requires aligned frozen visual/geographic profiles, axis IDs, release and uncertainty references, explicit weights/metric scales and geographical exclusion. It computes observed local dispersion and exact distant analogues without a dense all-pairs matrix, and distinguishes recorded observations from usable profile support. Its manifest records caller-supplied release qualification; the consumer cannot itself certify the model.

The remaining study decisions are explicit eligibility rules, the reference population and weights, recording footprint/radii, adopted explanatory terms and construction coding, analogue metric/exclusion, feasibility rules and the coverage–D-efficiency tradeoff. Model values await the qualified release. The selector is now built; qualified inputs, study precision and the pilot remain outstanding. No new metadata field supplies participant attachment, familiarity or study-time sound/weather.

Optional quantities not silently fabricated include a uniquely identified activity-mix entropy from disclosure-classed counts, national managed green/canopy/enclosure, unavailable noise/ownership/socioeconomic sources, and source-specific Geneva extensions or neighborhood shares for reference schemes beyond STL. Zürich response distributions and additional native reference point joins are now prepared. Available sector-share intervals and existing contextual fields can be used without adopting those optional quantities.

Source/method contracts: [first preparation](environment_metadata_cpu_20261007.md), [completion](environment_metadata_completion_20261007.md), [neighborhood certification](environment_neighborhood_certification_20261007.md), [supplement certification](environment_supplement_certification_20261007.md). Original sources, model outputs, public website and withdrawn selections remain unchanged.
