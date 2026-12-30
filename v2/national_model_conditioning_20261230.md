# Full national model with pedestrian-network context

Completed 30 December 2026 at the selected **nationwide on-demand conditioning** checkpoint. [Machine-readable checkpoint](qualification_national_model_conditioning_checkpoint_20261230.json) · [execution contract](national_network_conditioning_contract_20261230.md).

The frozen October national model now has a working countrywide pedestrian-context layer. It retains all 2,112 scene axes and exports contexts in the original 2,048 content + 64 configuration coefficient space through the saved rotation. Local observations and trained weights are unchanged. This is deterministic conditioning around the existing model, not a newly trained neural adapter or a replacement of its coordinate head.

## What a query returns

For a panorama capture ID, or an EPSG:2056 observer position, the interface returns the original local score where available; the full-axis mean and between-capture dispersion within specified outbound walking distances; uniform distance shells; signed local/context differences; donor IDs and distances; and source, acquisition-group, year, season, complete-view and effective-count support. Uniform and triangular distance weights are available. Context can also be restricted to complete-four-view panoramas, strict foot access or other acquisition groups.

These distances follow the mapped pedestrian network between projected positions. Off-network offsets are reported separately: they are not invented walkable links. Scales are query parameters, not discovered universal bodily scales. Street connectivity supplies additional spatial structure without requiring neighboring places to have similar visual descriptions.

A query can request any axis and supported position across the national catalog. The implementation streams the existing score shards; it does not create a giant capture × scale × axis tensor. No new SAE, image extraction, neural training or paid compute was performed. Other representation families retain their existing measurement identities and qualification ownership; this checkpoint does not claim their national completion.

## Complete national population and coverage

The release contains 9,570,939 observed captures. Its source enum identifies **2,172,447 panoramas**, all processed here. Perspective-only source captures are not promoted to panoramas. Partial supported panoramas remain recorded with their original counts.

- 1,945,554 panorama captures permit local score queries under the original partition policy.
- 226,893 test captures receive geometric metadata only; current score gates keep them closed.
- 1,015,378 fit captures are unambiguously attached and available as context donors under public access.
- All exact panorama image keys are unique. Source tracks, IDs and acquisition groups were joined independently to the original release. No exact-image aliases cross partitions; no non-test panorama falls in a test dependence group.

The 100 m graph lookup cells are a search index only: capture projections and travel distances retain continuous positions along original segments. Coverage describes the released panorama roster, not every terrestrial position or every road beyond the Swiss extract.

The full Swiss OSM graph contains **17,907,903 segments and 17,136,631 original nodes**. It retains float64 LV95 geometry, graph direction, bridge/tunnel/layer tags, node barriers and original OSM connectivity. Public access includes explicit foot ways and inferred public road walking; strict access admits explicit foot ways only.

| Attachment status | Public | Strict |
|---|---:|---:|
| matched | 1,457,299 | 399,903 |
| ambiguous | 57,997 | 26,969 |
| vertical ambiguous | 52,967 | 30,283 |
| prohibited | 226,545 | 226,545 |
| unknown | 28,859 | 1,139,967 |
| unmatched | 348,780 | 348,780 |
| unprocessed | 0 | 0 |

The public matched fraction is 67.08%. The 10 m attachment limit is the declared network-snap policy. “Unknown” in strict mode includes otherwise inferred road walking that strict mode does not admit. Vertical ambiguity is conservative: competing bridge/tunnel/layer tags can include approach transitions; no reliable camera altitude is assumed. Unsupported attachments retain local visual scores and have no fabricated network context.

## Measured countrywide execution

The metadata-frozen implementation panel selects one fit capture per occupied 25 km cell plus captures from the eight densest 1 km cells, after public attachment. It exercises **104 positions**, all 2,112 axes and five walking distances. It is an implementation panel, not a representative sample or a scientific effect estimate.

| Walking radius | Panel queries with positive donor support |
|---|---:|
| 50 m | 83 / 104 |
| 100 m | 92 / 104 |
| 250 m | 102 / 104 |
| 500 m | 103 / 104 |
| 1,000 m | 103 / 104 |

![National attachment coverage and query support](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/panel/national_coverage.png)

All saved local scores are byte-identical to their source-store values. Empty contexts remain missing, with explicit zero support. A separate dense 3.2 km query and strict-access, complete-view, triangular-weight and other-group sensitivities completed. The dense query used 16,175 donors and took 91.349s including score retrieval and full-axis aggregation.

## Checks and resources

Independent source-row parity, exact identity/partition checks, whole-population attachment/index accounting, original-node fixtures, and 18 focused tests passed. A separate Shapely projection check and NetworkX route calculation checked 12 national query locations; maximum route difference was 0m. Direct NumPy reductions checked actual full-axis neighborhoods independently of streaming moments; maximum absolute difference was 0. The saved rotation's orthogonality error was 4.67e-15; the synthetic inverse/forward roundtrip error was 2.04e-14.

Claude Fable supplied a bounded critical review; Sol independently checked implementation paths. The reviews led to fixes for excluded-way status, vertical ambiguity, donor gating, original partition binding, exact-image identity and stale numerical-result reuse. Original findings and fix receipts remain durable. Source-policy tests and numerical agreement do not validate every real-world OSM tag.

The graph source scan took 321.0s; corrected indexing took 139.0s with 6.09GiB peak process RSS. One obsolete index phase was stopped after its complete source checkpoint, then rebuilt from retained Parquet without reparsing the PBF. Public and strict attachments took 13.0s and 11.8s using eight workers. Attachment worker RSS includes shared mappings and must not be summed as physical RAM. The full-axis panel used 628.4s of query execution; worst panel query 103.903s. Its peak process RSS was 6.18GiB. Gate waits are additional. Source-read estimates are logical compressed bytes. A late-starting Linux process monitor recorded cumulative panel physical reads of at least 31.379 GB before exit. This is a lower bound, separate from the selected-column estimates. Disk-page waits were observed during slow queries. Cold panel queries reached 103.9 s; the dense 3.2 km query took 91.3 s end to end, despite sub-second route traversal in the earlier pilot. Interactive latency is therefore not certified.

This execution directory occupies 6.424GB including graph construction inputs, attachments, receipts and query outputs. The national score bank stays in place; no original data or trained precision was reduced. Fable's new review reported a list-price estimate of USD1.5209; actual account charge is unknown, and no user monetary cap is implied.

## Integrity incident and remaining limits

Before the mandatory score gate was added, an initial accessor parity check read protected track-3 capture 788969. The values were compared for accessor parity only and were not interpreted, fitted or mapped. The incident is preserved in `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/score_store/protected_access_incident.json`; that exposure must not be described as untouched validation. Current target and donor gates reject that capture before score reads.

Mapped walking access is not observed movement. Unknown and blocked barriers stop routes; pedestrian turn restrictions are not implemented (none were explicitly tagged as foot restrictions in this source). Pedestrian-area interiors and missing sidewalks are not invented. Repeated source/campaign coverage and varying image density affect capture-weighted contexts. Between-capture dispersion is not measurement uncertainty. The older mean H/Q capture representation is not newly certified as continuously yaw-invariant or as world-oriented cross-face configuration.

The coefficient conversion is checked. Feeding these context coefficients into the model's optional fusion solver would also require an explicitly calibrated prior strength; this run does not claim calibrated fusion. Interpretable landscape terms, a learned network adapter and exhaustive precomputed national context rasters remain separate tasks. They do not invalidate the added network information now available.

## Reuse

Run from the repository in the existing conda environment:

```bash
conda run -n baukultur_vpr python scripts/landscape_qualification/national/national_network_conditioning.py query \
  --capture-id 14750 --radii 50 100 250 500 1000 \
  --output /media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/user_query
```

Replace `--capture-id` with `--xy EASTING NORTHING` for an observer position; this returns context without pretending an unobserved local score exists. Outputs are JSON support/provenance and lossless NPZ arrays. The Python `scene_to_coefficients` function converts scene coordinates back to the original H/Q coefficient space; the saved panel includes those converted arrays. `--mode strict`, `--complete-four-only`, `--kernel triangular` and `--exclude-same-group` select the recorded alternatives. Saved-query reuse verifies identity, configuration, payload hash, shape and precision.

All selected tasks are finished. No worker, successor training job or heartbeat remains active for this checkpoint.
