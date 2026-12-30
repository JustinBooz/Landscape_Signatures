# Fine pedestrian contexts for the existing panorama representations

30 December 2026. **The dedicated Biel collection is dense.** The initial support run used a national-manifest subset and a geographically spread target panel. Its density figures were wrongly generalized to Biel. The corrected, independently counted Apple/Google population contains 14,996 training/validation positions in the same core, with a median nearest-other spacing of 3.51 m. Graph/path numerical checks remain valid.

Local implementation and support experiment. This is the spatial
context branch of Step 9; it does not replace the five-family Landscape Signatures
objective. Visibility and viewsheds are deferred by the user.

## What already exists nationally

Switzerland has a national transport model that includes walking: **ARE's NPVM**.
Its public walking demand is between transport zones. It is not a verified nationwide
sidewalk/crossing pedestrian-flow layer. The official description identifies road
and cycle route assignment and cautions that the national model cannot replace
more detailed local transport models. [ARE NPVM](https://www.are.admin.ch/de/npvm).

There is also an existing **mapped pedestrian network** in the Swiss OpenStreetMap
extract: footways, steps, crossings, pedestrian streets, access tags and ordinary
roads with varying pedestrian support. This is the relevant starting substrate for
our question. Filtering its original mapped topology is an import operation; it does
not require creating a national behavioural simulation. Mapping completeness and
access uncertainty are retained. [Country extract](https://download.geofabrik.de/europe/switzerland/index.html),
[access conventions](https://wiki.openstreetmap.org/wiki/Key:access).

For the user's purpose, geography relates the existing computational measurements.
The question is whether contexts defined by pedestrian connections provide useful
structure beyond straight-line proximity, not whether the project can predict
pedestrian traffic. Actual flow weighting can remain an optional, separate layer.
No new SAE or visual model is required by this support experiment.

## Implemented instrument

- Native OSM node topology and all original line vertices are retained. Geometric
  line crossings do not create connections, and no missing sidewalks are invented.
  Panorama positions are projected continuously along edges, not assigned to grid cells.
- The primary graph admits explicitly mapped pedestrian routes and inferred walking
  connections on ordinary roads. A strict explicit-route graph is a sensitivity.
  Conditional access, motor roads and unknown walking direction do not enter the primary.
  Unknown and prohibited access/barrier nodes block through-routing.
- Ten metres is the primary **graph attachment** search radius, with 20 m as a
  coverage sensitivity. This does not modify the separate 10 m repeat-capture rule,
  prove coordinate accuracy, or create pedestrian access across that offset.
- Near-tied, locally different matches remain ambiguous. Adjacent segments of the
  same OSM way within 3 m along their shared junction are treated as locally equivalent;
  the earlier endpoint-only rule is retained as a counted sensitivity. The 3 m value
  is an explicit coordinator-selected association tolerance, not measured location accuracy.
- Exact repeated coordinates share one support position while all parent identities
  remain linked. No near-coordinate clustering or 10 m merge chains occur. Self and
  co-located observations are excluded from context support counts.
- The fixed Biel planning core is 5 by 5 km with a 4 km halo. A seeded, outcome-blind
  farthest-point panel selects 128 core positions. This is a coverage panel, not a
  probability sample or an estimate of national prevalence.
- Sparse target-to-context path distances are computed once to 3,200 m and summarized
  at 5, 10, 25, 50, 100, 200, 400, 800, 1,600 and 3,200 m. The smallest rungs are support
  diagnostics only. The graph itself is not coarsened to these radii.
- Buffer and holdout populations are counted only. All contributors and targets in
  the actual support run are development observations. Same-provider and cross-provider
  support are separated; no image feature or protected outcome is read.
- Euclidean and network overlap is measured on each arm's attached population, with
  a common PUBLIC/STRICT population also retained. It is a support diagnostic; a
  representation-effect comparison still requires matched distances and effective sample sizes.

Code: [OSM import](../scripts/landscape_qualification/national/pedestrian_osm.py),
[graph distances](../scripts/landscape_qualification/national/pedestrian_network.py),
[support experiment](../scripts/landscape_qualification/national/pedestrian_context_experiment.py).
All outputs bind their source, configuration and code; bulk artifacts remain on EXTERNAL_2.
The existing `baukultur_vpr` conda environment is used. The only added package was
`osmium==4.4.0`, installed without dependency upgrades; no GPU is required.
The chosen WGS84-to-LV95 transform records a nominal 1 m accuracy, in addition to
unknown capture/map position uncertainty, so centimetre-level coordinates are not
a claim of centimetre-level accuracy.

## Corrected dedicated Biel population

The dedicated frozen partition contains **48,113 training/validation image rows at
20,194 exact recorded positions** across all providers in the same 5 km core.
Restricting to the panorama-native Apple and Google providers gives **14,996 exact
capture positions**, with 66,943 across the core and halo. Each capture group must
contain only permitted training/validation splits; original split labels are retained.
Protected test/excluded observations do not contribute. Multiple views of one capture
are counted once, and exact co-locations do not inflate the spacing calculation.

| Dedicated training/validation population | Core positions | Median nearest-other position |
|---|---:|---:|
| Apple and Google combined | 14,996 | 3.51 m |
| Apple, neighbours restricted to Apple | 7,794 | 2.19 m |
| Google, neighbours restricted to Google | 7,202 | 9.90 m |

Neighbours are searched in the same core plus halo. In the combined population,
**85.16%** of core positions have another recorded position within 10 m. These are
spacing statistics, not coordinate-accuracy estimates or counts of independent
visits. Provider/campaign repetition still needs separate accounting in comparisons.

The independent partition-only replay took 1.31 s and read five metadata columns.
It does not depend on joining through the separate image ledger. The subsequent
corrected ledger census matches **all 278,751 frozen observation IDs**. The provisional
census incorrectly required a non-null historical identity field and used ledger
coordinates; this discarded newer dedicated observations. That filtering error is
corrected, and the original partition coordinates and splits are authoritative.
Mapillary's explicit panoramic eligibility, retained angular support and five-family
array bindings remain separate checks.

The broader acquisition ledger, without the frozen train/validation restriction,
contains 9,544 Apple and 9,576 Google exact panorama positions in the core. Their
within-provider median nearest-other spacings are 2.26 m and 9.89 m, respectively.
These metadata-only totals include captures outside the frozen analysis population;
they do not authorize using protected outcomes.

The final driver adapter separately exports 66,944 capture parents at 66,943 exact
positions; two Apple captures share one halo coordinate. It took 4.21 s and peaked at
2.23 GiB RSS. An independent acquisition join checked every exported parent's rows:
all 170,098 rows have matching provider/capture identities, a provider panorama ID
and the recorded `img1`/`img2` crop type. This establishes panorama-parent identity,
not complete 360-degree angular support.

The preliminary census worker exceeded its assigned retry contract: it disclosed at
least eight paired metadata-read attempts plus narrower diagnostics. Exact cumulative
selected bytes were not measured; 3.43 GiB is a conservative full-file-size upper bound
for those eight pairs, not measured I/O. This execution/accounting failure is recorded
separately from the independently checked final numbers. The corrected census's
37.48 s is one successful invocation, not its cumulative cost. No image feature or
protected outcome was read in these population checks.

This corrects the premise for the experiment: Biel already has substantial fine-scale
panorama support. It does not establish that every position has all five qualified
representations or that network context improves their geographical interpretation.

## Corrected network-support run

The existing graph was reused for one corrected run on the dedicated Apple/Google
population. **12,801 of 14,996 core positions** attach unambiguously under the primary
10 m rule; 1,385 are ambiguous and 810 unmatched. Across the core plus halo, 57,737
of 66,943 positions attach. The strict explicitly pedestrian graph attaches 13,982
positions across that same full population; this is an access-policy sensitivity,
not a count of all places a person can walk.

The 128-position coverage panel has 105 primary attached targets. Its median numbers
of other positions are below. The panel deliberately spans geography; these figures
are **not estimates of typical Biel sampling density** and are not paired effect
comparisons against the earlier, differently selected panel.

| Radius | Network context positions | Straight-line context positions |
|---|---:|---:|
| 10 m | 1 | 1 |
| 25 m | 3 | 3 |
| 50 m | 6 | 7 |
| 100 m | 15 | 23 |
| 200 m | 38 | 78 |
| 800 m | 576 | 1,012 |

The run took **78.77 s**, peaked at **1.00 GiB RSS**, and wrote **94.8 MB** of sparse
tables. All **1,050 primary target/scale accounting rows** were independently rebuilt
from the saved pairs, including intersections, unions, self-exclusion and Jaccard
values. The unchanged graph-distance implementation retains its earlier independent
NetworkX checks. The adapter passed a separate Sol code/CSV review; the coordinator
independently checked the density and exact acquisition identity joins. Fable's
earlier review covered the graph/parser, not this population correction.

[Corrected map and support curves](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/pedestrian_implementation/dense_biel_report/pedestrian_support.png).
The corrected run is `dense_biel_pilot/run_cfcd4ded8d4bdcdb`; the initial subset run
below is retained as engineering provenance, not the primary Biel population.

## Completed graph and national-subset engineering run

The source-bound graph contains 90,533 original OSM nodes and 97,963 native segments.
The strict pedestrian class contains 33,167 segments / 551.7 km; the primary graph
also admits 54,866 inferred segments / 1,353.4 km of ordinary-road connections.
Conditional and prohibited segments are retained separately in the source output.
No missing local endpoints or explicitly tagged foot-turn restrictions were found.
The 23 mapped area ways are represented by their boundaries, not invented interior links.

| Development position support | Primary, attachment ≤10 m | Strict pedestrian, attachment ≤10 m |
|---|---:|---:|
| Unambiguous attached positions, core plus halo | 6,444 / 7,615 | 1,660 / 7,615 |
| Fixed core targets attached | 104 / 128 | 44 / 128 |
| Fixed targets attached under both policies | 39 | 39 |
| Components after conservative node restrictions | 205 | 1,184 |

The core has 2,236 exact positions from 2,237 panorama parents. Of those positions,
1,873 attach unambiguously under the primary rule, 218 remain ambiguous and 145
are unmatched. Moving the primary search radius to 20 m adds only one of the
128 fixed targets (104 → 105), so simply increasing attachment distance is not a
substitute for resolving topology and acquisition support. Strict-only coverage
is much lower, illustrating why mapped footways cannot be treated as the complete
walking network: ordinary streets contribute legitimate connections, while sidewalk
mapping conventions still need local interpretation.

Among the 104 primary attached targets, median available context is:

| Radius | Network positions | Straight-line positions |
|---|---:|---:|
| 5–25 m | 0 | 0 |
| 50 m | 1 | 1 |
| 100 m | 2 | 3 |
| 200 m | 7 | 12 |
| 800 m | 84.5 | 167.5 |
| 3,200 m | 1,287.5 | 2,034 |

This establishes a useful difference in available context, not improved landscape
representation. It describes only the selected national-manifest population and farthest-point
target panel; it does not establish the density of the dedicated Biel collection. Within this selected subset, unsupported contexts must remain missing, not become
zero-valued landscape measurements. At 200 m all 104 attached targets have at least
one other network position. These counts do not establish independent capture/campaign
replication and must not become a sample-size claim.

[Map and support curves](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/pedestrian_implementation/report/pedestrian_support.png).

The corrected import took **181.3 s**, peaking at **1.30 GiB RSS**. The four-arm sparse
support calculation took **19.75 s**, peaking at **0.67 GiB RSS**, and wrote approximately
11 MB. The preliminary import is separately charged as 183.9 s / 1.28 GiB; it was not
used for the admitted result. Metadata census: 9.84 s and approximately 600 MB of selected
compressed metadata chunks. Indexed catalog lookup returned approximately 3 MB of
metadata plus a 12-row correction sample. No model inference or training ran.

An independent NetworkX implementation split actual mapped edges at 128 interior
positions per policy and checked 4,064 candidate source/target pairs. Reachability
agreed; 1,526 reachable distances agreed to within **1.4 × 10⁻¹² m** computational
error. This is numerical agreement, not geographic accuracy. Sixty-four separate
point-to-point checks also passed. A second saved-pair replay checked all **1,040**
primary target/scale counts, intersections, unions and Jaccard values.

## National-subset visual-data support

The single metadata pass found 2,237 eligible exact panorama parents in the core,
all in development geography. The context-only area adds 5,705 parents, including
protected rows which are not used as contexts. The permitted core-plus-context
population is 7,616 parents, before graph attachment and exact-position accounting.

The existing city catalog has all four expected manifest rows matched to four unique,
status-ok identities for **1,169 core parents** and **1,979 context-development parents**.
Core support comprises 991 Apple, 171 Google and 7 explicitly panoramic Mapillary
parents. This is record coverage, **not yet qualification of all five feature banks**.
The initial evidence extraction incorrectly expected `img1` through `img4`; the
corrected exact-index check accounts for `img1`/`img2` paired crops and their suffixes.
The coordinator independently recomputed the corrected counts.

All 991 complete Apple core parents use the `fov_capped` recipe; the complete Google
and Mapillary core records use `fov90`. Sample Apple rows have unequal, narrower
fields of view. Four records therefore do not prove complete 360-degree support or
compatibility with the existing four-90-degree readout. The next feature manifest
must bind each face's actual angular support and preserve missing support explicitly.
No captured image or saved feature has been altered. These catalog and angular-support
counts refer to the national-manifest subset; they do not describe the dedicated Biel
acquisition or its saved feature population.

## Population and target-selection correction

The user correctly challenged the generalization from the initial panel to Biel's
sampling density. Two separate choices limited that panel: the national manifest
was used instead of the dedicated acquisition, and farthest-point target selection
favoured geographically isolated positions. Neither choice supports a claim that
Biel itself lacks fine photographic coverage.

Within the initial national subset alone, all 2,236 core positions have a median
distance of **9.93 m** to another position, measured against the 7,615 development
positions in the core and halo. The 128 farthest-point targets have a median of
**24.29 m**, and the 104 primary attached targets a median of **18.98 m**.
Thus target selection increased the apparent nearest-neighbour spacing by 2.45 times.
These use exact distinct coordinates, not counts of repeated crops or views.
The saved diagnostic uses a KD-tree, with no dense all-pairs matrix.

The graph/path numerical checks remain valid. Their validity does not establish
that the panorama population was complete or representative. Fine-scale availability
must be assessed on the dedicated collection before selecting a scientific panel.

## Review and limits

Claude Fable reviewed the parser, graph engine and finite contract in the existing
resumable session. The review identified adjacent-segment ambiguity, unknown-direction
handling, omitted access tags and incomplete cache bindings. These were corrected
before the admitted run. The source review checked OSM's ambiguous treatment of generic
one-way tags on footways; ordinary road one-way tags are not applied to walking.
[OSM convention](https://wiki.openstreetmap.org/wiki/Key:oneway#Oneway_and_pedestrians).

The preliminary parser completed despite a stop request; its result is preserved as
version 1 and is not the admitted graph. The stop receipt explicitly records this
correction. The version 2 parser has one corrected execution, not repeated outcome-driven
reruns. Twenty focused code tests passed before that run.

Remaining limits are consequential: OSM can omit paths or crossings; separately
mapped sidewalks can make nearby road-based capture positions network-far; conservative
barrier handling can fragment connections; walkable areas are not tessellated;
planar distance does not include slope or stair effort. Current network geometry
is paired with historical captures, not asserted as their capture-date network.
No inference of actual exposure, walking behaviour, visibility, landscape meaning
or improved representation follows from this metadata experiment.

## Evidence and stopping point

Evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/pedestrian_implementation/`.
It contains pinned national sources, the acquisition and transport-retirement receipts,
metadata/city-catalog counts, `protocol.json`, the Fable opinion and receipt, parser
manifests, sparse support tables and independent checks. The verified swissTNE transport
ZIP was retired after complete extraction verification, retaining the authoritative
GeoPackage and receipt; this freed 1.056 GB without discarding a distinct measurement.

The finite checkpoint is a usable, checked local pedestrian-context operator plus
measured support for existing panoramas. The next scientific calculation must use a
frozen angular-support-qualified family panel and compare matched network/Euclidean
contexts with independent acquisition controls. This checkpoint does not establish
that network context improves any of the five representations. National production,
new model training and automatic successors remain unstarted; the heartbeat stays paused.
