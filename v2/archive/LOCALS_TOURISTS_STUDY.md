> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Locals-vs-tourists micro-study (Fischer reanalysis over the embedding field)

**Status: code launch-ready + selftested; DATA-GATED** on the Tier-2 YFCC fetch
(`scripts/one_off/fetch_grounding_data.py --only yfcc` — written, not executed).
Code: `graph_pipeline/grounding/locals_tourists.py` (reuses `grounding/common.py`
primitives, `grounding/photo_density.py`'s YFCC gate/lattice, and
`grounding/inventories.load_axis_scores`). Nothing here has run on real data.

## 1. Question and hypothesis

**Registered question (analysis b):** *is touristic-vs-everyday attention linearly
decodable from the visual embedding field?* Concretely: does a sparse linear model
over the 32 registered axis fields predict the accessibility-residualized
tourist-vs-local contrast field on held-out spatial blocks better than a
placement-destroying spatial null?

**Hypothesis:** yes at country scale — touristic attention concentrates on visually
distinctive scene types (lakeshores, old towns, panoramic relief), everyday local
attention on residential/functional fabric, and that difference should be carried by
the embedding axes if the space measures human landscape attention. THE CONSTRUCT:
this is one of five interim human-perception proxies (kind: **revealed behavior**,
split by *who* is attending) validating that the embedding space measures human
landscape perception/attention; the real lab/field experiments are future work
(STL-39 expert classification is the existing proxy, s20).

## 2. Fischer provenance (pinned)

Eric Fischer, **"Locals and Tourists"** (Flickr set `72157624209158632`, June 2010),
built on his *Geotaggers' World Atlas* (geotagged photos from the public Flickr and
Picasa search APIs). His exact rule, quoted from the set description (re-verified
against the live set on 2026-07-16):

> Blue points on the map are pictures taken by **locals** (people who have taken
> pictures in this city dated over a range of a month or more). Red points are
> pictures taken by **tourists** (people who seem to be a local of a different city
> and who took pictures in this city for less than a month). Yellow points are
> pictures where it **can't be determined** whether or not the photographer was a
> tourist (because they haven't taken pictures anywhere for over a month).

**Swiss coverage of his atlas: exactly one city — "Locals and Tourists #66
(GTWA #58): Zurich".** No Geneva, Basel, Bern, Lausanne or Luzern map exists in his
set. Our city windows therefore contain one Fischer-verified window (Zurich) and
five clearly-labeled extensions. (Provenance note: the research hand-off payload for
this task arrived empty; the rule text and the Zurich map title above were
re-verified directly against the Flickr set and the map's title string on
2026-07-16 — if the research brief later lands with a different city list,
reconcile `CITIES` in the code before any real run.)

## 3. Operationalization (pinned in code, `locals_tourists.py` constants)

- **"City" → 25 km LV95 region cell** (`REGION_CELL_M`); "a month" → **span of
  `date_taken` ≥ 30 days** within the region (`SPAN_LOCAL_DAYS`).
- Per (photographer, region): **LOCAL** if span ≥ 30 d; else **TOURIST (strict)**
  if the photographer is local to ≥ 1 *other* region — in-corpus, or via the
  optional `--user-home-parquet` sidecar (`user_id`, `is_local_elsewhere`); else
  **UNDETERMINED** (Fischer's yellow).
- **CH-bbox consequence:** the Tier-2 fetch keeps only rows inside the Switzerland
  bbox (+0.15°), so foreign visitors can never show "local of a different city"
  evidence — Fischer-strict tourists are *domestic* tourists only. Two modes are
  always computed and reported side by side:
  - `strict` — Fischer-faithful (undetermined excluded);
  - `relaxed` — undetermined counted as tourist (short-burst visitors with no CH
    home region are overwhelmingly foreign tourists in a CH-bbox corpus).
  **Registered primary for analyses (a)/(b): `relaxed`;** strict is the
  Fischer-faithful sensitivity. Known asymmetry of `relaxed`: it also sweeps in CH
  residents who photograph rarely (single-burst locals) — reported, not corrected.
- Classification runs on the **full fetched set including the bbox margin** (so
  near-border home evidence counts); fields are then clipped to the corpus bbox.

## 4. Data route

Tier-2 fetch parquet `data/grounding/yfcc/yfcc100m_ch.parquet`
(YFCC100M metadata, stream-filtered to the CH bbox; columns per
`fetch_grounding_data.YFCC_KEEP`). Filters (all counted in meta): photos only
(`marker == 0`), geotag `accuracy ≥ 12` (~city-block), parseable `date_taken`
within 1990–2020 (the rule is date-based; era histogram reported), exact
(user, photo) dedup. The module **refuses loudly** when the fetch is absent or the
grounding manifest marks it partial (via `photo_density.load_yfcc`).

## 5. Pre-stated analysis

Fields on a 2 km LV95 lattice anchored on the manifest bbox (city windows: 250 m,
±6 km): per-cell **distinct photographers** per class (one user counts once per
cell per class — prolific-user damping; photo counts are diagnostics only).
**Contrast** = shrunken log-ratio (Monroe/Fightin'-Words informative-Dirichlet,
`alpha0 = 100` total pseudocount per class; the `pole_terms` convention), positive
= tourist-heavy; per-cell z reported. Both class fields (log1p) and the contrast
are **accessibility-residualized** (`common.residualize`) on the registered geodata
cell means (`photo_density.ACCESS_COLS`) + log manifest coverage; the access R² per
field is itself reported ("X% of raw attention is access").

- **(a) Which axes track tourist vs local attention:** per-axis Spearman of each
  residualized field vs the 32 registered axis cell-mean fields (raw
  `axis_scores.parquet`, the canonical scores; cells need ≥ 5 sampled manifest
  rows), against the **torus-shift lattice null** (99 shifts; never i.i.d.),
  BH-FDR per field across axes; plus the sparse regression of (b) run on the
  tourist and local fields (reported, not registered).
- **(b) The registered decodability question:** Lasso (alpha by spatial-block-CV
  LassoCV, 25 km blocks, 5 folds) of residualized contrast ~ 32 axes; skill =
  pooled held-out R²; null = identical protocol on 99 torus-shifted targets;
  `common.beyond_geography` (tensor-spline f(lon,lat) baseline) reported as the
  beyond-raw-geography complement. Cells entering the contrast need ≥ 3
  local+tourist photographers (thin cells are shrunk, not trusted).
- **(c) City-window zooms:** Zurich (Fischer-verified) + Geneva, Basel, Bern,
  Lausanne, Luzern (extensions); 250 m grids of local/tourist/contrast mirroring
  his blue/red maps, saved as npz for map rendering; windows with < 30 classified
  photographers are skipped (no fabrication). City fields are RAW (no accessibility
  residualization — windows are uniformly accessible urban zones).
- **(d) Confounds:** reported in meta + md (below), never silently corrected.

Outputs → `<outputs>/grounding/locals_tourists*.{json,md,parquet,npz}`
(`common.write_report`; v2 write-guarded). Reporting is **characterization, never a
pass/fail gate**.

## 6. Confounds (stated up front)

1. **Flickr era:** YFCC mass is ~2004–2014; the attention patterns are of that
   decade (pre-Instagram-shift). Era histogram is a first-class output.
2. **Accessibility/coverage:** controlled by residualization; the removed share is
   reported per field. Residualization is linear — nonlinear access effects remain.
3. **Urban dominance:** country fields keep all support cells; city windows are
   separated out; the urban share of photos is reported.
4. **CH-bbox truncation:** strict tourists are domestic-only; relaxed conflates
   foreign tourists with rarely-photographing residents (§3).
5. **YFCC user base:** Flickr photographers are not a population sample (hobbyist
   skew); the proxy is *shared-photo attention*, not attention per se.
6. **Torus-null granularity:** a single country-scale monotone gradient survives
   toroidal shifting (selftest demonstrates the widened null for smooth fields);
   the beyond-geography spline baseline covers that flank.
7. **Geotag accuracy:** floor at YFCC accuracy ≥ 12; city zooms at 250 m are near
   the geotag noise scale — read city maps qualitatively, as Fischer's are.

## 7. What the outcome means for the perception thesis

- **Positive (b)** (held-out R² clearly above the torus null, echoed by
  interpretable axis associations in (a) and Zurich patterns consistent with
  Fischer's map): the embedding field carries a *human-attention contrast* that is
  neither geography nor access — direct support for "the space measures something
  about human landscape perception", from the revealed-behavior flank,
  triangulating STL (expert), LABES (survey) and ScenicOrNot (aesthetics).
- **Negative** (skill within the null, or decodability driven only by
  urban-vs-rural axes): either the visual field does not separate touristic from
  everyday attention (a real bound on the perception claim — report it), or the
  proxy is too thin (CH YFCC volume, era). The n-per-cell and access-R² diagnostics
  distinguish the two readings; a thin-data verdict blocks *interpretation*, not
  the record.
- Either way the deliverable is the characterization (fields, associations, city
  maps), not a verdict bit.

## 8. Selftest (known answers, synthetic photographers)

`python -m graph_pipeline.grounding.locals_tourists --selftest` — planted locals /
domestic tourists / foreign visitors: classification recovered (locals 0.99,
domestic tourists 1.00, foreigners → yellow; home-evidence sidecar promotes them to
strict tourists); hotspot contrast positive (z 4.7–6.0), residential cells
negative; thin-cell shrinkage ordering; access pathway removed while planted
attention survives; planted axis found at the torus-null floor while noise/smooth
axes are not; decodability recovered (R² 0.86 at floor) with correct sign and a
noise target not decodable; Zurich-style city window reproduces the tourist core;
too-thin windows refuse. CPU-only, ~40 s.
