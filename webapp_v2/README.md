# Public v2 atlas

This is the source of the updated `landscape-signatures.com` frontend. The user
authorized replacing the v1 presentation and preserving the old site on 2026-10-08.
The original `webapp/` remains intact; do not deploy its old build script over v2.

The main routes are Overview, Swiss Manifold, Atlas (one map with stackable similarity / axes / regions /
photograph locations over aerial imagery), Landscape Index, Cities, Discoveries and How it works. Discoveries has four
focused chapters: visual character, external geographic evidence, local scale,
and distant resemblance. Each chapter links to its relevant explorer and keeps
measurement details expandable. The complete evidence report is a reference at
`#/evidence`, not the main narrative. The original Communities and
Predict bookmarks lead to their preserved v1 pages. All former v1 assets and
frontends are available at `/archive/v1/` and their hashes are saved in
`v2_data/site_archive_v1_20261008/archive_manifest.json`. The original immutable
Cloudflare deployment is recorded there as a second rollback reference.

`#/landscape-index` is the public photo-led tool. A completed upload shows
its scored crop beside measured 8 × 8 image-part atom maps and signed embedding-
direction maps. The mountain-ridge example opens on a measured feature whose
observed Swiss distribution is informative; the choice uses only the uploaded
profile and observed photograph counts, not the national final evaluation.
Feature and combination maps use photographed-view denominators; unphotographed
places are unknown. Similar original photographs are shown separately. A
national predictor layer shows the conditional distribution of similar visual
contexts only when a compatible hybrid response is available. The public
service uses the calibrated national production bundle.
It does not locate the uploaded photograph or estimate feature prevalence. The
route depends on a live same-origin `/api` service. Cloudflare Access now
requires email one-time PIN sign-in for a `usi.ch` or `ethz.ch` mailbox on its
analysis paths, while the site itself stays public. The gateway independently
checks the signed application token and keeps file-size, concurrency and storage
admission checks without a count-based upload quota. Image inference runs on the workstation: the national
ViT-L profile is scored on CPU, the bound DINOv3-7B descriptor uses the RTX 5090,
and Biel's frozen teacher uses the RTX 4090. The existing Cloudflare Tunnel
connects the website to loopback services; no GPU port is public. Anonymous denial is verified, and the user confirmed a school
login and new photo upload complete. The hosting runbook is in
`landscape_index_hosting/README.md`.
For local browser review after packaging, `local_preview.py` serves the staged
site on `127.0.0.1` and forwards `/api`, `/uploads`, and photo paths to the
local candidate service. It never updates Cloudflare. A bounded run is:

```sh
timeout 24h /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python webapp_v2/local_preview.py --port 8768 --upstream http://127.0.0.1:8771
```

The Atlas includes the current multilevel model's observed capture field,
direction maps and separately labelled 500 m analytical overlays. The earlier
sparse-atom explorers remain available as a distinct model generation. Map
provenance and fidelity records stay with each explorer.

The current national colour field is built by `build_point_gradient.py` from
observed capture coordinates and a fixed national display basis. Its neutral
Oklab palette, centring vector and common scale are recorded in
`/media/jubooz/DISK_4/multilevel_point_gradient_20261009/POINT_GRADIENT.json`.
`point-field32-worker.js` refits three display directions to photographed
variation at city scale; its palette is local to that view. These are display
projections, not full-profile distances or landscape class labels.
The rejected blue-biased prototype is preserved only in
`archive/point-gradient-worker.blue-biased.js` and is never packaged.

How it works now follows one verified Mezzovico-Vira photograph through the
released two-component model: original retained positions, sparse atoms,
content/configuration scores and a separate place prediction. The explanation
and measured example are integrated at each step. `multilevel_methods.py` and
`methods-current.js` render the bounded extraction in
`assets/methods-current-example.json`; its reproducible extractor is
`scripts/one_off/build_methods_current_example_20261009.py`. Image UID, current
model identity, complete score vectors and support are retained in that record.
The example is in the training population, so it is not an independent geographic
test. The current Atlas and the earlier explorers retain their own provenance.

`build.py` applies presentation overrides to a fresh copy of that public package.
The shared Areal font and black theme do not recolour scientific figures.
`manifold.js` uses the completed conditional geographic-separation probability for default height; uniqueness is its complement. The raw scale and selected distance remain visible, and the Atlas uses the same underlying capture scores.
Its flat map preserves LV95 positions and separates a draggable analytical
square from camera zoom. `axis_pages.py` reads existing public score-selected
photographs and word evidence; it does not choose new exemplars or invent names.

Build:

```sh
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python webapp_v2/build.py
```

Output: `v2_data/cloudflare_main_v2_20261008/`. Deploy that directory to the existing
Cloudflare Pages project `swiss-landscape-signatures`, production branch `main`.
Use a preview branch for browser inspection before production.

On 2 December 2026, the user adopted G2 as the final human-study site selection
and requested a dedicated page at `/tool/`, including the selection algorithm.
`STUDY_GEOGRAPHIC_RELEASE.json` activates `presentation: final-g2` ahead of the
earlier set package in `study_tool.py`. `study_geographic_restore.py` dispatches
to `study_g2_final.py`, which verifies the immutable October HTML/evidence and
the 36 selected image files, then publishes only the G2 data and dedicated
`study_g2_final/index.html` presentation. `/tool/geographic/` is an identical alias
for existing bookmarks. The original option release remains immutable; the final
page retains exact photographs, scores and dates, and distinguishes the six-single
score from the separately selected temporal pairs. No model analysis is rerun. The public presentation now stands alone: no main heading, adoption date, option label or earlier-design comparison; the method is condensed to five steps with expandable calculation details. Historical identifiers remain internal.
Publication receipts stay outside the served directory on EXTERNAL_2 under
`human_study_copy_clarity_20261202/`. The preceding concise release remains in
`human_study_standalone_20261202/`; the prior dedicated release remains in
`human_study_g2_final_20261202/`. The earlier restoration and production baseline
remain under `human_study_tool_publish_20261202/`.

The earlier corrected human-study website lives in `study_sets/`; Codex owns
its copy, layout and publication while Claude owns scene-selection engineering.
`study_sets_package.py` consumes an explicit image allowlist and curated selection
manifest. Production requires an independent review bound to that exact payload;
preview mode refuses the live staging directory. Replacement keeps a verified
restore copy and changes only `/tool` and its header rules. A future
`STUDY_SETS_RELEASE.json` pointer activates this package in the normal build.
That pointer is deliberately absent until the corrected selections are ready.
The existing public tool remains active in the meantime.

`prepare_study_sets_preview.py` makes an explicitly unfinished local layout fixture
from a preserved engineering proposal. It does not select sites or publish. Its
worked example independently recalculates the six saved small information
matrices. `test_study_sets_package.py` checks the publication boundary, asset
hashes, complete allocation, restore copy and preservation of unrelated routes.

`bash webapp_v2/deploy.sh preview` builds and publishes a preview;
`bash webapp_v2/deploy.sh production` publishes the checked build to the main domain.

`atlas_pages.py` combines those layers on one LV95 canvas. `atlas-layers.js` draws
SWISSIMAGE orientation imagery, exact saved region cuts and axis overlays with
independent opacity. `prepare_atlas_rasters.py` only reprojects existing coloured
axis rasters into that coordinate grid; its hash-keyed cache and geographic
fixtures record the display transformation. No axis or region model is refit.

The Atlas’s Main gradient map checkbox and on-map button control only the
similarity gradient, including its coloured photograph dots. Imagery, regions
and individual axes remain independently selectable in any combination. The
`layers` URL parameter preserves each selection; there is no master overlay gate.


### Current atlas controls and evidence

`current-atlas-controls.html/css` defines the independent layer cards. `atlas-layers.js` integrates saved current-model geographic regions, measured direction maps, panorama/word profiles, and the exact area-level uniqueness–homogeneity comparison. The photographic-support overlay is removed from the main controls. Photograph measurements and geographic predictions have separate explicit explanations.

`prepare_region_explorer.py` publishes only levels in the pinned primary handoff with matching independent verification receipts. The binary preserves every saved integer cut; `region-explorer-worker.js` paints their membership at actual capture coordinates, retaining the 500 m national / 50 m city analytical qualification. National Gaussian scale choices are saved results. Cities use the verified support30 reference for one fixed display centre/gain across all cuts and support settings; the enhanced shared national palette remains selectable, with the original palette retained verbatim for provenance. A centred city frame at 15 km or closer displays only its saved core. Unfinished diagnostics remain pending.

Publication uses a frozen handoff inventory. A city waits for its verified support-30 colour reference even if some other support settings are ready. The separate Zürich 5 km comparison is additional to the registered regional campaign, never counted toward its planned jobs. Repeated per-level metadata is consolidated into the explorer index with a source-path/hash manifest, keeping the complete campaign within the hosting file limit. Scientific source files and the v1 archive retain their original format.

The completed primary release is pinned to `PRIMARY_COMPLETE_WEBSITE_HANDOFF.json` and its completion-proof hashes: 393 hierarchies across all 55 cities, plus eight verified unavailable support settings, account for 401 registered jobs. Missing settings are independent; a missing lower setting does not exclude a higher one. A separate immutable cumulative diagnostic handoff, `diagnostic_handoffs/DIAGNOSTIC_HANDOFF_20261010T084745Z.json`, adds verified diagnostics for all 393 available settings while preserving the primary payloads and palettes: all six national capture-count settings, all ten national Gaussian bandwidths, all 55 city support-30 references and 322 additional city settings. No available setting is pending. `apply_diagnostic_handoff` binds that overlay to the primary snapshot and exact tested cuts. The national Atlas exposes fixed-distance and capture-count analyses separately so evidence links select the tested map.

`region_evidence.py` presents seven tested cuts for each delivered city setting, five tested cuts for each of the 16 national settings, and the paired national 500 m/1 km comparison. A city selector opens the exact support-30 reference table; the four additional city settings remain separate. Membership retention is reported alongside available-estimate coverage, local capture support and missing/weak profile correlations, with explicit primary-domain, block-resampling and approximate Gaussian effective-support qualifications. Cross-city counts describe city-by-region instances because study windows can overlap. The Zürich support-30, 500-region split-half correlation tail includes a region without local captures and one unavailable half; a high retention score does not establish reproducible visual content. Numerical verification is not certification of stability or landscape meaning. The resolution comparison is diagnostic and does not replace the primary maps.

`direction_profiles.py` joins all current-model directions to verbatim caption associations and multiple measured-score-selected panoramas. The 153 available stitched captures are an availability-limited illustration; full profiles preserve the separate whole-sample score examples and report sample percentiles, image identities, caption counts and frequency ratios. Panoramas geometrically reproject each capture's four exact original views. They are not fabricated scenes or selections based on scenic preference.

The new direction renderer is `axis-field.js` / `axis-field-worker.js`. It uses all 2,112 actual released coordinates, with separate observed and predicted 50 m capture means and the original fixed signed coolwarm limits. Close views draw at recorded capture positions using explicit native-coordinate cell-index sidecars; flooring the rounded public coordinates would misassign 36,131 captures. When 50 m is smaller than one rendering pixel, capture-weighted mean positions provide the display approximation. Scalar scores are averaged before colouring, with at most four adjacent screen pixels per point and empty areas retained. Each dot inherits its 50 m mean; this does not establish individual capture scores or 50 m prediction accuracy. The existing direction ranking still compares 500 m means and is labelled separately. A numeric selector opens any released direction alongside the leading-variation shortlist and photographic profiles.

`axis_field.py` requires the complete independently verified export under `multilevel_axis_display_50m_20261011/public/`, checks score/geometry/capture-index bindings, and publishes range-readable independent gzip frames inside raw `.bin` containers. It retires the 4,224 coarse axis images only after verifying their replacement; old renders remain in the scientific source and immutable `a1a771bb` deployment. `scripts/one_off/website_axis_field_20261011.py` packages this update incrementally, preserving the completed 393-setting region release, v1 archive and the newer unlisted human-study tool. Its receipt records publication separately from local implementation checks.

Cloudflare Pages can return a complete container with HTTP 200 despite a Range request. The client validates its size and the selected frame hash, slices locally and caches the container. A cold request can therefore transfer about 20 MB for eight directions instead of approximately 2.5 MB for one; deployment checks explicitly record which transport occurred. This changes transfer size, not displayed scores or their validation.

`homogeneity_display.py` changes only the colour display of the existing exact 2,112-coordinate distant-match distances. Homogeneity is their reversed national percentile, uniqueness its complement, relative to the photographed 500 m area profiles. Radius excludes nearby matches; match rank selects a particular ordered match, not an average or a set of independent places. This does not establish temporal homogenization.

### Current research presentation

`home_hero.py` renders the current national point field on the same pure black as the homepage. The shorter introduction retains the landscape definition and research questions, with no banner over the map.

`findings_pages.py` and `findings_current_assets.py` build Discoveries from the current frozen multilevel model: geographic regions, changing direction rankings across scales, linked panoramic evidence and caption associations, and distant visual resemblance. Figure provenance is published in `/discoveries/assets/FIGURES.json`. The six displayed ranking entries are a presentation limit, not a scientific dimension count. Panoramic examples remain national illustrations even when a direction leads within a city.

`multilevel_methods.py` defines atoms as learned dictionary elements contributing to reconstruction of patch embeddings, then explains how patch-derived scene profiles assemble geographic fields and regions. The separately fitted geographic predictor is distinguished from those observed results.

`retire_public_results.py` removes the previous clustering presentation and redirects superseded report entry points to current Discoveries. It transforms disposable build output only; archived source reports and the verified complete v1 site remain intact.

The Discoveries national hero uses the maximum saved cut from the delivered hierarchy, and its Atlas link uses that same count. `local_region_comparison.py` independently fits the centred Zürich 5 km subset of the verified support30 field with the existing contiguous Ward implementation. Both city figures show 20 regions within their own fit extents, retaining all 2,112 coordinates and the fixed 15 km city colour frame. The derived 5 km product has numerical, connectivity and serialization checks; its bootstrap and source-sensitivity checks have not been performed. It remains identified separately from the official regionalization delivery. The Atlas selects this smaller fit within its 5 km core and the original city fit at wider extents.

### Regional colour legibility and current city navigation

`prepare_region_explorer.py` applies one smooth hue-preserving contrast curve to each saved regional profile, with separately bounded lightness and chroma. Out-of-gamut colours lose chroma rather than having RGB channels clipped. The national/city reference orientation, centre and gain stay fixed across K and support; the contrast mapping is a display convention, not a change to scientific distances or memberships. `DISPLAY_RECIPE` records its constants and limitations. Original palettes are retained byte-for-byte; `national_palette.bin.gz` is the enhanced shared reference used by the national-scale checkbox.

The Discoveries hero uses the 1 km Gaussian neighbourhood setting and maximum saved region count. City figures use the same colour mapping as the interactive Atlas. `current_region_navigation.py` derives the Cities catalogue from verified current map deliveries; all 55 names remain listed and unavailable current results are identified. `site.js` keeps the Cities route around the unified current Atlas. Older standalone maps and diagnostic panels carry explicit earlier-generation notices and links to current results.

### Clicked-area evidence and sharper distant resemblance

`homogeneity_field.py` publishes the existing exact national comparison as numbers;
`homogeneity-field-worker.js` draws its scores at the verified capture positions.
All 500 m estimates, original national percentiles, separation distances and match
ranks are unchanged. Native 50 m support IDs map every capture to its original
500 m area; no coordinate rounding is used to infer membership. Broad views use
capture-weighted position summaries only for display.

`atlas-inspector.js/css` provides a draggable floating panel from an Atlas click.
It reports the exact clicked area's uniqueness/homogeneity, support, source mix,
setting sensitivity and saved kth distant match. Unsupported areas remain
unsupported. “Visible map” reports an equal-area median and totals for complete
areas whose centres are in view, not a new score for their combined geography.
`area_photos.py` packages 3,537 existing geocoded display examples, including 153
panoramas. They were selected for direction illustrations, not representative
local sampling; the panel strictly filters by the selected extent. A user can
explicitly expand the photo search to 5 km, with distances retained. No image is
silently borrowed from another area. Thumbnail clicks show the complete cached
view; the analytical exterior mask is not overlaid.

The incremental publisher is
`scripts/one_off/website_homogeneity_inspector_20261012.py`. It preserves all
axis payloads, region results, the study tool and v1 archive, saves prior frontend
files, and records delivery separately from the original scientific estimates.

### Active-layer inspection

The Atlas floating panel only offers currently enabled layers. Turning a layer off cancels its pending inspection and removes its tab; with all layers off the panel closes. Directions read the actual saved 50 m scalar and capture support, with capture-weighted summaries for the view and national word/panorama evidence. Regions read the saved assignment footprint and exact local capture positions, keeping the fitting neighbourhood separate. Visual-profile and imagery tabs give orientation and explicitly bounded available photo examples; they do not substitute homogeneity scores. Homogeneity retains its original 500 m estimand pending the scientific review in v2/RESULTS.md.

The adopted geographic-separation readout is packaged by `geographic_separation.py` from the completed national receipt and independent audit, and explained by `geographic_separation_evidence.py`. `build.py` refuses incomplete results before changing the staging directory. For presentation-only updates after the numeric package is complete, `publish_geographic_separation.py` preserves protected scientific, study-tool and v1 files. Its name means staging; it does not deploy. Failed affinity/appearance experiments remain private; `retire_similarity_experiments.py` removes them from every build.


## Direct visual analogue map

`visual_analogue_dispersion.py` packages complete per-capture results from the existing
2,112-coordinate landscape representation. `analogue-dispersion-worker.js` displays
original photograph positions: hue uses a fixed national 2nd–98th percentile linear
contrast stretch of the raw index, and retained patch support is opacity. The raw
index is unchanged; support never multiplies it. The legend gives actual endpoints
and the mapping is fixed across places and zooms. 3D heights retain the raw 0–1 scale. `g_radius` and `g_mode`
retain their Atlas/3D URL roles, with 20 km the new default. The popup reports match
strength, group keys (including unresolved captures), support and K sensitivity.
The reference bank is a computational and density-control choice, not a scoring grid.

`publish_visual_analogue_dispersion.py` stages the numeric package, Atlas, 3D and
methods locally once `NATIONAL.json` is complete and bound to its inputs. It checks
source hashes, bounds and missing data, archives the prior presentation, and
preserves the v1 archive, study tool and unrelated scientific payloads. It does not
deploy. The canonical build requires the new completed result before writing.

Run `node webapp_v2/check_analogue_worker.cjs` for the focused independent browser
worker fixture (binary checksums, missing support, score means, original capture
IDs, point rendering and uniqueness reversal). Scientific and photographic review
of actual results remains separate from these delivery checks.

The unlisted `/WSL_Experiment/` research page is packaged by `wsl_experiment_page.py` from the audited per-capture Zug comparison and by `wsl_artifact_comparison.py` from the existing 50 m Zug regionization, frozen national axis scores and overlapping WSL polygons. It matches the site’s black/Areal style, shows the completed frozen-cutoff direct test (132,975 existing and 4,896 newly acquired paired captures), coverage maps, display-only maps of the audited per-capture out-of-fold rankings and sampled photographs, and excludes raw WSL vectors, the internal report and void cell-level held-out maps. It explains that the location-only comparison predicts polygon membership using labels at nearby training cameras, without seeing the photograph. It has no incoming navigation link, carries noindex response headers and metadata, and is publicly reachable by URL.
