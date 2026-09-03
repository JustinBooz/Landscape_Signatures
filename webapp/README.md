# Swiss Landscape Signatures — webapp

A presentation-grade atlas of the project's central finding: **the Swiss visual
landscape is a continuum, not a set of discrete types.** Dark mode everywhere, real
photography throughout. Vanilla JS + deck.gl; charts are hand-rolled SVG.

## Run

```bash
python webapp/serve.py                 # threaded static server → http://127.0.0.1:8765/
# optional, for the Predict view (GPU — loads DINOv3 + the phase-4 model of record):
conda run -n baukultur_vpr python webapp/inference_server.py   # port 8766
```

Internet is required at view time (CDN deck.gl, CARTO basemap tiles). **Dark mode on
every page; all text (fonts) is solid black or solid white Helvetica** (2026-07-09 —
supersedes the earlier warm-paper light theme). No webfonts; code blocks are Helvetica
too now, not monospace. Hierarchy comes from weight/size/letter-spacing, never color —
only non-text chrome (borders, community/archetype swatches, chart data marks) keeps
its identity-carrying color, since that color-coding is functional, not decorative.

## The six views

| View | What it shows |
|---|---|
| **The Finding** | Narrative landing page around the question *"What is the visual structure of the Swiss landscape?"*: hero, archipelago⇄continuum animation, evidence pyramid, the 32 named axes with pole photographs, map-plate teasers, community mosaic, cross-model diagram |
| **Atlas** | One interactive map, **checkbox layer stack — any combination**: the four field plates, each with a "how it is computed" card — the **signature field** (ALL 32 axes at once: spatial PCA of the ~500 m-smoothed capture-residualized axis fields → top-3 geographic modes → perceptually-uniform Oklab color, uncertainty-faded where kriged; landmark-pinned color key, per-channel axis loadings, hover = strongest axes, click = full 32-axis profile, 32-map gallery), **localizability per frame** (5.93 M CH-only points, the s15 measurement itself, no interpolation), **rate of change** (observed s16 raster, alpha fades off-coverage), **local dimension** (kriged from 3,333 h3-r7 hexes + 6 r6 fallback at matched-n rank90@1000 — exploratory s19x, identity-gated against the registered r6 battery) — plus community/archetype mosaics, **per-component isolation** (116 communities and 48 archetypes as individually toggleable point layers with filter/all/none/solo), the 32 shared axes and the 32 *named* ICA components as overlays, click-to-trace |
| **Communities** | The 116 Leiden communities: search/sort, member photo galleries, VLM syntheses, axis profiles, verdict gates, stability, STL grounding |
| **Evidence** | Verdict band, full-data instrument table, the 54→3 threshold-sensitivity chart, stability bars, cross-backbone headline table, STL concordance, provenance |
| **Predict** | Upload a photo → the trained continuous field regresses it to its most likely LOCATIONS: the MDN mixture's top modes (lon/lat, weight, per-mode ±1σ), drawn as ranked markers with sigma rings and auto-fit camera. PLONK-style point prediction; the dense p(location\|image) raster is deliberately disabled until its rendering is properly tooled (server keeps it behind `?field=1`). Community probabilities remain in the API response but are not the UI. Needs the inference server (default checkpoint `phase6_structured`; `BIDIR_CHECKPOINT` overrides) |
| **Documents** | Eight living documents (final analysis, results, handout, WS1 scale & dimensionality, both methods docs, stability, the F1–F11 audit trail) under the framing question |

Kriging is applied **only** where interpolation is the point: the signature
field and the local dimension (**local ordinary kriging**, exponential
variogram, kNN neighborhoods — `prepare_data.py::_krige_fill` — plus a
**distance-adaptive de-facet** (`_adaptive_defacet`): bandwidth grows with
distance-to-data, because kNN-local kriging otherwise reads as tessellation
where supports sit km apart). **The signature plate (Plate I) carries ALL 32
registered axes at once** — no axis is hand-picked (a 3-hand-picked-axes
dominant-pole design was rejected: argmax erased 29 axes and the axes' true
variance shares): each axis field is capture-residualized (within-60 m-cell fixed effects on the s11b nuisance factors + month — geography cannot leak into the betas; axis 1 is ~80% viewing-direction within-place), binned at ~60 m, smoothed to ~500 m (300 m tried, speckles; single-capture cells kriged not trusted; orientation fixed by registered axes — axis 1 → orange, axis 6 CCW, axis 10 light — no landmarks as inputs). The plate legend refers to axes by NUMBER + pole example photographs, never names (names + validation grades live on the axis cards); landmark pins are a verification overlay: farthest-point sample of the pre-registered LABES set.
and a spatial PCA **fit on ~300 m observed blocks** (60 m cells would
over-weight urban road grids) gives the top-3 geographic modes → Oklab
(mode 1 → lightness, modes 2+3 → hue plane), quantile-stretched through the
block-estimated map (a global rank-equalize posterizes over kriged/halo
ties), with **uncertainty-faded chroma+lightness** by distance-to-data so
vivid color always marks measured landscape. The geographic variance
spectrum is nearly flat (~13/11/10%), so the compression is measured and
shown: rendered color distance tracks full 32-axis distance at ρ≈0.62;
exact reads come from the hover top-axes readout, the click-through full
profile, and the per-axis maps. Numbers/pins/loadings live in
`raster_meta.json::signature`. Localizability and rate-of-change are
deliberately NOT kriged: localizability is per-frame points, edges is the
observed raster. `points.bin` is **v3**: trailing u8 channels are dominant
archetype and the per-frame localizability quantile (0 = missing).

**Swiss-border occlusion is a contract on every map payload**: all rasters are
alpha-masked to the official border, and `points.bin`, the manifold geo sample
and the trace/boundary cell grid are filtered to inside-CH at build time
(`prepare_data._ch_geom`; the scrape margin contains cross-border frames that
must never render). Refilter driver: `webapp/_run_ch_refilter.sh` (logs →
`webapp/ch_refilter.log`).

Keyboard: `1`–`6` switch views. Views are hash-routed (`#/atlas?axis=3`,
`#/communities?c=12`, `#/atlas?layer=edges`) and deep-linkable.

## Data preparation

```bash
conda run -n baukultur_vpr python webapp/prepare_data.py     # heavy: grids, rasters, binaries (7.2M-row scans)
conda run -n baukultur_vpr python webapp/prepare_extras.py   # light: photo galleries + evidence extras (cache-only)
```

`prepare_data.py` writes the core payloads (clusters/axes/medoids JSON, field-raster
PNGs, `points.bin`, `manifold.bin`, grid JSONs, docs). `prepare_extras.py` adds
everything photographic and the evidence bundle, **using only the on-disk 10,039-image
archetype cache** (no tar drives needed):

- `community_thumbs/` + `clusters_extra.json` — up to 8 member photos per community,
  ranked by cosine-to-medoid (86/116 covered by the cache)
- `arch_thumbs/` + `archetypes_extra.json` — exemplars per manifold archetype by
  convex-mixture weight
- `axis_thumbs/` + `axes_extra.json` — 8 exemplars per axis pole
- `evidence_extra.json` — threshold-sensitivity sweep + headline numbers
  (transcribed from `FINAL_ANALYSIS.md` §2–§3, marked as such)
- `hero_*.jpg`, `strip/` — story-page backdrops and the filmstrip

Conventions baked into the frontend (verified against correlate signs, pole
syntheses and the rendered rasters): **VLM axis names read "+pole vs −pole"**, and
on every diverging map **warm = + pole, cool = − pole**. Axis 1's positive pole is
*natural wilderness* (NDVI +0.41, remoteness +0.34, light pollution −0.26).

## Remote hosting (Cloudflare Pages + GPU tunnel)

The atlas deploys as a static site; **Predict stays on the local GPU** (the
DINOv3-7B encoder is ~14 GB and GPU-bound — no free host runs it) and reaches
the deployed site through a Cloudflare quick tunnel:

- `_build_dist.sh` — builds `dist/` for static hosting: splits `points.bin`
  into <25 MiB parts (Pages per-file cap; `fetchMaybeChunked` in app.js
  reassembles them, single-file path untouched locally) + `_headers` caching.
- `_deploy_pages.sh` — deploys `dist/` to Cloudflare Pages (free tier; project
  `swiss-landscape-signatures` → https://swiss-landscape-signatures.pages.dev).
  One-time auth: `npx --yes wrangler@3 login` (or CLOUDFLARE_API_TOKEN).
- `_run_predict_tunnel.sh` — starts the inference server if needed, opens a
  `cloudflared` quick tunnel to :8766, and publishes the tunnel URL into the
  deployed `data/remote_config.json`. API resolution order in the app:
  `?api=` param → `data/remote_config.json` → `http://127.0.0.1:8766`.
  Quick-tunnel URLs rotate on every restart — re-run the script after a
  reboot (it re-uploads only the one changed file). Remote Predict works
  while the workstation is on; the atlas itself is always up.

## Dev parameters

- `?api=http://host:8766` — point Predict at a different inference server
- `?static=1` — disable all entrance animation (screenshots, print, embeds)
- `?shift=N` / `?scroll=N` — headless screenshot positioning helpers

Data refresh driver (HR kriged rasters + heroes; `REFRESH_ALL=1` also rebuilds
points.bin + docs.json):

```bash
systemd-run --user --unit=webapp-data-refresh -p ManagedOOMPreference=avoid \
  bash /home/jubooz/landscape_signatures/webapp/_run_data_refresh.sh   # logs → webapp/data_refresh.log
```

Headless screenshots (the GPU may be busy with training jobs — use SwiftShader):

```bash
google-chrome --headless=new --no-sandbox --use-angle=swiftshader --enable-unsafe-swiftshader \
  --window-size=1560,1000 --hide-scrollbars --virtual-time-budget=18000 \
  --screenshot=out.png "http://127.0.0.1:8765/?static=1#/finding"
```

## Gotchas learned the hard way

- `serve.py` must stay **threaded** (`ThreadingMixIn`): browsers hold several
  keep-alive connections and a single-threaded server serializes them — pages stall
  blank.
- deck.gl 9.0.34: a ScatterplotLayer fed **accessor-object data** can silently break
  instanced rendering for a whole OrthographicView deck — feed binary attributes
  (`data: {length, attributes}`) as the manifold layers do.
- The community/archetype raster palette is generated identically in
  `prepare_data._palette_rgb` (Python) and `app.js buildPalette` (JS); change both
  or neither.
