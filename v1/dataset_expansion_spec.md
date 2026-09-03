> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Dataset Expansion Spec — Pattern Grounding + Non-Road Coverage

Status: PLAN (2026-06-15). Not yet implemented. Standalone effort layered on top of the
existing pipeline + bidirectional model; does **not** rewrite either.

## 0. Scope & non-goals

Two goals, separable in implementation:

- **(A) Pattern grounding** — make the bidirectional model *sensitive to texture
  distributions*. Driven by the existing GBIF reference records. Touches the **model + a new
  sidecar only**; leaves the 14-step clustering untouched.
- **(B) Non-road coverage** — expand the visual corpus beyond Mapillary's road/vehicle
  bias with ground-level *scene* imagery from Wikimedia, Flickr (CC), hiking platforms, and
  iNat/GBIF habitat shots.

**Non-goals (carried from project invariants):**
- Not a geolocation product; not a discrete classifier.
- Specimen macros do **not** enter the visual manifold (capture-modality nuisance).
- No DR is promoted; coverage images are a *comparison axis*, not a separate pipeline.
- Leakage contract holds: location-derived features (incl. texture composition) never
  condition the image→location direction.
- Coordinate system EPSG:2056 throughout; full-data, no subsampling for gates.

---

## 1. Existing pattern source — GBIF reference records (PROFILED 2026-06-15)

GBIF Darwin Core Archive (download `0061789-260519110011954`, ~666 MB), profiled directly:

- **290,460 occurrences**, 100% geocoded, 100% in Switzerland (countryCode CH), 100%
  kingdom Plantae. gbifID unique per row (clean join key); 411,999 media items, every
  record has ≥1 image.
- **Coordinate quality is GOOD — the "2 km" is a filter ceiling, not the typical accuracy.**
  `coordinateUncertaintyInMeters` is present for 100% of rows and capped at 2000 m, but the
  distribution is fine: **≤10 m: 40.3% · ≤100 m: 69.6% · ≤1 km: 94.4% · 1–2 km: 5.6%**.
  ⇒ **Revised decision:** grid the texture field at **~250 m–1 km** (not ≥2 km) and
  **carry per-record uncertainty** for weighting/filtering — e.g. a ≤100 m high-res core
  (~202k records) + a ≤1 km broad tier (~274k). Spatial-CV blocks stay generous (≥5–10 km)
  but are no longer dictated by a 2 km floor.
- **Labelomy is strong:** 4,651 pattern / 1,384 groups; **96.9% identified to pattern**
  (rest subspecies/group/family) → well-supported for ordination axes.
- **basisOfRecord: 84.4% HUMAN_OBSERVATION (citizen science) + 15.5% PRESERVED_SPECIMEN
  (herbaria).** ⇒ **effort/accessibility bias is the DOMINANT validity concern** (not
  accuracy): citizen-science sampling clusters near population/trails/roads — correlated
  with Mapillary's own bias. TGB / effort-covariate correction is the real lever (§2.1 #2).
- **Temporal:** 1790–2026 but **83% since 2010, 71% in the 2020s** → filter to recent
  (≥2010 → ~242k) for current-landscape relevance; historical herbarium tail optional.
- **Sources (72 datasets):** iNaturalist Research-grade 54% · Pl@ntNet 19% ·
  Observation.org 10% · Swiss herbaria (UZH+ETH "Z/ZT", BERN, Valais, …) 15%.
- **License (records):** CC-BY-NC-4.0 52% · CC-BY-4.0 46% · CC0 1% — all usable for the
  field; NC matters only for image redistribution (§4E).

**Ingestion gotcha (must encode).** In `occurrence.txt` the **data column order does NOT
match the header row or `meta.xml`** (both are in meta order; the data is a *different
permutation* — e.g. gbifID is the 1st data column, not col 81 where `<id>` claims it;
"license" header position holds a taxonKey). Parse by **content-verified fixed indices**,
never by header name. (`multimedia.txt` IS correctly ordered.) 0-based data indices for THIS
download: gbifID=0, year=9, mediaType=18, datasetKey=37, license=68, basisOfRecord=105,
taxonRank=116, kingdom=121, species=140, decimalLongitude=195,
**coordinateUncertaintyInMeters=202**, decimalLatitude=209, countryCode=123. **Re-verify
indices on any fresh download — the permutation is not guaranteed stable.**

---

## 2. How the pattern data is used (the (A) consumer)

**Three levels of ambition** (decided 2026-06-16: build toward **Level 3**):
- **L1** — texture head on the global scene embedding (§2.2). Supervising `z_img` to
  predict local texture already forces the *visible texture* to shape the signature (the
  gradient routes through the texture pixels — they are the predictive part). This is the
  Phase-0 **probe / stepping stone**.
- **L2** — texture as a named, weighted region channel — subsumed by L3.
- **L3 — cross-modal texture grounding (§2.4, SELECTED):** the 290k reference images become a
  *texture-appearance teacher* so the street scene's visible texture maps into a real
  texture-appearance space. The target architecture; the reference photos' *appearance* flows into
  the signature, never as manifold rows.

L1's three artifacts (mirroring existing repo patterns):

### 2.1 Texture-field sidecar
New standalone module (checkpoint-driven, resumable, skippable, **not** in
`run_pipeline.STEPS`), e.g. `graph_pipeline/floristic_field.py`:
- Outputs `outputs/floristic/floristic_field.parquet` (per-cell) and
  `outputs/floristic/floristic_enriched.parquet` (per-image, positionally aligned by
  `global_index`, like `labes_enriched.parquet`; cells with too little data → the
  index-0 "missing" bucket convention).

Build steps:
1. **Labelomy normalization** — harmonize to GBIF/Info Texture backbone, resolve synonyms,
   restrict to vascular texture, drop cultivated/casual, choose rank (pattern, group
   fallback for sparse labels).
2. **Presence-only / effort bias (validity-critical).** Occurrence effort bias *partly
   correlates with road/trail access* — i.e. with Mapillary's own bias — so without
   correction the head can learn recorder effort, not texture. Apply **target-group
   background** (total reference-recording effort as background), spatial thinning of
   hotspots, and carry a per-cell **effort covariate**.
3. **Site×pattern matrix** on the ≥2 km grid, abundance (or presence), effort-weighted.
4. **Reduce to continuous targets (primary):** Hellinger+PCA / CA / DCA / NMDS(Bray–Curtis)
   → **4–8 texture-gradient axes** (continuous fits the project's continuum framing far
   better than discrete classes). Secondary targets: BAFU **6 biogeographic-region** soft
   assignments, richness, a few indicator-pattern presences (interpretable).
5. **Field self-validation:** Moran's I on axes, maps, sanity-check axis-1 ↔ alpine/
   elevation gradient. Apply the same indicator-quality scrutiny as LABES.

### 2.2 `TextureHead` (model side)
- `TextureHead` in `bidirectional_model/model.py`: small MLP from **`z_img` only** →
  k texture axes (regression) + optional region logits. Reads `z_img` only ⇒
  leakage-safe; texture targets are supervision, never input (document next to LABES in
  the §6.4 leakage contract).
- `texture_loss` in `loss.py`: masked Huber / Gaussian-NLL on axes (mask missing cells)
  + CE on region. Wire into `JointLoss` via `--texture-weight`, **default 0 ⇒ backbone
  byte-identical** (same gating discipline as the coassoc/stability heads).
- Optional second lever: `texture_soft_target` in the contrastive loss — Bray–Curtis
  composition similarity → B×B soft target (like the geo-Gaussian / co-association SupCon),
  within-batch only, never N×N.
- Inference: `image_to_texture`, `location_expected_composition` in `inference.py`.
  Smoke tests (weight-0 invariance, shapes, masking) in `bidirectional_model/tests/`.

### 2.3 Pattern-vs-interpolation probe — GO/NO-GO **before training**
`bidirectional_model/eval_texture.py`, the texture analog of the §6.3 landscape-vs-
coverage gate. Pre-register thresholds in `config/texture_preregistration.yaml`.
- **Claim under test:** does the image add texture skill *beyond geography*?
- **Baselines:** (i) location-only spatial interpolation (kriging/IDW of the axes);
  (ii) effort-only (sampling density). Must beat both.
- **Treatment:** non-parametric first — kNN in `z_img` space, average neighbors' axes;
  **runs on the existing phase-2 checkpoint with no training** (exactly how `eval_field.py`
  got its go/no-go). Then the trained head.
- **Spatial block CV** with ≥5–10 km blocks (per §1). Report image vs interpolation vs
  effort vs combined (marginal lift of image).
- **GO criterion:** image significantly beats interpolation on held-out blocks. If not:
  texture signal is just geography — keep it as validation, don't headline the head.

### 2.4 Cross-modal texture grounding — the target architecture (Level 3, SELECTED 2026-06-16)

Goal: the *visible texture* in each street-level frame contributes to the location
signature, **grounded in real texture appearance** — not via a coordinate-joined token. The
290k GBIF reference images are a **texture-appearance teacher**, never manifold rows. Lives entirely
in the bidirectional-model layer + new sidecars; the canonical raw street-scene manifold is
untouched (the texture encoder is a separate teacher artifact, NOT a promoted representation).

Four artifacts:

(a) **Texture-appearance space + pattern prototypes** — `bidirectional_model/texture_encoder.py`.
    Embed the 290k reference images with the canonical DINOv3 backbone (same family as the street
    patch tokens ⇒ comparable), train a supervised-metric head (SupCon / proxy-anchor / ArcFace)
    on the GBIF pattern labels → a space where distance ≈ texture-visual similarity. Emit
    per-label prototypes at **adaptive granularity** (pattern where ≥N images, else group /
    functional group). Optionally fold in iNat **habitat-scale** shots (§4E) so prototypes are
    multi-scale and bridge the macro→scene gap. Output:
    `outputs/flora/species_prototypes.parquet` + projection weights. **Frozen teacher.**

(b) **Texture channel in street frames** — reuse the Stage-B patch-grounding infra (patch
    tokens + region attention) to select **vegetated patches** per Mapillary frame (texture
    linear-probe on DINOv3 patch tokens, or ADE20K-texture classes), pooled into a per-image
    **texture descriptor** + a texture-fraction scalar (urban frames → low fraction →
    naturally down-weighted). Output `outputs/flora/texture_descriptor` (aligned by `global_index`).

(c) **Local composition target** — the §2.1 texture field, emitted as an **effort-corrected
    soft distribution over the (a) prototypes** per ~250 m–1 km cell. Supervision only
    (location-derived ⇒ target, never an input to image→location).

(d) **`TextureGroundingHead` + loss** (bidirectional model) — projects the street texture
    descriptor (image-derived, from `z_img` / texture patches) into the prototype space, scores
    against prototypes → predicted composition. Loss = **prototype-soft multi-label** (soft-CE /
    NLL against the local composition; the prototype geometry makes a near-miss to a visually/
    categorically similar label cheap — *this is what a flat label can't do*). The head's
    representation fuses into the joint signature so the **texture channel drives the
    signature**; its gradient flows back into `z_img`. Gated by `--texture-ground-weight`
    (default 0 ⇒ backbone byte-identical). Leakage-safe (image-derived input, location-derived
    target).

**Why this is "visible texture contributes," not a label:** (a) defines the *output geometry*
from real texture appearance; (c) says *which* texture should light up at each location; (d) makes
the *street texture appearance* learn to map into that geometry.

**Central design risk — the macro↔street domain gap.** A *Gentiana* close-up and an alpine
meadow containing it share almost no pixels. By design: (1) align at the **composition /
distribution** level via a learned projection — never force pixel-level street-texture ≈
macro-prototype equality; (2) use iNat **habitat-scale** shots as an intermediate-scale bridge
in (a); (3) grounding resolves to **texture-type / composition**, not per-frame pattern ID
(street view physically cannot see pattern — accepted ceiling).

**Go/no-go (extends §2.3):** the texture-grounded texture channel must beat BOTH (i) geography
(spatial interpolation) AND (ii) a **flat-label** baseline (same head, prototype geometry
removed) — else the appearance grounding adds nothing over a plain classifier. Plus a
texture-region vs whole-scene ablation. Spatial-block CV (≥5–10 km).

---

## 3. Shared ingestion contract (all visual coverage sources)

Applies identically to Wikimedia, Flickr, hiking, iNat/GBIF habitat shots.

1. **Swiss filter** — reproject WGS84→EPSG:2056, point-in-polygon on swissBOUNDARIES3D,
   drop (0,0)/null/low-precision geotags.
2. **Content triage BEFORE extraction.** The corpus fills Mapillary's *vehicle/dashcam* gap,
   which is BOTH off-road nature AND **pedestrian/car-free built environments** (old-town
   squares, alleys, village cores). So the keep/drop axis is **outdoor place-view vs
   non-scene**, NOT landscape-vs-built: **KEEP** any ground-level outdoor scene — natural
   landscape *or* settlement/streetscape; **DROP** only non-place content — indoor
   (interiors, ice caves/palaces, museum exhibits, station interiors), object/subject
   close-ups (statue, plaque, clock, sign, coat of arms, emblem, logo), reproductions/
   documents (paintings, maps, diagrams, advertising), and aerial/satellite. Lightweight
   classifier (DINOv3 probe / Places365 / CLIP zero-shot); category keywords are only a cheap
   recall pre-pass (can't separate church-exterior from church-interior) — the **visual
   classifier is the real arbiter**.
3. **Dedup** — perceptual-hash / embedding near-dup vs existing Mapillary and within-source;
   per-user/day burst dedup; cross-source dedup (Flickr↔YFCC, iNat↔existing 250k).
4. **Extraction — identical native path for all three backbones** (7B-4096 / vith-1280 /
   vjepa-1664) via the existing `scripts/archive_ingestion/` extractors. Each kept image
   gets the `embedding_file`/`sample_key`/`image_type` contract + a new `source` column.
5. **Manifest / alignment** — add rows to (a new variant of) the manifest, rebuild the
   cross-variant alignment rowmap (F8) and `META_ALIGNMENT_REPAIRED` markers, rebuild all
   location-derived sidecars for the new rows.
6. **Bias control — `source` as a modeled covariate** in s11b nuisance control and the
   bidirectional model's covariates. These sources swap road-bias for *framing*-bias
   (people shoot the scenic); a "source" axis must not masquerade as a landscape signature.
7. **Licensing/attribution** — persist license + attribution per image (registrations/
   licenses confirmed available 2026-06-15).

**Manifest strategy (recommended):** keep coverage images in an **expanded manifest
variant** (flagged by `source`), separate from the canonical 7,215,142-row Mapillary
manifest, so:
- canonical results are not disturbed and remain reproducible;
- the expansion becomes its own *comparison axis* (with/without coverage), like backbones;
- you can ablate the continuum/signature findings on Mapillary-only vs expanded corpus.

---

## 4. Per-dataset specs

Mini-template: Purpose · Access · Swiss yield · License · Domain/triage · Pitfalls.

### 4A. GBIF / iNaturalist occurrence records  *(pattern grounding — §2)*
- **Purpose:** texture field for (A); not a visual source.
- **Access:** GBIF occurrence **download** (citable DOI — reproducibility) filtered
  country=CH + has-coordinate; existing 250k already in hand. iNat reachable via GBIF or
  place_id=Switzerland.
- **Yield:** 250k in hand; expandable across all reference labels.
- **License:** confirmed available.
- **Domain/triage:** records only (coord + label + uncertainty + effort).
- **Pitfalls:** 2 km uncertainty ceiling (§1); presence-only effort bias (§2.1).

### 4B. Wikimedia Commons geolocated  *(top coverage pick)*
- **Purpose:** broad CH landscape/village/nature coverage, cleanest licensing.
- **Access:** WCQS / `geo_tags` table, or Wikidata WDQS (P625 coordinate + P18 image), or
  category "Media with locations in Switzerland"; bulk via Commons dumps.
- **Swiss yield:** ~50k–200k after triage.
- **License:** predominantly CC-BY / CC-BY-SA / PD; retain attribution.
- **Domain/triage:** strong built + nature; heritage/architecture-biased; filter scanned/
  historical by date/media type; triage to outdoor scenes.
- **Pitfalls:** heterogeneous resolution, indoor museum shots.

### 4C. Hiking-platform geotagged (Wikiloc / Komoot / Outdooractive / SchweizMobil / hikr.org)
- **Purpose:** the **gold** off-road/alpine/forest source — exactly Mapillary's blind spot.
- **Access:** official APIs where they exist (Wikiloc; SchweizMobil is the Swiss-official
  one). Honor each platform's API terms; user confirms necessary registrations/licenses.
- **Swiss yield:** potentially very large (CH is hiking-dense); access/API-rate bound.
- **License:** per-platform; user-confirmed available.
- **Domain/triage:** highest coverage value; triage to landscape scenes (filter selfies/
  summit-sign/gear closeups).
- **Pitfalls:** API rate limits/pagination caps; per-track burst dedup; geotag = waypoint
  vs photo location mismatch.

### 4D. Flickr live geo-search (CC-filtered)
- **Purpose:** tourist-viewpoint/trail coverage; complements road bias; no link-rot
  (vs frozen YFCC100M).
- **Access:** `flickr.photos.search` with CH bbox, `has_geo=1`, CC/PD `license` ids,
  `accuracy` filter; **tile the bbox + date-window** queries to beat the ~4k-per-query cap;
  fetch large/original.
- **Swiss yield:** tens of thousands–~100k CC-geotagged.
- **License:** restrict to CC-BY/BY-SA/CC0/PD ids; retain attribution.
- **Domain/triage:** heavy non-landscape (food/people/indoor) → strong triage + accuracy
  filter (≥ street level).
- **Pitfalls:** rate limits; YFCC overlap dedup; geotag accuracy variance.

### 4E. iNaturalist / GBIF multimedia — habitat shots  *(the bridge)*
- **Purpose:** the *context/habitat* (non-macro) photos attached to observations → coverage;
  the **same observations' records** feed the texture field (§2.1). One source, both goals.
- **Access — already in hand:** the existing archive's `multimedia.txt` is the fetch list
  (411,999 image URLs, ~99.9% JPEG). No new metadata pull needed. Host breakdown:
  iNaturalist S3 253k · Pl@ntNet 66k · Observation.org 41k · **Swiss herbarium scans ~44k**
  (digitalis.uzh.ch / iiif.ub.unibe.ch / vallesiana.ch / jacq / symbiota).
- **Domain/triage:** **exclude the ~44k herbarium scans and the 45k PRESERVED_SPECIMEN
  rows outright** (specimen sheets, not landscape); Pl@ntNet is mostly macros; the realistic
  habitat-shot yield is the *scene* subset of iNaturalist/Observation.org after the
  macro-vs-scene triage classifier (§3 #2) — expect tens of thousands usable.
- **License (media):** mixed CC-BY / CC-BY-SA / CC0 + ~44k blank; NC/SA attribution must be
  carried per image; academic use typically OK.
- **Pitfalls:** macro dominance; per-observation burst dedup (1–40 images per record).

---

## 5. Phased rollout

- **Phase 0 (cheap, no new images, no training):** inspect existing GBIF records *(done
  2026-06-15, §1)* → build the ~250 m–1 km texture field → run the non-parametric
  pattern-vs-interpolation probe
  (§2.3) on the existing phase-2 checkpoint. **Gate:** GO ⇒ proceed to Phase 1.
- **Phase 1 (model, L1):** implement `TextureHead` + `texture_loss` (default-off), retrain
  bidirectional model with `--texture-weight`; validate the trained head beats
  interpolation on held-out spatial blocks.
- **Phase 1b (model, L3 — the target):** (i) `texture_encoder.py` → pattern prototypes
  (light: embed 290k reference images + train metric head); (ii) texture channel over the 7.2M
  via the Stage-B patch infra (heavier — reuse, don't rebuild); (iii) recast the §2.1 field as
  a prototype-weighted composition target; (iv) `TextureGroundingHead` + loss, retrain with
  `--texture-ground-weight`; (v) go/no-go must beat geography AND the flat-label baseline.
- **Phase 2 (visual ingestion):** build the content-triage classifier; ingest in license
  order — **Wikimedia → Flickr-CC → iNat habitat → hiking** (hiking last, API/terms
  permitting). Extract all 3 backbones; build the expanded manifest variant; rebuild
  alignment + sidecars.
- **Phase 3 (re-validation):** re-run gates with `source` covariate; confirm the continuum /
  candidate-signature findings hold on the expanded corpus (Mapillary-only vs expanded
  ablation); verify `source` is not a dominant axis (s11b, s07e/s07g).

Heavy compute (extraction across 3 backbones, manifest/alignment/sidecar rebuild,
re-running gates) requires explicit OK before launch and respects GPU-lane discipline
(sequential driver, not parallel self-healing lanes).

---

## 6. Risks / open questions

- **Macro↔street domain gap (L3's central risk)** — mitigated by composition-level alignment +
  habitat-scale bridge + texture-type (not pattern) grounding (§2.4); still the make-or-break.
- **Texture encoder is a separate teacher artifact** — must stay OUT of the canonical raw manifold
  (no DR/representation is ever promoted); it lives in the bidirectional-model layer only.
- **Texture-segmentation errors** and **rare-label prototypes** (adaptive pattern→group
  collapse) degrade the grounding target — validate prototype quality before training.
- **Corpus expansion re-triggers full recompute** (N changes ⇒ everything downstream) —
  mitigated by the separate expanded-manifest variant + ablation framing.
- **Content-triage false negatives** would pollute the manifold with specimen/indoor shots.
- **Effort-bias double counting** — GBIF effort bias is correlated with Mapillary road bias;
  the TGB/effort-covariate correction must be validated, not assumed.
- **Hiking-platform terms/API** are the least open; confirm per-platform before relying on
  it; otherwise Wikimedia+Flickr+iNat carry the coverage goal.

## 7. Stage-0 coverage-gap results (2026-06-16)

Built by `graph_pipeline/coverage_gap.py` (CPU, standalone) → `outputs/coverage_gap/`
(`gap_report.md` + strata CSVs + `grid_2km_counts.parquet`). On the 7.2M frames:

- **Coverage is broad but shallow:** 9,357 occupied 2 km cells (~90% of CH land cells
  touched), and 7.2M frames collapse to **1.86M distinct (E,N) locations** — the bias is
  *roadside-only sampling within every cell*, NOT missing regions ⇒ **target by terrain
  stratum**, not empty map areas.
- **Cleanest gaps (harvest priorities):** elevation — only **5.25% > 1500 m, 1.56% > 2000 m**
  (CH is heavily alpine); slope — **3.9% on > 30°**; glaciers 0.08%, wetlands 1.1%; off-road
  **~16% beyond 100 m** of the mapped road network. Plus the **15 least-covered STL types**
  (Dolomite / high-mountain / rock-steppe / Jura-plateau / Südalpen-forest / moor / floodplain)
  in `strata_stl.csv`.
- **Caveats:** `landcover_class` over-assigns forest (nearest-feature artifact); the road
  bimodality reflects a major-road layer (off-road tail is partly trail capture); true
  area-normalised images-per-km² bias is **v2** (needs a CH land reference grid).

⇒ **Wikimedia harvest = gap-targeted** to alpine/subalpine, steep, glacier/rock, wetland/moor/
floodplain, forest-interior, the rare STL types, **and pedestrian/car-free settlement cores**
(old towns, squares, alleys — also missed by vehicle capture). Harvested candidates are gap-scored by
re-running the geodata/STL enrichment on the (small) candidate set. Commons geosearch API
confirmed reachable from this environment.
