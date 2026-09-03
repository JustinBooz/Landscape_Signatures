# Flickr / Commons / GBIF ingestion — scoping, design, and v2 integration

**Status (2026-07-19): BUILT + SMOKE-TESTED ON REAL DATA; full metadata harvest RUNNING.**
Additive to the v2 campaign; nothing here edits a running script or touches the website.
Verified on real data: both metadata harvests (selftest + live production + `--finalize`
parquet/summary); the pack lane's real download + QC accept/reject/downscale (all branches) +
multi-shard rollover + resume-skip + validation of produced shards against the REAL
`build_corrected_manifest`. **NOT yet proven: end-to-end embedding EXTRACTION of a Flickr shard**
(extract_*.py `--expansion` → manifest → reconcile) — the manifest side is contract-validated,
but the extractor side is blocked on the 7B `--expansion` port (pending campaign task) and is
post-campaign. No independent audit (build-to-contract + self/smoke-test only). Pixel download +
extraction are deliberately deferred until v2 concludes and disk frees.

Three external open-image sources, in **two distinct roles**:

| Source | Role | What it becomes |
|---|---|---|
| **Flickr** | **scene rows** | a badged `flickr` source lane in the v2 crop manifest |
| **Wikimedia Commons** | **scene rows** | a badged `commons` source lane (near-clone of Flickr lane) |
| **GBIF** | **flora teacher (labels only)** | species-at-location supervision for the flora subspace — never a crop row |

---

## 1. Exact counts — FINAL harvested (2026-07-20; pre-harvest estimates struck through)

| Source | Count | License reality |
|---|---|---|
| **Flickr** | **3,711,014** deduped geotagged (harvest COMPLETE 2026-07-20; ~~est ~0.9M~~ — the quadtree tiler recovered ~4× the approximate geo `total`). All 20 tourist/local columns present. | ~80% All-Rights-Reserved (usable for embeddings; not for public display). Open subset ≈ CC-BY/BA/CC0/PD-Mark. |
| **Commons** | **HARVEST COMPLETE 2026-07-23: 569,214** geotagged files in the CH bbox → **~271,558 inside the CH border** (47.7%; rest = FR/IT/DE spillover, dropped at pack time). **~9× the old "~28–30k" estimate** (that counter didn't recurse the 500-cap). Almost all real photos — **535,424 JPEG + 17,468 TIFF + 16,219 PNG; only 80 SVG** (the maps/scans worry was unfounded — non-primary-geotagged). Usable outdoor count after the mandatory semantic gate: TBD (~150–250k CH, drops indoor/portrait/food/artwork). | CC BY-SA 3.0/4.0 · CC BY · PD/CC0. |
| **GBIF** | **340,611** CH Plantae HUMAN_OBSERVATION field photos (harvest COMPLETE 2026-07-20; **3,679 distinct species**; all carry media_url) | CC-BY-NC 203,228 · CC-BY 125,250 · CC0 12,133. |

**License consequence.** For the **tourists/locals analysis and for embeddings, ALL licenses
are usable** (research use; you derive signals, you don't redistribute pixels). Only *public
display* on the website is gated.

**Real-data structural note (2026-07-20 smoke of `flickr_even_sample.py` on the full 3.71M):**
3,711,014 → **3,639,298** survive the metadata gate (coarse_geo 13 · too_small 71,703 · bad_aspect
18,720) — BUT **46% (1.66M) lack `width_o/height_o`** (Flickr only returns o_dims when the original
is public), so their resolution is un-screenable pre-download and fetch_pack gates them at the 518
check. Consequence: the §4(B) subset must raise `--overprovision` (or accept a larger post-download
drop) — the sampler warns loudly and reports the fraction. 45 s wall for the whole 3.71M pass.

---

## 2. What was built (all in `scripts/archive_ingestion/`)

### `flickr_even_sample.py` — the §4(B) even-sampled subset builder (NEW 2026-07-20)
- CPU-only, deterministic, no network/GPU. Reads `photos.parquet` + the **v2 manifest** (for the
  road-density inverse weighting) → emits `flickr_subset.parquet` (identical Flickr schema +
  `h3_cell/road_count/cell_weight/is_offroad/sample_round` diagnostics) that `flickr_fetch_pack.py
  --in` consumes directly (no fetch-pack edit, no schema drift).
- **H3 cap ∝ 1/(1+existing-corpus density)** (water-filling to `--target-n`, capped per cell) so
  Flickr fills off-road gaps; **owner round-robin** within a cell kills single-account hotspot
  bursts; structural quality gate (geo present, real `datetaken`, orig short-edge ≥ 518, aspect
  ≤ 2.8, geo-accuracy floor). **1.3× over-provision** absorbs the post-extraction semantic drop.
  **No aesthetic/NIMA score** (would re-inject gaze bias). `--manifest` optional (pre-finalization
  → uniform weights + warn). **Selftest PASS** (drops bad rows, schema preserved, 400-photo hotspot
  crushed to <30, off-road >80%, owner-cap ≤5, deterministic). The **semantic outdoor-scene gate is
  a SEPARATE post-extraction pass** (`qc_archetype_images`, needs embeddings) — not in this script.
- **Adversarial review (2026-07-20, 4-lens workflow → verify each finding; 8 confirmed, all fixed):**
  (i) `road_density` projected to `lat/lon/source` (was `columns=None` → would pull the full 7.2M×23
  manifest into RAM → OOM risk on this box); (ii) default `--min-accuracy` raised 6→**12** (region-level
  geo mis-bins the H3-r7 cells / off-road weighting; now tracks `--h3-res`, with a mismatch NOTE);
  (iii) resolution gate now checks the **PREDICTED fetched short edge** (fetch_pack pulls url_l =
  1024-longest first, so tall frames the naive gate passed were rejected at download — over-provision
  now honest); (iv) `dims_unknown` counted + a loud WARNING when a high fraction lacks `width_o/height_o`
  (the pre-filter is a no-op for them); (v) `photo_id` coerced to str once (int-typed columns silently
  broke best-res ordering); (vi) clean SystemExit on empty allocation. All re-verified by selftest + a
  null-dims/int-id smoke.

### `flickr_harvest.py` — maximal-recall metadata harvest
- **Defeats Flickr's ~4000-results-per-query wall** by recursive **bbox-quadtree → upload-date
  bisection** tiling until every leaf query is < 3500, then pages it fully. Validated: a single
  0.05° alpine cell reported 7,969 (>wall) and the tiler recovered 7,157+ unique from it.
- Captures per photo exactly the **tourist/local fields**: `owner` (stable NSID), `ownername`,
  `datetaken`, `dateupload`, `accuracy`, lat/lon, license, title, tags, views, image URLs.
- Durable append-only `photos.jsonl` + resumable `cells_done.txt`; dedup by photo id across
  restarts; ~1 req/s throttle (Flickr's 3600/hr ceiling); key read from `Flickr_secret.md`,
  **never printed** (errors sanitized because a urllib exception echoes the key-bearing URL).
- Run: `--selftest` (1 call), full CH harvest (resumable), `--finalize` (jsonl→deduped parquet).
- **Nothing is silently dropped**: a leaf that can't resolve even at the floor is logged LOUD
  with its residual count.

### `flickr_fetch_pack.py` — download + QC + pack into v2 crop shards
- Reads `photos.parquet` → downloads JPEG (large→medium→original) → EXIF-orients → QC-gates →
  downscales (shortest edge ~800, ≥518) → packs into
  `v2_data/corrected_crops/flickr/native/corrected-flickr-NNNNNN.tar`, each photo as
  `<id>.img.jpg` + `<id>.meta.json`. Crash-safe `.part`+atomic-rename; resumable `packed_ids.txt`.
- **QC**: Flickr `content_type=1` already restricts to photographs, so structural QC suffices —
  reject shortest-edge < 518, aspect ratio > 2.8 (panoramas/banners), decode failures. (A
  semantic outdoor-scene gate via embedding-space `qc_archetype_images` is the recommended
  downstream belt-and-suspenders pass; documented, not required.)
- **`--selftest` is offline and validates a produced shard against the REAL
  `build_corrected_manifest`** (`source_dataset_of` → `corrected-flickr`, `_meta_fields` accepts
  every row, `image_uid`s unique+deterministic). This is the proof of clean integration.

### `gbif_flora_harvest.py` — flora teacher (labels, not rows)
- Partitions by **(year, month)** to beat GBIF's 100k offset wall (every CH monthly plant slice
  is well under it — July 2023 = 10,069). Filters `country=CH`, `mediaType=StillImage`,
  `basisOfRecord=HUMAN_OBSERVATION` (drops the ~818k specimen scans), `kingdom=Plantae`.
- Captures species/genus/family + taxonKey, lat/lon + coordinateUncertainty, eventDate, license,
  datasetKey, and the media image URL. Resumable by slice. No GBIF account needed. (For the full
  multi-million Download API path — async DwC-A, needs a free GBIF account — see §7.)

---

## 3. The v2 integration seam (verified, not guessed)

Flickr/Commons scene rows plug into the existing pipeline through the **documented crop-lane
contract**, confirmed by reading `reproject_fix.py`, `extract_7b_embeddings.py`, and
`build_corrected_manifest.py`:

- **Crop dir / tar name**: `corrected_crops/<source>/native/corrected-<source>-NNNNNN.tar`.
  `source_dataset_of` auto-detects the source from the tar basename → `corrected-flickr`. No
  registry edit needed for detection.
- **Per-sample members**: `<key>.img.jpg` + `<key>.meta.json` (webdataset grouping). Single-frame
  `image_type = "img"` — the same path as `mapillary_expansion` (`decode_sample_single`).
- **`image_uid`** from `reproject_fix.image_uid(provider, pano_id, suffix, image_type, fov,
  crop_version)` — imported, not re-implemented, so it can never drift. For Flickr:
  `image_uid("flickr", photo_id, "", "img", "native", crop_version=0)`.
- **`crop_version = 0`** = "native full-frame, EXIF-oriented, no reprojection / no lens
  correction". The extractor's `adaptive_transform` resizes shortest-edge→518 then **center-crops
  (never squashes)** → no aspect distortion is possible.
- **meta.json** carries the v2 identity payload (`provider`, `pano_id`, `suffix`, `crop_version`,
  `image_uid`, `license`, `lat`, `lon`, `capture_date`, `is_ugc`, `fov_variant`) **plus** the
  `flickr_*` tourist/local provenance extras (the manifest ignores unknown keys; they survive
  into the sidecars for downstream analysis).

### The ONE required live edit at integration time (deferred — do NOT apply while campaign runs)
```python
# build_corrected_manifest.py  (and the extractor's provider allow-list, if separate)
CROP_VERSION_EXPECTED["flickr"]  = {0, 3}
CROP_VERSION_EXPECTED["commons"] = {0, 3}
```
That's it — everything else is data. `--selftest` simulates this edit in-memory and proves the
shard passes.

### Extraction command (post-campaign)
```bash
# needs the 7B single-frame/expansion mode — the SAME port the finalizer already gates on;
# AIM + V-JEPA2 already carry it.
extract_7b_embeddings.py  --v2 --expansion --shard-dir .../corrected_crops/flickr/native
extract_aim_embeddings.py --v2 --expansion --shard-dir .../corrected_crops/flickr/native
extract_vjepa2_embeddings.py --v2 --expansion --shard-dir .../corrected_crops/flickr/native
```
Then `build_corrected_manifest.py` picks the rows up automatically, and they enter the
cross-variant rowmap + `v2_reconcile.py` like every other lane.

---

## 4. Two-way use of Flickr (USER DECISION 2026-07-20 — supersedes the "comparison stratum only" framing)

**Why fold Flickr into the main dataset at all:** road-based photography (Mapillary/Google/Apple)
structurally *cannot see* the places Flickr captures — alpine trails, summits, forest interiors,
lakeshores-from-the-water, viewpoints, gorges. That off-road reach is coverage the corpus is
otherwise blind to (the same argument that motivated the Mapillary off-road census). So Flickr is
**promoted from a held-out comparison stratum to a first-class source lane** in the main v2 corpus.
The one hazard — Flickr is *aesthetically* sampled (people photograph the photogenic; Zermatt +
Interlaken would swamp a naive merge) — is defeated at the SAMPLING stage, not by down-weighting
after the fact. Hence two distinct uses of the harvest:

**(A) Tourists/locals test — ALL / most of the ~2.8M harvest.** Density is a *signal* here, not a
contaminant (the classification keys on `owner`+`datetaken`, §5), so use the full metadata frame.
The classification itself needs **no pixels**; only the signature-link step (§5.3) needs
embeddings, and those come from the (B) subset (extended per §5 if a region/type cell is thin).

**(B) Main-dataset fold-in — an EVENLY-SAMPLED, quality-gated, off-road-weighted SUBSET.** The
subset is chosen to *add coverage without importing gaze bias*:

- **Even spatial sampling, inverse to existing road-frame density.** Grid CH by H3 (reuse the
  r6/r7 units the pipeline already uses). Per cell, cap the Flickr take, and set the cap *high where
  road frames are sparse/absent, low where the road corpus already saturates* — so Flickr fills the
  off-road gaps and cannot pile onto already-covered towns. This is the frame-vs-location /
  off-road-census weighting applied *before* download, so it also shrinks the pixel pull.
- **Owner/time diversity within a cell.** Spread the per-cell take across distinct `owner`s and
  dates so one tourist's 50-shot burst of the Matterhorn can't fill a cell — kills the hotspot
  effect at its source.
- **"Quality" = technical validity + genuine outdoor SCENE, NOT aesthetic.** Structural gate
  (shortest edge ≥ 518, aspect ≤ 2.8, decode/EXIF-orient — already built) **plus a now-REQUIRED
  semantic gate** (embedding-space `qc_archetype_images` outdoor-scene / artifact pass) to drop
  indoor shots, faces, food, documents, memes, night-flash. **Deliberately no NIMA/aesthetic
  score** — curating for "beautiful" would re-inject exactly the gaze bias the even-sampling
  removes. High-res + sharp + outdoors, full stop.
- **License is NOT an inclusion gate.** All licenses are usable for embeddings (you derive signals,
  you don't redistribute pixels); license only gates *public webapp display* (§1). So the subset
  draws from all 2.8M; the CC/PD flag rides along for the display layer.

**The robustness guardrail is PRESERVED, not dropped.** Folding in ≠ laundering the gaze bias:
- `source ∈ {flickr, commons}` stays a propagated categorical and a **nuisance covariate to
  residualize** (phase-6 source-adversary contract); tourist/local labels + geo remain analysis
  targets, never image→location conditioning inputs (leakage contract unchanged).
- Every gate/clustering runs **both ways — road-corpus-only vs +Flickr** — so "does the finding
  depend on the Flickr rows?" is always answerable. The robust claim is still *structure persisting
  across Mapillary + Flickr*; structure appearing **only** in Flickr rows is flagged a gaze
  artifact, exactly as before. Default corpus now includes the (B) subset; the split stays for audit.

**Open parameters (tunable at execution, deferred — recommended defaults):** per-cell cap curve
(default: cap ∝ 1/√(road-frame density), floored so empty-road cells still admit a handful);
target subset N (**default ~250–400k** — enough to matter against ~17M, small enough to stay evenly
sampled and cheap: ~40–75 GB pixels vs the full 2.8M's ~420 GB); the exact quality thresholds
(inherit the structural gate; calibrate the semantic gate's precision on a montage first, per the
QC-samples lesson). These are recorded as defaults, not locked — revisit at the post-validation
download.

---

## 5. Downstream: your tourists-vs-locals recreation

The Fischer / Crandall method keys on **photographer identity + time**, all captured by the
harvest (`owner`, `datetaken`, `dateupload`, geo):

1. **Within-CH span rule (no extra scraping).** For each `owner`, compute the time span and
   spatial spread of their CH photos. Long span + repeated visits to an area ⇒ **local**; a
   single short visit (all photos within ~a few days) ⇒ **tourist**. Classic threshold ≈ photos
   in an area spanning > ~1 month ⇒ local.
2. **Home-city inference (optional second pass).** For a sharper local/tourist split, query each
   contributing `owner`'s *global* photo timeline (a per-user `flickr.people.getPublicPhotos`
   pass) to locate their home region; a CH photo is "tourist" if the user is a local of a
   different city. This is a large secondary scrape (one lane per user) — documented here as the
   escalation, deliberately NOT part of the harvest.
3. **Signature link.** Join tourist/local labels to the `flickr` embedding rows and ask whether
   the visual-signature distribution of tourist-taken vs local-taken imagery differs by
   region/STL type — a genuinely new axis your Mapillary corpus can't provide.

The harvest output is analysis-ready: 100% of validated rows carry `owner`+`datetaken`+geo.

**Two sampling objectives, one corpus (note 2026-07-20).** The (B) main-dataset subset (§4) is
sampled *even in space, off-road-weighted*; the signature-link test (step 3) wants coverage *even
in tourist/local × region*. These mostly overlap, but a scenic cell can be all-tourist. So: build
the (B) subset first, then **top up** any region×type cell that is thin in either the tourist or
the local arm with a small targeted embed — the classification (steps 1–2) already spans all 2.8M,
so the labels exist; only a few extra pixels are ever needed. Don't let the top-up reintroduce
hotspot density: cap it per cell like (B).

---

## 6. Cost, disk, and recommended sequencing

- **Harvest metadata NOW — safe.** Network-only, no disk pressure, no campaign interference.
  Flickr full-CH (running): **2.87M+ photos kept** (the quadtree tiler far exceeds the ~0.9M the
  doc first estimated — Flickr's geo `total` undercounts), ~15k API calls, ~2 GB jsonl → deduped
  parquet at `--finalize`. GBIF flora ✅ done (340,611 rows).
- **Defer pixel download + extraction until v2 concludes.** Final volumes (2026-07-20, §4): the full
  **3.71M** full-frame pull is **~560 GB**, but the even-sampled off-road-weighted main-dataset SUBSET
  is only **~40–75 GB** (~250–400k photos) — even-sampling *is* the disk fix, not just the bias fix.
  Extraction also waits on the shared GPU + the 7B single-frame port (now landed). The full metadata
  frame still feeds tourists/locals with no pixel cost.
- Suggested order: (a) harvests now → inspect the real catalogues [in flight]; (b) **post-VALIDATION**
  (with v1 purge + JXL archival, when disk + GPU free): apply the one `CROP_VERSION_EXPECTED` edit,
  build the even-sampled subset id-list (H3 × road-density × owner/time diversity + quality gate),
  `flickr_fetch_pack.py` that list, extract 3 backbones via `--expansion`, manifest + rowmap +
  reconcile; (c) tourists/locals layer over the full frame + the subset embeddings.

---

## 7. Commons scene lane — BUILT + RUNNING (2026-07-22, user go)

`scripts/archive_ingestion/commons_harvest.py` — the near-clone of `flickr_harvest.py`: **grid-seeded**
recursive bbox-quadtree over the CH bbox (465 ~0.15° cells; the whole-CH bbox is rejected by
geosearch's max-`gsbbox` size, so it must seed from a grid like `commons_geo_count.py` — this was the
launch-day fix), `list=geosearch` namespace 6 + batched `imageinfo` (url|mime|size|extmetadata).
Structural filter: `image/*` only (drops PDFs/DjVu/video). Durable geo.jsonl + photos.jsonl, resumable
by pageid, `--selftest`/`--harvest`/`--finalize`. Output `v2_data/commons/photos.parquet` (schema:
pageid, title, lat, lon, img_url, mime, width, height, license, license_url, artist, datetime,
categories, source). **Dense floor cells (>450 in ~1 km) residual-cap LOUD** — affects very few of the
~28-30k. **Deferred (post-validation, with Flickr):** the MANDATORY outdoor-photo **semantic gate**
(Commons carries SVG maps, scans, artwork — the one place it is required), a `commons`-flavored
`flickr_fetch_pack` (imageinfo `img_url` direct, not Flickr url_l/c/o), `CROP_VERSION_EXPECTED["commons"]
={0,3}`, extract via `--expansion`. Packs to `corrected_crops/commons/native/` with `provider="commons"`,
identical meta contract; `source_dataset_of` auto-detects `corrected-commons`.

## 8. GBIF flora-teacher IMAGE set — SCHEDULED (2026-07-22 user decision: "download when the time is right")

The GBIF field photos ARE wanted — as a **flora-teacher image set** (L3 prototypes for the vegetation
subspace), NOT scene rows. Our `v2_data/gbif/flora.parquet` (340,611 obs · 3,679 species) **already
carries `media_url`** for every row, so **no GBIF Download-API / account is needed** — the credential-free
search harvest is sufficient. Sizing (per-species cap on flora.parquet): **cap 20 → 40.3k imgs (~6 GB) ·
cap 40 → 65.7k (~10 GB, default) · cap 60 → 86k (~13 GB)**. **Adaptation needed before running:**
`scripts/archive_ingestion/download_flora_teacher_images.py` currently reads a GBIF **Download-API
`occurrence.txt`** (`~/Downloads/…`, which we don't have) — repoint it at `flora.parquet` (species /
media_url / year columns already present). **WHEN:** post-validation, with the flora-subspace work + once
disk frees (it's small — ~10 GB — so not disk-gated the way the Flickr pixels are). Output
`graph_pipeline/outputs/flora/teacher/` (per-species cap, min-year, QC, `teacher_manifest.parquet`).
