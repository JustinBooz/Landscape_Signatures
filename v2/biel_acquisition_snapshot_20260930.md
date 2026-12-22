# Biel/Bienne 15 km acquisition snapshot (2026-09-30 17:51; Goal 11; ledger `v2_data/biel_acquisition_20260930/ledger.parquet`, `coverage.json`, `sources.json`; builder `scripts/corpus_expansion/biel_acquisition/ledger.py`; pixels `fetch.py`)

Footprint: the city scope square of `scene_graph_cities_U8E8_20260929` (centre E 2 586 652.75, N 1 221 366.125; 15 × 15 km; WGS84
bbox 7.1634–7.3616, 47.0755–47.2107). Every candidate is filtered on its LV95 position inside the square. Acquisition is
separate from eligibility: nothing here decides what trains. The ledger has 333,753 rows.

## 1. What the corpus already holds inside the square (frozen manifest, all sources, eligible or not)

| source | rows | distinct provider ids | note |
|---|---|---|---|
| google | 22,636 | 5,543 panoramas | 4 crops per panorama (headings 0/180 and 90/270 × two image types) |
| apple | 16,116 | 4,029 panoramas | 4 crops per panorama (face pairs × two image types) |
| mapillary_expansion | 15,309 | 15,309 | native frames |
| mapillary_sequence | 7,496 | 3,666 pairs | sequence pairs |
| flickr | 1,077 | 1,077 | |
| commons | 273 | 273 | |
| mapillary_pano_ch / mapillary_pano | 216 / 44 | 54 / 11 | reprojected panoramas |
| total | 63,167 | | of which 37,824 are U8E8-eligible (the experiment substrate) |

## 2. Candidates enumerated per source (metadata; identities, dates, positions, headings where the source gives them)

| source | candidates in the square | of which matched to a held row | new (not held) | years (candidates) | licence / terms | route |
|---|---|---|---|---|---|---|
| Apple Look Around | 135,670 panoramas (3,721 z17 tiles) | 1,541 panoramas (Apple re-issues ids per build: 2,488 held panoramas are not under a current id) | 134,129 | 2021: 65,580 · 2025: 58,462 · 2026: 9,632 (two full captures four years apart) | terms caveat (user's decision; the corpus's own route) | `streetlevel.lookaround` |
| Google Street View | 41,000 panoramas (coverage tiles: currently shown panoramas; historical dates not yet enumerated) | 4,865 | 36,135 | dates need per-id lookup | terms caveat (user's decision) | `streetlevel.streetview` |
| Bing Streetside | 38,301 panoramas | 0 (source not in the corpus) | 38,301 | 2017: 849 · 2019: 12,844 · 2020: 24,608 | terms caveat | `streetlevel.streetside` |
| Mapillary | 37,172 images, 322 sequences, 30 creators (tiles refresh = the 2026-07 census exactly; no growth) | 19,040 | 18,132 | 2019–20: 3,733 · 2025: 9,996 | CC-BY-SA (Mapillary terms) | census + `mly1_public` tiles + Graph API thumbs |
| Flickr | 13,118 (catalogue 11,856 + 185 refreshed uploads + held) | 2,154 | 10,964 | 2005–2026, every year | 1,907 CC of 11,871; All-Rights-Reserved usable for embeddings under the standing research-use rule, never displayed | `flickr_harvest` catalogue + search refresh |
| Wikimedia Commons | 2,063 (1,756 + 34 refreshed + held) | 546 | 1,517 | 2009–2026 | CC BY-SA / CC BY / CC0 / PD | `commons_harvest` + geosearch refresh |
| GBIF field photos | 4,357 (all kingdoms; the flora catalogue held 1,794) | — | 4,357 | 2020–2026 | CC BY / BY-NC / CC0 | occurrence search refresh (one 429 recovered) |
| Panoramax | 255 items in 41 collections (complete; the large collections touching the bbox lie mostly outside) | 0 | 255 | mixed | CC-BY-SA 4.0 | STAC search |

Candidates not held: **243,790**, of which 208,565 are panoramas (each yields 4 crops under the corpus convention) and
35,225 single frames. Duplicates: exact pixel duplicates are found at fetch time (sha256 per download and against the
store's `pixel_sha256`); cross-source identity (the same physical capture under two ids, e.g. Apple's re-issued ids) is
flagged by position within 2 m, heading within 5° and date within one day, in the duplicate stage after the fetch.

## 3. Not harvestable within the existing authorisation (recorded, not silently skipped)

- KartaView (CC-BY-SA street-level): the API answers "Restricted access" without a registered key; needs a user-created key.
- Municipal and cantonal archives (Stadtarchiv Biel, Kantonsarchiv Bern, ETH e-pics): catalogues without bulk access;
  licences vary; a request per archive.
- Social platforms: not permitted. swisstopo: aerial / oblique, not street-level.
- Terms caveats, recorded once for the user's decision: Apple Look Around and Google Street View have no published
  research-reuse licence and Google's and Microsoft's terms restrict storage; these are the routes of the corpus's own
  Apple and Google rows (the user's earlier practice with `streetlevel`), so the fetch is running; it can be stopped.

## 4. Fetch state (17:51)

Licence-clear sources (Panoramax, Commons, GBIF, Mapillary thumbs, Flickr) run in one sequential unit; Look Around runs
in four hash-sharded workers (zoom 2, six HEIC faces per panorama, 140 KB per face measured: ≈ 0.84 MB and ≈ 2 s per
panorama, ≈ 113 GB and ≈ 19 h with four workers); Street View (zoom 3 equirectangular) and Streetside (stitched cubemap)
run in one worker each. Tar shards of 2,000 rows with manifests under `/media/jubooz/Data_1/biel_acquisition_20260930/`
(844 GB free at start; spinning; few large files). Per-row status (downloaded / unavailable / excluded / failed with
retries) in `fetch_status_<source>.parquet`. Coverage gaps and failures are counted in the receipts, never claimed away.

## 5. Consequences for the full-resolution plan (`biel_fullres_contract_20260930.md` §6)

Crops to extract if everything downloaded is reprojected under the corpus convention: 4 × 208,565 + 35,225 ≈ **870,000**
new 518 crops plus the 37,824 existing eligible rows. At 1.12 MB per image (aligned int8) that is ≈ 1.0 TB of native
tokens, beyond the free SSD space; at 43 img/s (tf32) ≈ 5.6 card-hours of forward passes plus decode I/O. The plan must
therefore present a selection or placement decision before launch: (a) all crops with the token store on the spinning
drive; (b) one Apple capture per position (the 2025 build; the 2021 build kept for the correspondence test only), which
roughly halves the panorama count; (c) spatial thinning to one panorama per 10 m per capture, which the census's rule
already defines for Mapillary. None is chosen here.

## 6. Preserved by construction

Provenance (source, source id, query, page, date of query), capture dates, headings, sequence and collection identities,
creator ids, licences, provider status, held-row links, and both Apple captures. Dense capture sequences do not define
the training distribution by default: eligibility, balance and thinning are separate, registered decisions.

## 7. Processing parity (user 2026-09-30 18:30) and the pipeline as launched

New images are handled exactly like the rest of the v2 dataset: panoramas by `reproject_fix.py` (crop_version 2; Google and
Bing downloaded and cropped by the pass itself from a ledger worklist, with its Google tile patch, throttles and done
ledger; Apple faces staged first in the v1 layout, `unified_<pano>_<suffix>.img1/img2.jpg` JPEG members in
`biel-apple-NNNNNN.tar`, then reprojected by the pass reading that staging directory), Flickr and Commons by their
fetch-and-pack scripts on the Biel cuts of the harvest catalogues, native Mapillary frames by the expansion convention
(thumb_1024 verbatim, crop_version 0), then `build_corrected_manifest.py`. Output generation:
`/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/<source>/...` (separate from the corpus).
Storage rule: full-resolution Apple faces are 14 MB per panorama (1.9 TB for the square), so the Apple pipeline streams
(stage 2,000 panoramas → reproject → verify done → delete the faces, manifests with hashes kept). Recorded deviations:
Apple serves HEIC and the staging re-encodes to JPEG at quality 95 (the v1 encoder's quality is not on record); Bing was
dropped from v2 in 2026-07 for corruption in the v1 acquisition and is re-acquired here through the same pass with its
QC, to be judged on its QC receipts. The raw zoom-2 HEIC shards and raw Bing cubes fetched before the parity ruling
(`apple.s*of4/`, `bing/`, 2.2 GB) are not part of the generation and are deleted once the pipeline has passed them.
Rates as launched: Google 16 workers, 16 panoramas/s and 128 tiles/s ceilings (the 2026-07 rate sweep's safe stage);
Bing 8 / 8 / 64; Apple staging 24 workers, 24/s ceiling (network-bound at full resolution).

## 8. Open stages (18:50)

- **Flickr / Commons members already packed nationally**: the pack ledgers show most Biel candidates were packed in
  2026-07/08; `select_packed_members.py` header-scans the national tars (0.4 s per tar, no data reads) and copies the members
  verbatim into `corrected-<source>-sel-*.tar` in the generation: Commons 92 copied (1,425 not packed → the pack unit fetches
  1,391; 34 fall outside its worklist cut); Flickr 10,378 of 10,964 located (contiguous in the late shards: packs follow
  harvest order), copy running; the remainder are national-ledger rejects or absent and are recorded as such.
- **Mapillary native frames** (18,132 new ids; 18,131 in the national census): the expansion scraper itself, driven on a census
  subset (`expansion_crops/_wsc_work/census/`, provenance json beside it) with the national sequence gate copied (188/189
  sequences resolved perspective; the last resolved by the gate stage). The convention's rules apply and are recorded: 3,300
  already-ingested frames excluded, 10 m per-sequence thinning, seeded order. Unit `biel-mapillary-expansion2`, 18:58.
- **Raw pre-parity shards** (`apple.s*of4/`, `bing/`, `google/`: zoom-2 HEIC faces, raw cubes) are outside the generation and
  are deleted after the parity passes cover their panoramas.
- **Google metadata refusals**: about half the coordinate lookups return nothing regardless of rate; the acquisition mode
  requeues them (4 attempts, 200 m radius with strict id match); the final unavailable share is reported when the pass ends.

- **18:50 Apple staging fixed**: HEIC decoding moved to a process pool (0.7 → 4.7 panoramas/s), graceful stop, receipts
  reconciled against staged shards (9,300 pre-parity receipts reset), shard index never reused after a streamed deletion.
  Format verified: a Biel Google output tar matches a corpus tar member by member (518 × 518 fov90 / fov72, crop_version 2).
- **18:59 Mapillary native frames DONE** under the expansion convention: census subset 18,131 → pool after already-ingested
  exclusion and 10 m thinning 7,804 → 7,774 written (7,241 sequence-verified perspective, 533 null-imputed and badged), 30
  dropped after three transient failures, 0 gate violations; two shards in `expansion_crops/mapillary_expansion/native/`.
- **19:00 Flickr / Commons member selection** running (`select_packed_members.py`: header-scan index of the national packs,
  verbatim member copy into `corrected-<source>-sel-*.tar`; absent keys recorded).
- **19:12 Apple receipts incident**: the first parity round's 2,000 receipts were overwritten at the next round by the stale
  pre-parity status files (`fetch_status_apple.s*of4.parquet`, now in `superseded_preparity/`), and the driver looked for the
  reprojection ledger at the wrong path, so no staged shard was deleted. Fixed: the fetcher merges only its own status file,
  reconciliation is two-way (staged manifests restore lost receipts: 1,730 restored, 2,024 panoramas staged), the driver reads
  `corrected_crops/apple/done_panos.txt`. 270 panoramas were staged twice (bytes only; the worklist keys one shard per panorama).
- **20:36 Apple staging on the SSD**: overlapping staging with reprojection saturated the spinning Data_1 (94 % busy); staging now
  writes to DISK_3 (`BIEL_APPLE_STAGING`), the pass reads the SSD staging and the pre-move tars on Data_1. exFAT on both drives
  forbids symlinks. Receipts restored from manifests after a mislaunch (7,707 staged or reprojected).
- **20:50 Google first pass ended**: 18,380 panoramas reprojected (fov90 + fov72), 604 dropped permanently, 17,755 requeued after
  a transient "no panorama at coordinates" (metadata refusals); retry passes 2–4 run automatically (`biel-google-retries`); the
  final unavailable count is reported after pass 4.
- **21:34 Panoramax complete (255 of 255)**: the 28 failures were items of a second instance (mapcomplete) whose asset links the
  federated search returns instance-relative; the ledger stage now resolves such links through the item record, the 28 rows
  were repaired and fetched (2 shards, 556 MB).
- **22:02 user ruling: Apple 2021 capture only** (DECISIONS). 62,993 non-2021 candidates excluded from acquisition; 65,639
  panoramas of 2021 in scope (10,207 already staged or reprojected). The 5,497 non-2021 panoramas fetched before the ruling are
  listed in `apple_non2021_panoramas_excluded.txt` and are dropped at the manifest step. Consequence for §5: Apple contributes
  ≈ 262,600 crops instead of ≈ 536,500; N if everything else downloads ≈ 620,000 (token store ≈ 700 GB aligned int8).
  The Apple repeat capture is no longer available for the correspondence test (Google historical dates or Mapillary repeat
  sequences instead). A first application of the ruling parsed the whole ledger's mixed date formats as missing and excluded
  every Apple candidate for one minute (22:02–22:03); repaired from the ISO year string, verified by crosstab, nothing fetched
  in between.
- **23:08 Google passes finished** (four attempts): 31,598 of 36,135 candidate panoramas reprojected (fov90 + fov72, 21 GB),
  2,899 dropped after four refused metadata lookups ("no panorama at coordinates"), 1,004 dropped by the magenta-glitch QC,
  496 with no panorama within 200 m, 113 whose id is not among the current + historical panoramas at the position; the fifth
  pass (23:21) resolved the last 25: final 31,598 reprojected, 2,915 refused four times, 1,011 magenta, 496 absent, 115 not at
  position. The refusal is persistent for about 8 % of the candidates.
- **2026-10-01 05:21 Apple complete**: 71,136 panoramas reprojected through the corpus pass (fov_capped, 26 GB): 65,639 of the
  2021 capture (every 2021 candidate) plus the 5,497 non-2021 panoramas fetched before the ruling, which the manifest step
  excludes (`apple_non2021_panoramas_excluded.txt`). Resolution: 211,827 crops by recorded metadata, 1,569 by nearest
  metadata, 12 by fallback FOV. Staging directory empty; no unavailable panoramas.
- **2026-10-01 10:42 Bing complete**: 38,301 panoramas, all resolved by id, fov90 + fov72 crops (18 GB), 16 h of the pass; the
  pass's quality flags mark 16,623 of 306,408 crops (5.4 %; fov72 8,398 of 153,204), kept as flags for the eligibility step
  (Bing was dropped from v2 in 2026-07 for corruption in the v1 acquisition; this re-acquisition is judged on these receipts).
  With Bing done, the scanners for the 7,824 Mapillary-expansion rows of the matched set started on the released drive.

## 9. Distortion audit of the new images (user 2026-10-01: "ensure that none of the new images are distorted", "especially concerned about the bing panoramas"; state 12:10, F47)

Evidence (contact sheets, measurements) in `v2_data/biel_acquisition_20260930/distortion_audit/`; scripts `verify_*.py`,
`sheet_bing_selected.py`, `prototype_bing_upright.py`, `streetside_attitude.py` beside the acquisition code. The corpus's pixel
gate (`crop_qc`, AUROC 0.75) cannot certify geometry, so each source was tested geometrically and read by eye. Eligibility is
recorded in `eligibility_exclusions.parquet` (read by the manifest step; the corpus is untouched).

| source | geometry | action |
|---|---|---|
| Bing (38,301) | projection correct: views continuous across their edges (median edge correlation 0.95; reversed order 0.09), rectilinear, not mirrored (signs read correctly). Crops inherit the un-levelled Streetside attitude: roll or pitch above 3° in 39 % of panoramas, front / back views lean by about the roll. Source defects: 2019 composite seams that split near objects, blown-out sky tiles, tone mapping, flare, capture car in frame; pass flags = night captures and tunnels | **no re-download (user 13:07)**: usability rated against the corpus's Google and Apple under the rule registered in DECISIONS 13:07; every Bing crop is cut unless it passes; flagged panoramas excluded either way |
| Google (31,598) | level (median lean 0.91° vs corpus 1.11°); views continuous and not mirrored; the corpus sampler's yaw turns left, so `90_270.img1` is the view 90° counter-clockwise (Bing's is clockwise): a label convention, recorded for any cross-provider view matching | eligible |
| Apple (65,639 of 2021) | level (1.13°); fallback-lens and neighbour-lens panoramas look like the rest | eligible |
| Mapillary (7,774) | the corpus lens step (`undistort_expansion.py`) had been skipped; run with the corpus script: 6,758 corrected (86.9 %, national 87 %), generation reads `native_corrected/` | 527 dashcam frames with no lens data excluded (uncorrectable barrel; dashboard content is not a reason, user 09-23); 322 unknown-camera frames with no lens estimate **excluded (user 13:07)** (51 visibly barrelled dashcam frames among them; the national corpus keeps such frames badged); 167 phone frames kept with the corpus badge |
| Flickr (10,398) / Commons (1,471) | upright (packer applies EXIF rotation); no 360° or equirectangular frames | 3 Commons stitched wide panoramas excluded |
| Panoramax (255 raw) | 71 are 360° equirectangular spheres stored as is; 8 phone photos carry an unapplied EXIF rotation | spheres excluded; the rest need the EXIF-applying render step before use |
| GBIF (4,357 raw) | 2 equirectangular images | excluded (GBIF is a flora teacher, never a crop row) |

