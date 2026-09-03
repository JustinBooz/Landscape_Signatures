# WS-C expansion scrape — contract + camera_type fisheye gate

**Date** 2026-07-15 · **Status** SPEC + analysis. BUILT+RUN since (expansion download COMPLETE, 6.65M) — the scrape script did not exist at spec time and is not
built here. Nothing live was touched: no unit stopped/restarted, no write into
`v2_data/corrected_crops/` or `training_data_v2_7b/`, `reproject_fix.py` and
`extract_7b_embeddings.py` unmodified.
**Implements** the D7 scrape contract + the user decision of 2026-07-15 (seq/expansion fisheye
frames must be **corrected or filtered**, never ingested silently as "clean native").
**Evidence base** `graph_pipeline/outputs/qc/seq_and_expansion_geometry.{md,json}`,
`PREREG_AMENDMENTS.md` #6, `mapillary_offroad_census/census_enriched.parquet`,
`qc/camera_probe_expansion_merged.parquet`.
**API use here** 20 image ids, 2 batch requests, ≤2 req/s, ~1.4 s total — the live pano lane's
budget is untouched. Every population number below is computed from **local census + probe
artifacts**, not from new API calls.

---

## 0. Headline — what this spec settles

| # | Item | Result |
|---|---|---|
| 1 | **Exact `is_pano` recount** (open item owed by this spec, D7) | **345,356**, not ~336k. Flat pool = **6,832,545** |
| 2 | Fisheye rate **on the thinned pool** (audit's number was raw-pool) | **3.15%** [2.74–3.63] = **215,313 frames** — *higher* than the 2.79%/191k estimate |
| 3 | Can the gate run at **sequence** level? | **YES. `camera_type` is exactly a sequence property (ICC = 1.000).** **116× cheaper**: 1,178 requests / ~10 min instead of 136,651 / ~19 h |
| 4 | Is the `<null>` stratum a hidden device population? | **No** — 100% of sibling-resolvable nulls (929/929) resolve to `perspective`. Nulls are per-frame metadata gaps (ICC 0.767, 150 mixed sequences), not a camera |
| 5 | v2 corpus under the gate | **Policy A 13,119,050** · **Policy B 13,532,731** (ungated baseline 13,824,487 ✓ reproduces the spec's "~13.8M") |

**Recommended: Policy B** (exclude fisheye, keep the null stratum) **with sequence-level
imputation** — the nulls are measured-perspective by their own sequence-mates, and excluding
them costs 379,519 frames to buy nothing.

---

## 1. The gate

**Rule.** A frame enters the WS-C expansion **iff** its Mapillary `camera_type` resolves to
`perspective`, at the **sequence** level, **before download**.

**The gate is metadata, not pixels.** This is not a preference — the pixel instrument is
measured inert. `qc_archetype_images::bow_metrics` scores **AUC 0.478 (p=0.71)** against
ground-truth `camera_type`, and injected barrel is undetected to **k1=0.30** (where the
edge-ratio moves the *wrong way*). Mechanism: `bow ≈ κ·L/8` is proportional to chord length, and
warping fragments long Canny chains (`n_lines` +144%), cancelling the curvature it should reveal.
**Do not build a pixel detector for this gate.** (Full derivation: `seq_and_expansion_geometry.md`
§3.)

**Excluded values.** `camera_type ∈ {fisheye, brown, equirectangular, spherical}`. The observed
non-perspective set in this pool is `fisheye` only (+2 `brown` frames in the v1-seq lane); the
other two are listed as defensive — `is_pano` already removes 360° frames (§2), and an
`equirectangular` leaking past `is_pano` must fail loud, not enter.

**Closed device set** (100% of observed fisheye, both lanes — 4 families):

`GoPro HERO7 Black` · `GoPro Max` · `Blackvue DR900S-1CH` · `BlackVue DR900M-1CH`

Note the `Blackvue`/`BlackVue` casing split — **match `make`/`model` case-insensitively** if they
are ever used as a fallback discriminator. They are a *cross-check*, not the gate: `camera_type`
is the gate.

**What the gate does and does not claim.** `camera_type` is the provider's declaration about the
camera *model*, not a measurement of delivered pixels. GoPro "Linear" mode rectifies in-camera, so
some fisheye-labelled frames may arrive already rectilinear. The gate is therefore
**conservative**: it may exclude some usable frames. That is the correct direction of error, and
it is consistent with dropping `bing` (113,538) for geometric unfixability — **215,313 fisheye
frames is 1.9× the entire dropped bing source.**

---

## 2. Pool ladder — exact, recomputed

Reproduced from `census_enriched.parquet` via the census's own `_greedy_thin` (10 m, per
sequence), cut `motorway/0/new`, `inside_ch`:

```
  thinned motorway/0/new                7,177,901
  − is_pano            EXACT RECOUNT     −345,356    <- closes the D7 open item (spec said ~336k)
  = D7 flat "clean native" pool         6,832,545
  − fisheye            3.15% thinned     −215,313    [186,974 .. 248,230]
  − <null> unverified  5.55% thinned     −379,519    [318,456 .. 434,294]
  = verified perspective                6,237,713
```

**Thinning order is a non-issue (measured).** Thin-then-drop-panos = 6,832,545;
drop-panos-then-thin = 6,832,548. **A 3-frame difference** — panos and flats effectively never
share a sequence, so the spec may use either. Use **drop-panos-then-thin** (it is the honest
reading of "thin the pool you intend to download").

⚠️ **The census's `pano_frames` column (816,261) is NOT this number.** It is computed on the
*unthinned* 17.44M pool. Anyone quoting 816k as the pano count of the expansion is off by 2.4×.

### 2.1 The audit's raw-pool rates do not transfer — and the error is in the unsafe direction

The audit flagged this as its headline limitation ("treat as the order of magnitude, not a final
number") and guessed thinning would move fisheye **down**. **Measured: it moves UP.** I re-scored
the *existing* 20k probe against the thinned mask — 7,895 of the sampled frames land in the
thinned pool, no new API calls:

| stratum | raw flat pool | **thinned pool (what we scrape)** | 95% CI (sequence-cluster bootstrap) | est. frames |
|---|---:|---:|---|---:|
| perspective | 89.71% | **91.29%** | 90.43–92.27 | 6,237,713 |
| **fisheye** | 2.75% | **3.15%** | **2.74–3.63** | **215,313** |
| `<null>` | 7.54% | **5.55%** | 4.66–6.36 | 379,519 |

**Mechanism (confirmed, not inferred).** Thinning keeps ≥1 frame per 10 m of travel, so it culls
*dense/slow* capture and spares *fast* capture. Retention by camera_type:

| stratum | thinning retention |
|---|---:|
| fisheye | **47.3%** (GoPro HERO7 Black **63.5%**) |
| perspective | 42.0% |
| `<null>` | 30.3% |

Vehicle-mounted dashcams and action cams are already >10 m apart at speed → they survive thinning
nearly intact, while dense pedestrian capture is decimated. **Thinning enriches the exact
population the gate must remove.** Any estimate quoted from the raw pool understates the problem.

---

## 3. Sequence-level gate — the 116× finding

**`camera_type` is a sequence property.** Measured on the probe: of **3,941** sequences with ≥2
sampled frames (12,158 frames), **3,941 are homogeneous in `camera_type` — zero violations.**
`ICC(fisheye) = 1.000`. `make` and `model` likewise (4,016/4,016).

This is what a Mapillary sequence *is* (one upload from one camera), and it is now measured rather
than assumed. 95% upper bound on the sequence-violation rate: **≈0.076%** (rule-of-three on
0/3,941).

**Cost consequence:**

| gate resolution | ids | requests @50/req | wall @≤2 req/s |
|---|---:|---:|---:|
| per **frame** | 6,832,545 | 136,651 | **19.0 h** |
| per **sequence** | **58,878** | **1,178** | **9.8 min** |

**116× cheaper** (6,832,545 / 58,878 = 116.0 frames per sequence). One frame per sequence
classifies the whole pool.

**Why this matters beyond cost — it is the only part that can be precomputed.** `thumb_1024_url`
is a **signed, expiring fbcdn URL** (§5), so per-frame metadata *cannot* be fetched far ahead of
download; it must be just-in-time. `camera_type` does not expire. So the sequence pre-pass is the
only way to **know the corpus size and composition before committing to the download**, and it
lets the worklist be gated *before* the D11 shuffle (§4).

**Use it as a pre-pass, not as the only check.** Per-frame `camera_type` rides along free in the
fetch call the scrape must make anyway (§5), so:

1. **Pre-pass** — resolve 58,878 sequences (~10 min), drop fisheye sequences, size the corpus.
2. **Fetch-time confirm** — assert the per-frame `camera_type` matches its sequence verdict.
   A mismatch is a **loud failure** (it would falsify ICC = 1.000), not a silent skip.

Sample one frame per sequence **deterministically** (lowest `id`), not randomly — resumability
depends on it.

---

## 4. Scrape contract

### 4.1 Per-frame fields to persist

Everything the census already has, **plus the three fields it never captured (audit V2-18 — this
is what made O9's fisheye audit unexecutable)**:

| field | source | why |
|---|---|---|
| `id` | census + API | key |
| **`camera_type`** | **API (new)** | **the gate** |
| **`make`**, **`model`** | **API (new)** | device attribution, gate cross-check, nuisance level |
| `sequence_id` | census (**API field is `sequence`** — §5) | the gate's unit; clustering/n_eff |
| `lon`, `lat` | census (API `computed_geometry` as cross-check) | LV95 projection |
| `captured_at` | census + API | era, nuisance |
| `is_pano` | census + API | D7 exclusion; confirm at fetch |
| `foot` | census | capture mode |
| `compass_angle` | census | viewing direction (axis1 is 80% viewing-direction within-place) |
| `creator_id`, `organization_id` | census | **the 62.6% concentration problem (§7)** |
| `quality_score` | census | nuisance |
| `height`, `width` | API | source resolution; crop sanity |
| `crop_version` | writer | `= 2`, study-wide |
| `gate_verdict` | writer | `perspective` / `fisheye_excluded` / `null_imputed` / `null_unverified` |
| `camera_type_source` | writer | `frame` / `sequence_imputed` — never let an imputed value look measured |

`gate_verdict` + `camera_type_source` are **contract, not convenience**: the whole point of the
user's decision is that a frame's geometric status is never silent.

### 4.2 Thumb field (D7)

**`thumb_1024_url`** for flat frames. Pinned, not chosen per frame. Census-measured median
**110,935 B**/frame. Not `thumb_2048_url` (that is the pano lane's field, `reproject_fix.py:897`),
not `thumb_original_url` (unbounded size, no benefit — the crop is 518²).

### 4.3 `is_pano` exclusion (D7)

Excluded at worklist build from the **census** `is_pano`, and **re-asserted** from the API
response at fetch time. A frame whose API `is_pano` is true but census says false → **exclude +
log**; it means the census tile snapshot is stale. Panos enter v2 only via the `mapillary_pano`
reprojection lane at `crop_version=2`.

### 4.4 Seeded global random processing order (D11)

```
worklist = census[inside_ch & ~is_pano & dist_motorway_m > 0 & ~already_ingested]
worklist = greedy_thin(worklist, 10.0)          # per sequence, by captured_at
worklist = worklist[sequence_id ∉ fisheye_sequences]   # <-- GATE FIRST
worklist = worklist.sample(frac=1, random_state=SEED)  # THEN shuffle
```

**Gate before shuffle.** D11's requirement is that truncation be *composition-unbiased*; gating
first additionally makes truncation **fisheye-free at every prefix**, and makes the committed
corpus size known up front. Shuffling first and gating during the walk would satisfy D11 but leave
the final count unknown until the end.

`SEED` is registered in the spec and never changed. The shuffled worklist is **written to disk
once** (`wsc_worklist.parquet`, with a `shuffle_seed` + `census_fingerprint` in the metadata) and
re-read on resume — never re-derived, since a pandas/numpy version bump could re-order it.

### 4.5 Resumability

Same pattern as the census (`--stage`, idempotent, checkpointed):

- **Shard by worklist position**, not by geography or sequence — a random-ordered worklist means
  any completed prefix is already a representative sample.
- Append-only progress parquet keyed by `id`; resume = anti-join the worklist against it.
- Flush every N frames (census uses 500 tiles/chunk); crash loses ≤ N.
- **`.tmp` + `os.rename`** for every artifact (the census convention) — a half-written parquet on
  a crash must never be readable.
- A frame is `done` when its **crop is on disk AND its row is in the progress parquet**. Marker
  files do not count as completion (`feedback_marker_not_validated_completion`).
- Long runs via `systemd-run --user --unit=v2scrape-wsc -p ManagedOOMPreference=avoid` with the
  absolute conda path — foreground/nohup gets killed (exit 144), and dedicated user-unit cgroups
  are systemd-oomd's preferred victims.

### 4.6 Rate limits

- **Batch endpoint** `/images?image_ids=…`, **50 ids/request** (measured: 20 ids → 200 in 1.36 s).
- **Hard global token-bucket cap, ≤2 req/s**, shared with the live lanes. The live pano lane is on
  the API now; this lane must not compete with it. If they run concurrently, **split the budget
  explicitly** (e.g. 1 req/s each) rather than each assuming it owns 2.
- **A single deleted/invalid id 400s an entire batch** (verified live by the census,
  `_sample_thumb_bytes` docstring). Fall back to per-id lookups to isolate the poisoned id; skip
  ids deleted since the census. Expect ~0.1% attrition (census reverse recall 0.999).
- Retry 429 with backoff; never hot-loop.
- Image downloads (fbcdn, not the Graph API) have their own budget — do not count them against the
  2 req/s.

---

## 5. Measured API facts (three gotchas that will break a naive implementation)

Verified live, 20 ids, 2 requests:

1. **`sequence_id` is NOT a valid field name — it returns nothing.** The field is **`sequence`**.
   Requesting `sequence_id` yields `0/20` populated and **fails silently** (no error, the key is
   simply absent). The existing probe's `sequence_id` column came from a *census merge*, not the
   API — so this bug has never been hit yet. Verified: `sequence` = 20/20, and its values match the
   census `sequence_id` exactly.
2. **`thumb_1024_url` is a signed, expiring `scontent-*.xx.fbcdn.net` URL.** Metadata cannot be
   bulk-prefetched and downloaded later — **fetch and download must be paired** (TTL not measured
   here; treat as short). This is precisely why the sequence-level pre-pass (§3) is valuable: it is
   the only non-expiring part of the gate.
3. **The gate is free.** One batch call returns
   `id, camera_type, make, model, thumb_1024_url, computed_geometry, captured_at, is_pano, height, width`
   — **20/20 non-empty on every field**. `camera_type` costs nothing beyond the call the scrape
   must make anyway to get the thumb URL. Precedent: `reproject_fix.py:886` already requests
   `camera_type` alongside `thumb_*_url` in the live pano lane.

---

## 6. The `<null>` stratum — resolve it, don't discard it

**5.55% of the thinned pool (379,519 frames) returns `camera_type = null`.** It is *not* a hidden
device population:

- **100% of sibling-resolvable nulls resolve to `perspective`** — 929/929 across the full probe,
  190/190 within the thinned subset. **Zero** resolve to fisheye.
- **Nulls do not nest in sequences**: 150 of 4,033 multi-frame sequences are *mixed* null/resolved.
  `ICC(null) = 0.767` — clustered, but a per-frame gap, against `ICC(fisheye) = 1.000`.
- Nulls come from the same creators and the same modal resolution (3840×2160) as perspective
  frames (the audit's own correction of its first read).

**Therefore: impute null frames from their sequence-mates** (`camera_type_source =
sequence_imputed`). At **116 frames/sequence** in the full scrape, a sequence is unresolvable only
if *every one* of its ~116 frames lacks the field.

**Residual bound.** In the thinned probe, frames in sequences with no resolved sibling: **≤3.13%**
of the pool (2.53% restricting to sequences with ≥2 sampled frames — 47 of the 105 are singletons
and carry no evidence either way). **This is a sparse-sample upper bound** (mean ~1.3 sampled
frames/sequence); the real post-imputation residual will be far smaller, and the scrape measures it
**exactly and for free** in the §3 pre-pass. Frames that genuinely remain unresolved are badged
`null_unverified` — never silently labelled perspective. That is the user's decision applied to
the stratum the fisheye question exposed.

---

## 7. Recomputed corpus size — both policies

**Policy A** — exclude fisheye **and** the null stratum (strict "verified perspective only").
**Policy B** — exclude fisheye, **keep** the null stratum (imputed + badged). **Recommended.**

| | expansion | v1-seq lane | + corrected core | **v2 total** |
|---|---:|---:|---:|---:|
| ungated baseline | 6,832,545 | 1,531,942 | 5,460,000 | **13,824,487** ✓ *= the spec's "~13.8M"* |
| **Policy A** (exclude unverified) | **6,237,713** | 1,421,337 | 5,460,000 | **13,119,050** |
| **Policy B** (keep unverified) | **6,617,232** | 1,455,499 | 5,460,000 | **13,532,731** |

Policy A − Policy B = **379,519 frames** (expansion) / **413,681** (incl. seq lane).
All figures **pre-attrition** (~0.1% census deletion + download failures).

### Consequences

Rates are PROGRAM_SPEC's measured values (7B **14.87 img/s** compiled; AIM-7B **104.9 img/s** @224
with the block-19 early exit; V-JEPA2 **68.1 img/s**, back-derived from its 2.35 GPU-d @ 13.8M).

| set | frames | GPU (3 backbones, single pass) | + milestone ladder | download | crops | embeddings | **storage total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| fisheye (A **and** B) | 215,313 | 5.5 h = **0.23 GPU-d** | 0.27 GPU-d | 23.9 GB | 9.3 GB | 8.5 GB | **41.7 GB** |
| null stratum (**A only**) | 379,519 | 9.6 h = **0.40 GPU-d** | 0.48 GPU-d | 42.1 GB | 16.5 GB | 15.0 GB | **73.5 GB** |
| **both (Policy A)** | 594,832 | 15.1 h = **0.63 GPU-d** | 0.75 GPU-d | 66.0 GB | 25.8 GB | 23.5 GB | **115.3 GB** |
| v1-seq lane fisheye+null | 110,605 | 2.8 h = **0.12 GPU-d** | 0.14 GPU-d | — *(already held)* | — | 4.4 GB | — |

Storage per frame: download 111 kB (census-measured median), crop 43.4 kB (0.6 TB / 13.8M),
embeddings 39.4 kB (= (4096+4096+1664) × fp16 × (`.pt` + mmap)).

**Reading of the trade.** Choosing **A over B** costs **0.40 GPU-days and buys nothing** — it
discards 379,519 frames that their own sequence-mates measure as perspective, to avoid a risk the
data says is absent (0/929 nulls are fisheye). **B is the better policy**, provided the nulls are
imputed and badged rather than assumed.

Neither policy is a budget event: the gate saves **~0.23–0.63 GPU-days** of the ~17–18 GPU-day
extraction and **~42–115 GB** of the ~1.44 TB persistent allocation. **The gate is justified by
validity, not by cost** — the same rule that dropped bing. Pre-download filtering is simply the
cheap way to enforce it (~24–66 GB never fetched, and the excluded frames never enter the crop
tree where a later consumer could pick them up).

---

## 8. What this spec does NOT decide

- **The road cut.** Numbers above are `motorway/0` (take-all, D7). Fisheye is **2.0–3.3% under
  every candidate cut** — the gate does not hinge on the cut, but the pool size does.
- **The v1-seq lane's own gate.** Its ~76,443 fisheye + ~34,162 null frames are the same problem
  under D6; this spec only recomputes their contribution to the v2 total. The seq lane's
  `pano_id = {img1_id}_{img2_id}` structure makes both halves retrievable, so the same metadata
  gate applies there — but that lane's amendment is the orchestrator's.
- **Correcting rather than excluding.** The device set is small and closed (4 families), so a
  per-device lens model is tractable if the ~267k frames are wanted. Not specified here.
- **The "already clean" justification in `v2/CROP_FIX.md` / D6** is false as written for ~5% of
  seq frames and must be withdrawn — owner: orchestrator.

## 9. Escalations (out of this spec's scope, flagged)

1. **⚠️ The expansion pool is 62.6% one contributor** (creator `1237997876864149`, 4,703
   sequences, ~94% from 2025). Excluding them, **fisheye rises 2.79% → 7.45%** — so the headline
   rate is an average over a pool one person dominates, and everyone else's rate is ~2.7× higher.
   This is a larger threat to v2's external validity than fisheye, and it is not a geometry
   problem. It compounds the O15 sampling-frame overclaim and O12 near-duplicate chaining.
2. **The corrected crops remain unverified.** The instrument everyone assumed measured them
   (`bow_metrics`) is inert on photographs, so `qc/distortion_report.md`'s negative conclusion
   ("no provider shows a radial reprojection signature") must be **withdrawn** — it is not
   evidence of absence. O14 needs a real instrument (vanishing-point / straight-structure residual
   on *fitted* lines; apple round-trip self-consistency; the never-run fov/cy sweep). None of it
   requires pausing the campaign — `crop_version=2` tars are auditable after the fact with no
   re-download.
3. **A live Mapillary token is committed in plaintext** (`mapillary_census.py:57`,
   `reconstruct_missing_shards.py:66`) and is in git history; `reproject_fix.py` falls back to it
   when env/`.env` are unset — which is the path the live campaign is on right now (`.env` defines
   only `WEBHOOK_URL`). Rotate + move to `.env`. **This spec's scrape must read env → `.env` and
   fail loud, not fall back to a literal.**

---

## Reproduction

| number | source |
|---|---|
| pool ladder, `is_pano` = 345,356, thin-order 3-frame delta, 58,878 sequences | `census_enriched.parquet` + census `_greedy_thin` (10 m, `motorway/0/new`, `inside_ch`) |
| thinned-pool camera mix + cluster-bootstrap CIs (n=7,895; 5,942 seqs; 400 resamples, seed 0) | existing 20k probe re-scored against the thinned mask — **no new API calls** |
| ICC 1.000 / 0.767, homogeneity 3,941/3,941, nulls 929/929 → perspective | `qc/camera_probe_expansion_merged.parquet` |
| `sequence` vs `sequence_id`, signed thumb URL, one-call field set | 2 live batch requests, 20 ids, ≤2 req/s |
| bow AUC 0.478, k1=0.30 undetected | `seq_and_expansion_geometry.md` §3 |
| throughput 14.87 / 104.9 / 68.1 img/s; storage 0.6 TB crops, 272 GB/copy embeddings | `PROGRAM_SPEC.md` §3–4 |

**Known limits.** `camera_type` is a provider declaration about the camera model, not a
measurement of delivered pixels — the gate is conservative by construction (§1). ICC = 1.000 rests
on sparsely-sampled sequences (mean ~1.3 frames/seq; 3,941 with ≥2), so the §3 fetch-time assert is
what turns it from a strong estimate into an enforced invariant. The null residual bound (§6) is a
sparse-sample upper bound. The 62.6% single-contributor concentration means every rate here is an
average over a pool one creator dominates.
