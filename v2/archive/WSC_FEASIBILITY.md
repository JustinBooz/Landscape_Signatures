> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# WS-C expansion — feasibility measurement (download rate · storage · GPU)

**Date** 2026-07-15 · **Lane 3** · **Status** MEASURED. The expansion ETA was quoted with no
measurement; this replaces it with numbers.
**Verdict headline:** the expansion is **GPU-affordable (+6.91 GPU-days)** and
**bandwidth-affordable (1.9–2.5 d, hides under the GPU)**, but it **DOES NOT FIT ON DISK as
designed** — short **396 GB** even after enlisting the spare NVMe. It fits **only** if the
expansion crops are streamed-and-deleted per chunk rather than accumulated. **Two planning
constants in the live docs are wrong by ~2× and were about to bite.**

**Nothing live was touched.** No unit stopped/restarted; no write into `v2_data/corrected_crops/`
or `training_data_v2_7b/`; `reproject_fix.py` unmodified. This lane wrote only
`scripts/one_off/wsc_download_probe.py`, `scripts/one_off/wsc_feasibility_project.py`,
`v2/wsc_probe/*`, and this file.

**API use:** **2,050 downloads over 1,630 distinct frames**, **43 Graph requests**, **70.9 s** of
measured wall-clock across **7 runs**, **0 × 429, 0 × 5xx, 0 failures** (2,050/2,050 succeeded).
Graph cap held at the spec's **2 req/s** (one run at 4 req/s); the brief's 8 req/s allowance was
never needed — the batch endpoint returns 50 frames per request, so 43 requests covered everything.
Downloaded bytes were counted and **discarded** (the disk is tight; these frames are not the corpus).

---

## 0. Headline table

| # | Question | Measured answer |
|---|---|---|
| 1 | **Download rate** | **30.1 f/s** (c=16, graph 2/s) → **40.2 f/s** (c=48, graph 4/s), *while the live lanes run*. Expansion = **1.91–2.54 days** |
| 2 | **Thumb bytes** | median **83,403 B**, **mean 92,102 B** (n=1,450 fresh, from the exact expansion pool) — the census's 110,935 B is **a different population** and overstates by 20% |
| 3 | **Storage** | **DOES NOT FIT.** Need **2.09 TB**, have **1.15 TB** root + **0.55 TB** NVMe = 1.70 TB → **short 396 GB** |
| 4 | **GPU** | **+6.91 GPU-days** (Policy B, 3 backbones): 7B 5.15 d · AIM 0.73 d · vjepa2 1.03 d |
| 5 | **Critical path** | **GPU.** ~10 d (M1+M2) → **~17 d**. The download (1.9–2.5 d) hides under it entirely |
| 6 | ⚠️ **The disk fills in ~3.0 days** | measured net fill **382 GB/day**, 1,150 GB free — **without the expansion** |

**Two wrong constants found (both ~2×, both load-bearing):**

| constant | doc says | **measured** | error |
|---|---:|---:|---|
| bytes per crop | **43.4 kB** (`0.6 TB / 13.8M`) | **88.6–135.1 kB** | **2.0–3.1×** |
| M3 7B extraction | **6.6 d** for +6.84M | **5.15 d** for the gated 6.62M | 6.6 d is at the **eager 12.0 img/s**, not the compiled 14.87 the same doc pins |

The crop error is the dangerous one: it under-budgets the *persistent* allocation, which is exactly
the thing that is about to run out.

---

## 1. The pool ladder reproduces the spec exactly

Before trusting any projection, the probe re-derived the ladder from `census_enriched.parquet`
with a verbatim port of the census's own `_greedy_thin` (10 m, per sequence, `motorway/0/new`,
`inside_ch`). **All four counts match `WSC_SCRAPE_SPEC` §2 to the frame:**

| quantity | probe | spec | |
|---|---:|---:|---|
| thinned motorway/0/new | 7,177,901 | 7,177,901 | ✓ |
| `is_pano` | 345,356 | 345,356 | ✓ |
| flat pool (thin-first) | 6,832,545 | 6,832,545 | ✓ |
| flat pool (drop-panos-first) | 6,832,548 | 6,832,548 | ✓ |

*(One 1-unit drift: sequences in the flat pool = **58,879**, spec says 58,878. Immaterial to the
~10-minute sequence pre-pass; noted for completeness.)*

**Independent confirmation of the fisheye rate.** The 600 fresh frames of the pipelined run — a
sample the spec never saw — return `camera_type`: perspective 545 (90.83%), `<null>` 36 (6.00%),
**fisheye 19 (3.17%)**. The spec's thinned-pool estimate is **3.15% [2.74–3.63]**. That is an
out-of-sample hit, from live API data, on the number the whole gate rests on.

Working population throughout: **Policy B = 6,617,232** frames.

---

## 2. Download rate — measured

**Method.** Seeded (`SEED=0`) sample from the thinned flat pool → batched metadata (50 ids/req,
token-bucket capped) → concurrent `thumb_1024` downloads (fbcdn, its own budget per §4.6) with
AIMD back-off. Bytes counted, discarded.

**The real scrape must pipeline metadata and download** — `thumb_1024_url` is a signed, expiring
fbcdn URL (§5.2), so they cannot be separated. The headline numbers use that pipelined design;
a naive staged design measures faster but is not implementable.

| run | mode | n | concurrency | graph | wall | **f/s** | MB/s | 429/5xx |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validation | staged | 60 | 4 | 2/s | 10.1 s | 6.0 | 0.6 | 0 |
| ladder | staged | 180 | 8 | 2/s | 11.8 s | 15.3 | 1.8 | 0 |
| ladder | staged | 180 | 16 | 2/s | 8.3 s | 21.8 | 7.2 | 0 |
| ladder | staged | 180 | 32 | 2/s | 5.9 s | 30.4 | 6.5 | 0 |
| **sustained** | **pipelined** | **600** | **16** | **2/s** | **20.0 s** | **30.1** | **2.8** | **0** |
| **sustained** | **pipelined** | **600** | **48** | **4/s** | **14.9 s** | **40.2** | **3.7** | **0** |

The pipelined run is **dead linear** — 100 frames per ~3.0 s throughout (marks at 4.29/7.31/10.70/
13.76/16.74/19.89 s), so 20 s is a real steady state, not a burst.

**Extrapolation to 6,617,232 frames** (bandwidth = mean × n = **609 GB**):

| basis | rate | **expansion wall-clock** | confidence |
|---|---:|---:|---|
| measured, contended, conservative | 30.1 f/s | **2.54 d** (61.1 h) | **measured** |
| measured, contended, best observed | 40.2 f/s | **1.91 d** (45.7 h) | **measured** |
| link ceiling once google/apple finish | ~125 f/s | ~0.61 d | **extrapolation — NOT measured** |

**Stated range: 1.9–2.5 days**, and I would plan on **2.5 d**. The optimistic 0.6 d is arithmetic
against the NIC, not an observation — the probe never reached it (see §3).

### 2.1 The ceiling is the NIC, not politeness

```
/sys/class/net/enp131s0/speed = 100        <-- 100 Mbit/s = 12.5 MB/s theoretical
live lanes (google+apple), probe off       =  5.61 MB/s  (measured, 20 s window)
probe at c=48                              =  3.73 MB/s
                                              --------
                                              9.34 MB/s = ~75% of a 100 Mbit link
```

This reframes the whole download question. **Throughput scales sublinearly** — 3× the concurrency
and 2× the Graph rate bought only **1.34×** (30.1 → 40.2 f/s). We are not being throttled by
Mapillary (**zero** 429s across 1,630 frames); we are running out of **link**. Consequences:

- **Politeness is free.** The spec's 2 req/s Graph cap costs nothing — 12 requests covered 600
  frames. The bottleneck is 6 orders of magnitude away from the API's patience.
- **More workers will not help.** Any "just raise the concurrency" plan is answered: it doesn't.
- **The expansion competes with the live lanes for one 100 Mbit pipe.** Running it now costs the
  google/apple lanes throughput and extends *their* ETAs. Running it after they drain is strictly
  better and roughly free (the GPU is the critical path anyway — §5).

---

## 3. Storage — the real constraint

### 3.1 The 43.4 kB/crop planning constant is wrong (measured 2.0–3.1×)

`PROGRAM_SPEC` §4 / `STAGING` budget crops at **0.6 TB / 13.8M = 43.4 kB/frame**. Measured from the
**live tars right now** (read-only, `tarfile` + `du -sb`):

| lane | stored dims | median | mean | **bytes/img incl. tar+meta** |
|---|---|---:|---:|---:|
| `apple/fov_capped` | 518×518 | 82,178 | 87,068 | **88,604** |
| `google/fov90` | 518×518 | 86,362 | 91,032 | **92,311** |
| `mapillary_pano/fov90` | 518×518 | 81,724 | 86,306 | **87,843** |
| `mapillary_sequence/native` | **1024×576/768 (native!)** | 123,066 | 133,284 | **135,077** |

Every lane is **2.0–3.1× the planning figure**. Projecting each lane by its own measured bytes/pano
× its target pano count (targets from the v1 manifest; progress from the status ledgers):

| lane | now | progress | final | |
|---|---:|---:|---:|---|
| google/fov90 | 38.0 GB | 108,849/809,087 (13.5%) | 282.7 GB | *transient* |
| ~~google/fov72~~ | **DELETED — fov72 reclaimed (~204 GB); fov90 is the sole FOV** | | | |
| apple/fov_capped | 5.4 GB | 30,009/486,867 (6.2%) | 87.0 GB | persistent |
| mapillary_pano/fov90 | 13.6 GB | 41,798/41,798 (**done**) | 13.6 GB | *transient* |
| ~~mapillary_pano/fov72~~ | **DELETED (fov72 reclaimed)** | | 0 GB | persistent |
| mapillary_sequence/native | 43.9 GB | 183,005/494,270 (37.0%) | 118.5 GB | persistent |
| **total** | **152.6 GB** | | **802.7 GB** | **+650 GB still to write** |

**The plan budgets 0.6 TB of crops for 13.8M frames. The core+seq alone — 6.99M frames, half the
corpus — will land at 0.80 TB.** 296 GB of that is reclaimable fov90 (D14) *after* the M1 7B pass.

### 3.2 Downloads are streamed, not stored (the brief's "~730 GB of crops" is two errors)

The brief projects "expansion crops ~730 GB". That figure is `6.6M × 110,935 B` — the **census
median**, applied as if downloads land on disk. Both halves are wrong:

1. **Wrong population.** The census sampled `dist_major_m > 25`, **unthinned**. The expansion pool
   is `motorway/0`, **thinned**. Measured on the actual pool (n=1,450 fresh): median **83,403 B**,
   mean **92,102 B**. Thinning enriches fast vehicle capture, whose frames differ. The three
   independent draws agree tightly — medians **83,998 / 83,534 / 83,403**, means **92,149 / 92,752
   / 92,102** — so this is a population difference, not sampling noise.
2. **Downloads never touch disk.** `reproject_fix.py` decodes from `io.BytesIO` straight into the
   tar (`ShardWriter.add_pano`). The 609 GB is **bandwidth**, not storage.

**What the expansion actually costs on disk** depends on a design choice not yet made. All three
measured on the *same* 250 frames (paired):

| design | bytes/frame | **× 6,617,232** | note |
|---|---:|---:|---|
| **verbatim raw passthrough** | 92,102 | **609 GB** | lossless; re-croppable later |
| native re-encode q90 (`mapillary_sequence`'s convention) | 132,929 | **880 GB** | **+44% for negative quality** |
| pre-cropped 518² q90 | 57,605 | **381 GB** | **bakes the crop — not v2-safe** |

**Validation that this measurement is real:** my native-q90 re-encode mean (**132,929 B**)
reproduces the live `mapillary_sequence` tar mean (**133,284 B**) to **0.3%**. The probe faithfully
models the lane.

**Actionable, independent of the expansion:** the seq lane re-encodes a JPEG it already has, at
q90 — **inflating it 1.443×** while *losing* information (generation loss). Storing the downloaded
bytes verbatim is **smaller and lossless**. On the seq lane's remaining 311k panos that is ~36 GB;
on the expansion it is **271 GB** (880 → 609). Recommend **verbatim passthrough** for WS-C.

*(The 518² option is listed for completeness and should be rejected: v2 exists precisely because v1
baked a bad crop. `mapillary_sequence/native/` stores native and defers the 518² crop to the
extractor — the expansion should inherit that, not re-introduce the v1 mistake.)*

### 3.3 Does it fit? — No.

Free **now**: root **1,150 GB** (`df`) · DISK_1 NVMe **546 GB**. Data_1 (63 GB), Data_2 (0),
EXTERNAL_3 (988 MB) are **full — not options**.
⚠️ `PROGRAM_SPEC` §4 reasons against "**~1.85 TB free**". That is already **stale by 0.7 TB**; the
"not a blocker" conclusion it supports does not survive the current `df`.

| scenario | needed | vs 1,150 GB root | vs 1,696 GB all-in |
|---|---:|---:|---:|
| **[A] campaign as-is (M1+M2, no expansion)** | **1,078 GB** | **fits, +72 GB** | +618 GB |
| **[B] + expansion, crops accumulated (verbatim)** | **2,092 GB** | −942 GB | **−396 GB ✗** |
| **[B'] + expansion, crops accumulated (native-q90)** | **2,362 GB** | −1,212 GB | **−666 GB ✗** |
| **[C] + expansion, chunked-streaming** | **1,582 GB peak** → 1,286 after fov90 reclaim | −136 GB | **+410 GB ✓ (thin)** |

[A] = 650 GB crops + 276 GB embeddings + 152 GB pipeline (0.3 TB pro-rated to 6.99M).
Expansion adds 261 GB embeddings + 144 GB pipeline **irreducibly** (those are the deliverable).

**[A] fits with a +72 GB margin — that is not a margin, it is a rounding error.** The campaign
without any expansion is already at the edge.

### 3.4 The way it fits: stream the expansion, don't accumulate it

The 609 GB of expansion crops is **transient by PROGRAM_SPEC's own policy** ("expansion crops are
deleted after all-3-backbone extraction with a retained QC sample") and the retrieve‖extract
pattern already runs live as `v2stream-7b`. If WS-C downloads a chunk → extracts **all three
backbones** → deletes that chunk's crops, peak crop storage is **one working chunk (~100 GB)**
instead of 609 GB. That is scenario [C]: **fits, ~410 GB margin, using the NVMe**.

**Condition — one download must feed all three backbones before deletion.** Three separate passes
would re-download 609 GB each: **+1.2 TB of bandwidth = +4–5 days on a 100 Mbit link**, to save
nothing. (PROGRAM_SPEC rejects *decode* fusion on GPU-time grounds — that verdict is about compute
and does not apply here; sequential forwards over a resident chunk cost the same GPU time and save
two downloads.)

### 3.5 ⚠️ The disk fills in ~3 days regardless

Measured over two windows (15 min, 23 min — rates agree to 0.15%):

```
crop tree growth   14.18 GB/h  =  340 GB/day
net disk fill      15.91 GB/h  =  382 GB/day
root free                        1,150 GB
                                 -> ~3.0 days to FULL, with NO expansion
```

This is not an expansion problem — it is a **campaign** problem arriving in ~72 h. [A] says the
campaign lands at ~1,078 GB against 1,150 GB free, i.e. it finishes **just** inside the disk if
nothing else is written. **The 296 GB fov90 reclaim after the M1 7B pass is the only real slack,
and it is currently the difference between finishing and a full disk.** Recommend the orchestrator
treat the fov90 deletion as **scheduled**, not opportunistic.

**Cross-check — two unrelated methods agree within 6%.** §3.1's itemized budget (measured
bytes/pano × target panos + embeddings + pipeline = **1,078 GB** still to write) and the observed
fill rate (**1,150 GB free ÷ 382 GB/day = 3.01 days**; 1,078 ÷ 382 = **2.82 days to write [A]**)
are the same statement reached from byte accounting and from `df`/`du` respectively. They are not
derived from each other. That agreement is why the "does not fit" verdict in §3.3 should be
treated as solid rather than as a modelling artifact.
*(Caveat in the safe direction: the fill rate will fall as google/apple finish downloading, so 3.0
days is the pessimistic end — but the itemized budget does not depend on the rate at all.)*

---

## 4. GPU

Rates are `PROGRAM_SPEC`'s measured values (7B **14.87 img/s** compiled · AIM-7B **104.9 img/s**
@224 stop-at-19 · V-JEPA2 **13.4 ms/img**). Frames are this lane's gated counts.

| set | frames | 7B | AIM | vjepa2 | **total (3 backbones)** |
|---|---:|---:|---:|---:|---:|
| **Policy B (recommended)** | 6,617,232 | **5.15 d** | 0.73 d | 1.03 d | **6.91 GPU-d** |
| Policy A | 6,237,713 | 4.86 d | 0.69 d | 0.97 d | 6.51 GPU-d |
| STAGING's M3 line | 6,840,000 | 5.32 d | 0.75 d | 1.06 d | 7.14 GPU-d |

**STAGING's M3 line is wrong and should be corrected.** It reads "+6.84M ≈ 6.6 d" for the 7B. At
the compiled 14.87 img/s, 6.84M is **5.32 d**; 6.6 d implies **12.0 img/s — the eager rate** —
even though the same document's budget table pins 14.87 and derives its 13.5 d ladder total from
it. The doc is internally inconsistent. **Corrected for the gate: M3 7B = 5.15 d**, i.e. STAGING's
M3 line is **~1.4 d pessimistic**.

Policy A saves **0.40 GPU-days** and discards 379,519 frames that their own sequence-mates measure
as perspective. This lane's arithmetic **independently confirms the spec's Policy-B recommendation**
— A is not worth it.

---

## 5. Honest end-to-end

**The GPU is the critical path; the download is not.**

```
download 6.62M frames   1.9 - 2.5 d   (measured; 609 GB over a 100 Mbit link)
GPU 3 backbones         6.91 d        (7B 5.15 + AIM 0.73 + vjepa2 1.03, one 5090, serialized)
```

Downloads run **concurrently** with extraction (that is what `v2stream-7b` does), so the
expansion's wall-clock is `max(2.5, 6.91) ≈ 6.9 days`, not the sum.

| | GPU critical path |
|---|---:|
| M1 + M2 (current campaign) | ~10 d |
| **+ WS-C expansion** | **+6.91 d** |
| **total** | **~17 d** |

**Does it extend the critical path? Yes — by ~6.9 GPU-days (~+69%).** The download does not: its
1.9–2.5 d hides entirely under the GPU time, *provided* it is overlapped. What the expansion cannot
hide is the GPU, because all three backbones share one 5090.

Against the other lanes' downloads (apple 2.33 d, google ~1 d): the expansion's download is
**larger than both combined** and shares the same 100 Mbit link. Starting it **after** they drain
costs nothing on the critical path (the GPU is busy either way) and avoids slowing them down.

---

## 6. Recommendations

1. **Do not accumulate the expansion crops.** Chunked stream: download → all 3 backbones → delete
   the chunk (retain the QC sample). This is the difference between **−396 GB (impossible)** and
   **+410 GB (feasible)**. It is also already PROGRAM_SPEC's stated policy.
2. **Store the downloaded JPEG verbatim** — do not re-encode. Measured: re-encoding at q90 costs
   **+44% bytes** and *loses* information. Saves 271 GB on the expansion, ~36 GB on the seq lane.
3. **Enlist the DISK_1 NVMe (546 GB).** Without it, [C] is 136 GB short on root alone. It is
   internal NVMe, so it will not bottleneck extraction the way the USB drives would.
4. **Schedule the fov90 reclaim (296 GB) as a gated step** after the M1 7B pass. It is currently
   load-bearing for a campaign that has ~3 days of disk left.
5. **Fix the two constants**: crops are **~88–135 kB**, not 43.4 kB (PROGRAM_SPEC §4 / STAGING);
   M3 7B is **5.15 d**, not 6.6 d (STAGING). And PROGRAM_SPEC §4's "~1.85 TB free" is now 1.15 TB —
   the "not a blocker" line must be re-derived.
6. **Start the expansion download after google/apple drain.** One 100 Mbit link; the GPU is the
   critical path regardless, so there is no wall-clock reason to contend.

## 7. Limits of this measurement

- **Rate is contended.** Every download number was taken while google+apple were pulling 5.61 MB/s.
  The uncontended rate is *higher* (unknown by how much) — so **1.9–2.5 d is conservative**, which
  is the right direction for a plan. The 0.61 d link-ceiling figure is arithmetic, not observation.
- **n=1,450 fresh frames** for bytes. Median is very stable across independent draws (83,998 /
  83,534 / 83,403), so the central estimate is solid; the **mean** (92.1 kB, right-skewed, p90
  145 kB) drives bandwidth and is the less stable of the two — though it too agreed across draws
  (92,149 / 92,752 / 92,102).
- **Sustained windows are ~15–20 s.** They are linear and clean, but they do not capture hour-scale
  effects (fbcdn shaping, diurnal load, a long-run 429 regime). A multi-hour pilot would.
- **Crop projections assume current per-pano bytes hold to completion.** google is 13.5% done and
  apple 6.2%; if their remaining panos differ systematically (resolution, era), the 802.7 GB moves.
  `mapillary_pano` is 100% done, so its 26.6 GB is exact.
- **Pipeline artifacts (0.3 TB @13.8M) are pro-rated linearly.** kNN/graph structures are not
  guaranteed linear in n; this is the softest number in §3.3 and it is ~150 GB.
- **The 100 GB working-chunk figure in [C] is a design parameter I chose**, not a measurement —
  it is whatever the eventual chunk size is.

## Reproduction

| number | command / source |
|---|---|
| pool ladder + spec agreement + seeded sample | `python scripts/one_off/wsc_download_probe.py --stage pool` → `v2/wsc_probe/pool_ladder.json` |
| sustained rate (pipelined) | `--stage pilot --n 600 --concurrency 16 --graph-rate 2 --offset 180 --pipeline` |
| rate ceiling probe | `--stage pilot --n 600 --concurrency 48 --graph-rate 4 --offset 780 --pipeline` |
| raw vs native-q90 vs 518²-q90 bytes | `--stage cropsize --n 250 --offset 1400` → `v2/wsc_probe/cropsize_*.json` |
| all storage + GPU arithmetic | `python scripts/one_off/wsc_feasibility_project.py` |
| live crop bytes/dims | `tarfile` over `v2_data/corrected_crops/*/*/*.tar` (read-only) |
| targets / progress | v1 `manifest.parquet` `source`×`pano_id`; `corrected_crops/*/status/status-*.parquet` |
| NIC ceiling / live-lane RX | `/sys/class/net/enp131s0/{speed,statistics/rx_bytes}` |
| fill rate | `du -sb` + `df` over two windows (914 s, 1,406 s) |

**Token handling:** `wsc_download_probe.py` reads env → `.env` and **fails loud** — it contains no
literal and never logs the token (httpx's INFO logger is silenced: it would print the *signed* thumb
URLs). Env/`.env` are currently unset, so the run sourced the literal from `mapillary_census.py` at
call time per the brief's chain. **This re-confirms escalation §9.3: the live token is still in git
and is the only working path. Rotate it.**
