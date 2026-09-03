> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 campaign schedule — critical path, overlap, and where the GPU idles

> **⚠ HISTORICAL ANALYSIS (epoch t0 = 2026-07-15).** Superseded in several particulars — fov72/M2 is
> DEAD (fov90-only decision 2026-07-16), the expansion scrape COMPLETED, the seq reshard + AIM extractor
> were built, apple was parallelized. Current state lives ONLY in `v2/CAMPAIGN_STATUS.md`.

**Analysis only. Nothing in this document was executed.** Written 2026-07-15 ~15:05 CEST against the
LIVE campaign (`v2run-google`, `v2run-mapillary_pano`, `v2run-apple`, `v2stream-7b` — all four
`active` before and after; no unit touched, no script edited, no campaign directory written).

**Reference epoch `t0` = 2026-07-15 14:53:49 CEST** — the google lane's restart at the 160 tile-rps
ceiling (the AIMD-fix generation). All ETAs below are relative to `t0`.

---

## 0. TL;DR

1. **The GPU is the true critical path — ~16.8 GPU-days of extraction — but only if it is kept fed.
   As the campaign is configured right now it will NOT be.** A ~1.9-GPU-day starvation window opens
   at **t0+3.4 d** and closes at **t0+6.0 d**, caused entirely by the apple lane.
2. **The apple lane is running ~6.4× slower than budgeted: 1.06 s/pano measured, vs the 0.154 s/pano
   in the budget → 6.0 days, not 0.9.** Root cause is measured, not inferred: `run_apple()` never
   touches the process pool, so apple runs **single-threaded on 1 of 24 cores while ~14 cores sit
   idle** (`pgrep -P 211765` → empty; 61.4% system idle).
3. **The fix for the GPU hole needs no new code and no new data**: ~3.2M **fov72 (M2) crops are
   [SUPERSEDED — fov72 was stopped + reclaimed (~204 GB); fov90 is the sole FOV, no fov72 crop set exists] ~~already being written to disk~~ and were 2.54 GPU-days of work with **zero gate
   dependency**. Queued as M1-first backfill they cover the hole exactly.
4. **The M3 expansion scrape blocks nothing and can run now** — different provider (Mapillary) from
   google, and the pano lane frees Mapillary in ~2.7 h. **[HISTORICAL — the WS-C scrape is now built+run, expansion download COMPLETE 6.65M.] The WS-C scrape script did noes not
   exist**, and — more binding than any schedule argument — **its 616 GB of crops do not fit**
   (projected peak 1.66 TB vs 1.20 TB free).
5. **Two M1 prerequisites have no producer**: the `mapillary_sequence` reshard (D6 — 1.53M rows, and
   the v2 extractor **hard-refuses** the `dataset-*` tars they live in) and the AIM extractor (D17).
   The seq reshard is on the M1 critical path.
6. **Wall-clock floor with everything overlappable overlapped: ~18 days** to the last embedding
   (~2026-08-02), ~25–32 days including the WS-F downstream rebuild. Apple's 6.9× miss costs **0
   days** of that floor — but it costs **~5 days of delay on the M1 verdict**, which is the decision
   the campaign exists to produce.

---

## 1. Measured rates (live, this session)

Every row is measured from the running units. Method is stated so each can be re-derived.

| lane / stage | measured | method |
|---|--:|---|
| **7B extraction** | **14.67 img/s** | `stream_7b.log`, batch 10 → batch 70: 5,760 img / 392.61 s. (Spec: 14.87 — reproduces to 0.99×.) |
| **google, avg since t0** | **3.45 panos/s** attempted, **3.32 ok/s** | `run_google.log`: 2,000 panos in 580 s; ok 1,924 |
| google, marginal | 2.78 – 4.17 panos/s (sawtooth) | successive 500-pano progress intervals |
| google operating tile rate | **~100 tile-rps** vs the 160 ceiling | 3.45 panos/s × ~29 tiles/pano (zoom 3 ⇒ 7×4 tiles) |
| google throttle churn | **55 AIMD backoffs in 11 min** (~5/min) | `/usr/bin/grep -c BACKOFF run_google.log` |
| google attrition | **96.2% ok** (3.2% drop, 0.65% transient) | ok 1,924 / 2,000 |
| **mapillary_pano** | **3.85 panos/s** attempted, **2.64 ok/s** | `run_mapillary_pano.log`: 2,000 in 520 s |
| pano attrition | **68.6% ok — 31.4% permanent drop** (http400) | drop 628 / 2,000 |
| **apple** | **0.94 panos/s marginal (1.06 s/pano)** | `corrected-apple-000001.tar.part`: +787 members / 139 s ÷ 6 members-per-pano |
| apple, incl. cold start | 0.76 panos/s | 4,548 members ⇒ 758 panos in ~996 s |
| **apple parallelism** | **1 busy thread, 0 child processes, 84.7% of ONE core** | `ps -Lo -p 211765` (12 helper threads at 0.0%); `pgrep -P 211765` → empty |
| system CPU | **61.4% idle (~14.7 of 24 cores free)**, load 9.03 | `mpstat 1 1` |
| GPU | 100% util, 22.85 / 32.61 GB | `nvidia-smi` |
| crop size | **~90 kB/crop**, 4 crops/pano ⇒ ~358 kB/pano/variant | `corrected-google-000002.tar`: 103.4 MB / 1,140 jpg |
| root disk | **1.20 TB free** (`/dev/nvme1n1p2`, 3.6 T, 66% used) | `df -h` |

**Not measured / unknown (flagged, never presented as fact):** the WS-C expansion scrape rate (no
script exists); AIM-7B's 104.9 img/s and V-JEPA2's 13.4 ms/img (taken from the brief — AIM has no
code, weights, or env yet per D17, so its figure is unverifiable here); M1/M2/M3 clustering
wall-clock (extrapolated from v1-known scale + the `seqprobe.log` FAISS rate of 5,890 vec/s @4096-D).

### 1.1 The google AIMD incident and its fix — reading the live log

The 14:46:27 generation ran a **384** tile-rps ceiling with per-response halving and **collapsed
384 → 0.5 rps in ~6 minutes** (12 halvings; the same signature the code's own docstring records as
"281 → 0.5 rps in seconds"). The 14:53:49 generation carries the fix — `PENALTY_COOLDOWN_S = 2.0`
(one halving per *episode*, not per response) and `RATE_FLOOR_FRAC = 0.05` (floor is a fraction of
the ceiling) — at a **160** ceiling. It is stable: the rate now sawtooths ~60 → 160 and the lane
sustains 3.45 panos/s.

**Interpretation (stated as inference, not measurement):** at ~100 operating tile-rps against a 160
ceiling with ~5 backoffs/min, **google's server-side limiter — not the configured ceiling — is the
binding constraint.** The sweep's 9.68 panos/s (281 tile-rps) was a 31-second burst; it did not run
long enough to trip the limiter and is not a sustainable production rate. Raising the ceiling will
not help; the sweep number should not be used for planning.

---

## 2. Corpus arithmetic at measured attrition

| set | pre-attrition (docs) | **at measured attrition** |
|---|--:|--:|
| google fov90 | 3,256,718 | 805,004 × 0.962 × 4 = **3.098M** |
| apple fov_capped | 1,955,792 | 486,864 × 1.00 × 4 = **1.947M** |
| mapillary_pano fov90 | 248,190 | (39,999 × 0.686 + 1,799) × 4 = **0.117M** |
| **corrected core (fov90)** | 5,460,700 | **5.162M** (−5.5%) |
| + mapillary_sequence re-extract (D6) | 1,531,942 | 1.530M |
| **M1** | "~7.0M" | **6.692M** |
| **M2** (google+pano fov72) | "+3.5M" | **3.215M** |
| **M3** (expansion) | +6.84M | 6.840M (unverified — no scrape) |
| **final corpus (all 3 backbones)** | ~13.8M | **13.532M** |

> ⚠ **The pano lane's 31.4% drop rate is a composition finding, not just a number.** The planned
> 248,190 pano images become ~117k — a **53% loss of the mapillary_pano lane** (the count shortfall
> is partly a worklist question: the lane's worklist is 41,798 panos, which × 4 crops ≈ 167k, not
> 248,190 — that gap is *not explained* by this analysis and is owed). The http400s are being written
> as **permanent** drops (`done_panos` tag `*`, never reattempted). If they are genuine absences,
> fine. If they are a client/token artifact — the log does warn `MAPILLARY_TOKEN not in env or .env
> -- using embedded literal fallback` — then the campaign is **irreversibly burning 31% of the pano
> lane**. This is cheap to check against a handful of ids and worth checking before the lane drains
> in ~2.7 h. It is not a schedule item; it is a data-integrity item.

### 2.1 GPU-day budget (recomputed at the measured 14.67 img/s)

| pass | images | GPU-days |
|---|--:|--:|
| 7B M1 | 6.692M | **5.28** |
| 7B M2 (fov72) | 3.215M | **2.54** |
| 7B M3 (expansion) | 6.840M | **5.40** |
| **7B ladder** | 16.75M | **13.21** |
| AIM-7B @104.9 img/s | 13.532M | **1.49** |
| V-JEPA2 @13.4 ms/img | 13.532M | **2.10** |
| **extraction total** | | **16.80** |
| + milestone clustering GPU (FAISS kNN + cuGraph Leiden + s07 batteries, ×3 milestones) | | **~1.0 – 1.5** (est.) |
| **GPU total** | | **≈ 17.8 – 18.3** |

This reproduces STAGING's "≈17–18 GPU-days" — **but note STAGING's per-milestone column is
internally inconsistent with its own total.** The rows (M1 6.7 d + M2 3.4 d + M3 6.6 d = 16.7 d) are
computed at the **eager 12.0 img/s** rate; the total (13.5) is at the **compiled 14.87**. At the
measured compiled rate the rows are **5.28 / 2.54 / 5.40**. Anyone reading the ladder table for
scheduling gets ~25% too pessimistic per-milestone numbers.

---

## 3. The dependency DAG — what TRULY blocks what

```mermaid
graph LR
  subgraph NET["network — 3 DIFFERENT providers, no shared limiter"]
    G["google re-crop<br/>805k panos @3.45/s<br/><b>2.70 d</b><br/>net: streetviewpixels-pa"]
    P["pano re-crop<br/>40k panos @3.85/s<br/><b>2.7 h</b><br/>net: graph.mapillary.com"]
    A["apple re-crop<br/>487k panos @0.94/s<br/><b>6.0 d</b> ⚠ 1 core<br/>net: apple coverage tiles<br/>+ USB Data_1"]
    X["WS-C expansion scrape<br/>6.65M frames<br/><b>BUILT+RUN (download COMPLETE)</b><br/>net: mapillary"]
  end
  subgraph DISK["crops on disk"]
    C90["fov90 + fov_capped<br/>5.16M imgs / 476 GB"]
    C72["fov72<br/>3.22M imgs / 297 GB<br/><b>already landing NOW</b>"]
    XS["expansion crops<br/>6.84M / 616 GB ⚠ no room"]
  end
  R["seq reshard<br/>1.53M rows<br/><b>SCRIPT DOES NOT EXIST</b><br/>USB Data_1 + EXTERNAL_3<br/>v2 extractor REFUSES dataset-*"]
  SQ["corrected seq tars<br/>1.53M"]
  subgraph GPU["ONE GPU — everything below serializes"]
    E1["7B M1 · 5.28 GPU-d"]
    E2["7B M2 fov72 · 2.54 GPU-d"]
    E3["7B M3 · 5.40 GPU-d"]
    AI["AIM · 1.49 GPU-d<br/>⚠ extractor unwritten (D17)"]
    VJ["V-JEPA2 · 2.10 GPU-d"]
  end
  V1["M1 clustering + gates<br/>G1-G7 verdict"]
  MG["M3 MERGE<br/>(the ONLY gated edge)"]
  WF["WS-F downstream<br/>@13.5M · 1-2 weeks"]

  G --> C90; G --> C72; P --> C90; P --> C72; A --> C90
  R --> SQ
  C90 --> E1; SQ --> E1
  C72 --> E2
  X --> XS --> E3
  E1 --> V1
  V1 -. "gates the MERGE only,<br/>NOT any extraction" .-> MG
  E3 --> MG
  C90 --> AI; SQ --> AI; XS --> AI
  C90 --> VJ; SQ --> VJ; XS --> VJ
  MG --> WF; AI --> WF; VJ --> WF
```

**The load-bearing reading of this DAG:**

- **`X` (expansion scrape) → `E3` is the ONLY thing the M1 verdict is near, and the verdict does not
  touch it.** The gated edge is `V1 ⇢ MG` — the **merge** into clustering. The scrape, the crops, and
  the M3 *extraction* have **no dependency on M1 whatsoever**. Answering the question directly:
  **no, the M3 expansion scrape blocks nothing on the M1 critical path, and yes, it can run now** —
  it is pure network against Mapillary, a different provider from google, and the pano lane releases
  Mapillary in ~2.7 h. **The blocker is not the DAG; it is (a) the script is built and has run (expansion download complete, 6.65M) and (b) disk
  (§7).**
- **`R` (seq reshard) → `E1` is on the M1 critical path and has no producer.** M1 = corrected core
  **+ 1.53M re-extracted seq** (D6). Those rows live in `dataset-unified-*` tars, and
  `extract_7b_embeddings.py --v2` **hard-refuses `dataset-*` basenames** (`V2_REFUSED_PREFIX`, a
  deliberate D16 guard). So 1.53M M1 images — 1.2 GPU-days, ~23% of M1 — are **not extractable
  today by any path**. Nothing in the live campaign is producing them.
- **`AI` (AIM) has no extractor** (D17: "no AIM code, weights, or environment exists yet"). It sits
  at the end of a ~17-day chain. Its 1.49-GPU-day figure is an unverified estimate.
- **Every GPU box serializes** (one 5090; repo rule: one GPU job at a time). The GPU boxes sum to
  16.8 GPU-days and that sum *is* the floor.
- **The three network lanes do not contend.** google (streetviewpixels-pa), Mapillary
  (graph.mapillary.com), Apple (coverage tiles) are three separate limiters. The only Mapillary
  collision is pano ↔ expansion, and pano ends in 2.7 h.

---

## 4. The critical path, with numbers

### 4.1 Supply vs. demand

GPU demand: **14.67 img/s**. M1 (fov90) supply, at measured rates:

| lane | img/s into the M1 queue | until |
|---|--:|---|
| google | 3.45 × 0.962 × 4 = **13.3** | t0+2.70 d |
| pano | 2.64 × 4 = **10.6** | t0+2.7 h |
| apple | 0.94 × 4 = **3.8** | t0+6.0 d |
| seq | **0** — blocked, no reshard | — |

| phase | window | supply | vs 14.67 demand | backlog |
|---|---|--:|---|--:|
| A | t0 → +2.7 h | 27.7 img/s | +13.0 surplus | → 126k imgs |
| B | +2.7 h → +2.70 d | 17.1 img/s | +2.4 surplus | → **663k imgs = 0.52 GPU-d buffer** |
| C | +2.70 d → **+3.41 d** | 3.8 img/s (apple only) | −10.87 deficit | buffer drains |
| **C′** | **+3.41 d → +6.0 d** | 3.8 img/s | **GPU at 26% duty** | **⚠ ~1.92 GPU-days lost** |

### 4.2 The two chains

**Chain 1 — GPU (the true critical path): ≈ 17.8–18.3 GPU-days → last embedding ≈ t0+18 d
(~2026-08-02).** This is the floor and nothing shortens it except GPU throughput itself (already
measured: compile gives +22%; larger batch gives exactly 0).

**Chain 2 — the M1 verdict (the campaign's actual decision):**
`apple 6.0 d` → M1 extraction tail (~+0.1 d under an M1-first policy) → seq reshard **(unwritten)** →
manifest / identity bridge / provenance audit → s01–s04 → clustering + rigor battery (~2–4 d at 6.7M,
v1-known scale, **contends with the GPU**) → **M1 verdict ≈ t0 + 8–10 d.**
With apple parallelized: **≈ t0 + 3–5 d.**

**Wall-clock floor if everything overlappable overlaps: ~18 days to the last embedding**, then WS-F
at 13.5M (1–2 weeks) → **~25–32 days end-to-end.** Apple's 6.0 d, google's 2.70 d, and the expansion
scrape (if ≤9 d) all sit *inside* the 18-day GPU envelope and cost nothing — **provided the GPU is
never allowed to starve.**

### 4.3 Is apple on the critical path?

**No — and that is the counter-intuitive result worth being precise about.** apple at 6.0 d < 18 GPU-d,
so its 6.9× miss does **not** move the end-to-end floor *provided filler work is queued*. What it
actually costs:
- **~1.92 GPU-days of idle** if no filler is queued (then it *does* move the floor, to ~20 d).
- **~5 days of delay on the M1 verdict** — which gates the M3 merge and therefore the whole
  interpretation ladder. This is the real cost, and it is a decision-latency cost, not a throughput
  cost.

---

## 5. Q4 answered explicitly — is the GPU the bottleneck, or does it idle?

**End-to-end, the GPU is the bottleneck: 16.8 GPU-days of extraction against a 6.0-day crop phase and
a 2.7-day google lane. But it is not the bottleneck continuously, and as configured today it will
idle.**

| idle source | window | GPU-days lost | avoidable? |
|---|---|--:|---|
| **apple-only supply phase (C′)** | t0+3.41 d → t0+6.0 d, 74% idle | **~1.92** | **Yes** — queue fov72 (zero new code), or parallelize apple |
| **seq gap** | wherever M1 drains before the reshard exists | up to **1.20** | Yes — write the reshard |
| **M3 gap** | if the expansion scrape starts only after the M1 verdict (t0+8–10 d) | up to **~5** | Yes — start the scrape early (but see §7 disk) |
| **stream poll granularity** | 600 s sleep per drained pass | ≤0.007 per drain | Mostly benign; observable **right now** — the stream is on shard 11/12 of the 12 pilot tars and google's next tar finalizes at 5,000 panos (~t0+24 min), so a ~10-min idle is imminent |
| **milestone clustering** | M1/M2/M3 kNN+Leiden compete with extraction | ~1.0–1.5 (a tax, not idle) | Schedule, don't parallelize (one GPU job at a time) |

**Worst realistic case (no action): ~8 GPU-days of idle → ~26 days instead of ~18.**
**Best case (fov72 backfill + seq reshard + early scrape): ~0 idle → ~18 days.**

---

## 6. Ranked overlap opportunities

Ranked by *value of the decision unlocked*, not raw days — because apple is sub-critical for
throughput but critical for the M1 verdict.

### #1 — Parallelize the apple lane across tar groups
**Expected saving: apple 6.0 d → ~1.0 d at 6 workers; pulls the M1 verdict ~5 days earlier
(t0+8–10 → t0+3–5 d); removes the 1.92-GPU-day starvation hole at its root.**

The evidence is direct, not inferred:
- `pgrep -P 211765` → **empty**. `ps -Lo -p 211765` → one thread at 84.7%, twelve at 0.0%.
- `_ppool()` (the `ProcessPoolExecutor`, `REPROJECT_POOL_WORKERS`, default 4) is referenced at
  exactly two call sites: `_emit_crops` (line 675 — the async google/bing/pano path) and `_pool_run`
  (line 694). **`run_apple()` calls neither.** Its decode → `apple_face_to_rect` → `_pack_crop`
  chain runs inline in the main thread.
- The campaign script exports `REPROJECT_POOL_WORKERS=6` for apple. **That export is a no-op**, and
  its comment (`# CPU + USB tar-sequential; no network knobs`) is doubly wrong: apple *does* use the
  network (`_tile()` → `lookaround.get_coverage_tile_by_latlon`, throttled by `SyncThrottle`).
- 84.7% of one core with only 7.1 MB/s of USB reads ⇒ **CPU-bound, not IO-bound** ⇒ it parallelizes.
- The work is embarrassingly parallel across **4,813 tar groups**, and ~14.7 cores are idle.

**On the 0.154 s/pano budget figure:** the live lane does **1.06 s/pano**. I could not locate the
provenance of 0.154 in the logs or docs. **Hypothesis, explicitly not a measurement:** 1.06 / 0.154 =
6.9× ≈ the 6 pool workers the campaign script exports but apple never uses — i.e. the budget may have
been taken from a parallel probe, or divided by a worker count the production path never had. Either
way, **0.9 d is not reproducible from the running lane and should not be planned against.**

**Risks:**
- `reproject_fix.py` is **in use and must not be edited or restarted** under the current constraints.
  Any fix is a *next* apple generation, resumed from the ledger (which is designed for exactly this:
  done-on-finalize, `.part` re-processed on resume — a restart costs only the current `.part`).
- **`ShardWriter` is explicitly not concurrency-safe.** A parallel apple must keep the single-writer
  discipline `_pool_run` already implements (N workers → one writer coroutine).
- **USB seek contention.** Each tar group is one front-to-back pass; parallelism must be capped
  **per mount** (Data_1 holds 1,744 unified + 185 apple-recovery tars), not globally.
- **Memory:** `APPLE_BUF_CAP` is 4 GB *per group*; N workers ⇒ N×4 GB against 63 GB available.
- Repo memory `[[feedback_concurrent_lane_oversubscription]]`: many CPU lanes → BLAS-thread
  segfaults (rc=139) + starvation. Cap `OMP_NUM_THREADS`/BLAS threads per worker; 6 workers against
  14 idle cores is comfortable, 16 is not.

### #2 — [SUPERSEDED — fov72 deleted/reclaimed; no fov72 backfill exists] ~~Queue the fov72 (M2) crops as GPU backfill~~
**Expected saving: ~1.92 GPU-days (the entire C′ hole). Zero new code, zero new data.**

3.22M fov72 images = **2.54 GPU-days** of work with **no gate dependency**, already accumulating on
disk (`google/fov72/corrected-google-000009.tar.part` was 836 MB at 15:04). The stream driver's
`DIRS` list deliberately covers only the three fov90/fov_capped dirs. Adding the two fov72 dirs is a
one-line change to `_run_v2_stream_extract.sh` (not one of the pinned in-use files).

**Risk — and it is the important one:** if fov72 is added naively it **interleaves** into the same
pass and delays M1 completion by up to 2.5 d, pushing the M1 verdict *later*. The correct policy is
**M1-first, fov72 only as backfill**: add the fov72 dirs only when the fov90/fov_capped set is fully
drained (i.e. the GPU has caught up to the crop lanes). That is a driver change, not a code change to
the extractor. Secondary risk: fov72 is transient (D8/D14) and costs 297 GB while it waits for the
G3-M2 verdict — see §7.

### #3 — Write and run the `mapillary_sequence` reshard early
**Expected: unblocks 1.53M M1 images (1.20 GPU-days, 23% of M1). It is a hard M1 prerequisite,
not an optimization.**

D6 dropped the seq embedding reuse; D16 made the v2 extractor refuse `dataset-*`. Nothing bridges
those two decisions. The reshard reads `dataset-unified-*` (1,744 tars on Data_1 + 993 on
EXTERNAL_3 ≈ 2.7 TB) and re-emits the seq members as `corrected-*` / `expansion-*` tars.

**Risks:**
- **Direct USB contention with apple on Data_1** — the collision the brief flags. Mitigation: run the
  reshard against **EXTERNAL_3 first** (apple's open fds are on Data_1 right now), or defer the
  Data_1 half until apple drains that mount.
- **EXTERNAL_3 and Data_2 are 100% full (0 B / 988 MB free)** — the reshard output must go to the
  root volume or `DISK_1`, and must be counted in §7.
- Est. ~0.3–0.5 d USB-bound if uncontended; **unmeasured** — no such pass has been run.

### #4 — Start the WS-C expansion scrape now
**Expected saving: up to ~5 days end-to-end** (the difference between the scrape overlapping the
9-day GPU runway and being deferred to the M1 verdict at t0+8–10 d).

The DAG permits it unconditionally (§3). Provider-wise it is free: Mapillary ≠ google, and pano
releases Mapillary in 2.7 h. CPU-wise it is free: ~14 idle cores.

**Risks, in order of severity:**
1. **Disk — this is the actual blocker, not the schedule.** 616 GB of expansion crops against a
   projected ~360 GB free once the core crops land (§7). **It does not fit.** The scrape must be
   **chunked** (scrape ~1M → extract all 3 backbones → delete crops → repeat), which is what D14's
   transient policy already implies but which the 6.84M single-batch framing hides. Chunking to ~1M
   frames = 90 GB/chunk is comfortable — but it forces 7B/AIM/V-JEPA2 to interleave per chunk, which
   collides with "one GPU job at a time" and with the AIM extractor not existing.
2. **Built and run — expansion download complete (6.65M).** Build cost is the real gate on this item, and it carries registered
   contracts: `camera_type`/`make`/`model` per frame (D7, O9 input), `thumb_1024` pinned,
   **seeded global random order** so truncation is composition-unbiased (D11), `is_pano` excluded
   (D7 — and the exact recount is still owed).
3. 2.7 h of Mapillary contention with the pano lane — trivially avoided by starting after pano drains.
4. The pano lane's 31.4% http400 rate is a **warning about Mapillary's behavior against this token**
   that should be understood *before* pointing a 6.84M-frame scrape at the same endpoint.

### #5 — Stand up the AIM lane during the crop window
**Expected saving: removes an unwritten dependency from the end of a 17-day chain. ~0 GPU contention
if done now.**

D17 owes `extract_aim_embeddings.py`, the weights, the env, the width pin, and the **pre-registered
frozen probe**. None exist. All of it can be built and probed against **v1 data** — no v2 crop
dependency at all — during the 6-day crop window while ~14 cores idle. The probe itself is a labeled
slice (minutes of GPU). Deferring it risks discovering an AIM blocker at t0+16 d.

**Risk:** GPU contention with the 7B stream — keep the probe to a small slice and schedule it into a
drain window; do not run a second sustained GPU job.

### #6 — Do NOT tune the google throttle
**Expected saving: ~0.3–0.5 d at best. Recommendation: leave it alone.**

google is at ~100 operating tile-rps against a 160 ceiling with ~5 backoffs/min — the sawtooth wastes
the top third of the range, and a ceiling nearer ~110–120 with gentler recovery would trim 503 waste.
But google finishes at **2.70 d, deep inside the 18-day envelope — it is not on the critical path**,
and the 14:46 collapse (384 → 0.5 rps) is a live demonstration of what touching this costs. The
sweep's 9.68 panos/s is a 31-second burst and must not be planned against.

---

## 7. The constraint nobody has costed: disk

**This is more binding than any scheduling question in this document.**

| item | GB | note |
|---|--:|---|
| google crops, both variants | **576** | 805,004 × 358 kB × 2 |
| apple crops | **171** | 486,864 × 352 kB |
| pano crops, both variants | **21** | |
| **core crops peak** | **768** | of which fov72 ≈ **297 GB transient** (retained to the G3-M2 verdict, D14) |
| expansion crops | **616** | 6.84M × 90 kB |
| 7B `.pt` (13.5M × 4096 × fp16) | 111 | |
| AIM `.pt` (13.5M × 4096) | 111 | |
| V-JEPA2 `.pt` (13.5M × 1664) | 45 | |
| **projected peak** | **≈ 1,651** | **vs 1,203 GB free** (`df`: 1.2 T avail on `/`) |

**PROGRAM_SPEC §4 states "corrected crops ~0.6 TB" and "≈1.44 TB against ~1.85 TB free."** Measured
today: **the core crops alone project to 0.77 TB** (+28% vs the 0.6 TB line, because the dual-FOV
emission doubles google and pano), and **`df` reports 1.20 TB free, not 1.85 TB** — a 0.65 TB gap
against the doc's premise.

**Timing of the wall:** google's two variants accumulate at 3.45 panos/s × 723 kB = **2.5 MB/s**, plus
apple at 0.33 MB/s. The core crops complete around t0+6 d at ~768 GB, leaving ~435 GB — which is
**less than the 616 GB the expansion needs**. So the expansion cannot be a single batch under any
schedule; it must be chunked, or fov72 must be deleted first (frees 297 GB → ~732 GB free vs
616 + 56 GB of M3 `.pt` = 672 GB — feasible but with <60 GB of margin, and it forfeits the D14/G3
retention guarantee that fov90 crops survive to the M2 framing verdict).

**Unused headroom worth naming:** `/media/jubooz/DISK_1` (`nvme0n1p1`) has **546 GB free** and is
NVMe, not USB. D12 pinned the crop root to the root volume and purged `External_1` references — but
nothing in D12's reasoning (assert the output root is not under `graph_pipeline/outputs/`) forbids a
second NVMe. `Data_2` (0 B free) and `EXTERNAL_3` (988 MB free) are full and unusable.

---

## 8. Q6 — serialization the docs assume that is actually unnecessary

1. **"The WS-C expansion MERGES ONLY AFTER the M1 verdict" (PROGRAM_SPEC §6) reads as a scrape/extract
   constraint.** It is not. §6 even says the scrape "may run in parallel with Phase 1" — but D1's
   emphasis ("gates scored at M1, no expansion") makes deferral the default reading. **Scrape, crop
   and M3 extraction are unconditionally safe to run early; only the clustering merge is gated.**
   Cost of the wrong reading: up to ~5 days.
2. **The M1→M2→M3 ladder reads as a serial *extraction* ladder** (STAGING's "+3.5M", "+6.84M"
   phrasing). **Extraction order is completely free; only *scoring* order is registered** (D1: gates
   at M1; D7: merge after M1). M2's 3.22M fov72 images have no gate dependency and are the natural
   filler for the apple-starvation hole.
3. **fov90/fov72 are emitted in ONE pass (D8) but consumed in two serialized milestones.** There is
   no technical reason; the dual emission was designed precisely so the FOV lever costs one download.
4. **"The re-crop (~2–3 days network/CPU) is not the critical path"** (`_run_v2_stream_extract.sh`
   header, D14, STAGING). True for google (2.70 d). **False for apple as it currently runs (6.0 d)** —
   and it is false for a reason that is fixable in an afternoon.
5. **The seq re-extraction (D6) is treated as "+2 GPU-days" with no producer step.** D6 costs it purely
   in GPU-days; D16's `dataset-*` refusal makes a reshard mandatory; no decision, script, or budget
   line covers it. It is a silent M1 blocker.
6. **The campaign script's apple comment asserts a shape apple does not have** — `REPROJECT_POOL_WORKERS=6`
   (no-op) and "no network knobs" (apple *does* fetch coverage tiles through `SyncThrottle`). The
   defaults it implies (`--max-rps` unset) apply to a network path the comment says doesn't exist.
7. **STAGING's per-milestone GPU column is eager-rate while its total is compiled-rate** (§2.1) —
   a 25% internal inconsistency in the one table the schedule is planned from.

---

## 9. Contention map (24 cores · ONE GPU · USB · network · disk)

| resource | current | headroom | collision to watch |
|---|---|---|---|
| **GPU** (1×5090, 22.85/32.61 GB) | 7B stream, 100% util | none | **Every** other GPU consumer queues: M1/M2/M3 kNN+Leiden, s07 batteries, AIM probe, AIM pass, V-JEPA2. Repo rule: one GPU job at a time (`[[feedback_sequential_driver_over_parallel_gpu_lanes]]`). |
| **CPU** (24 cores) | google 8 pool + 1 async ≈4.2 · pano 4+1 ≈3.6 · **apple 1** · 7B loader 4 ≈1.3 → **61.4% idle** | **~14.7 cores** | apple-parallel (6) + expansion scrape (8) + seq reshard (2) ≈ saturation → cap OMP/BLAS per worker (`[[feedback_concurrent_lane_oversubscription]]`: rc=139 segfaults). |
| **USB** | apple reading `Data_1/dataset-apple-recovery-*` @7.1 MB/s | large (seek-bound, not bandwidth-bound) | **apple ↔ seq reshard both want Data_1** (1,744 unified + 185 apple tars). Route the reshard to EXTERNAL_3 first. `Data_2` 0 B free, `EXTERNAL_3` 988 MB free — read-only in practice. |
| **network** | 3 independent providers | — | Only pano ↔ expansion share Mapillary; pano ends in 2.7 h. google's limiter is the binding constraint on its own lane (§1.1). |
| **disk (root)** | 1.20 TB free, crops 4.7 GB | **negative at peak (§7)** | **The real ceiling.** Projected peak 1.65 TB. `DISK_1` has 546 GB unused. |

---

## 10. Recommended schedule (analysis; requires explicit go)

| when | action | why |
|---|---|---|
| **now** | Check ~10 pano http400 ids by hand before the lane drains (~2.7 h) | 31.4% is being written as **permanent**; if it's a token artifact it is irreversible |
| **now** | Decide the disk plan (§7): chunked expansion, or `DISK_1`, or early fov72 delete | Everything downstream depends on it; the wall arrives ~t0+2.5–4 d |
| **now** | Add fov72 dirs to the stream driver **as M1-first backfill** (gated on the fov90 set draining) | Covers the entire 1.92-GPU-day hole at t0+3.41 d; no new code, no new data |
| **now** | Write the apple-parallel generation (6 workers, per-mount cap, single writer); restart the apple unit from its ledger when ready | 6.0 d → ~1.0 d; M1 verdict ~5 d earlier |
| **now** | Write the seq reshard; run the EXTERNAL_3 half first | Hard M1 prerequisite with no producer; avoids Data_1 contention with apple |
| **now** | Stand up the AIM lane + frozen probe on **v1** data (~14 idle cores) | Removes an unwritten dependency from the end of a 17-day chain |
| **now** | Write the WS-C scrape (chunked); start it after pano drains | 9-day slack if started now; ~5 d penalty if deferred to the M1 verdict |
| t0+~1 d | apple done (if parallelized) → M1 core crops complete | |
| t0+2.7 d | google done → fov72 fully on disk | M2 filler fully available |
| t0+~4 d | M1 extraction complete → **M1 clustering + gates** (schedule the GPU) | **M1 verdict ≈ t0+3–5 d** (vs 8–10 unparallelized) |
| t0+~18 d | last embedding (7B ladder + AIM + V-JEPA2) | **the floor** |
| +1–2 wk | WS-F downstream at 13.5M | ~t0+25–32 d end-to-end |

---

## 11. Assumptions, and what is NOT measured

**Assumptions** (each would move the numbers):
- Measured rates hold. google sawtooths 2.78–4.17 panos/s; I use the 580-second average 3.45. apple's
  0.94 panos/s is a 139-second marginal window; the run-average including cold start is 0.76.
- ~29 tiles/pano for google (zoom 3, 7×4). Derived from arithmetic consistency (9.68 panos/s × 29 ≈
  the 281 tile-rps in the brief), **not** from instrumenting the tile fan-out.
- 4 crops/pano and ~90 kB/crop hold for apple and the expansion as they do for google (verified for
  google and apple; **assumed** for the expansion, whose crops don't exist).
- Attrition measured on the first 2,000 panos/lane is representative. The D13 stratified pilot is the
  registered instrument for this; these are production first-2k numbers, not the pilot.
- M1/M2/M3 clustering ≈ 0.3–0.5 GPU-d each, extrapolated from v1 scale + `seqprobe.log`'s 5,890 vec/s.
- Apple parallelizes ~linearly to 6 workers (84.7% single-core CPU-bound with 7.1 MB/s IO supports
  it; **not demonstrated**).

**Explicitly not measured / speculation flagged as such:**
- **The WS-C expansion scrape rate.** No script exists. Every M3 timing above assumes it lands inside
  the ~9-day GPU runway; **that is an assumption, not a projection.** If it runs slower than ~9 GPU-days
  it becomes the critical path.
- **AIM's 104.9 img/s** and **V-JEPA2's 13.4 ms/img** — taken from the brief. AIM has no code, weights,
  or environment (D17), so nothing here verifies it. D17 itself notes the D13 pilot must re-baseline AIM.
- **The seq reshard cost** (~0.3–0.5 d USB-bound) — an estimate; no such pass has run.
- **The provenance of 0.154 s/pano** — not found. The 6-worker hypothesis in §6 #1 is a hypothesis.
- **The pano worklist gap** (41,798 panos × 4 ≈ 167k vs the 248,190 planned) — observed, unexplained,
  owed.
- **WS-F's "1–2 weeks"** — carried from PROGRAM_SPEC, unverified at 13.5M (≈2× v1 scale).
