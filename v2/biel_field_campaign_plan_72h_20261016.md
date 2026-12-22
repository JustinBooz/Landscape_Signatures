# Biel field: proposed next campaign within 72 hours on the local host (2026-10-16, proposal, not launched)

User ruling 2026-10-16 (DECISIONS): the next substantive campaign must be tractable on the local hardware within 72 hours end to end, controls, validation, export and reporting included. This plan answers it with a measured budget (`v2_data/biel_field_engineering_20261016_r3/runtime_budget.json`, script `scripts/biel_field/runtime_budget_20261016.py`). It is a proposal for the user's word; nothing in it is launched. The scientific objective is unchanged: the 15 km Biel visual / within-image spatial / geographic / conceptual representation; the outer test (55,321 rows) stays sealed throughout.

## 1. The question the campaign answers

The completed campaign (2026-10-15/16) left one decision open: is the weak geographic prediction a weak **read-out** (the density head) or a weak **representation** (the shared code)? The repaired engineering (r3) can answer it on fixed codes without new production fits: read-out heads trained by the proper score of the actual decoded predictive, on the preserved detached representation and on the frozen-v3 control, under one held-in and three held-out protocols, against the raw-teacher nearest-capture reference. The guarded joint variants (`aligned`, `joint_regularized`) are a **second** question (representation change) and are not in this 72 h block: their development fits with matched controls cost about 30 h of fitting alone (measured epoch times 637–991 s on the 178,684 rows) and are proposed as the next block, conditional on this one.

## 2. Measured throughput (RTX 4090, this host; nothing assumed from the RTX 5090)

| item | measurement | source |
| --- | --- | --- |
| code cache, one model | 95–115 rows/s on 512-row chunks (reader start-up included), 204 rows/s on 2,048-row chunks; steady reader rate 359 rows/s (2026-10-14) | `cache/*/manifest.json` estimates; population 220,105 rows → 0.64 h conservative, 0.17 h at the steady rate; 3.56 GB per model |
| head epoch, decoded K = 8 (S_k = 4, batch 256) | 6.88 s at 18,432 rows → **67 s at 178,684 rows** | `readout/timing16k_b/heads/decoded_k8/status.json` (2 epochs) |
| head epoch, decoded K = 16 (batch 64) | 13.6 s → **132 s** (batch 256 exceeds the 24 GiB card: measured OOM) | same run |
| head epoch, decoded K = 8 on the band target | 10.1 s → **98 s** | same run |
| head epoch, single Gaussian (decoded) | 0.93 s → **9 s**; ambient incumbent 0.10 s → **1 s** | same run |
| unconditional K = 8 (decoded) | 74 s (2,048-row measurement, conservative) | bounded run |
| read-out evaluation | 11 s per 512 rows × 4 heads → 5.4 ms per row and head (the 2,048-row timing evaluation ran at 4.4 ms) | bounded runs |
| representation fit, 178,684 rows | detached 637 s/epoch (36 epochs, 6.4 h); frozen-heads control 1,115 s/epoch (13 epochs, 4.0 h) | preserved campaign `fits/*/status.json` |
| memory | fits 3.0 GB card; read-out evaluation batches of 128 under 24 GiB; host RAM 125 GiB; root volume ≈ 187 GB free | bounded runs |

Uncertainty: head costs are linear extrapolations in rows from an 18,432-row measurement (8× the first bound; the per-epoch fixed overhead is amortised at that size, so the 2,048-row figures were 10–60 % higher); the unconditional head keeps the more conservative 2,048-row figure; cache rates depend on the external SSD and the page cache (the conservative first-chunk figure is used). Every stage below is budgeted at its **epoch cap**, i.e. as if patience never stopped a head; patience 8 with min-delta 1e-4 is expected to stop most heads earlier (the campaign's heads stopped at 13–44 epochs).

## 3. Stages, caps and budget (worst case at the caps)

| stage | content | head fits | worst-case hours |
| --- | --- | --- | --- |
| 0 | full code caches for `prod_geo_detached` and `prod_frozen_v3_heads` (one reader pass each, 7.1 GB) + diagnostics | — | 1.5 (likely 0.5) |
| 1 core, held-in | per cache: decoded K = 8, incumbent ambient K = 8, unconditional K = 8 (decoded), single Gaussian (decoded); protocol `readout_only` (fit 90 % / stop 10 % of the training rows by capture; scored = all 41,421 validation rows); references: own code, nearest captures decoded and raw teacher | 8 | 6.2 (5.4 training + 0.5 evaluation) |
| 2 held-out confirmation on the production caches | the same four heads under `capture_fold:0`, `territory_fold:0`, `region_fold:3` (scored = the held fold; **read-out generalisation only**: the production adapter saw every training row, disclosed in every scores file) | 24 | 14.7 (12.9 + 1.3) |
| 3 unseen-adapter territory | fit `geo_detached` and `frozen_v3_heads` **outside region fold 3** (`--region-fold 3`, caps 40 / 20 epochs, patience 8, the held fold is the stop set and the scored set, as in the campaign's stage A), chain evaluate / export / reproduce; caches of both fold adapters; the four core heads under `region_fold:3`; the only claim about unseen territory with an adapter that never saw it (the frozen foundation's exposure stays disclosed) | 8 (+ 2 representation fits) | 17.0 (10.5 fits + 1.3 caches + 4.7 read-outs) |
| core total | | 40 | **39.3** |
| reporting / validation margin | reproduce, receipts, plots, report | | 4.0 |
| contingency reserve (15 % of the core) | reader faults, resumes, a repeated stage | | 5.9 |
| **core plus margins** | | | **49.2 of 72** |
| 4 optional sensitivities | on the better cache, `readout_only` only: K = 1, 4, 16 (batch 64), σ ∈ [0.05, 0.5] and [0.2, 4.0], coarse / fine scales, band target, ambient comparators | 8 | 9.4; admitted only if stages 0–3 finish inside 48 h; K = 16 first (in the 16k timing run it scored 0.320 against the raw-teacher 0.328 after two epochs: a bounded observation, not a result) |

Caps are scope decisions and are reported as such: a head that reaches its cap is published as **capped, not converged** (its curve shows it), never as a converged fit; row populations, the capture-balanced weighting, the fixed measurement space and the stop rule are the campaign's, unchanged. The exhaustive grid of the registry (14 heads × 2 caches × 4 protocols = 112 fits) is **not** asserted to fit 72 h (36–290 h of training at 25–200 epochs); this plan replaces it with the necessary core, matched controls, held-out confirmation and optional sensitivities.

## 4. Admission, sequencing and fallbacks

- Sequencing: serial on the RTX 4090 through the memory gate (`_gated_run.sh`, 24 GB), the per-card flock by UUID and the busy-card check (`_readout_compare_driver_20261016.sh` convention); one run lock per read-out run; every stage resumable and identity-bound (cache content, run binding, head binding). The RTX 5090 keeps the inspector; no two-card speedup is assumed (if the user frees it, stage 2 can be split across the cards with the measured 437 rows/s combined reader rate, a bonus, not a requirement).
- Admission to each stage: the previous stage's reproduce agrees and its receipts are written; the elapsed time is under the stage's cumulative worst case; otherwise stop at the stage boundary and report.
- Fallbacks, in order, each an explicit scope reduction reported in CAMPAIGN_STATUS: (a) drop stage 4; (b) in stage 2 keep `region_fold:3` and `capture_fold:0`, drop `territory_fold:0`; (c) in stage 3 keep the detached adapter and drop the frozen-heads fold control (the production control's read-outs stand in, disclosed as not fold-matched); (d) lower the decoded cap from 60 to 40 epochs with the cap reported. Nothing is traded against row populations or the measurement space.
- Resources: 7–14 GB of caches and about 10 GB of predictions on the root volume (187 GB free); 3 GB card memory for fits, under 12 GB for read-out evaluation; the inspector and the two national report units are untouched.
- Outputs: per stage `scores.json` / `reproduce.json` with the full calibration histograms, the configuration panel and the paired differences to the raw-teacher nearest captures; one dated report; CAMPAIGN_STATUS entries at stage boundaries; accepted numbers to RESULTS only after the receipt.

## 5. What this block can and cannot show

It can show whether a properly trained read-out on the detached representation beats the unconditional law, the control's read-out and the raw-teacher nearest captures, held in and held out, and whether that holds with an adapter that never saw the scored territory. It cannot show a better representation (the guarded variants are the next block), concept grounding (no verified paired text) or any human validity; the outer test stays sealed.
