<!-- Independent design of identity, partitions, metrics, block bootstrap, search ledger, calibration, naming and local extensions, with 38 listed ambiguities.
     Output of a sub-agent of the 2026-10-02 planning session, saved verbatim. Not an accepted result and not a contract:
     where it differs from v2/multilevel_axis_implementation_20261002.md or from Codex's plan review, those govern. -->

# Identity, partition, evaluation-statistics and selection design for the multilevel axis model

Read-only work: nothing was written, launched or queued. I had no write tool, so the design is returned here rather than in the plan file. Figures marked "measured" come from metadata-only reads I ran this session on the manifest, census, mask bits, panel, contexts and concept atlas.

## 0. Measured facts that change the design

- **Captures before support filtering: 9,945,391.**
  - Verified sequence (census-matched Mapillary): 8,249,102 (82.9 %).
  - Pair-only (mapillary_sequence frames with no census match): 125,872.
  - Parent-only: 1,270,488 (Google 771,280; Apple 485,302; unmatched mapillary_pano 13,906).
  - Image-level fallback: 299,929 (Flickr 240,825; Commons 59,104).
- **Census join on exact integer id.** Expansion and pano_ch match 100 %; mapillary_sequence 84.6 % of 819,378 frames; mapillary_pano 63.1 % of 37,669.
- **Sequences.** 64,178 are present; size median 16, 99th percentile 1,036, maximum 7,697 captures. 19,454 sequences span more than one manifest source. Every sequence has one creator, and one creator holds 42.3 % of matched captures.
- **Sample pairs.** All 388,228 pairs with both frames census-matched share one sequence. 69,583 pairs have neither frame matched; 80 have exactly one.
- **No cross-cohort overlap in this manifest.** mapillary_pano ∩ mapillary_pano_ch = 0, native ∩ pano ids = 0, sequence ∩ expansion = 0. Every (parent, suffix, image_type) slot is unique. 2,177,676 panorama parents have 4 rows and 1,741 have 2.
- **Duplicate exports in mapillary_sequence.** 93,241 frames are exported more than once (up to 13 times), giving 96,404 surplus rows. 8,606 of those frames have different mask bits across exports, so they are alternate renderings rather than byte copies. The manifest `dup_group_size` disagrees with measured multiplicity on 0.046 % of rows.
- **Coordinate defect in mapillary_sequence.** Both rows of a pair carry the same manifest coordinate, and it is frame A's. img1 rows sit within 0.5 m of their own census position in 96.2 % of cases; img2 rows in 0 %, with offsets up to 15.5 m. 84,567 captures have exports with differing coordinates.
- **Support.**
  - Zero-cell rows: 450,015, of which 80,294 are all-invalid (no patch data); no row is partially invalid.
  - One cell: 61,876 rows. Two to seven cells: 162,267 rows. Distinct bitsets: 2,085,634.
  - Supported captures P = 9,570,934; zero-support captures 374,457 (350,241 of them expansion).
  - |V_p| = 1/2/3/4 for 7,408,287 / 11,016 / 5,435 / 2,146,196 captures.
  - Supported canonical views 16,031,408; views with at least two cells 15,969,767, in 9,519,009 captures.
  - Every source has intact views (Google 173,872, the smallest share at 5.6 % of its rows).
- **Tiles.** 582 ten-km tiles are occupied, not 400–500. Captures per tile range from 2 to 629,629; the largest tile holds 6.3 %. The effective tile count is 72. By group-median block: 10 km gives 582 blocks (effective 72), 20 km gives 161 (effective 21), 40 km gives 49 (effective 12).
- **Group extent.** 49.1 % of captures are in groups touching more than one 10-km tile (19.6 % more than two; maximum 12). Under an illustrative 20/20/60 tile hash, 22 % of captures in fit tiles belong to groups that also enter reserved tiles.
- **Panel.** 512 photos are 511 captures in 488 groups, which contain 118,044 captures (1.19 %).
- **Alignment.** The ViT-L and 7B manifests have identical `image_uid` order, so the 7B-row CLS store and the existing `capture_metadata` table are aligned.
- **Contexts.** All eight context arrays are −1 on the 674,158 legacy-ineligible rows, including the 224,143 supported rows with 1–7 cells.

## 1. Inventory and identity (§3)

### 1.1 Recorded capture

| Source | `capture_key` | `view_slot` | `identity_basis` |
|---|---|---|---|
| google | `google:{pano_id}` | `{suffix}\|{image_type}` | pano_parent |
| apple | `apple:{pano_id}` | same | pano_parent |
| mapillary_pano, mapillary_pano_ch | `mapillary:{pano_id}` | same | pano_parent |
| mapillary_sequence | `mapillary:{mapillary_image_id}` | `frame` | mapillary_frame |
| mapillary_expansion | `mapillary:{mapillary_image_id}` | `frame` | mapillary_frame |
| flickr / commons | `flickr:{pano_id}` / `commons:{pano_id}` | `image` | image_fallback |

All Mapillary sources share one namespace, so any future cross-cohort overlap collapses automatically. Parse ids with the exact uint64 path in `/home/jubooz/landscape_signatures/scripts/one_off/prepare_landscape_capture_metadata.py`, never through float.

### 1.2 Canonical view and duplicate export

- Within a capture, each `view_slot` has exactly one canonical row: the lowest `global_index`. Every other row of that slot is a `duplicate_export` with zero mass; it is still scored as a record.
- Panoramas contribute up to four canonical views. Sequence frames, expansion frames, Flickr and Commons contribute one.
- The duplicate relation is measured multiplicity of the capture key. `dup_group_size` is kept only as a diagnostic with a mismatch flag.
- The rule ignores support (literal reading). The ledger reports how many captures have an unsupported canonical view but a supported duplicate.

### 1.3 Capture coordinate

- Use the manifest coordinate of the capture's lowest-index row whose coordinate is its own. That means any row for non-pair sources and an img1-role row for mapillary_sequence.
- If no such row exists, use the canonical row's manifest coordinate with `coord_basis='pair_anchor'`. At least 361,487 captures are in this case (819,378 frames minus 457,891 pairs); the measured error is up to 15.5 m.
- Census coordinates and the discrepancy are stored as diagnostics. This is ambiguity 18.

### 1.4 Dependence group

A group is a connected component over captures under verified relations only:

1. **Parent**: rows collapse to their capture.
2. **Duplicate**: rows collapse to their capture.
3. **Sequence**: each census-matched Mapillary capture links to a virtual node `seq:{sequence_id}`.
4. **Sample pair**: frame A links to frame B for each `unified_<A>_<B>_seq` sample. This counts as a verified sequence relation because all 388,228 testable pairs agree with the census; it is the only link for the 69,583 unmatched pairs.

Never unioned: geographic proximity, time adjacency, creator_id, the day×camera badge, or anything for Flickr and Commons.

### 1.5 The badge stays a recorded diagnostic

The badge must not enter the union. The argument from the text:

- §6 defines groups as "the union of **verified** parent/duplicate/sequence relations". The badge is an inference, not a recorded relation.
- §6 already prescribes the treatment of the missing case: "Unknown sequence identity weakens the claim and is reported separately."
- §3 says: "Unknown parent identities use a separately labelled image-level fallback. Do not infer identity from geographic proximity."
- Mechanically the badge is wrong in both directions. For Apple it would merge every vehicle nationwide on a given day; for Google it degenerates to singletons.

Persist `badge_key` and `creator_id` per row. Use them only for two things: an exposure report (share of weaker-stratum held-out captures sharing a badge with a fit capture) and a descriptive badge-blocked or creator-blocked re-bootstrap of saved per-view losses. Neither gates anything.

### 1.6 Identity strata

- `verified_sequence`: every member capture is census-matched. This is the primary stratum.
- `pair_only`, `parent_only`, `image_fallback`: the weaker-identity strata, reported separately and pooled as "weaker".
- A group mixing matched and unmatched frames (80 pairs) goes to `pair_only` with `mixed=True`.

### 1.7 Support

- `usable_bits = retained_bits & ~zero_code_bits`, and `|E_i| = popcount(usable_bits)`.
- Zero-code retained cells get their own columns (`n_zero_code`, `zero_code_bits`, `zero_code_fraction`, original `token_l2`). The count is 0 today, re-verified at inventory.
- `support_status` is one of `supported`, `fully_masked`, `no_patch_data` (all 64 invalid bits), `all_zero_code`.
- Zero-support views and captures stay in every ledger and denominator report but get no scores and are excluded from P.
- Views with 1–7 cells are ordinary supported views with κ = 64/|E_i|. They have full capture mass and T-eligibility. S-eligibility requires at least two cells. There is no eight-cell threshold anywhere.
- A flag `legacy_ineligible` records that these rows have no context membership.

### 1.8 Per-row ledger

One parquet, 16,576,564 rows, position equal to `global_index`. Columns:

- **Identity**: `global_index`, `image_uid`, `source`, `capture_key`, `capture_id`, `view_slot`, `row_role`, `export_rank`, `n_exports`, `manifest_dup_group_size`, `dup_mismatch`, `identity_basis`, `census_matched`, `sequence_id`, `creator_id`, `pair_partner_capture_id`, `group_id`, `group_key`, `identity_stratum`, `mixed`, `badge_key`.
- **Time and camera**: `date_resolution` (ms, s, day, month, missing), `capture_day`, `season`, `year`, `camera_make`, `camera_model`, `fov`, `fov_variant`, `crop_version`, `is_ugc`.
- **Location**: `capture_e`, `capture_n`, `coord_basis`, `census_e`, `census_n`, `coord_discrepancy_m`, `tile10`, legacy `block5km`, legacy `spatial_split` (diagnostic only).
- **Support**: `retained_bits`, `zero_code_bits`, `usable_bits`, `n_usable`, `support_status`, `intact`, `legacy_ineligible`, `n_canonical_views`, `n_supported_views` (|V_p|), `capture_supported`, `view_mass_in_capture`.
- **Tasks**: `s_eligible`, `s25_query_bits`, `s50_query_bits`.
- **Partition**: `capture_track`, `development_only`, `panel_relation`, `dev_sample_rank`, `replication_panel`, `tile_role`, `group_crosses_reserved`, `dist_to_reserved_tile_m`, `half`, `block_5km`, `block_10km`, `block_20km`.

Companion tables: one row per capture, and one row per group (member count, sources, stratum, coordinate median, bounding box, tiles touched).

### 1.9 Union–find and hashing

- `capture_id` is the rank of `capture_key` in byte-sorted order. Compute components with `scipy.sparse.csgraph.connected_components` on the capture-plus-sequence-node graph.
- Component identity is independent of the algorithm: `group_key = "g:" + min(capture_key in component)`.
- Post-checks: at most one `sequence_id` per group (report exceptions); no group spans partitions.
- All assignments use one registered namespace `NS` and SHA-256:

```
H(purpose, key) = uint64_be( sha256(f"{NS}|{purpose}|{key}")[:8] );  u = H / 2^64
```

- Per-cell and per-resample draws use counter-based splitmix64, with a salt equal to `H(purpose, "")`. That makes them independent of platform and library version.

### 1.10 Forcing the panel to development-only

- Map `frames.parquet.global_row` to ledger capture, then to group. Do not reuse the pilot's `parent` strings: they group mapillary_sequence rows by frame A only.
- Every capture in a group containing a panel capture gets `development_only=True` and `capture_track='fit'`, whatever its hash. That is 118,044 captures in 488 groups.
- This is a superset of the literal "parents/duplicates" requirement. It is needed so that no group is split between development and held-out data.
- Report the realised departure from 70 % (about 0.36 % of captures moved). This is ambiguity 15.

## 2. Partitions (§6)

### 2.1 Capture-transfer track

- `u_g = H("capture-track", group_key)`. Fit is u < 0.70, selection 0.70–0.80, calibration 0.80–0.90, test at or above 0.90. The panel override then applies.
- All rows follow their capture; all captures follow their group.
- Report realised shares by captures, views, source, stratum and support stratum. No re-draw.

### 2.2 Geographic track

- `tile = (floor(E/10000), floor(N/10000))` of the capture coordinate.
- `u_t = H("geo-tile", f"{tx}_{ty}")`. Validation tile if u_t < 0.2; challenge tile if 0.2 ≤ u_t < 0.4; fit tile otherwise. Tiles are hashed individually, so realised capture mass will deviate from 20 %; report it.
- A crossing group is a fit group with at least one capture inside any validation or challenge tile. The whole group is removed.
- `d_i` is the point-to-rectangle distance from a capture to the nearest reserved tile. It is frozen at inventory, so the fit set is a deterministic function of the buffer:

```
F_geo(b) = { capture-track fit captures in fit tiles, group not crossing, d_i > b }
```

- One `F_geo(b)` serves both validation and challenge, per "every validation/test tile".
- Evaluation sets:
  - geographic selection: selection-group captures located in validation tiles;
  - geographic calibration: calibration-group captures in validation tiles;
  - final challenge: test-group captures in challenge tiles.
- Nothing is tuned on the geographic track. Lengths, ridges and capacities come from the capture track. "Geographic selection" yields two things only: the out-of-support finding of rule 4 and the half/double-buffer check.

### 2.3 Buffer estimator

Computed from training data only, after the decisive fit and its stability refits.

- **Scores.** Use visual-only (f = 0) capture scores of fit captures, centred by the training mean m, for each individually stable axis. For each stable family use the trace-normalised cross-covariance.
- **Correlation.** `ρ_j(d)` over cross-group pairs in doubling distance bins from 62.5 m up to d_max, which is half the shorter bounding-box side (about 113 km). Anchors are a hashed uniform capture sample.
- **Upper bound.** The 97.5th percentile of 1,000 block resamples at 10-km blocks.
- **Estimate.** `b̂` is the largest bin edge at which any stable axis or family still has an upper bound above 0.1.
- **Fixed-point check.** Recompute once with blocks of `max(10 km, 2·b̂)` and keep the larger `b̂`.
- **Unresolved** if there is no stable axis, the bootstrap is degenerate, the bound is still above 0.1 at d_max, or `F_geo(b̂)` is empty. In that case geographic refits run with b = 0 and 10-km blocks, labelled descriptive, and the independently-calibrated-transfer claim is withheld.

### 2.4 Halves for the two decisive refits

- Each fit group goes to the half of its coordinate-median 10-km block: `half = H("half", f"{bx}_{by}") & 1`.
- The halves are group-disjoint by construction and block-disjoint up to route extent.
- Report the realised mass split; no re-draw. Do not reuse the existing `contexts/half.npy` (5-km fold parity over the legacy population).

### 2.5 Development sample

- Rank supported fit captures by `H("dev-sample", capture_key)` and take the first 65,536, with all their usable canonical views and cells.
- Prefixes of the same order are nested samples. Inclusion probability is uniform, so capture weights are exact.
- **Overlap measure.** For each candidate length l, the capture-weighted median number of other-group development-fit captures within l of a selection capture.
- **Trigger for the replication panel.** That median is 0 for at least one candidate length. This is a declared convention; ambiguity 19.
- **Replication panel.** A Poisson cluster sample: every supported fit capture in 1-km cells with `u = H("replication", cell) < π_c`, with π_c set so the expected addition is about 65,536 captures. The union with the development sample has the same first-order inclusion probability for every capture, 1 − (1 − π_0)(1 − π_c), so weights stay uniform and exact. Report G separately inside and outside panel cells.

### 2.6 Freeze F1, hashed before any fit

1. Input receipts: manifest, census, `primary_bits`, `invalid_bits`, flat-archive `complete.json`, panel `frames.parquet`, contexts, concept-atlas `views.parquet`, warm-start checksum.
2. Row, capture and group ledgers.
3. `capture_track`, tile roles, `d_i`, crossing flags, halves, development-sample ranks, replication cell set, S query bitmasks (25 % and 50 %), calibration footprint inventory and assignment.
4. Block ids at 5, 10 and 20 km, the block rule for any other side, and bootstrap seeds.
5. The landmark candidate pool, the 100,000 hashed training pairs and the resulting candidate lengths (all metadata-only).
6. The resolved search ledger: trial queue, grids, decision code hash, budget meter, every ambiguity resolution from §11.
7. Git commit, file hashes, environment.

Deferred, with the rule frozen now: `b̂`, the final block side L0, the winner and comparators, calibration coefficients, the claims list.

## 3. Metrics (§6 table)

The evaluated set is the supported, task-eligible captures of a partition and stratum; P counts them. The primary stratum is `verified_sequence`; weaker and pooled figures are computed from the same stored arrays.

```
T:  t_i  = mean_{c∈E_i} ||x_ic − μ_c − W Wᵀ(x_ic − μ_c)||²
    d0_i = mean_{c∈E_i} ||x_ic − μ||²        d1_i = mean_{c∈E_i} ||x_ic − μ_c||²
    T = (1/P) Σ_p (1/|V_p|) Σ_{i∈V_p} t_i
    retention = 1 − Σt/Σd0   (gate)          centred-factor retention = 1 − Σt/Σd1  (reported)
```

All supported views are T-eligible. μ and μ_c are those of the fit stream that produced the model, never of the evaluation data.

```
S:  q_i = max(1, (|E_i|+2)//4),  requires |E_i| ≥ 2
    Q_i = the q_i cells with smallest splitmix64(salt_S ^ (64·global_index + cell));  C_i = E_i \ Q_i
    θ_i from C_i only, f = 0, κ_i = 64/|C_i|
    s_i  = mean_{c∈Q_i} ||x_ic − μ_c − W A_c θ_i||²
    s0_i = mean_{c∈Q_i} ||x_ic − μ_c||²
    S = (1/P_S) Σ_{p: V_p^S≠∅} (1/|V_p^S|) Σ_{i∈V_p^S} s_i
```

Disclose P_S, Σ|V^S|, Σ|Q|, and the capture mass and within-capture view mass that have no task.

**Withholding rule: per-view hash rank, not independent per-cell thinning.** Reasons:

- The spec's eligibility sentence ("views with fewer than two usable cells have no context/query task") implies every view with at least two cells has a task. Independent thinning leaves a two-cell view with no task 62.5 % of the time.
- It keeps the eligible denominator fixed and independent of the model, as "Compare the same eligible cells across models" requires, and does not randomly drop the low-support views the spec insists on keeping.
- It matches the completed pilot (`max(1, round(.25n))` in `/home/jubooz/landscape_signatures/graph_pipeline/explanatory_axes/multilevel/pilot.py`).
- It is still "by deterministic hash".

The 50 % robustness set is the nested prefix of the same order, capped at |E_i| − 1.

```
G:  g_i = mean_{c∈E_i} ||x_ic − μ_c − W A_c f(s_p)||²  =  d1_i − 2 h_iᵀf + fᵀM_i f
    control (a): f ≡ 0  →  g_i = d1_i
    control (b): the α=0 frozen-basis model's own W⁰, B⁰, f⁰
```

G uses no target tokens. Eligible captures are supported captures whose group is outside the fit; none lack coordinates. The identity through h_i and M_i makes head selection token-free once those are stored.

```
I:  z_p = mean over views of Vᵀ(θ_i^{f=0} − m),   ẑ_p = Vᵀ(f(s_p) − m)
    I_j = 1 − C[(z_pj − ẑ_pj)²] / C[z_pj²]        (training-mean reference)
    trace form: 1 − C[||z − ẑ||²] / C[||z||²]
```

Compute I on the capture track (interpolation) and on the geographic track (out of support). It is reported, never a gate (ambiguity 26).

**Stored per-view outputs**, keyed by `global_index`, for every trial and every evaluation set:

- Once per fit stream: `d0`, `d1`, `s0`, and the μ-reference on query cells.
- Per model: `t` and `s` as float32 (float64 for decisive models).
- Per head candidate: `g`.
- For decisive models (winner, comparators, halves, second initialisation) additionally: θ and z, `h_i`, leverage diagonal, log condition number, observed axis energy, rank and zero-energy flags, `s50`, real-footprint S, and count of extrapolated cells.

Group, block, stratum and tile come from the ledger. So every bootstrap, stratum split, block side and k-SE sensitivity is a pure function of saved arrays.

## 4. Block bootstrap (§5)

### 4.1 Scheme

1. **Capture loss.** `ℓ_p` is the mean of view losses over the capture's task-eligible views.
2. **Group and block.** Each group is assigned to the block `(floor(E_med/L), floor(N_med/L))`. The median is component-wise, taken over all captures of the group in the ledger, so it is independent of model and task. The group carries all its evaluated captures wherever they lie.
3. **Block aggregates.** `L_B = Σ ℓ_p` and `N_B = Σ 1`. K is the number of occupied blocks.
4. **Resampling.** R = 1,000 draws of K blocks with replacement. Indices come from splitmix64 with seed `H("bootstrap", eval_set|L)`. One count matrix per (evaluation set, L) is reused for every model, metric and stratum; sub-tasks only change N_B.
5. **Ratio estimator.**

```
θ*_r = Σ_B c_rB L_B / Σ_B c_rB N_B
Δ*_r = Σ_B c_rB (L_B^comparator − L_B^candidate) / Σ_B c_rB N_B
```

Retention is the ratio of sums `1 − ΣT/Σd0` within each resample.

6. **One paired block standard error**: the standard deviation (ddof 1) of `Δ*_r`.
7. **95 % interval**: the percentile interval [q.025, q.975], linear interpolation.
8. **One-sided p-value**: `p = (1 + #{r: Δ*_r − Δ̂ ≥ Δ̂}) / (R + 1)`.
9. **Sides.** Everything is recomputed at L0/2 and 2·L0 from the same stored losses. Decisions use L0; side sensitivity is flagged, not gating.
10. **Published with every interval**: K, `K_eff = (ΣN_B)²/ΣN_B²`, group count, `G_eff`, largest block share, largest group share.

For BH families the 1/1001 p-value floor blocks single discoveries. Extend the same deterministic stream to R_fdr, the smallest multiple of 1,000 with R_fdr + 1 ≥ 20·m, used for p-values only (ambiguity 29).

### 4.2 Degenerate bootstrap, literal definition

Any one of:

- K < 2;
- K_eff < 2 (one block carries more than about 70 % of the mass);
- G_eff < 2;
- the 1,000 statistics have fewer than two distinct finite values while the per-capture paired differences are not identically zero;
- any resample has a zero denominator.

Result: the claim is "unresolved (degenerate)", point estimate only, no promotion. No other minimum count is introduced (ambiguity 12).

### 4.3 Ordering problem and its resolution

The block side depends on the buffer, which depends on the stable axes of the selected model, whose selection needs standard errors.

1. **Provisional side L_A = 10 km.** This is the floor of the formula, the spec's own fallback, and equal to the final side whenever b̂ ≤ 5 km or is unresolved. All development-scale decisions use it. They are "descriptive until final confirmation" anyway.
2. **Robustness table at decision time.** Recompute the decisions at 5, 10, 20 and 40 km from saved results. Larger sides widen envelopes, so any alternative winner is almost always a simpler registered comparator that is fit at production anyway.
3. **Production fits**, then stability, then b̂ from training scores (§2.3), giving L0 = max(10 km, 2·b̂).
4. **Recompute every rule at L0 from saved results**, both development-scale and production-scale. No model passes are needed.
   - If nothing changes, the winner stands.
   - If the winner changes to an already-evaluated model m₂, m₂ is the registered winner. Re-estimate the buffer once from m₂ to get L0′ and recompute.
   - If that flips again, declare "selection unstable to block side". Freeze the simpler of the alternating models by rule 2's ordering, use the larger side for all later intervals, and stop.
5. **Path dependence.** If a stopping decision (rule 7 or rule 5) differs at L0, list the affected rungs as "unsearched: path fixed at provisional side". Run them only as a continuation batch.
6. **Report on any flip**: both decision tables, the rule that flipped, intervals at L0/2, L0 and 2·L0, and the registered L0 decision.

## 5. Search ledger and selection (§7)

### 5.1 Role of α

**α is not a coordinate in every (H, Q) cell. It enters only at Order step 4 and around the winner.** Text support:

- Steps 1–3 name "capture-weighted PCA and content-only scene controls", "add Q at fixed H" and "retest the incumbent Q against Q=0". These are α = 0 objects by §4.2: "For α=0, W is capture-weighted token PCA; fit F conditionally afterwards."
- Step 4 is the first mention: "then fit joint α alternatives".
- The interpolation is "around the winning α/Q/penalty neighborhood".

Cost of the two readings:

| Reading | Joint fits required | GPU time |
|---|---|---|
| α only at step 4 (recommended) | about 7 at H_dec, plus up to 4 challengers and up to 12 warm-started sensitivities | 1–4 h at H ≤ 1,024 |
| α in every cell, no per-α penalty search | about 180 | more than 15 h |
| α in every cell with penalty search | about 2,000 | more than 150 h |

### 5.2 Streams

- Every development trial is a complete replica on the development stream: its own μ, μ_c, PCA, B and heads.
- The representation-coverage rung H_cov of rule 6 is read from the production PCA ladder. It is closed-form from the full-partition moments and evaluated on selection. H_cov is the smallest rung with retention at or above 95 %; the 90 % rung is the sensitivity. Both ladders are reported.

### 5.3 Trial queue

Fixed order, budget charged in GPU-seconds of fit plus evaluation.

**B1 — Order step 1.** One sufficient-statistics pass at the top rung gives all nested rungs:

- T(H) for H = 64 … 2,048;
- content-only S(H, λ_a) in closed form (a = ȳ_C / (1 + κλ_a)) for λ_a in the grid, plus λ_a = 0 (pseudoinverse control) and one edge extension;
- the μ and μ_c baselines.

**B2 — Order step 2**, at H = 64 and α = 0. Q = 4, 8, 16, … Each rung runs the penalty search of §5.4. After each rung, test it against the incumbent rung (§5.6).

**B3 — Order step 3.** For H = 128, 256, … ascending up to H_cov: the cell (H, Q_inc) with penalty search, then the retest against (H, 0). This block has a reservation. When the reservation is exhausted, finish the active fit; H_dec becomes the highest completed rung.

**B4a — heads on frozen coefficients** of the incumbent at H_dec. Token-free via h_i and M_i.

- Single heads: each candidate length × the λ_f grid, plus edge extension. The first head must beat μ_c with a positive paired 95 % G interval.
- Greedy additions under rule 5: evaluate all remaining lengths; add the one with the largest G gain among those with a positive interval; stop at the first pass with none.
- One factor-of-two extension at a winning end of the length range.

**B4b — joint alternatives.** α ∈ {0, 0.25, 0.5, 1} × heads ∈ {none, the selected bank}, at (H_dec, Q_dec) with the incumbent's penalties.

- α = 0 with no heads is the incumbent, already fitted.
- α = 0 with the bank inside F is the frozen-basis geographic control, a new projected-space fit.
- The six α > 0 cells are the joint fits.
- If the provisional winner has α* > 0, add its Q = 0 counterpart.

**B5 — Order step 5.** (2·H_dec, 0), (2·H_dec, Q*) and (H_dec, next Q) in the winner's α and head class. Mark "unavailable at boundary" if 2·H_dec exceeds the ladder.

**B6 — factor-of-two sensitivity.** One-at-a-time perturbations of the winner:

- each penalty at ×½ and ×2;
- α at the geometric midpoints to its grid neighbours;
- Q at the geometric midpoints to its neighbouring rungs.

These are report-only; they do not enter selection.

**B7 — continuation.** If budget remains, resume B3 at higher H and re-enter B4–B6.

### 5.4 Penalty coordinate descent

Run in every visited (H, Q) cell at α = 0. α > 0 fits inherit the incumbent's penalties.

- Start at λ_a = λ_q = λ_B = 0.01 every time.
- Cycle 1: sweep λ_a, then λ_q, then λ_B, each over its full grid with the others fixed, adopting the best.
- Cycle 2: repeat once.
- Objective: minimum selection S among T-compatible settings.
- Evaluations are cached by configuration hash: 12 to 23 fits per cell, 5 at Q = 0.
- After cycle 2, any coordinate at a grid edge gets one ×10 or ÷10 extension. λ_B = 0 has no lower extension. If the extension wins, adopt it and record "edge unresolved"; no further sweep.

### 5.5 Budget

- **Meter.** Cumulative GPU-seconds of trial processes, excluding inventory, moments and benchmark.
- **Reservations**, frozen after the benchmark as scheduling parameters: B1–B3 at most 55 %, B4 25 %, B5 12 %, B6 8 %. Unused budget rolls forward. This guarantees geography and joint training are not starved by the H ladder.
- **At 12 GPU-hours.** Finish and checkpoint the active fit and launch nothing further. Every unrun queue entry is recorded as "unsearched (budget)". An interrupted penalty search uses its best completed setting, flagged incomplete.
- **Rough expectation** from the supplied costs: B1 under 10 minutes; B2 about 0.75 h; B3 about 13, 25, 46, 96 and 200 minutes for H = 128 … 2,048. The 2,048 rung may not complete inside the first batch. That is then a reported boundary.

### 5.6 Selection rules as a procedure over saved results

Evaluated on the selection partition, verified stratum, block side L_A, then L0.

- **Step 0, validity.** A trial is numerically failed if it has NaN or Inf, violates constraints beyond tolerance, has an unrecovered Cholesky failure, or ends with J increasing. Failed trials are reported and excluded. Unconverged trials at 30 passes are kept and flagged.
- **Cell representative.** For each (H, Q, α, heads), the T-compatible minimum-S penalty setting.
- **Rule 1.** `T_m − T_best(H) ≤ SE_pair(T_m − T_best(H))`. Sensitivities at 0 and 2 standard errors, and with the best model's own block SE, come from saved arrays.
- **Rule 6, capacity.** H_dec is H_cov if completed, otherwise the highest completed rung, flagged with its retention. Rungs below H_dec appear in the tradeoff table but cannot win.
- **Rule 7, Q growth.** Rung k passes if the paired 95 % interval of S(incumbent) − S(Q_k) is above zero. The incumbent is the last passing rung, or the Q = 0 control. Stop after two consecutive failures or the boundary.
- **Rule 2, visual winner.** Candidates are T-compatible representatives trained without heads at H in {H_dec, 2·H_dec}. Take the minimum S. The envelope is `S_m − S_min ≤ SE_pair`. Within it choose the smallest `n_par = 32768·H + 64·H·Q + Σ_b M_b·(H+Q)`, then lower Q, fewer heads, lower α, then configuration hash. Publish the whole table.
- **Rule 3, configuration.** If Q* > 0, the control C0 is the lower-S of (H, 0) and (2H, 0), same α and head class, each with its own λ_a. Require the 95 % interval of S(C0) − S(winner) above zero. At production, additionally require a positive point estimate in both half refits. Otherwise the Q = 0 counterpart becomes primary and the Q* model is an exploratory residual.
- **Rule 5, head bank.** As in B4a.
- **Rule 4, joint geography.** A model with α > 0 trained with the bank is promoted only if all four hold:
  - it is T-compatible;
  - it is inside the S envelope;
  - the 95 % interval of G improvement over μ_c is above zero;
  - the 95 % interval of G improvement over the frozen-basis geographic control (α = 0, same H and Q, bank fitted inside F) is above zero.

  Among qualifiers, apply the rule 2 ordering. Otherwise keep the visual winner plus post-hoc heads as a separately labelled geographic estimate. If no head beats μ_c, the place estimate is unavailable.
- **Out-of-support finding.** If, on geographic validation, the G-improvement interval over μ_c is not above zero, place estimates are labelled interpolation-only. This does not veto capture-track promotion.
- **Production re-check.** Rules 3, 4 and 6 are re-evaluated on selection data with production fits and halves. Only surviving increments enter the claims list.

### 5.7 Final-test claims and comparators

| Claim | Candidate vs registered comparator | Metric and rule | If it fails |
|---|---|---|---|
| Baseline (descriptive) | winner vs capture-weighted PCA / content-only at same H, and vs μ_c | T, S with intervals | — |
| Configuration increment | winner vs C0 | S interval > 0; sign positive in both halves | Q = 0 counterpart is primary |
| Joint visual (α* > 0, no heads) | winner vs α = 0 at same (H, Q) | S interval > 0; T cost reported | α = 0 counterpart |
| Joint geography | winner vs frozen-basis geographic control, and vs μ_c | both G intervals > 0; T and S envelopes repeat | visual model plus post-hoc heads |
| Post-hoc geography | bank vs μ_c | G interval > 0 | place estimate unavailable |
| k-th head length | bank_k vs bank_{k−1} | G interval > 0 | bank_{k−1} |
| H-family reproducibility | rule 6 gate | see ambiguity 7 | reported |
| Geographic transfer | geographic refit of winner vs μ_c and vs refit comparator, challenge tiles | G interval > 0 | transfer claim withheld |

### 5.8 Production-scale fits and priority

**Tier A — core; nothing else may block it.**

- A1: full and half moments; PCA ladder; closed-form content-only controls.
- A2: the winner on the full fit partition.
- A3: comparators required by live claims. The Q = 0 control at H (and at 2H if inside the ladder), and the α = 0 frozen-basis counterpart. These are free or projected-space when α* = 0.
- A4: half refits of the winner on A and B. Half fits of the Q = 0 control only if α* > 0.
- A5: second initialisation of the winner.
- A6: landmark-doubling check if heads are in the winner (W and B frozen).

Then: axes and stability, b̂ and L0, re-decision, claims freeze, calibration, capture-track final test, instrument freeze, corpus scoring.

**Tier B — geographic transfer.**

- B1: winner and immediate simpler comparator on `F_geo(b̂)`.
- B2: winner on `F_geo(b̂/2)` and `F_geo(2·b̂)`.

**Tier C — optional, budget-bounded.**

- C1: source-omitted fits in descending capture mass, each only if eligible (ambiguity 32).
- C2: the global next-rung residual extensions needed as local comparators.
- C3: comparator second initialisations.
- C4: the gated residual dictionary for a national union claim.

CLS has no fits (§10).

In the worst case (joint geography with Q* > 0), Tier A is about six full-fit equivalents. An infeasible item is reported with measured cost and the exact missing output.

## 6. Calibration (§5 products 1–3)

### 6.1 Product 1: missing-support error

- **Reference views.** Intact views (|E| = 64) of held-out captures: selection fits the regression, calibration sets the offset, test measures coverage. A hashed uniform capture subsample of 32,768 captures with at least one intact view per partition bounds the cost; all their intact views are used.
- **Footprint inventory.** Usable-bit patterns of fit-partition canonical views with |E| < 64, in six strata by cell count: 1, 2–7, 8–15, 16–31, 32–47, 48–63.
- **Per intact view, nine footprints.**
  - One real footprint per stratum, drawn capture-weighted by hashed inverse CDF from the same-source inventory. If the source has none in that stratum, use the pooled inventory, flagged.
  - Three random thinnings: hash-ranked subsets of 48, 32 and 16 cells.
- **Error.** `e_{ikj} = |z_j(footprint k) − z_j(intact)|`, with f = 0.
- **Regression: one per axis, and one per stable-family norm, not pooled.** Text support: "leverage per coefficient" and "observed-axis field energy" are axis-specific; the offset is in score units; and the capture maximum is taken "over its evaluated views/footprints", not over axes. A pooled fit on raw absolute errors would also be mis-scaled across eigenvalues.
- **Predictors.**
  - retained fraction |E|/64;
  - log condition number of (M_i + κ_iΛ), via the Schur block structure per bitset;
  - leverage of the axis, `[Vᵀ(M_i + κΛ)⁻¹ M_i V]_jj`;
  - observed loading energy of the axis, `V_jᵀ M_i V_j`.

  Rank and zero-observed-energy flags are kept separately.
- **Fit.** Standardise on selection rows. Minimise capture-weighted mean pinball loss at τ = 0.9 plus 0.001·‖β‖², intercept unpenalised. Each capture's rows share mass 1/P. Clip predictions at zero.
- **Offset.** On the calibration split, `R_pj` is the maximum over the capture's evaluated views and footprints of (error − predicted scale). The offset is the inverse-CDF 0.9 quantile of R over captures. The published scale is max(0, prediction + offset).
- **Other levels.** Repeat the whole procedure at τ = 0.5, 0.8 and 0.95 for the coverage tabulation.
- **Coverage strata**, reported on test: source × footprint type (real or thinned) × cell-count stratum × missing-centroid band (top, middle, bottom) × identity stratum × axis class (individually stable, family, other). Capture-level and view-level.
- **Uncalibrated.** A stratum is marked uncalibrated when the 95 % block interval of its capture-level coverage lies wholly below 0.9. It is unresolved when the bootstrap is degenerate. Scores are kept either way.

### 6.2 Product 2: place predictive variation

Only produced if a head beat its baseline.

- **Unit.** A held-out capture; `e_pj = |z_pj − ẑ_pj|`.
- **Predictors, from fit captures only.**
  - log(1 + number of other-group fit groups within l_b of s_p), one per selected length;
  - distance to the nearest other-group fit capture;
  - source proportions (seven free) and season proportions (three free) among fit captures within the longest selected length, plus a season-unknown share;
  - a no-neighbour indicator;
  - |ẑ_pj|.
- Same regression and offset procedure. One residual per capture.
- Run on both tracks. The out-of-support version uses calibration groups in validation tiles for the offset and challenge tiles for coverage.

### 6.3 Product 3: model stability

Fits compared: full winner, half A, half B, second initialisation.

- **Subspace angles.**
  - Patch subspaces: cosines are the singular values of W₁ᵀW₂, for leading-k subspaces k = 1, 2, 4, …, H.
  - Scene-axis fields: the cross-Gram `K = Σ_c π_c (A¹_c V¹)ᵀ W¹ᵀ W² (A²_c V²)`.
  - Alignment and signs use training observations only.
- **Eigenvalue families.** Maximal runs of consecutive axes whose eigenvalue 95 % block intervals chain-overlap.
- **Proposed convention** (ambiguity 25). An axis is individually stable if its interval is disjoint from both neighbours and, in each of the three refits, its mutual best match has squared cosine above 0.5. A family is stable if all squared principal cosines of its span exceed 0.5 in each refit. All angles are stored so that another threshold can be applied later.
- **Held-out score stability.** Each half model scores the other half's fit captures (out-of-fold) and the selection captures. The residual is δ = aligned out-of-fold score − in-fold score. Stability per axis is `1 − C[δ_j²]/C[z_j²]`, with block-resampling intervals of these fixed residuals. It is labelled as not a refit posterior.

## 7. Final test and freeze (§6, §7, §11)

- **F2, claims freeze**, before any test read. Contents: winner and comparator checkpoints, axes, signs and order, b̂ and L0, the claims table of §5.7, calibration models, and the code and configuration of every later confirmation block. Later blocks' pre-test outputs are deterministic functions of non-test data.
- **Test access.** Only the `final_test` stage may write test-partition per-view outputs. It requires the F2 hash and writes a `test_read` marker per block. A second run refuses.
- **Confirmation blocks, each read once, in this order. No block's outcome may alter a later block's frozen configuration.**
  - R1, capture-track test: T, S, G, I for the winner, comparators, halves and second initialisation; claim intervals and one-sided p-values at L0 with L0/2 and 2·L0 sensitivities; verified, weaker and pooled strata; the 50 % and real-footprint S robustness; coverage for products 1 and 2.
  - R2, geographic challenge (Tier B).
  - R3, source transfer (Tier C).
  - R4, language confirmation.
  - R5, local-extension confirmation.
- **Written per block**: per-view arrays, the claims outcome table, fallbacks applied, effective counts.
- **F3, instrument freeze**, after R1. The primary model is the winner with failed increments removed by the fallback column. Then corpus scoring of every supported record with fit coverage and score coverage reported separately.

## 8. Language and naming (§10)

- **Units.** The 65,147 captioned admitted views, each joined through `original_global_index` to its row, capture, group and capture-track partition. Captioned views carry no population mass. Panel groups are training only. Expected sizes are about 45.6k, 6.5k, 6.5k and 6.5k; exact counts come at inventory.
- **Weights.** Capture-clustered equal weight (1 / captioned views in the capture). No reweighting to the corpus.
- **Model**, per axis j and term t:

```
logit P(y_vt = 1) = β0 + β·z_vj/√d_j + γ_source + γ_season + γ_campaign + γ_support
```

  - Season includes an explicit missing category. Campaign is p1, existing or p2. Support is retained fraction plus an intact indicator.
  - Ridge on standardised coefficients, intercept free.
  - The nuisance-only counterpart drops β. The unadjusted model drops γ.
- **Splits.**
  - Training subset: fit all (axis, term) heads.
  - Selection subset: choose the ridge from the 10⁻⁴ … 1 grid; shortlist, per pole, terms with positive selection log-loss gain and the right sign.
  - Calibration subset: within each shortlisted concept's documented synonym set (from `concept_phrases`, `translation_equivalence`, `norm_groups`), pick the phrase with the largest calibration log-loss gain. Ties go to higher support, then lexicographic order. Freeze one low and one high term per axis.
  - Test subset: confirmation only.
- **Reporting.** Unadjusted and adjusted β, captioned coverage per corpus score decile and split, source and block resampling, and a sensitivity excluding p2.
- **p2.** The pole-sampled p2 store stays in, with the campaign covariate. Its selection depended on old scores, which are functions of the image, not on captions. So it is ignorable for the conditional model but not for marginal percentages.
- **Nomination only.** Whole-image stores outside `views.parquet`, DINO.txt ranks and external typologies may nominate terms. They never establish associations.
- **Confirmation family.** All frozen (axis, pole-term) tests, at most two per axis. The statistic is the paired test log-loss improvement of the frozen head over nuisance-only, capture-aggregated, block-bootstrapped at L0, one-sided, BH at 0.05. Report coefficient sign across the training, selection, calibration and test refits.
- **Unresolved language.** A term with no test positives or negatives, or a degenerate bootstrap, is "unresolved language transfer".
- **Families.** Axes inside an unstable family get a family-level association with no low/high pair.
- **Statuses.**
  - Uncharacterized: no confirmed pole.
  - Caption-supported candidate: at least one pole confirmed under FDR, per pole.
  - Photographically reviewed: never assigned by this build.
- **Cards**, deterministic:
  - Bands: low [0, 10], middle [25, 75], high [90, 100] capture-weighted percentiles, with targets 5, 50 and 95. This is the existing convention in `/home/jubooz/landscape_signatures/scripts/one_off/field_location_atlas_20261001.py`.
  - Candidates: supported canonical views in the band, without the axis's zero-observed-energy flag.
  - Order: |score − target|, ties by hash.
  - Greedy acceptance requires an unused dependence group and an unused L0 block. If fewer than 20 result, allow two per block.
  - Unavailable images stay in the ledger and the next candidate is shown.
- **What stays at candidate.** Every name. The blinded two-reviewer packets (pole, source and geodata labels hidden) are generated, but no review result, agreement statistic or "reviewed" label is produced.

## 9. Local extensions (§10)

- **Domains.** The 483 registered contexts, used exactly as stored: per-view membership; rows at −1 have no membership. Record generation hash, size by partition and cross-family overlap.
- **Context weights.** Each member capture has mass 1/P_k, shared over its member views.

**Route 1 — new content outside W.**

- Residual: `e = (I − WWᵀ)(x − μ_c)`.
- Uncentred capture-weighted local PCA on the context's fit members, by matrix-free subspace iteration as in `/home/jubooz/landscape_signatures/scripts/one_off/local_axes_pass.py`.
- Ranks r = 1, 2, 4, …
- The gain over the frozen global model, `A_k[‖U_rᵀe‖²]`, is non-negative by construction. The decisive comparison is therefore against the next global rung at matched rank. `G_r` is the leading r eigenvectors of the globally pooled residual covariance, which is the spec's own rule for extending W.

```
Δ_r = A_k[||U_{k,r}ᵀ e||²] − A_k[||G_rᵀ e||²]     on the context's selection members
```

- A rung is supported if the 95 % interval of its increment over the last supported rung, net of the matched global increment, is above zero, and the point estimate is positive with loadings from each fit half.

**Route 2 — local arrangement of known content.**

- Fit a local field `B^k_c` (H × r) to the scene residual `y − A_cθ` with the same ridge and Schur scoring and the winner's frozen λ_q and λ_B.
- Evaluate with the S task: θ and the local coefficients are inferred from context cells.
- A rung is supported if both intervals are above zero and the sign repeats in both halves:
  - S(global) − S(global + local r);
  - S(global + global residual-configuration rung r) − S(global + local r).

**Both routes.**

- Stop after two unsupported rungs or the declared boundary.
- A context is unresolved if its fit, selection or test members are empty or its bootstrap is degenerate. No other minimum.
- **BH family.** m = 966 registered tests (483 contexts × 2 routes), fixed in advance. Each test is on the test partition (block R5). Its p-value is the larger of the two one-sided p-values against the two comparators. Unresolved contexts and those with no supported rung get p = 1. Use R_fdr = 20,000 resamples.
- **Overlap.** Coverage is conditional on the context: explained share of that context's own held-out residual, with its capture-mass share alongside. Never summed. No national union statement until the gated residual dictionary (C4) is fitted and remeasured once.

## 10. CLS branch (§9)

**Unavailable.** The spec's own condition is met: there is no registered reviewed wholly admissible population. The implementer must not manufacture one.

- The 3,280,284 intact views are unreviewed, and "All-64 retained alone is not independent proof".
- The 24,861 / 24,881 captioned intact whole views are admitted by the mask, not reviewed.
- The 80-photo audit is far too small to select γ by S or to train the auxiliary head.

Report exactly:

1. Status `cls_auxiliary: unavailable — no reviewed qualified population`. It is not recorded as "γ = 0 after failure", which the spec reserves for a tested failure.
2. An inventory table of each candidate population: counts by source and partition, CLS presence, a reviewed yes/no column, and the reason it does not qualify.
3. That the identity half of the precondition holds: the store is complete (16,576,564 rows present) and the manifests are row-identical.
4. What would open the branch: a registered review list with fit-partition and selection-partition members.
5. That no γ fit, no CLS-private residuals and no CLS input to any score exist. The existing aligned-input and decoder-residual pilot is cited as the matched representation check.

## 11. Ambiguities and under-determined points

Each entry gives the quoted text, the recommended reading (R) and the alternative (A). The five that most change the outcome are 1, 2, 3, 7 and 13.

1. **Which stratum decides.** "The primary result uses verified independent groups; weaker-identity results are a separate stratum" against "Use these weights for fitting, centering, coverage, selection and reported losses."
   R: all decisions on the verified stratum; weaker and pooled computed from the same arrays and flagged where they disagree. Consequence: the decision data are Mapillary-only (82.9 % of captures).
   A: decide on the pooled population.
2. **What "one paired block standard error" is.** "no more than one paired block standard error above the lowest T at the same H. This protects token preservation while allowing a limited measured tradeoff."
   R: the standard error of the paired difference. Consequence: with about 0.8M captures, any α > 0 model with a detectable T cost fails rule 1, so joint training is probably unpromotable.
   A: the block standard error of the lowest T's own mean, which is a real tolerance. Both are computed.
3. **Role of α.** "(4) select geographic heads cheaply on frozen visual coefficients, then fit joint α alternatives."
   R: α only at step 4 and around the winner.
   A: a coordinate in every cell (15 to 150 GPU-hours).
4. **"the adequately capacitated Q=0 control".**
   R: the lower-S of (H, 0) and (2H, 0), in the same α and head class.
   A: same-H only.
5. **Q stopping.** "Q growth stops after two consecutive rungs fail the supported-increment rule."
   R: each rung is tested against the incumbent rung, interval clause only during search; the halves clause applies once at the decisive stage.
   A: each rung against Q = 0, which would never stop once any Q helps.
6. **Rule 2 against rule 6.** "choose the fewest fitted … parameters" against "H growth serves representation coverage, not just S."
   R: rule 2 only among H ≥ H_dec.
   A: across all H, which would undo H growth.
7. **Rule 6 family gate.** "positive held-out compression gain in each of the two training-half fits after span alignment."
   The gate is vacuous for nested orthogonal projections, where gain is always ≥ 0.
   R: record the literal gate as "satisfied by construction", and report the cross-half transfer fraction and the excess over the isotropic expectation.
   A: the designer supplies a threshold.
8. **Retention denominator and stream.** "held-out T retention reaches 95% of full atom variance."
   R: denominator `A[‖x − μ_train‖²]`, the μ_c contribution included; H_cov from the production PCA ladder.
   A: the μ_c-centred denominator; the development-stream ladder.
9. **Withholding.** "Withhold 25% of admitted nonzero cells by deterministic hash."
   R: per-view hash rank with q = max(1, (n+2)//4).
   A: independent per-cell thinning.
10. **κ during S inference.**
    R: 64 / |context cells|, because the inference function sees only the context.
    A: 64 / |E_i|.
11. **Block side ordering.** "block side max(10 km, 2*estimated buffer)."
    R: provisional 10 km, re-decide at L0 from saved results, one re-entry.
    A: 10 km for all selection and L0 only at confirmation.
12. **"degenerate".**
    R: the literal list in §4.2.
    A: a designer minimum on effective blocks.
13. **Buffer.** "training residual score correlations … upper 95% block-bootstrap bound remains above 0.1 across all … axes"; "exceeds the study domain."
    R: residual means mean-centred visual-only score; maximum over axes and families; 97.5th percentile; unresolved as defined in §2.3, with b = 0 refits labelled descriptive.
    A: residual after subtracting f(s); minimum over axes; 95th percentile.
    Consequence of R: national-gradient axes probably make the buffer unresolved. And at b ≥ 10 km almost no fit tile survives a 40 % hashed reservation.
14. **Halves and "repeats".** "Two decisive refits on spatial/dependence halves"; "repeats".
    R: hashed 10-km group-median blocks; positive point estimate in both halves.
    A: checkerboard parity; interval above zero in both.
15. **Panel.** "all related known parents/duplicates are development-only."
    R: whole dependence groups, forced into fit.
    A: captures only; or exclusion from fit as well.
16. **Badge and creator.** "union of verified parent/duplicate/sequence relations."
    R: diagnostics only.
    A: none consistent with the text. Note the 42.3 % creator.
17. **Sample-pair edge.** Not named in the spec.
    R: counts as a verified sequence relation (100 % census agreement).
    A: omit it, which splits 69,583 pairs.
18. **Canonical export and coordinate.**
    R: lowest `global_index`; own manifest coordinate where one exists.
    A: support-aware canonical choice; census coordinates.
19. **Overlap trigger.** "inadequate overlap … metadata-selected geographic replication panel."
    R: the median-zero-neighbours trigger and the 1-km Poisson cluster panel.
    A: the designer defines adequacy.
20. **Penalty search scope and start.**
    R: every α = 0 cell, always starting at 0.01; α > 0 inherits.
    A: search per α.
21. **Interpolation.** "One factor-of-two interpolation … is the final numerical sensitivity."
    R: one-at-a-time, report-only.
    A: adopt the best point.
22. **Edge extension timing.**
    R: after cycle 2, once per coordinate.
    A: after each sweep.
23. **Calibration regression.** "leverage per coefficient"; "also tabulate empirical 50/80/95% coverage"; "does not transfer."
    R: per-axis regression; the diagonal in axis coordinates; rerun at each level; interval wholly below 0.9.
    A: pooled regression; trace/(H+Q); evaluate only the 90 % envelope.
24. **Place predictors.** "within the fitted kernel lengths", "available source/season proportions."
    R: as defined in §6.2.
    A: log distance; a single radius.
25. **Stability thresholds.** "individually stable"; "stable family." No numeric criterion is given.
    R: interval overlap plus squared cosine above 0.5.
    A: a designer threshold.
26. **Metric I.** "Compare independent capture scores and out-of-support geographic scores."
    R: reported, not a gate.
    A: gate transfer on I.
27. **Geographic refits.** "Only the decisive model and its immediate simpler comparator receive these geographic refits"; "Check half/double … on the frozen winner."
    R: one `F_geo` for both tile sets; half/double on the winner only.
    A: separate fits; comparator too.
28. **Read once.** "tested once on final tests", while `local_extensions` follows `freeze` in §12.
    R: confirmation blocks R1–R5, each read once under F2.
    A: a single read, which holds the core hostage.
29. **Language.** "ridge logistic regression"; "FDR 0.05 across axis/term confirmation tests."
    R: per (axis, term) heads; ridge grid 10⁻⁴ … 1; family = frozen pole terms; R_fdr ≥ 20·m.
    A: per-term multi-axis heads; 1,000 resamples only, which requires at least 0.02·m tests at the floor.
30. **Cards.** "low/middle/high score quantiles"; "geographic-group diversity."
    R: the existing atlas bands; one per L0 block.
    A: registered regions.
31. **Local PCA and comparator.** "local PCA to full-atom residuals"; "its next global-capacity rung."
    R: uncentred; matched-rank global comparator; m = 966.
    A: centred with a local mean; the full next rung, which is nearly unreachable; m = tests conducted.
32. **Source transfer eligibility.** "sources with geographic/support overlap and sufficient comparison data."
    R: non-degenerate bootstrap, non-zero block overlap and non-empty support-stratum overlap, all reported.
    A: designer thresholds.
33. **"Remove whole crossing dependence groups".**
    R: crossing means any capture inside a reserved tile; buffer exclusion is per capture.
    A: crossing includes the buffer zone.
34. **CLS.** "existing reviewed wholly admissible population."
    R: unavailable.
    A: treat the captioned intact views as reviewed, which changes a scientific gate.
35. **Production stopping.** "using selection data for the already frozen stopping rule."
    R: rules 3, 4 and 6 are re-applied to production fits on selection data before F2.
    A: convergence monitoring only.
36. **Second initialisation.** "Repeat only the winner and comparator that change the conclusion."
    R: the winner always; iterative comparators of live claims in Tier C.
37. **Legacy dictionary split.** The manifest `spatial_split` and the dictionary's training population are not addressed.
    R: carry as a diagnostic and report metrics by legacy split.
38. **Other inspected panels.** The 80-photo audit and the atlas photographs are not named in the spec.
    R: not forced to development; listed.

### Critical Files for Implementation

- /home/jubooz/landscape_signatures/graph_pipeline/explanatory_axes/multilevel/pilot.py
- /home/jubooz/landscape_signatures/scripts/one_off/prepare_landscape_capture_metadata.py
- /home/jubooz/landscape_signatures/scripts/one_off/field_location_atlas_20261001.py
- /home/jubooz/landscape_signatures/graph_pipeline/s44_content_regions.py
- /home/jubooz/landscape_signatures/scripts/one_off/local_axes_pass.py
