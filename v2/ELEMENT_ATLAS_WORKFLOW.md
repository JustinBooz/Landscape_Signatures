> **STATUS 2026-09-02 13:00 — REFRAMED BY THE USER; THIS DOCUMENT IS SUPERSEDED IN SCOPE.** The atlas is the
> consumer at the END of the patch-SAE, DINO.txt-atom and spatial-record lanes, not a lane that runs now. The
> per-element record gains channels this draft lacks: patch atoms in the inventory; DINO.txt patch terms and
> patch-SAE co-localization in language; the LiDAR spatial record (form + its language). "Certified" below means
> *passed its own synthetic known-answer battery* — never user approval; no single zone frame is privileged.
> The geography channel (self-masked shift null) and its battery stand as built. Rewrite follows once the
> prerequisite lanes land.

# Element Atlas — workflow + design pass (v0.1, 2026-09-02)

**Status: DESIGN + CODE + BATTERY DONE; REAL-DATA VERDICT RUN AWAITS APPROVAL.**
Seed spec: `v2/ELEMENT_ATLAS_SPEC.md` (2026-08-14). Machine registration:
`config/element_atlas_registration.yaml` (`status: DRAFT`; flip to `REGISTERED` +
`registered_utc` = approval). Code: `graph_pipeline/element_atlas/` (ea00–ea06,
`ea_common.py`, `ea_battery.py`, `run_atlas.py`). Launcher:
`scripts/one_off/_run_element_atlas.sh` (gated queue, 48 G). Battery marker (sha-pinned,
PASS 2026-09-02 10:28 UTC): `outputs_synthetic/element_atlas_battery/ELEMENT_ATLAS_BATTERY_CERTIFIED.marker`.
Nothing in this lane has touched real data beyond `ea00` (input inventory only).

## 1. Spec → artifact status map

| Spec link (§3) | Built on | Status |
|---|---|---|
| element = SAE atom | 7B production dictionary `sae_native4096_m32768_k64` (codes CSR 16,576,564 × 32,768; feature_stats; corpus selector 9,525,693 rows) | on disk |
| element cross-backbone tier | `sae_crossmodel_match_7b_v2_aim_v2*` landed; **7b↔vjepa2 pending** | T1 is PROVISIONAL until the vjepa2 pair lands (`tier_basis` column says so; AIM never upgrades a tier) |
| element → geography | 1-km cell fields on the frame lattice: mean_raw / incidence / **capture-residualized mean** (within-cell FE-OLS on source, image_type, is_ugc, suffix, capture_month; Plate-I idiom) | ea02 (code) |
| element → signature | certified joint-scheme zones k4/10/39/48 (`dimzones_assignment.parquet`, s27 amendment 3) as tested rungs; final Leiden partition K=324 (`rigor.effective_partition`, min_size 100) descriptive composition only | ea03 (code) |
| element → cultural geography | R1 layer set (§3 below): STL typology + 3 STL flags, biogeoregion, canton on disk; language_region / urban_portrait / BLN / ISOS reported ABSENT (never fabricated) | ea03/ea04 (code) |
| element → language | existing caption caches only (4 models × 55,971 frames, `caption_terms_cache.parquet`) — Fightin'-Words contrastive terms, **no prompts, no names** | ea05 (code) |
| synthesis | `element_atlas.parquet`, plates, per-element sheets + rasters, `atlas_report.{json,md}` | ea06 (code) |

Dropped from the seed spec, with reason: **K=193 zones** (exist only for the caption
sample; not certified → not a rung); **verified names / A1 scored naming / C0–C2 tiers**
(superseded by the no-prompts ruling — labels are measured terms verbatim; the "unnamed
structure" plate keeps its meaning as *term-associated vs not*); **patch-level
aggregation** (deferred, hook noted in §5 Q3).

## 2. Workflow (checkpointed; `run_atlas.py --start/--only/--force`)

| Step | Module | Reads | Writes (`outputs_v2_7b/element_atlas/`) | RAM |
|---|---|---|---|---|
| ea00 | `ea00_registry` | stats every input + layer; per-partner match | `registration.json` (embeds the YAML) | trivial |
| ea01 | `ea01_elements` | feature_stats, match jsons/evidence | `elements.parquet` (freq, n_firing, powered, nuisance_*, per-partner match, tier, tier_basis) | trivial |
| ea03 | `ea03_units` | manifest, selector, zones, cluster labels, layers | `units/frame_units.parquet` (row, cell, block, zone_k*, cluster, layers), `cells.parquet`, `units/cell_units.parquet` (majority per cell), `units/units_meta.json` | ~10 G |
| ea02 | `ea02_fields` | codes npz (selected rows), manifest capture factors, caption frames | `fields/field_{mean_raw,incidence,mean_resid}.npy` (n_cells × M), `capture_beta.npy`, `r2_within.npy`, `composition_*.npy` (K_eff × M, descriptive), `caption_codes.npz` | ~40 G peak |
| ea04 | `ea04_membership` | fields, cell units | `membership.parquet` (long: element × layer × class; d_obs, z, z_null_max, n_draws, p, p_emp, q, log2_lift, incidence_lift, member), `composition.parquet`, `membership_meta.json` | ~20 G |
| ea05 | `ea05_language` | caption_codes, caption term cache, frames strata | `language.parquet` (badge per element), `terms.parquet` (top terms, per-model z), `language_meta.json` | small |
| ea06 | `ea06_synthesis` | all above | `element_atlas.parquet`, `composition_zone_k*.parquet`, `layer_contrast.parquet`, `unnamed_structure.parquet`, `sheets/<element>.md`, `rasters/<element>.png`, `atlas_report.{json,md}` | small |

Order: ea03 before ea02 so composition + caption-frame codes are cut while the codes are
in RAM (one pass). ea04/05/06 **refuse** without the sha-pinned battery marker and, in
`run_atlas.py`, while the registration is `DRAFT` (`--allow-draft` = dry run, outputs are
not deliverables). Launch only via
`systemd-run --user -p ManagedOOMPreference=avoid --unit element-atlas _gated_run.sh 48 element-atlas _run_element_atlas.sh`
(lint → battery → run). Log: `v2_data/logs/element_atlas.log`. Rasters: ~13.6 k PNGs
(`--no-rasters` / `n_sheets` cap in the YAML `sheets` block).

## 3. R1 — cultural-geography layer set (registered in the YAML `layers:` block)

| Layer | Source · vintage | Unit | Status |
|---|---|---|---|
| stl_typology (TYP_NR) + stl_touristic / naturnahe / seelandschaft | `stl_point_validation.parquet` · 2011 | STL polygon → frame | on disk |
| biogeoregion (`biogreg_c6`) | `labes/muni_key.parquet` · 2018 | municipality | on disk |
| canton | `geodata_enriched.parquet` · 2026 | canton | on disk |
| language_region (Röstigraben test case) | BFS ThemaKart ID_18 | commune | **NOT_ACQUIRED** — reported absent |
| urban_portrait | task #40 layer | zone | **NOT_BUILT** — reported absent |
| bln / isos | grounding inventories | polygon | **NOT_FETCHED** — reported absent |
| rodewald_survey | LABES_Rep_2020 (27 route-A columns) | municipality | panel role only (continuous targets; NOT a class layer; not in the membership family) |

Zone rungs k4/10/39/48 are tested in the same family as the layers. Class power: ≥30
observed cells and ≥15 5-km blocks; sub-powered classes are listed, never padded.
Temporal caveat per layer (spec §8) is carried in the YAML `vintage` field and printed on
every sheet. Adding a layer after results are seen is a dated amendment + full re-run.

## 4. R2 — the deliverable (registered in the YAML `sheets:` / `deliverables:` blocks)

Per element: id (`7b_v2:a<atom>`), tier + `tier_basis`, powered / sparse / nuisance
badges, field stats (n firing, r²_within of the capture model), per-layer and per-rung
membership rows (graded log2 lift with p / q / member), descriptive cluster composition
top-3, language badge (`term-associated` / `unnamed (tested)` / `underpowered`) + top
measured terms, capture-residualized raster (σ 2 cells, distance-to-data fade 6 km,
CH-border occluded). Plates: composition per zone rung, layer contrast, unnamed
structure. Sheets for the top 300 by (tier_rank, powered, n_firing) + all T1.
Public rendering: none until v2 concludes (website freeze).

## 5. The six open questions (spec §7) — recommended answers

1. **Granularity — atom.** One family over atoms; concept-cluster collapse is an annex
   (would need the A2 identity space, which is not built). Family size is fixed by the
   registration: 13,564 powered atoms (≥1,000 firing selector frames; 10 dead, 16
   nuisance-suspect badged) × powered classes of 7 layers/rungs (~150) ≈ **2.0 M pairs**,
   one BH family q = 0.01, effect floor |log2 lift| ≥ 0.5.
2. **Membership statistic — graded cell-field lift under a self-masked toroidal-shift
   null, per pair.** Statistic = in-class mean of the residualized field minus
   out-of-class mean; null = the class map shifted cyclically on the 1-km lattice (min
   10 km), evaluated **outside the class's own footprint** (see §6 amendment); two-sided
   empirical p per pair, GPD tail below the floor (shape ≥ 0), one BH family. Incidence
   lift reported alongside; both lifts are effect sizes, the verdict is the q. Small
   layers enter only if class-powered (≥30 cells / ≥15 blocks) — otherwise listed.
3. **Patch aggregation — deferred.** ea02 consumes CLS-level codes; a `patch_codes`
   input slot is the only hook (no registration, no claim). Revisit if Leg-C patch
   dictionaries land before the atlas is published.
4. **Signature frame — certified joint zones (k4/10/39/48) are PRIMARY**; the K=324
   Leiden partition is an annex (descriptive composition shares only — atoms and the
   partition share the embedding, so a test would be circular). K=193 is not a rung.
5. **Language authority — measured terms, no names.** Elements are cited by id; captions
   contribute only Fightin'-Words contrastive terms (top-300 firing caption frames vs 3×
   strata-matched negatives (zone_k39 × source), consensus = min-z over the models
   present, 200 strata-matched redraws, pooled standardised permutation p, BH q = 0.01).
   Badges are the only language verdict; "unnamed structure" = geographic member with no
   term association — a finding, not a residue.
6. **Public interactivity — out of scope until v2 concludes.** Internal atlas only; the
   public-docs contract (findings only, no internals) applies to any later rendering.

## 6. Battery (certified 2026-09-02; `ea_battery.py`, CPU, ~12 s)

Synthetic 350 × 220 km lattice, 235 k frames, three Voronoi layers (12 / 15 / 44
classes), 90 elements: 20 planted (+0.35 rate in one class), 10 weak (+0.08, measured
not gated), 10 source-confounded (+0.40 for one capture source, source mix varying by
region), 50 null (rate 0.08 × smooth GRF). Arms: (1) FDR — null member pairs 0.0 %,
null p<0.05 4.4 %, p<0.01 0.7 % (calibrated); (2) power — planted 20/20, weak 9/10
measured; (3) confound — residualized field 0/10 members, raw field 10/10 (and planted
survive on both); (4) terms — planted term-associated 20/20 with the correct top term,
other 1.7 %. Planted |z| 30–130 vs null max ≈ 3.

**Dated amendment (2026-09-02, before any real-data use) — the null.** The draft's
*pooled standardised permutation p* (Amendment-5 idiom) was retired: battery v1/v2 showed
the pooled |z| null — global or per element — is **not exchangeable** here. An element
with a real hotspot yields large null draws for every class whose shifted copy lands on
the hotspot, with an excursion size that depends on class size (pooled p for planted
pairs 1e-4–3e-3, q 0.05–0.37, 0/20 recovered), and unmasked partial self-overlaps put
the alternative into the null (per-pair z 4–7 vs null max 4–7 even after dropping
>25 % self-overlap draws). The registered null is now **per pair + self-masked**: each
draw removes the class's own cells from both the shifted class and its baseline (under
H0 those cells are exchangeable with the rest), a draw is admissible if ≥ 50 % of the
shifted class survives the mask and lands on ≥ 25 % of its size in observed cells, a
pair needs ≥ 100 admissible draws (n_perm 500 real / 200 battery), p_emp floor
1/(n_draws+1) resolved by a POT-GPD tail on the pair's n_draws/4 largest draws (shape
clamped ≥ 0; the sae_match 2026-09-01 lesson), `p = min(gpd, floor)`, `p_emp` reported
alongside. YAML keys: `torus_null.self_masked / min_kept_frac / min_draws / significance`.

## 7. Flags (carried on every deliverable, never resolved silently)

- **T1 provisional**: 7b↔vjepa2 match pair not landed; `tier_basis` says so per row.
- **Seed stability not persisted** for the SAE (`seed_stability_unverified = True`).
- `stability.json` of the SAE run is malformed (noted in the 2026-09-02 input survey; not an atlas input).
- DINO.txt atom-level bridge deferred (not an atlas input).
- Absent R1 layers (language_region, urban_portrait, bln, isos) are reported absent;
  the Röstigraben test case therefore does not exist in this run.
- Composition vs the Leiden partition is descriptive by construction (shared embedding).
- Layer vintages 2011–2026 vs imagery 2015–2025: printed per sheet.

## 8. Sequencing + cost

Behind the running clustering/language sequence on the ONE memory-gated queue (need
48 G; CPU-only; est. ea02 ~1 h I/O-bound on the 6 GB codes npz, ea04 two 500-draw passes
of a 150 × 40 k sparse @ 40 k × 13.6 k product ≈ 20–40 min, ea05 ~30 min, ea06 rasters
~1 h). GPU untouched. To approve: set `status: REGISTERED` + `registered_utc` in the YAML
(any wording change to the six answers above is a dated amendment), then launch the
launcher line in §2.
