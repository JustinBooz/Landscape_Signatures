# CLAUDE.md

Guidance for working in this repository. Keep it current as the project evolves.

> **▶ START AT [`v2/README.md`](v2/README.md)** — one plain page: the question, what we are building, how we
> work, where we are, what happens next. Then [`v2/CAMPAIGN_STATUS.md`](v2/CAMPAIGN_STATUS.md) for the live
> lane map (finished · running · armed · built · designed, per lane), [`v2/DECISIONS.md`](v2/DECISIONS.md) for every user ruling, [`v2/RESULTS.md`](v2/RESULTS.md)
> for accepted numbers, [`v2/FUTURE_WORK.md`](v2/FUTURE_WORK.md) for what is only talked about.
> The v1 pipeline and finding (7,215,142 frames; the valid finding until v2 validates) are frozen in
> [`v1/README.md`](v1/README.md). **The website must not change until v2 concludes.**

## What this project is

**Swiss Landscape Signatures** derives a data-driven visual typology of Switzerland from street-level
imagery: frozen vision-backbone embeddings (v2: DINOv3-7B, AIM-7B, V-JEPA2 over a 16,576,564-frame
corpus; DINOv3 is the native geometry reference, cross-backbone F3 axes start interpretation) → full-data geometry
(intrinsic dimension, persistence, clusterability) → shared axes + supported DINO-specific extensions → graph clustering as a
*confirmation* → language grounded only in photograph content (caption terms, DINO.txt, SAEs; **no
prompts, no invented names — measured terms verbatim**) → a patch-level element substrate and a spatial
(LiDAR point-cloud) leg → the **Element Atlas** as the consumer at the end, toward an own Swiss landscape
foundation model (SLFM). The standing finding from v1 is a **continuum**: communities are modes within a
gradient, reported as candidate signatures only when they survive every co-equal paradigm.
Coordinate system throughout: **EPSG:2056** (Swiss LV95 / CH1903+).

## Environment & how to run

- **Use conda, not venv/uv.** The env is `baukultur_vpr`
  (`/home/jubooz/anaconda3/envs/baukultur_vpr`). The repo's `.venv` has an older
  torch (2.6/cu126) that lacks Blackwell (sm_120) kernels — don't use it.
- Run the graph pipeline from `graph_pipeline/`:
  ```bash
  conda run -n baukultur_vpr python run_pipeline.py            # full pipeline (resumable)
  conda run -n baukultur_vpr python run_pipeline.py --start 6  # from step 6
  conda run -n baukultur_vpr python run_pipeline.py --only 6   # only step 6
  ```
- Every step is **checkpoint-driven and resumable** — it skips work whose output
  already exists. Failures stop the run and print a `--start N` resume hint.
- Data, geodata, memmaps, `.npy`/`.pkl`, and `graph_pipeline/outputs/` are
  **gitignored** (see `.gitignore`). Don't commit large artifacts.

## Repository layout

- `v2/` — **the live programme.** `README.md` (start here: the high-level picture — question, end state, rules,
  where we are, what is next), `CAMPAIGN_STATUS.md` (lane map: state · unit · next · paths, + last 7 days), `DECISIONS.md`
  (every dated user ruling), `RESULTS.md` (accepted results with provenance), `FUTURE_WORK.md` (talked
  about, not developed). Registered instruments (pre-registrations / design docs that running code cites)
  sit beside them; `v2/archive/` holds superseded plans, audits and handoffs (banner on each); `v2/spatial/`
  is the spatial (LiDAR point-cloud) leg; `v2/paper/` drafts.
- `v1/` — the frozen v1 record (7.2M-frame pipeline, finding, deliverables, specs). Read-only.
- `results_1_audit.md` — the sole forensic archive (F1–F30): what was wrong, how it was found, what changed.
- `graph_pipeline/` — the clustering + rigor pipeline (`config.py` is the single source of truth for paths and
  parameters; `LANDSCAPE_VARIANT` ∈ {7b, vith16plus, vjepa2, **7b_v2, aim_v2, vjepa2_v2**, synthetic};
  outputs in `outputs_<variant>/`). v2 additions: `interrogation/` (SAEs + cross-model match),
  `dinotxt_bridge.py`, `s32_axis_discovery.py`, `s34_local_axes.py`, `element_atlas/`, `v2_gates/`, `v2_dedup/`.
  Module-local specs (`*_spec.md`, `PIPELINE_FLOW.md`) describe the code they sit next to.
- `bidirectional_model/` — dual-encoder field model (v1 trained; `V2_RETRAIN_PLAN.md` for v2).
- `webapp/` — the public atlas. **Frozen until v2 concludes** (exceptions: the style-only e-flux restyle
  2026-07-28; the CARTO basemap API key 2026-09-17, after CARTO began watermarking unkeyed tiles; the
  2026-09-17 em-dash scrub of all public copy, punctuation-only, so new public copy uses no em-dashes). `webapp/public_docs/` is the curated public text; internal docs are never served.
- `scripts/archive_ingestion/` (scrape → crop fix → extract → manifest → patch stream), `scripts/one_off/`
  (drivers `_run_*.sh`, waiters, `_gated_run.sh` — the ONE memory-gated queue every heavy job enters through),
  `scripts/corpus_expansion/` (Flickr / Commons / GBIF harvest), `scripts/legacy/`.
- `config/` — committed YAML: criteria, LABES, pre-registrations, `element_atlas_registration.yaml`.
- `tools/` — vendored third-party model code (`vjepa2_repo`, `Utonia`, `sonata`, `Concerto`) + env builders.
- Data, memmaps, `.npy/.pkl`, `graph_pipeline/outputs*/`, `v2_data/` are gitignored. Never commit artifacts.

## Documentation rules (user, 2026-09-02)

- **Keep and consolidate accepted, rigorous results** (`v2/RESULTS.md`, numbers with provenance).
- **Itemize** what is finished, in the compute queue, developed (built + battery-certified, not run) and
  designed (registered spec, not built) — the lane map in `v2/CAMPAIGN_STATUS.md` is that itemization, per
  lane; `v2/README.md` stays high-level and plain (it must read correctly to someone new).
- **Anything talked about but not developed goes in `v2/FUTURE_WORK.md`**, nowhere else.
- Every user ruling lands in `v2/DECISIONS.md` the day it is made; a reversed ruling moves to its
  *Superseded* section with both dates. Superseded results are deleted or voided (never annotated in place);
  `results_1_audit.md` records the forensics.
- One home per fact. v1 records live in `v1/` and are not edited. Never mix v1 and v2 documents.
- Memory (`~/.claude/.../memory/`) holds user preferences and cross-session lessons, not project state.

## Conventions & constraints

- **Do not rewrite the pipeline.** New steps must be checkpoint-driven, resumable,
  configurable, and skippable. Leiden remains the **reported/interpreted anchor**
  partition — but it is NOT privileged as a *test*: HDBSCAN (density), spherical
  k-means (centroid) and the soft-mixture (probabilistic) are **co-equal clustering
  paradigms** in the robustness hierarchy. Their **disagreements are findings**, not
  nuisance (e.g. a Leiden community that HDBSCAN calls noise is graph-connected but
  not density-coherent → a fragile gradient slice, not a signature).
- **The whole apparatus tests the robustness of structure in the RAW embeddings.**
  Backbones (native4096 / native1280) are a *comparison axis*, NOT separate pipelines;
  they are cross-compared across every paradigm/DR/parameter permutation. DINOv3 remains the native
  geometry/coverage reference. The user adopted F3 as the initial interpretive frame on 2026-09-23;
  other families may help discover interpretable coordinates, superseding their validation-only role.
  Supported DINO-specific additions remain eligible without a cross-family veto. Image reconstruction,
  directional stability and cross-model agreement do not by themselves certify landscape meaning.
  STL-guided discovery has priority over Gemma completion and 7B regionalization (09-23).
  ViT-L region atoms lead the element arm: DINO.txt words and spatial activation join scene
  atoms and STL types to distinguish landscape, localized capture artifacts and appearance.
  Words and location are evidence, not automatic names or exclusions. Current region
  `seed_stable` flags are invalid (AUD F31); correctly mapped co-firing consensus is separate.
  Identify landscape-bearing atoms throughout the dictionary, including broad shared and
  within-STL-type features. STL specificity is not an eligibility condition (user 09-23).
  The initial 188 STL-selected atoms are a starting review panel, not the landscape vocabulary.
  **No DR replaces native geometry** — explanatory PCA/rotation summarizes native variation;
  PCA/UMAP/PaCMAP remain diagnostic for topology/clustering, with no best DR.
  Topology (H0) and clusterability probes are **full-data, never a subsample**.
- **No dense all-pairs / N×N matrices.** Sample ≤1000 points per cluster for any
  O(n²) spatial metric. Never compute all-pairs geographic distances.
- Comparator paradigms must skip gracefully if a dep is missing (FINCH, ripser/Mapper).
  Do not add EVōC. UMAP islands are visualization only.
- **Reporting language:** say *"Leiden identifies visual-embedding communities;
  communities stable across the robustness checks (and recovered by the other
  paradigms) are treated as candidate landscape signatures."* Do **not** write
  "Leiden discovered landscape signatures."
