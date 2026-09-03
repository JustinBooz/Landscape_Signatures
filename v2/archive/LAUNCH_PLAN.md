> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 LAUNCH PLAN — resequenced, two-GPU, launch-ready wiring (2026-07-31)

**The authoritative run sequence for the v2 analysis era.** Integrates: the DECIDED reframe
(`ANALYSIS_REFRAME.md`), the pipeline audit + drop/demote set (`PIPELINE_AUDIT.md`; FINCH
DROPPED by user 2026-07-31), the launch-blocker fixes (streamed recall, `check_edge_ceilings.py`,
`s05_ram_projection.md`, `permanova_v2` amendment), the geometry-first resequencing (user
2026-07-31), and the two-GPU policy. Supersedes the WSF phase ORDER (the orchestrator's steps
stay; their sequence and device placement follow this plan).

## Hard constraints (verified, not assumed)
- **N ceiling:** gated corpus N must satisfy the `check_edge_ceilings.py` preflight —
  topology/geodesic leg runs at **k=50** (clean ceiling 21,474,836; projected max corpus ~20.9M
  pre-gate → ~0.5M headroom). Phase 0 runs the checker against the REAL frozen N and refuses on
  FAIL. k=100 lanes (Leiden reference grid) are edge-count-safe for graph builds per
  `s05_ram_projection.md`; the MST/H0/geodesic consumers are the k=50-forced ones.
- **RAM:** no planned s05 cell exceeds 110 GB (worst 86.6 GB central / 106 GB adversarial
  bound). k=200 snn_jaccard step raises `WSF_MIN_FREE_GB=105`. RAM-heavy s05 builds are
  SERIALIZED against everything heavy (the rc=139 lesson); BLAS/OMP caps on every CPU lane.
- **Per-device one-job:** 5090 and 4090 each run at most one GPU job; cross-device concurrency
  is the design, same-device concurrency stays forbidden.
- **Flock convention:** every extractor/writer takes the per-output-dir flock.

## Phase P (pre-freeze, NOW → ~Aug 6): zero-dependency work, CPU + spare GPU
| lane | device | work |
|---|---|---|
| finalization tail | 5090→4090 | drain → backfill → 8c AIM (5090); vjepa2 crops (4090) — running |
| additive extraction | whichever frees first | flickr+commons × 3 backbones as tars complete (task #32) |
| sidecar rebuild | CPU | geodata_enrich_v2 + LABES on the growing v2 manifest (launch at first manifest) |
| VLM refresh | none (download) → 5090 verify | gemma-4-12B-it weights + env verify per VLM_REFRESH_PLAN.md |
| Leg-C curation | CPU/human | vocabulary probe seeding + montages on the CORE Layer-A sidecars |
| Urban Portrait | CPU | vector extraction + georef build (non-blocking, task #40) |
| content gate | CPU + brief GPU | probe curation → fit → calibrate as additive 7B embeddings land |

## Phase 0 (freeze, ~Aug 6-7): substrate + preflight — CPU-dominant
1. Content gate `apply` → gate parquet + calibration report (REQUIRED before freeze).
2. WSF phase 0: preflight + v1 write-protect + battery certs + reconcile + manifests (identity
   sidecar registered) + rowmap + phash/dedup selector → **frozen analysis corpus N**.
3. `check_edge_ceilings.py --n <frozen N>` — hard gate.
4. s02 normalize/memmap per variant (IO-bound; stagger by variant; DISK placement: memmaps on
   root NVMe, graph spill dir on DISK_2).

## Phase G (geometry-first, ~Aug 7-14) — the reframe's priority order
| slot | 5090 | 4090 | CPU pool |
|---|---|---|---|
| G1 | s04 kNN 7b_v2 (k∈{50,100,200}) | s04 kNN aim_v2 → vjepa2_v2 | s15/s16 prep, sidecars |
| G2 | s09_gpu_mst + s07i H0 (k=50) 7b | same for partners | s07j/s07m ID cross-checks (streamed) |
| G3 | s07g clusterability + s07h precursors | s19 unit geometry (GPU) | s07n geodesics (CPU Dijkstra) + s15/s16 fields |
| G4 | axes (make_axis_atlas v2 refit — count MEASURED, not inherited: bounded by measured ID + cross-model agreement decay, report the curve) + s18 | archetypes (LEGACY comparator only) + s19x | s07l + s07n concord (CPU) + s20 |
| G5 | — | — | **s26_local_spectrum** (profiles → similarity field → concordance/novelty) + **s25_multi_extremity** (count-extremity + independent-shuffle null + combinations). Both CPU, both need the G4 axes/frames; both certification-gated. Registered 2026-08-04 (ANALYSIS_REFRAME §5b). |
- Nuisance-dominance screen on the axes at end of G4 = the pre-VLM artifact checkpoint
  (replaces the old M1-gate role for interpretation; the gate itself still runs in Phase C).
- WS1 outputs (s15-s20) complete here; s21-s24 stats run on CPU tail (permanova_v2 registered).

## Phase L (language, ~Aug 12-18, overlaps G3+)
- Leg C `fit`/`evaluate`/`apply` on curated vocab (CPU; certification-gated).
- VLM Leg A/B: QC re-calibration under new weights (5090 when free; 4090 takes gemma-4-E4B-size
  loads only if the model fits — 12B is 5090-only per plan) → axis-pole + archetype captions →
  pole_terms cross-model consensus. Community captions APPEND in Phase C when clusters exist.
- SAE fit (design doc → build; 5090 slots between VLM batches) + cross-backbone matching.
- Charting design → fit AFTER G-phase measurements exist to validate against.

## Phase C (clustering-as-confirmation, ~Aug 15-21)
- s05 graphs (SERIALIZED, RAM-guarded; `symmetric` type dropped; FINCH dropped) → s06 Leiden
  (rapids_umap env, GPU, one device at a time) → s07/s07b stability → s09c (demoted vMF-only)
  → s08 medoids → s11/s11b/s11c → s12/s12b (+s12c Urban Portrait when ready) → s13 → s14
  `--require-gates` with `candidate_signature_criteria_v2.yaml` → s07e consensus + s07f
  (demoted provenance emitter) → s07k sensitivity.
- The gate verdict is REPORTED AS THE SUB-TEST (reframe §2); M1 checkpoint semantics = regression
  stop only.
- Community VLM captions append; decision_table + G6/G7 harvest close the phase.

## Timeline (from freeze, both GPUs, per audit + this resequencing)
Geometry results ~day 5-8 · language underway ~day 6-9 · clustering verdict ~day 12-15 ·
end-to-end ~2.5-3 weeks with human gates prompt. Contingencies: each CPU-fallback event on the
GPU steps adds ~1-2 days (serialized); the schedule holds without the 4090 at +~40% wall time.

## Wiring changes this plan requires (the delta to implement before launch)
1. WSF driver: phase re-order per above + `WSF_SKIP_S09B=1` (FINCH drop) + `symmetric` graph
   type removal from the s05 grid + k=50 pin for s07i/s09-MST/s07n + `WSF_MIN_FREE_GB=105` on
   the k=200 s05 step + `check_edge_ceilings.py` into phase 0 + per-phase CUDA_VISIBLE_DEVICES
   assignments (5090/4090 per the tables) + BLAS caps on CPU lanes.
2. s24 reads `permanova_v2` (registered 2026-07-31) — no code change if it keys on variant.
3. Content-gate + geodesics + Leg-C certification markers required by their consuming phases.
4. The nuisance-dominance screen: a small new check (axes vs source/UGC/month R² bar) at G4-end.
