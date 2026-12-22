# Predictive landscape: prepare independent encounters

**26 October 2026 · Authorized data preparation · Claude implements and executes; Codex independently reviews**

Justin's instruction, **“Start the first 3”**, refers to the next steps in the r4 engineering-acceptance report: verify camera/crop conventions; extract frozen teacher features for eligible cached later captures; qualify repeat pairs and assemble protected evaluation groups. Start and carry out these steps. The subsequent substantive training/evaluation campaign remains outside this authorization.

The [design brief](predictive_landscape_representation_design_brief_20261025.md) remains the scientific contract. The [r4 review](../v2_data/predictive_landscape_engineering_20261025/reviews/r4/review.md) accepts the engineering, not the data or experiment. Preserve the original Apple-2021 generation, all r1–r4 submissions and their artifacts. Do not rerun the completed joint-field campaign.

## Ownership and deliverables

- Claude works in the ORIGINAL **Biel Study** session `5822eb67-07bf-401f-a77e-540341b85fa4`.
- New workflow root: `v2_data/predictive_landscape_data_20261026/`. Bulk data: `/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026/`.
- Claude owns implementation, `handoff_ack.json`, atomic `status.json`, logs, receipts, `review_ready.json`, and immutable `generations/dN/` submissions. Codex owns `review_state.json` and `reviews/`.
- Acknowledge this handoff and its SHA, freeze a concrete data recipe, then execute. Report camera qualification, feature completion, pair qualification, protected cohort readiness and experiment authorization separately. A deficiency in one part must not fabricate readiness or prevent independent authorized work.
- Final deliverables: authenticated candidate/exclusion manifests; camera-convention validation report; resumable verified teacher store; exact corresponding-view and query qualification tables; protected setting/campaign cohort manifests; executable readiness preflight and explicit remaining-input/acquisition shortlist. Include reproducible commands, code/config/input/output hashes, costs and failure counts.

## 1. Inventory and protection before teacher extraction

Use the accepted r4 eligible manifest at `/media/jubooz/EXTERNAL_2/predictive_landscape_20261025/r4/manifest/views.parquet` as the positive development anchor population. The existing `later_apple_missing_inputs.parquet` in that directory supplies cached later-crop locations. Its old nearest-anchor search is incomplete: it searched collection-only anchors and missed native-corpus anchors. Recompute sparse spatial candidates against all eligible Apple anchors; never use dense geographic all-pairs arrays.

Available inputs:

- Acquisition metadata: `v2_data/biel_acquisition_20260930/{lookaround.parquet,collection_manifest.parquet,footprint.json,apple_non2021_panoramas_excluded.txt}`.
- Cached corrected crops: `/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/apple/fov_capped/corrected-apple-000000.tar` through `000005.tar`. No downloads are required to inspect these.
- Existing accepted correspondence evidence: `/media/jubooz/EXTERNAL_2/biel_native33/correspondence_20261012/`.

Read-only planning found 5,497 cached later panoramas / 21,988 crops, and 55,451 eligible Apple-2021 anchors. Recomputing nearest anchors and requiring the later camera's own 500 m block in the eligible block allowlist gave 92 / 389 / 1,127 / 2,489 candidate panoramas within 2 / 5 / 10 / 20 m (62 / 96 / 161 / 279 nearest anchors). **Reproduce these counts; they are planning observations, not qualified data or accepted scientific results.** The candidate later population spans only four capture days, which does not establish four independent campaigns.

Freeze archive/member identities, dates and date precision, camera positions in EPSG:2056, source capture/view keys, available sequence/trip identities, per-crop metadata, and exact eligibility/exclusion reasons. Verify offset/size against tar headers, metadata sidecar/panorama/face agreement, decode integrity and decoded pixel hashes. Distinguish byte duplicates, pixel duplicates and independent capture events.

Inherit existing block roles; do **not** rerun the balancing allocator in `scripts/cloud/biel/capture_split.py` on the expanded population. Propagate transitive duplicate/capture/sequence closure and omit components crossing protected roles. An eligible nearest anchor alone does not admit a later camera across a protected block boundary. Do not load sealed outer-test rows, photographs, features or outcomes. Use existing protection artifacts or a pre-existing membership guard where available; if no sufficient deny-membership proof is available, record the exact limitation, quarantine affected records and do not assert sealed-duplicate protection. Do not open the sealed test to resolve it.

Register candidate radii and selection before inspecting prediction outcomes. Use the existing 20 m candidate-search bound with 2/5/10/20 m inventory sensitivity; these are proposal radii, not correspondence thresholds. Preserve failures and genuine changes. Prioritize the close, eligible candidates for the first extraction tranche, then the remaining prespecified eligible cached repeat candidates. Identify the selected panorama/view population explicitly; do not silently redefine “eligible” to mean a visually easy match.

Freeze development grouping and calibration/validation membership before teacher extraction. If later qualification exposes a new cross-role connection, conservatively exclude its affected component and version the amendment, without moving records between roles. No teacher or prediction scores determine split membership.

## 2. Verify recorded camera queries

Inspect the pinned `v2_data/engineering/streetlevel_0_12_13_20261016/streetlevel/lookaround/` sources and `scripts/archive_ingestion/reproject_fix.py`. Apple heading is documented as north-zero and west-positive; the panorama centre faces backwards. The existing encounter-manifest `heading + face_index*90` is deliberately UNVERIFIED. Establish units, handedness, face offsets, pitch/roll axes and rotation order explicitly. Do not certify the existing source label wholesale.

The corrected crop is centred and has a recorded, face-specific capped FOV. Pitch/roll zero during reprojection is relative to the rig, **not proof of gravity leveling**. `pano_orientation` is recorded but is not applied in that reprojection. Verify achieved FOV, actual dimensions, principal point/pixel-centre convention, crop version and precise member identity. Raw Apple staging tars have been deleted by the existing acquisition pipeline; cached corrected pixels plus provenance can support bounded validation. Record unavailable raw replay rather than downloading replacements.

Use the previously validated signed face-to-gravity map in `graph_pipeline/attention_lane/corpus_pass.py` and the CPU line/vanishing-direction check in `graph_pipeline/outputs_v2_vitl/attention_lane/pilots/gravity/gravity_inventory.py`. Select a small stratified calibration cohort if conversion choices need resolving, freeze those choices, then test on separate settings/captures across the available later dates. Include synthetic known-answer coordinate and pixel-centre tests. Report evidence count, coverage, residual distribution and failures. Relative image matches cannot identify a common absolute yaw offset; if only relative yaw is established, claim only that. An absolute-heading claim needs an independent bearing reference.

Admit geometry per record only when provenance supports it. `resolve=metadata_nearest`, fallback FOV, missing/nonfinite pitch/roll, mismatched metadata/member, and unsupported conventions remain unqualified. Do not replace unknown tilt with zero. The r4 physical copy is level-camera pure yaw with a 2 m displacement approximation; do not upgrade it to physical accuracy by fiat. Significant tilt or unsupported displacement must retain a separate status. A separately versioned general-rotation adapter is permissible only when needed and independently tested against the same design; preserve the accepted r4 source and artifacts.

Photo correspondence may validate recorded conventions; it must not supply a hidden target-dependent query or cell selection. Query construction uses qualified recorded information and a target-independent lattice. Target masks and image-derived registration remain scoring/qualification evidence or explicitly privileged diagnostics.

## 3. Extract frozen teacher features

Use the existing frozen teacher assets and preprocessing, with no teacher training, new downloads or model substitutions. The reusable local loader is `scripts/biel_visual_graph/teacher_local.py`; core execution is `scripts/cloud/biel/teacher_engine.py` and checkpointed output is in `teacher_batches.py`. The old cloud extractor is bound to its original population/cloud launch: do not run it unchanged for these new records.

The assets receipt is `c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20`; the existing verified SSD mirror is under `/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/teacher_assets_mirror/`. Authenticate actual assets, reference code and runtime before use. Review/orchestration uses `/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`. The full frozen teacher has an existing pinned conda subprocess runtime at `/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python`; use it where required to preserve the MoGe/FlexGEMM contract, recording its identity. Do not install or replace packages or substitute the repository `.venv`.

The required target is native **33×33×1024 DINO.txt-aligned int8 `al_q` plus its scale/quantisation provenance and `support33`**. Normalize aligned cells exactly as r4 does. Q64 samples are not an 8×8 lattice. Preserve the frozen support policy and all per-record measured/unsupported/failure states. Avoid needless extra storage while retaining inputs needed to audit the frozen support/geometry computation.

First build and independently check a new driver on synthetic identity/resume fixtures and a small existing eligible train/validation parity cohort. The new driver must reproduce the archived image decode, features and support within declared numerical tolerances. Validate the frozen path before deriving later-capture targets; record exact pixel hashes, feature discrepancies and support equality. Existing service parity receipts inform tolerances but do not replace this driver-specific check.

Use atomic shards and manifests; content hashes bind image, camera metadata, teacher, preprocessing, precision, masks and code. Resume must verify completed bytes and reject changed identities. Test interruption/recovery on a small batch. New captures get a new dataset/bundle identity and a versioned feature adapter; never masquerade as old bundle row indices or overwrite r4's hardcoded reader/trust root. Freeze and review any integration changes separately.

Measure a small batch's throughput, peak RAM/VRAM and output bytes before scaling to the frozen eligible population. Use EXTERNAL_2 for bulk data and bound scratch usage; last planning check showed about 392 GB free there, versus 75 GB on the nearly full home filesystem. Recheck free space and retain a reserve. No unbounded extraction across the national corpus.

Every heavy job uses `scripts/one_off/_gated_run.sh`. GPU work also requires shared UUID-lock admission, occupancy checks under lock, host-memory reserves, a new-phase usage ledger, and ownership for the whole CUDA lifetime. Respect both national 5090 and Biel 4090 upload workers; do not stop, reconfigure or preempt services. Inspect their actual existing admission behavior, not just GPU utilization. Use resumable finite work chunks with release between chunks where needed to share the workstation. Queue or report a concrete resource conflict if safe admission is unavailable.

## 4. Qualify exact repeat views and assemble cohorts

Use prespecified candidate IDs and the existing CPU correspondence implementation (`graph_pipeline/attention_lane/place_model/eval2/correspondence.py`) as the starting point. Its SIFT / F-H RANSAC / essential-matrix checks need exact crop/FOV identities, spatial-support and degeneracy diagnostics. Freeze thresholds and document their engineering purpose; inspect photographic examples and failures. A repetitive facade patch does not qualify an entire encounter. Do not select only unchanged places or use a high embedding cosine as correspondence proof.

For each direction, record independently captured membership, exact corresponding view, qualified recorded relative query, displacement, source/date relationship, overlap/support evidence, change/occlusion status, and exclusions. Qualification of one face does not qualify siblings. Preserve the distinction between independent encounters and same-panorama diagnostics.

Construct both represented-setting and excluded-setting development manifests while withholding whole target captures and all siblings. Establish protected setting components before assigning comparison roles; settings, panoramas, ordered pairs, dates and independent acquisition campaigns have different denominators. Do not invent campaign independence from provider/year, geographic proximity or a filename. Preserve unknown trip metadata and report the consequences for grouped uncertainty.

Run the accepted admission/preflight against actual consumed features and the new adapter, without substantive fitting or evaluation. Retain the registered minimums and report the stricter uncertainty rule (20 settings / 5 campaigns) where applicable; never lower them to force readiness. List exactly which constraints remain unmet and the smallest justified future acquisition decision, if any. More cached photographs may still leave insufficient independent campaigns or qualified queries.

## Review and stop boundary

Submit immutable `generations/dN/` packages with source/config/input identities, completed output receipts, all changed adapter/qualification code, known-answer/parity/resume evidence and the runnable preflight. A `review_ready.json` must identify a closed submission, not a changing tree. Codex authenticates and independently tests material contracts, returning concrete repair requests to the same Claude session until this data preparation is reliable or an exact external dependency is established.

No panorama downloads, paid compute, sealed outer-test access, substantive model fitting/selection/evaluation campaign, deployment or unrelated service changes. Finishing these three steps does not authorize step four. Report prepared data and remaining scientific limitations plainly; leave experiment authorization false. Pause recurring data review after verified completion or a documented external prerequisite that prevents further authorized progress.
