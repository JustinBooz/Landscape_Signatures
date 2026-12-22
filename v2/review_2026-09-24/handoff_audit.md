# Overnight handoff audit — 2026-09-24

Scope: current code, saved receipts, the live process/service state, and the scientific claims in the programme record. This is a bounded independent audit, not a rerun of the corpus or a blanket certification. No running scientific implementation was changed. Claude's existing national/city calculations and the reconstruction control were preserved.

## Verified

- The primary reconstruction covers 16,576,564 rows in 2,028 shards. Its existing attestation reports matching row/member ordering, UID agreement on 7,562,449 capture-metadata rows, and the same 80,294 missing rows in all three views. It independently rederived 2,000 primary-arm rows. This is not 16.58 million freshly re-encoded photographs.
- An additional independent calculation averaged individual regional decoder outputs for 16 seeded rows in one shard, for **all three arms**. Minimum cosine to saved vectors exceeds 0.99999997 in each arm. Decoder and tier-table SHA256 values match the reconstruction identity. Receipt: `graph_pipeline/outputs_v2_vitl_iso/reconstruction/handoff_audit_replay_20260924.json`. This bounded check corroborates arithmetic; it does not replace full-corpus attestation.
- Current explanatory-axis certification passes its identity check. All 59 recorded stage products across primary, full-reconstruction and native-CLS generations match their receipt identities (20 / 20 / 19).
- My twelve-photo audit checks current canonical bytes, producer row/member keys, code global indices and staged crop pixels, and all twelve pass. Eight canonical resolutions are `identical`; four are `equivalent_not_identical`. It does not certify historical pixel identity for those four or explain historical-token disagreement. The amended current-encoder perturbations must remain separately labelled.

## Operational failure and action

At inspection the primary `iso-geom-iso.service` was **failed**, `Result=oom-kill`, exit 10:37:05. Its native1024 kNN checkpoint preserves three of five shards. The full-reconstruction control was running on the 4090; national dense-ladder nulls and Zürich capture-point work were active. Captions were paused. My earlier statement that the primary geometry was running was wrong.

At 10:55:48 the same primary service was requeued through the established gate, raised from 50 to **85 GiB**, retaining the five-minute settling interval and its existing checkpoint. At 10:58 it was **waiting for memory**, not computing. No alternate accumulator implementation or scientific parameter was introduced. The resource gate reduces risk; it does not guarantee peak-memory safety. Check the actual process and checkpoint progress before reporting it as running.

## Corrections made in the record

1. The 3.15% / 5.99% calculation is the centered squared **difference between separately normalized views**, divided by the full view's centered energy. It is not an additive variance decomposition. Removed the unsupported inference that the landscape-only arm retains 94% of variance. Source-specific ratios use global centering; cosine quantiles are sampled per chunk. Numerical artifacts are preserved.
2. Regional split halves use the registered source/day/camera proxy, with frame-level fallback for undated images. They are not verified independent physical drives. Updated the national result's description.
3. Updated stale lane entries: reconstruction and axis fits are complete, primary geometry is queued after OOM, captions are paused, and capture-removed ViT-L is the current primary. Older dated F3/caption descriptions are historical, not current scheduling instructions.

## Open defects and evidence limits

- **City coverage:** `city_regions_points.py:138` keeps only the largest connected component despite the all-points intent. Zürich's running log reports 101,649 points but only 100,890 retained: **759 omitted**. Three-nearest-neighbor edges prevent isolated vertices, not disconnected components. Retain/report omitted components before calling this a complete municipal map; do not silently add arbitrary long spatial bridges. This also applies to the planned national capture-point route.
- **Split-half scope:** the same city code uses full-data capture counts to smooth each half (`:151`). Features are fitted separately, but weighting/support are shared. Together with the proxy key, this limits claims of independent-acquisition validation. Same-place observations can also differ legitimately by season and field of view.
- **Resume safety:** reconstruction `_build_part` skips on a matching receipt and quantity file without checking stored memmap slices. Reallocating a missing/truncated memmap while retaining part receipts could skip required reconstruction. Its pooled-part identity is size plus second-resolution mtime, not the promised content hash. Existing all-row zero checks and sampled rederivation offer evidence for this generation; they do not make future rebuilds safe. City completion skips solely on file existence, without input/parameter identity. Harden these before reusing outputs after an input or parameter change.
- **Build provenance:** reconstruction build receipts use code hash `ab3975fe36e7`; the current certificate and attestation use `105e1470e051`. The current hash matches the present source and registration. The original certified producer source/certificate needs preserving or recovering to close exact build provenance. Do not rewrite old receipts to match current code. The bounded replay agrees numerically.
- **Meaning:** tier rules are relative evidence standings, not calibrated landscape probabilities. The capture-removed K16 sheet still includes dashboard/windshield and boilerplate terms such as json/label. Caption co-occurrence cannot establish that these are what an axis visually encodes; neither can geographic agreement prove landscape content. The tier intervention is useful and explicitly authorized, but semantic isolation remains unproven.
- **Scale:** the city points are 10 m bins with neighborhood smoothing (30 m plus nearest neighbors), followed by a contiguity-constrained tree. Point spacing is not demonstrated resolving power, and resulting spatial coherence is partly imposed. The national dense ladder is likewise a spatially constrained description, not independent proof that visual embeddings alone recover geography.
- **General lint:** the tar-reader lint fails on eight pre-existing files; the new twelve-photo audit is not an offender. No blanket repository lint pass is claimed.

## Keep the next deliverable on task

### Follow-through at 11:29

The primary geometry has passed its gate and is computing; the city study restarted with four workers after another OOM. The national waiter now requires all ten city completion receipts and its refusal was exercised. These operational changes do not resolve the coverage and split-half defects above.

The subsequent 93-photograph primary/control review exposes surviving tunnel, darkness, blur and weather contrasts. Exact decoder attribution shows that these selected contrasts draw strongly on retained landscape-tier atoms. The whole-dictionary caption counterevidence audit also finds 152 landscape-tier atoms with the same registered capture term and route transferring with positive sign in both caption families. These are descriptive counterevidence, not automatic exclusions. Results and provenance live in RESULTS §3m.

Structured Gemma response syntax contaminated the old term cache. A separately hashed payload correction and K16/K32 refit are complete; geometry was preserved, and K16 directions barely changed. Correcting language does not remove the visual confounds. A full eligible-Mapillary acquisition-crossing index is now running under its execution specification, extending the earlier small reference audit. It supplies candidate comparisons for testing place versus acquisition persistence; proximity is not verified scene overlap. The isolation objective remains open.

The user-authorized regional analyses remain relevant, but more ladder rungs are not the missing named-axis deliverable. The next interpretive output should use the completed primary ViT-L K16/K32 frames: actual canonical photographs at both poles and middle scores, measured terms verbatim, explicit capture/appearance readings, and coverage in the precise reconstructed representation. Pair those readings with the full-reconstruction control to show which contrasts actually changed. Do not force semantic names onto unresolved axes.

Then connect supported axes/atoms to the national and local maps, reporting within-subset residual coverage and season/source dependence. Retain uncertain and broadly shared landscape features. STL/biogeography provide contextual corroboration; they neither label photograph contents nor certify a confound-free mask. No new backbone fit, caption completion, or additional geographic rung is a prerequisite for the first illustrated primary-axis reading.

## Geometry/F3 overlap failure and recovery (09-24, around 13:01)

The primary geometry unit again terminated with `Result=oom-kill` while loading
shard 5/5, after its 12:55:10 shard-4 checkpoint. F3-L PID 473581 remained live.
The overlap admission used the current geometry footprint plus a F3 fit estimate;
it did not reserve enough for the geometry shard-transition peak. Systemd confirms
the OOM termination; a complete kernel allocation trace was unavailable. Do not
interpret the earlier live-memory snapshot as a safe bound on later stages.

Checkpoint metadata independently inspected: `next_shard=4` (zero-based resume at
the fifth shard), `n_shards=5`, N=16,576,564, D=1024, kmax=200; accumulator files
retained. Recovery `iso-geom-iso-after-f3-20260924.service` waits for both F3-L
producer and post-processing units to become terminal, then enters a 100 GiB gate
before invoking the existing resumable geometry driver. It has not resumed yet.
No duplicate geometry computation was launched. National-point work stays held;
its original-unit success guard must be reconciled with the recovery unit after
recovery completes. No F3 scientific inputs or fitted method were changed.
