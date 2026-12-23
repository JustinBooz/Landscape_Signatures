## 2026-12-23 — Reclaim capacity before choosing national precision

**Strategy reviewed with Claude and independently audited; no cleanup or filesystem change applied.** The user asks which artifacts can be compressed, consolidated, removed or restored byte-identically so the national analyses can finish across representation families and scales. The current recommendation is to recover redundant capacity first, preserve distinct measurements and then measure extraction **plus downstream analysis** storage together. The earlier 1.40 TB target remains a soft buffer, and the earlier limited-space int8 scenario is not an adopted precision choice.

The complete evidence-backed [storage strategy](/media/jubooz/EXTERNAL_2/disk_optimization_audit_20261223/REPORT.md) gives paths, dependencies, source/allocated-byte distinctions, restoration checks and limitations. Engineering completion is recorded in CAMPAIGN_STATUS. The main candidates are separate, but remain conditional:

| Proposed action | Capacity opportunity | Required qualification |
|---|---:|---|
| Adjust approximately 5% ext4 reservations to 1% on DISK_4 and EXTERNAL_1/2/3 | ~240.10 GB | Administrator-visible superblock confirmation and a separate operating free-space floor; EXTERNAL_4/DISK_2 already appear near 1% |
| Keep the fast flat regional code bank; retire only duplicate source `.codes.npz` after exact restore qualification | 282.783 GB | Full 2,028-shard file-hash certification and legacy-reader adapter; retain distinct raw-token norms, global identities, masks, dictionaries and all provenance |
| Consolidate only the duplicate Biel teacher subtree on EXTERNAL_2 | 512.043 GB payload | Fresh complete retained-copy checksum verification, stable path/receipt migration and consumer checks; preserve live derived arrays/metadata |
| Share identical cold graph topology and reversibly narrow node IDs | 137.399 GB before compression | Full equality and reversible readers; sufficient-width CSR pointers, original order and weight bits retained |
| Pack immutable small files on Data_2 | Up to 58.184 GB before overhead | Preserve content, names/identities and actual file/URL consumers; quiesce only the affected writable collection during any later migration |

The first three offer about **1.035 TB** of additional capacity. Both duplicate consolidations remove independent local copies: analytical information remains in the canonical bytes, but disk-failure resilience decreases unless a separate verified backup is retained. Any such backup reduces the net saving. Neither deletion of a hardlink alias nor an apparent sparse-file size is a valid reclamation estimate.

The recommended first implementation is an exact sparse-source restore adapter plus a full resumable certification pass, one source shard at a time (maximum existing shard 430.305 MB). Current legacy readers and audit rehashes must pass through this declared transport layer; do not invalidate source identities or pretend absent files still exist. Preserve the immutable scientific manifest and add a transport attestation. For a shard that cannot be reserialized exactly, keep a losslessly compressed original file instead. A subsequent teacher-only migration must preserve the roughly 19.22 GB Biel derived arrays used by the live service.

Compression and regeneration have different guarantees. Losslessly stored original bytes can be recovered exactly. Source CSR reconstruction has a working bounded file-byte proof, still awaiting national certification. Graph format changes currently have only structural evidence, and graph-table regeneration has tolerance-based certification rather than general file-byte parity. Re-running inference, image decoding, approximate neighbours, training or GPU solves is not a certified exact restore. Keep native33 measurements, all backbone spaces, masks, residual-bearing dense banks, dictionaries and selected/resumable fit states. Coarse features cannot stand in for finer scales. The previously retained P/S2 caches remain retained; GPU theta/Gram replay is not certified byte-identical, and the bounded theta compression result suggests modest rather than transformational savings.

After the primary proposals, estimated usable space across eight volumes with 40 GiB held free on each is about **2.609 TB**, before staging, analysis workspace, growth and additional backup allocation. The prior core sample plus two layer images gives illustrative national totals of **2.194–2.320 TB for fp16 part means** or **3.111–3.237 TB for losslessly stored fp32 means**. These are not representative national estimates, and fp16 is not yet fidelity-certified; optional words alone add about 0.131 TB. Thus cleanup creates room for a less aggressive retention decision but does not prove full fp32 persistence fits. The full native patch cache remains around 148 TB at fp16 and cannot be enabled by this cleanup.

For the national design, retain one identity-bound canonical generation per family/scale with shared provenance and bounded chunk access; keep derived graph/word/presentation tables as views only where qualified. Fuse extraction and full-precision analysis where valid, persist resumable sufficient statistics only for the registered analyses they actually support, and cap scratch/restore/serving caches explicitly. Measure the high-water mark of the complete downstream multiscale workflow, not extraction alone. These are engineering targets, not a reduction to the U8E8 subset or a claim that every future fine-scale query remains possible from pooled summaries. Recalculate capacity after actual certified changes before choosing precision or launching production.

---

## 2026-12-23 — National integration of all five representation families

**High-level plan reviewed with Claude; national extension unbuilt and unrun.** The user's clarification makes the existing Landscape Signatures analyses the target of this baug-irl-013 chat. JBLT owns human-study playback/acquisition/analysis software; human applications consume the research products and do not drive this national work package. This replaces the earlier emphasis on developing human-comparison analyses here. The completed reader is recorded in CAMPAIGN_STATUS. This section holds the unbuilt national extension and research priorities; no national extraction is implied. Claude's read-only source review and independent storage/population audits inform the plan; the smaller U8E8 population is a possible first stage, not a substitute for the requested national target.

**Research purpose.** Connect native visual geometry, dense scene/region features, genuine sparse atoms, their ordered configurations, transformer attention/true intermediate features and spatial relations to the existing national axes, recurrence and regionalization instruments. First establish what each description preserves, what it omits, and which differences persist across comparable captures. Then test whether arrangements and relations contribute beyond content/position/capture controls, and whether that contribution has reproducible geographic structure. Existing negative graph/depth ablations and capture-sensitive recurrence are baselines, not findings to rediscover. Dictionaries and derived descriptors share their inputs; a more accessible readout is not newly created information or an independent sensor. Candidate landscape signatures remain qualified structure within a possible continuum.

**National census and existing assets.** Metadata/header and file-existence checks on 2026-12-23 establish the following storage coverage; this is not a new payload audit.

| Family | Already stored | What extension requires |
|---|---|---|
| Dense scene and regional features | Native 7B `[16,576,564,4096]` fp16 (135.80 GB); all 2,028 regional int8/scaled shards (1.089 TB) | A national identity/availability adapter; reference the banks in place |
| Genuine sparse codes | Scene CSR has 16,576,564 rows (6.16 GB compressed); regional CSR and a 287.61 GB random-access flat generation exist | A sequential/lossless indexed scene-CSR derivative and efficient batch access; retain dictionary-specific atom identities |
| Dictionaries and ordered atom patterns | Both decoders plus biases; regional codes retain 64 cell positions/image | Shared references and derived pattern views, not new per-image decoder copies or duplicated regional codes |
| Attention and true intermediate layers | City attention for 243,517 images; true layer features for two exact crops | National extraction for admitted observations, with explicitly chosen retained summaries and certified precision |
| Spatial relations and scene graphs | City extraction and derived tables | Extend extraction and expose graph tables from compact primitives, after exact reconstruction checks |

The archive has **16,576,564 rows**, representing **16,480,160 canonical views** after 96,404 duplicate exports. The existing multilevel inventory records **16,031,413 usable canonical views**, **368,453 fully masked views**, and **80,294 views without original patch data**. Reuse its `rows.parquet`, `captures.parquet` and `groups.parquet` (about 1.12 GB together). The earlier exterior criterion admits 15,902,406 rows with at least eight exterior cells; the current graph U8E8 ledger admits 7,510,458 rows. These are different populations, not interchangeable national completion counts.

The national registry must account for every archive row and canonical view, with per-family states for available, pending, outside-domain, ineligible, missing input and failed. A complete status registry is an accounting prerequisite, not completion of five measured families. The extraction design must qualify the remaining usable national views beyond U8E8, retain where the current support/partition recipe fails, and test an explicit extended recipe where needed; a pending design question cannot simply be relabelled unsupported to declare completion. Completing the current U8E8 population would still not mean measured graph coverage for every usable national view. A broader support rule requires an explicit scientific amendment and qualification; no eligibility change or zero-filled missing measurement may be used simply to make coverage or storage look complete. Derive independent exclusion counts from the underlying E/U/C/I and domain fields, not a first-failing exclusion reason; the old ledger's unreachable invalid branch is not evidence of zero invalid views. Dense shards also retain their fp32/tf32 and extractor-revision provenance.

**Storage constraint.** Nine distinct mounted data disks currently have **1,948,606,881,792 bytes available (1.949 TB / 1.772 TiB)**, excluding root. The largest spaces are Data_2 (869.12 GB), EXTERNAL_2 (357.21 GB), DISK_1 (177.63 GB) and Data_1 (142.91 GB). This is fragmented capacity, not one contiguous file allocation. Existing source banks remain in place.

All projections below conservatively use all 16,576,564 archive rows, decimal units. Variable-table projections extrapolate the two-city generation and need a national source/support pilot.

| New storage choice | National size | Interpretation |
|---|---:|---|
| Current city store + graph tables unchanged | 5.652 TB | Does not fit; words add approximately 0.131 TB, with shared reference assets counted once |
| Current graph numerical primitives alone | 1.721 TB | Excludes repeated graph/atom tables, words, metadata and new true-layer features |
| True four-layer part means, fp32 | 2.173 TB | Does not fit even alone |
| True part means, fp16 | 1.086 TB | Additional storage; fidelity not yet certified |
| True part means, int8 with per-part fp16 scales | 0.544 TB | Additional storage; new quantization contract requiring tests |
| Current primitives + int8 true part means | 2.265 TB | Still exceeds free space before overhead; deduplication alone is insufficient |
| Three diagnostic raw attention queries, fp32 | 13.927 TB | Not required by the existing pooled graph analyses; omitting them does not preserve those query rows |
| Full four-layer patch tokens, fp16 | 147.881 TB | Cannot be retained nationally within the current disks |

The existing pooled attention summaries occupy only 6,720 bytes/image (111.39 GB nationally) within the numerical store. They retain CLS-to-part heads, part-to-part mean/SD, excluded-support and removed-token mass; they do not retain every attention matrix. The two-image layer export is dominated by diagnostic attention queries and repeated receipts, so its current ZIP format is not the proposed national format.

**Proposed architecture, with explicit fidelity boundaries.**

1. **National identity first.** Decouple `Catalog` from city graph sidecars. Join the existing national manifest/duplicate/capture ledgers and source-bank indices once, retaining optional family locations and coverage. Add sequential batch identity verification; the current one-row lookup repeatedly traverses million-row Parquet groups. Use shared provenance tables instead of copying long receipts per image. Keep the city reader compatible.
2. **Reuse and index existing numerical banks.** Dense and regional sparse data stay where they are. Convert the scene CSR in one sequential, checkpointed pass into a versioned lossless flat or sharded derivative: pointers/IDs/values need approximately **8.885 GB**, plus small headers/receipts. Verify exact values, ordering and row identities against the original; preserve the compressed source. Current repeated-prefix decompression is not a national access method.
3. **Store extraction primitives once.** New compact shards retain original pixel/UID/recipe identity, support and four part maps, final-layer raw/aligned pooled vectors required by existing consumers, registered attention summaries, and the actual depth/normal/node validity and uncertainty measurements. Add true layer-specific means from the same tower pass. Historical `raw_q/al_q` remain labelled as final-layer features pooled on different partitions. Do not silently replace them with intermediate features.
4. **Reconstruct repeated graph tables as views.** Use the existing ordered sparse cells, support, part labels and frozen overlap calculation to regenerate part-atom matrices and shared-atom lists. Derive node/edge/triple tables where the frozen computation is reproducible from retained primitives. Shared term IDs and dictionary/provenance tables replace repeated strings. These are candidates for lossless redesign only after exact parity against existing city outputs. Preserve full-pixel node summaries that cannot be reconstructed from coarse depth alone; `cell_valid` is a fractional float32 measure, not a Boolean.
5. **Compress bounded chunks; qualify any changed precision separately.** Measure per-source/support bytes and random-access cost, with exact decompression checks. FP16 or int8 true-layer means require numerical and downstream-neighbourhood/axis/graph checks before adoption. Compression is lossless; quantization, omitted full patch tensors and omitted raw attention queries change what is retained and must have their own declared limits. Neither PCA nor a smaller arbitrary axis set substitutes for native geometry.
6. **Stream analyses without pretending every tensor is cached.** Where registered national analyses need full-precision intermediate values, update their sufficient statistics or bounded retrieval structures during the forward pass and save resumable analysis state. If values are not retained, later queries require recomputation from verified source pixels. Distinguish completed per-image measurements, completed streaming analyses and on-demand capability in every release.

**Measured compression and allocation plan.** The bounded engineering probe recorded in CAMPAIGN_STATUS preserves every existing numerical primitive with exact decompression, at about 73.06 KB/image on its 338 sampled city rows. Combining those core observations with the **uncertified two-image** int8 layer rate gives illustrative gross totals of **1.518–1.644 TB**, including the 8.885 GB scene-CSR derivative and explicit 1–4 KiB/image metadata allowances. These are scenarios, not national estimates; catalog/container overhead beyond the allowances, words, temporary workspace and concurrent growth remain unmeasured or additional. Lower-precision layer features require analysis-fidelity checks; the two-image int8 relative L2 errors reach approximately 5.1%. FP16 layer means preserve values much more closely in this tiny check but require substantially more storage. An existing city core may be referenced without copying only after generation/crop/support/dependency compatibility is established; true layers exist for only two images, so the entire 243,517-row package cannot be credited as already stored.

A first **soft engineering target** is at most **1.40 TB of additional permanent data**, including the new CSR derivative, catalog and metadata. This target is our planning buffer, not a user-imposed limit or a reason to reduce national scope. Proposed per-volume caps in decimal GB: Data_2 714; EXTERNAL_2 270; DISK_1 130; Data_1 99; EXTERNAL_4 83; EXTERNAL_3 62; EXTERNAL_1 42. Do not place new campaign storage on nearly full DISK_2 or DISK_4. These caps leave about 549 GB of aggregate free space and at least **40 GiB** on each selected mount at the snapshot. The selected seven disks hold 1.864 TB free; reserving 40 GiB each leaves **1,563,472,818,176 bytes** before staging and concurrent growth. Thus the smaller measured scenarios may fit only with tight overhead control, while the larger ones exceed that reserve-adjusted capacity. Neither physical impossibility nor a national fit has been established. Revisit the soft target after a source/support-stratified pilot; any higher allocation still needs a measured placement and staging budget.

The allocator must use byte-exact checks, place complete bounded shards, reserve measured worst-case bytes before writing, and retain a stable location manifest. The old driver uses `df -BG` (GiB) alongside decimal-GB projections and assumes two roots with half the projection each; the new multi-volume adapter must remove both ambiguities. The memory gate does not itself check GPU occupancy or disk capacity. If conservative output plus staging exceeds the actual per-volume allocation, stop at a resumable checkpoint and report the shortfall or an explicitly different retention design. Preserve existing data and the national population. A whole-image intermediate summary could reduce storage further, but it would not substitute for retained per-part layer features; no such scientific retention change is adopted here.

**Three work packages, in order.**

| Package | Owner and deliverable | Acceptance before advancing |
|---|---|---|
| A. National access | Claude implements the identity/availability adapter and single-pass scene-CSR derivative; baug-irl-013 independently checks it | All national rows accounted for; exact bank joins, duplicates and missingness; batch access and resume/changed-source rejection; bounded storage and city-reader compatibility |
| B. Compact national format | Claude implements an isolated compact writer/reader and derived graph views; baug-irl-013 checks on existing city data | Exact lossless reconstruction, source/support-stratified size/latency measurements, preserved uncertainty/geometry; any lower precision passes separately registered numerical and analysis-fidelity checks |
| C. Integrated extraction and landscape consumers | Extend the current shard extractor to capture true means in the existing forward pass and feed existing landscape analyses; baug-irl-013 owns launch and scientific checks | A tested route for usable national views beyond U8E8; declared population/eligibility and fidelity contract; measured bytes and throughput; per-disk placement/reserves; dependency-bound resumable shards; one limited pilot before a national queue |

The current layer helper depends on existing graph partitions and exact historical crop pixels, so it is not a stand-alone national extractor. Collecting true means inside the graph tower avoids a second backbone pass. Source decode and crop parity, support differences and model/runtime identities must qualify each new generation. Preserve legacy source/receipt bindings through a separate versioned adapter; do not invalidate city receipts by changing their declared producer. The current spatial reader rejects NPZ files over 256 MiB, while some national source shards would exceed it: bounded subshards must retain original row mappings. Word scores use population reference moments, so a national vocabulary/reference pass defines a new generation rather than inheriting city scores silently. Existing city receipts sum to 62,164.7 extraction seconds, approximately 0.255 s/image; extrapolating gives about 49 serial GPU-days for all archive rows, excluding later assembly/words/verification and national I/O changes. This is a historical planning reference, not a promised runtime. Benchmark the complete integrated path on the available GPUs through the shared memory gate while preserving running services.

**Immediate handoff after Claude's storage review.** Build Package A first, with a source-by-support population and byte ledger; retain the full national target. The next bounded engineering measurements should test source/support variation, production framing overhead, exact atom-table reconstruction and whether identical final-layer means can be shared within a new single-pass generation. Do not assume historical layer means are interchangeable: accumulation and quantization recipes differ. A broader-support extraction pilot is necessary because the compression sample contains only city U8E8 rows. Whole-image layer summaries are a separately declared retention alternative to measure, not an adopted replacement for per-part features. Use the byte-exact 40-GiB calculation and component-specific `storage_probe/probe_r2.json` receipt above for allocation and reuse accounting. No scientific scope reduction, deletion of either sparse generation, or low-precision default follows from the review.

**Scientific integration after the access/format gates.** Use the existing analysis instruments on identical supported observations to (a) account for native variation retained/omitted by atoms and current axes; (b) test capture-stable content versus configuration/relations with explicit nuisance controls and meaningful effect/inconclusive rules; (c) extend national recurrence, local explanation and geographic transition profiles only where the new families add reproducible structure. Preserve sealed evaluation populations, full-data native topology/clusterability rules, sparse/streaming comparisons and the prohibition on corpus all-pairs matrices. Human-study support remains a later consumer of these frozen research products.

Evidence for the capacity audit and review is stored under `/media/jubooz/EXTERNAL_2/national_representation_plan_20261223/`. Storage/readout experiments may establish feasibility; they do not establish new landscape findings or certify the unbuilt national format. Accepted scientific outcomes will go to RESULTS, execution states to CAMPAIGN_STATUS, and an operational registration will replace this proposal before production.

---

**2026-10-20 — national geography beyond the bounded engineering plan (unbuilt).** The single-photo benchmark, cached-descriptor index, geographic alternatives, calibration and app adapter are now designed and handed to Claude for engineering; their scope and state belong in the [engineering contract](geographic_predictor_engineering_plan_20261020.md) and CAMPAIGN_STATUS. Large-backbone fine-tuning, a new corpus extraction campaign, additional sensor modalities and a separately validated outside-Switzerland predictor remain later options only if measured failures justify them. Public deployment and any expansion of the geographic domain require their own design. Engineering readiness does not establish high localization accuracy.

**2026-10-20 — Biel shared / campaign field: extensions outside the engineered plan (talked about, not developed).** Whole-district (region-fold) prediction stays supplementary and is not in the plan: a later registered variant could score the r3 region folds with the same laws. Viewing direction is disclosed (absolute heading for most Apple and a few Mapillary rows; Google relative only; none for Commons / Flickr) and never modelled; season, light and genuine change are not separated from capture conditions. A sweep of the residual rank, prior scale or balancing radius beyond the declared weak-prior sensitivity, and human validation of the shared profiles, would each need a new request and registration. After the accepted production result (20:02), a confirmatory test on untouched data (for example the sealed 55,321-row outer test, which no run has opened) would need its own registration and the user's ruling. Nothing here is built or authorised.

**2026-10-22 — Biel visual-graph tool: arrangement-aware candidates, a CPU depth path and stable prototype sets (talked about, not developed).** g1's stage 1 selects candidates by image content alone, so arrangement and combined rankings re-rank a content shortlist. Measured top-10 recall against exhaustive arrangement ranking was 0.4 to 1.0 at k = 300. An arrangement-aware selector (for example 2 × 2 band-mean similarity, or a union with a positional signature) would need its own recipe revision and evaluation on fresh queries. A CPU path for uploads would need a depth estimator other than the frozen MoGe-3, and therefore a new teacher contract, because the relation profile depends on it. The model map's nearest-prototype sets change with small latent differences: opposing views of one capture shared 0 of 16. A soft prototype weighting or a stable latent (see the next entry) would need design and tests. Record: `v2_data/biel_visual_graph_tool_20261022/generations/g1/limitations.md`.

**2026-10-21 — Biel joint field: a stable decorrelated adapter latent (talked about, not developed).** On real rows the fixed-radius latent of the compact adapter lies in a narrow cone (mean pairwise cosine about 0.98 after one to four pretraining epochs). Centring it on the atoms' mean before normalisation was tried in engineering and rejected: training became unstable and the latents collapsed onto one axis (record: `v2_data/biel_joint_field_engineering_20261021/design/adapter_centring_attempt/attempt.json`). A version that spreads the latent without the 1 / ||z - c|| step amplification (for example a whitening or decorrelation term in pretraining) would need its own design and real-row check; the submitted generation keeps the uncentred adapter.

**2026-10-21 — Biel representation proposal moved into authorized engineering.** The recurring-contrast objective, compact jointly trainable adapter, matched controls and bounded view/observation design are now governed by the [engineering contract](biel_joint_field_engineering_plan_20261021.md); implementation and independent review belong in CAMPAIGN_STATUS. This supersedes the October20 discussion-only status for that specific proposal. Full-backbone tuning, new extraction, independently grounded conceptual learning, human validation and final untouched confirmation remain outside that engineering task. A positive successor scientific result or production launch is not implied.

**2026-10-19 — Landscape Index extensions beyond the local consumer (updated 2026-10-20).** Arbitrary-polygon place comparisons and public deployment remain future extensions. Indexed localization, calibrated single-image geography and encoder/archive parity now belong to the registered Geographic Predictor engineering lane; no completion is implied. The implemented consumer now provides CPU new-photo queries, reference-bank relationships and exact viewport geography down to recorded photograph locations; its engineering checks and numerical limitations belong in CAMPAIGN_STATUS/RESULTS. Human-study validation and cross-paradigm support remain necessary before giving recurring combinations landscape-signature status. This entry does not authorize fitting or paid compute.

**2026-10-18 — guarded joint variants: a scale-preserving anti-collapse default (talked about, not developed).** Campaign 2's fold adapters show the registered variance hinge (γ = 0.3, gated at 512 captures, pool 4,096) does not hold the code scale against the joint pull (cache z std 0.052 aligned, 0.030 joint_regularized vs 0.147 detached) although effective rank and decoder amplification rise. A fixed-scale latent with a post-hoc density refit (the 2026-10-14 note) or a stronger / adaptive hinge would be a new registered variant with its own fold read-out; nothing is built.

**2026-10-15 — beyond the delivered Option C expansion (unrun).** If new historical temporal pairs are adopted, recover standardized source views, compute their frozen-model endpoint profiles and evaluate the complete designs before replacing approved pairs. Resolve exact Aqua Viva intervention footprints, especially the removed Altbach weir, and qualify pre/post panorama visibility; recent nearby panorama coverage alone is insufficient. A broader provider-history search beyond the current budgeted neighbourhoods, and new multi-scene C-like optimization, remain possible extensions rather than completed national searches. Existing bounded results and publication belong in RESULTS/CAMPAIGN_STATUS; no fitting or paid compute is implied.

**2026-10-13 — human-study response-model recovery and recording calibration (unrun).** The bounded whole-set selector and ten-image candidate options are now implemented; their completed scope belongs in CAMPAIGN_STATUS and RESULTS. Remaining work is a declared human-response model, participant/physical-place/recording dependence, model-recovery simulation, response variance and DSI-24/Aria recording calibration on actual standardized stimuli. These are needed for prospective precision or power claims. The computed distance-design proxies do not supply measured human information gain. Preserve the joint attention, perception, EEG, affect and familiarity scope; published fixed-gaze, longer-exposure or two-park studies do not establish power for this protocol. Historical capture means must be reassessed on actual recaptured panoramas, and presentation/order, audio and gaze handling still require a frozen acquisition protocol. A broader overlapping allocation across participants remains only a possible later amendment. Literature and earlier design audit: `outputs/human_study_20261001/reselection_20261013/SET_DESIGN_RESEARCH.json`.

**2026-10-12 — conditional localizability extensions beyond the first fit (unbuilt).** After the registered first fitted density and photographic review, evaluate larger training/capacity fits, spatially withheld territories, cross-provider transfer, a direct latent-neighbour density comparator and a declared spatially standardized reference population. Equal-area and observed-capture references target different populations; dense Swiss coverage does not remove this distinction. Preserve the full frozen visual representation and original outer tests. National scoring and website replacement follow measured calibration and first-fit review. Built first-fit work has moved to [CAMPAIGN_STATUS](CAMPAIGN_STATUS.md) and [its registered instrument](plonk_localizability_registration_20261012.md).

**Biel evidence extensions remaining unbuilt, updated 2026-10-13.** Further audit of channel redundancy, continuous normals/camera conditioning, axial depth versus radial range and near-field reliability remains deferred. The protected-content/scene-decoder correction and order-only metric-loss removal are built in adopted recipe v3; their execution state belongs in CAMPAIGN_STATUS. Future independent retrieval judgments, broader verified cross-capture correspondence, photographic versus in-place experience and render-to-photograph transfer remain separate evidence requirements. New scientific comparisons must keep the outer test sealed during recipe selection; no new extraction follows automatically from a compressed representation's limitations.

**Biel optional efficiency work, updated 2026-10-13 (unbuilt).** A packed retained-token store, archive-level coalescing of repeated field reads, positive-row-only activation decoding, chunked full-vocabulary presence objectives, lower precision and fused kernels remain optional. They require numerical/optimizer/recovery parity before adoption and are not prerequisites for the one USD 100 v3 fit. Archive-backed local-disk staging, quantized ordered prefetching and portable v3 recovery are now built and recorded in CAMPAIGN_STATUS. Do not convert these deferred optimizations into another architecture or hardware benchmark campaign without a new request.

**2026-10-09 — reconstructive memory as a test of landscape signatures (exploratory proposal, not adopted or registered).** User questions relying on retrospective self-assessment and asks whether the construction of continuity/coherence can itself become experimental evidence. Candidate assay: hold an initial target scene and its later recognition alternatives identical, randomize subsequent visual context, and test whether errors shift toward context-associated environmental relationships predicted by the frozen model. A separate pre-exposure version would test experimentally learned expectations; these are different interventions. Proposed controls include simultaneous-view discriminability, neutral/matched interference, content and basic-appearance alternatives, randomized response positions, and disjoint items for immediate/delayed tests. Errors must have a predicted direction beyond reduced accuracy; distinguish reconstruction from perceptual confusability, response bias and source confusion. Preserve participant and scene dependence. Existing precedent already links CNN-selected scene prototypes to false recognition ([Děchtěrenko et al., 2021](https://doi.org/10.1016/j.visres.2020.09.009)); novelty would require a stronger test of learned/context-dependent environmental relationships. Boundary distortions can occur during visible copying as well as memory ([Bainbridge & Baker, 2020](https://doi.org/10.1016/j.cub.2019.12.004)). No questionnaire, stimulus allocation, ethics protocol or active study is changed by this discussion. Prerequisites: choose the theoretical contrast, verify candidate stimuli and matched controls, pilot discriminability/learning and participant burden, and register the resulting analysis before confirmatory collection.

**2026-10-09 — viewport-adaptive atlas interaction discussed.** User asks whether model-based tools can adapt to a viewing window instead of static images. Existing colour refits and hierarchy-cut navigation are distinct from refitting a spatial partition for a selected extent. Current regionalization rebuild exports numerical fields, support and complete trees; an on-demand viewport regionalization service, caching, user-facing mode distinction and browser integration are not implemented by this discussion. The geographic component could supply predicted profiles at queried locations; these must remain distinguished from observed photograph profiles and supported measurement density.

**Human-study temporal stimuli: remaining acquisition and inference work, updated 2026-10-13.** Bounded mixed-cost selection, exact temporal endpoint profiles, construction-record screening and photographic inspection are complete for the new ten-image options and are recorded in CAMPAIGN_STATUS/RESULTS. Remaining participant-ready work includes safe stationary field positions, standardized new panoramic/audio acquisitions, independent frozen-model scoring of actual final stimuli, presentation/order and familiarity handling, unchanged-view controls where the intended inference requires them, and response-model calibration. Mols requires stronger project-phase dating if a strict independently documented pre-groundbreak condition is imposed. A before/after image pair alone does not identify a causal construction effect. The nationally exhaustive candidate search and participant precision study remain unrun; do not describe the bounded candidate selector as national optimality. [Original temporal discovery registration](human_study_temporal_construction_20261008.md).

**Further geography tuning (2026-10-06, unbuilt).** The first production-evidence package is now built and GPU-tested; its deployment state is in CAMPAIGN_STATUS. Remaining candidates are a general identity-bound dense/CSR timing registry with bounded cold/warm trials, adaptive mixed-correction stopping and selective re-enablement for materially better-conditioned fits, and larger row caches after joint GPU admission. These are not implemented by the conservative policy that keeps the registered dense route and disables fine-scale mixed solves. Performance and full-campaign budget feasibility remain unproven.

**Biel extraction throughput (2026-10-05, unbuilt/unrun).** Establish stable sustained timing after the observed warm-up drift, compare 2 versus 4 workers under that protocol, then test 8 workers if justified. Profile GPU execution separately from CPU cuts and synchronization before choosing further scheduling changes; CUDA MPS or explicit stream scheduling are candidates, not demonstrated improvements. The completed worker-count sweep is in `biel_h100_concurrency_sweep_20261005.md`.

# v2 Future Work (consolidated 2026-09-02)

Qualifies: ideas that have been talked about, recorded or specced but NOT developed — no code, or code that exists only as a seed/stub with nothing run. Finished, queued, developed (built + battery) and designed-and-registered (prereg exists) items live in `v2/CAMPAIGN_STATUS.md`, not here.
Supersedes the root `future_work.md` (v1-era index) and `v2/DEFERRED_BACKLOG.md` (the 2026-07-15 v1→v2 backlog); both are archived as records, neither is an input any more.
Each item: what · why it matters · trigger/prerequisite · source. Ordering follows the user's priority stars as recorded in the sources.

## 2026-10-07: qualify model inputs and finalize the human-study design

The earlier equal-cost singleton selection instrument was built and synthetically certified under the [completion contract](human_study_preparation_completion_20261007.md). Its production scope is superseded by the image-budget clarification above; the nationally certified paired replacement remains unbuilt. The bounded ten-image set selector is delivered separately in CAMPAIGN_STATUS; it does not supply a national selection certificate or participant precision model. Execution and national metadata preparation belong in CAMPAIGN_STATUS. The adopted candidate frame is every canonical capture coordinate. The former atlas-based selectors remain withdrawn. Selecting actual locations still requires the qualified new visual-geographic release.

Choose and register a small set of competing explanatory models, reference-population weights, primary recording footprint, construction coding, spatial/visual metrics, analogue exclusion and efficiency tradeoff. These choices are not implied by metadata availability. Assess site correlation, alternative response forms, sensitivity to measurement intervals, removal/replacement robustness and study precision. Full-population model-profile operations and review-image acquisition now run in the exploratory options lane (CAMPAIGN_STATUS); independent rescoring of newly selected temporal photographs and recaptured panoramas remains necessary. Marginal model intervals are not a joint posterior; source or regional context is not participant attachment.

<!-- environmental-column-derivations:start -->
### Environmental extensions that remain unbuilt (2026-10-07)

The 67 original-field dispositions and 25 proposed families now have a [current preparation handoff](environment_metadata_readiness_20261007.md) and machine-readable registry. Source/raster/historical-survey repairs and the built neighborhood, cultural/STL and Zürich-inventory instruments belong in CAMPAIGN_STATUS, not this backlog.

Optional source-specific extensions remain: Geneva inventory harmonization, matched fine-area/historical geography for Zürich survey joins, and neighborhood shares for reference schemes beyond STL. The Zürich response-distribution tables and16 native reference point-join schemes are now prepared and belong in CAMPAIGN_STATUS. A uniquely identified activity-mix entropy is not inferred from disclosure-classed sector totals; implementing an interval or explicitly adopted plug-in estimator would need its own stated estimand. Do not fabricate these columns or substitute regional sources for national coverage.

Candidate-ready national canopy height, visible enclosure/sky view, modeled noise, air pollution, current traffic/pedestrian activity, property ownership/tenure and socioeconomic-position measurements are not established by the audited holdings. Additional sources/validation or field observations are needed if adopted. Participant familiarity, study-time sound/weather and human responses remain study observations.
<!-- environmental-column-derivations:end -->

## 2026-10-05: distributed optimization of a single Biel fit

Talked about, not built: multi-GPU/multi-node DDP for the Biel place encoder. The
cloud migration kit runs one fit per GPU and parallelizes independent seeds or
controls. Consider DDP only if a measured expanded-data benchmark shows that
single-fit duration is the limiting cost; register any changed batch size,
optimization or numeric behaviour and test equivalence before adoption. Source:
the user's cloud-cluster preparation request and
[`biel_cloud_execution_plan_20261005.md`](biel_cloud_execution_plan_20261005.md).

## 2026-10-02: multilevel axes (`mlaxes_20261002`), work outside the registered implementation

**Source:** `v2/multilevel_axis_implementation_20261002.md` ("Records"), approved 2026-10-02 11:32; specification §9–§11.

- **CLS auxiliary branch** · the specification's optional whole-scene target (§9) · opens only with a registered reviewed wholly admissible population that has fit- and selection-partition members (none exists; the 3.28 M intact views and the 24,881 captioned intact views are mask-admitted, not reviewed) · spec §9, contract R46.
- **Human photographic review of axis names** · the third naming status, "photographically reviewed" (§10): blinded two-reviewer coding of the low/middle/high cards · needs reviewers; the build generates the blinded packets and leaves every name at candidate status · spec §10, contract R17.
- **Full-data descriptive refit** · a later generation that refits on every supported capture after the held-out claims are settled; it must not inherit the current checkpoint's held-out performance claims · after `freeze` of the current generation · spec §11.
- **Regionalisation and graph generation comparison** · whether the new visual-only axes change the region maps, graph and clusters; a generation comparison, never an automatic consequence of a new axis list · after `corpus_score` · spec §11.

## 2026-10-01: field acquisition and human validation still needed

The earlier atlas remains an exploratory historical product. Its nominees and selector are withdrawn as the source of this human-study panel by the2026-10-07 model-first ruling; its configuration is not the authority for selecting the18 locations. The current candidate frame and selector are described above.

After a qualified model supports a proposed design, inspect photographic meanings and capture concerns, assess sequence/date dependence, establish accessible recording positions, and record any required viewpoint changes. Field access, replacement rules, participant/site sample sizes, study precision and the pilot need explicit decisions and evidence. These checks must preserve the model-based design objective and account for every eligibility exclusion.

The user will recapture imagery at selected sites. Score the new panoramas independently, document changes relative to historical evidence, and link imagery, audio and LiDAR through site/capture/view identities. Existing photographs establish neither current visibility nor acoustic/three-dimensional properties. These later observations are separate from the ongoing Biel representation engineering lane.

## 2026-09-30: Biel acquisition, full 33×33 pilot and local tool

**Source / priority:** latest DECISIONS 2026-09-30, “expand Biel imagery before its full-resolution local pilot”. **Status:** planned follow-on work, not implemented or launched here. **Trigger:** Claude's current pilot finishes and its receipts/results are reviewed. Preserve its jobs and outputs. The deliverable is a Biel-specific tool; replication of the method at larger scales is the eventual objective, not mandatory transfer of Biel's atom identities to Zürich.

**Review follow-up (proposed, not implemented):** [independent experiment-1 review](place_experiment1_independent_review_20260930.md) identifies corrections needed before using the existing scientific pass/fail reader for the full-resolution pilot. It specifies a bounded rerun on existing inputs, independent test partitions, corrected directed/support-aware descriptors and depth baselines, a trained prior, and certified pattern-fitting comparisons. Prepare these alongside acquisition; preserve old receipts and register corrected evaluations as a new generation. This is a recommendation, not a launched job or a reversal of the acquisition-first sequence.

1. **Inventory and harvest first.** Use the existing 15 km Biel/Bienne footprint and reuse the project's source adapters and identity conventions. Inventory every existing corpus source and assess additional accessible sources rather than limiting the expansion to Mapillary. For each source record query footprint/date, pagination or coverage limits, candidate identities, already-held/downloaded/unavailable/failed counts, licensing/access provenance and retry/checkpoint state. Preserve viewpoints, dates and captures; track exact duplicates without silently deleting provenance. Record inaccessible sources and unmet coverage explicitly. Keep the acquisition ledger separate from model eligibility; preserve exclusions and denominators. Freeze a versioned acquisition snapshot and coverage report before the pilot rather than claiming exhaustive web coverage.

2. **Build full-resolution evidence on the expanded snapshot.** Retain native 33×33 raw and text-aligned ViT-L patch vectors in a separate versioned store. Benchmark extraction, storage and student processing; recalculate costs from the expanded image count. Use the required environments and memory-gated queue. Reuse geometry only with matching verified identities and preprocessing; extract missing geometry as needed. Retain coarse exterior-mask provenance and fractional overlaps: 33×33 vectors do not make 8×8 masks finer. Avoid unrestricted dense attention stores; use hierarchical/local student processing where appropriate.

3. **Fit and test Biel-specific atoms and representation.** Register the new dictionary, convergence rules, capacity/sparsity choices and train/validation/test identities before fitting. Keep ViT-L frozen; new atoms have new identities and require new interpretation checks. Existing atoms remain a comparator, not a prerequisite for accepting a local dictionary; broadcasting coarse codes is not new patch-level evidence. Compare 8×8 and 33×33 on identical held-out Biel observations, testing reconstruction, fine content, boundaries, openings, arrangement sensitivity and retention, and repeatability across seeds. Control capture/sequence leakage and photographic density. Test independent-capture correspondence only where supported. Cross-city dictionary transfer is not an acceptance gate. The previous 37,824-image runtime/storage estimates are conditional baselines, not budgets for the expanded collection.

4. **Build the local tool on accepted outputs.** Support Biel-specific content/arrangement retrieval and contextual comparison with traceable photographic evidence, geographic indexing, support and uncertainty. Preserve fine detail and unusual configurations; human-perception validation remains separate. Specify the concrete tool interface after the pilot establishes usable capabilities. Do not modify the frozen public website. Keep stage receipts separate for acquisition, feature construction, dictionary fitting, representation evaluation and tool readiness; no completed stage implies scientific validation of the next.

## 2026-09-25: Geometry-session handoff after Claude's atom-token rebuild

**Source:** user requests a summary of the Geometry session, recognition of Claude's replacement
approach, and a plan to take up unfinished work, especially regionalization and axis naming.
**Status:** remaining consumer adaptations and interpretation plan; not built or launched here.
Claude owns the numerical axis and graph lanes under DECISIONS 2026-09-25 12:50. Its running
state belongs in CAMPAIGN_STATUS. Resume only work absent from its completed receipts; preserve
the frozen mask, full sparse token representation and exact 8×8 locations.

- **Naming handoff, independent of map completion:** consume the exact spectrum, held-out/split
  measurements, token loadings/scores and original-cell pole records as they become available.
  Use the existing all-store, exact-UID caption inventory to extract measured verbatim pole terms;
  captions and DINO.txt suggest language while retained-cell photographs establish meaning.
  Deliver a common axis register and illustrated cards with both poles, middle scores,
  counterexamples, source/season/place behavior, mask support, coverage and stability columns.
  Keep unresolved and appearance directions visible; no forced small named set. The 256-direction
  reporting batch is not a dimensionality decision. Report named-span variance without double
  counting; distinguish token-space coverage from image/geographic variation. Use F3/AIM/V-JEPA
  for characterization only with aligned evidence, without assigning their scene scores to
  individual DINO region cells.
- **Regionalization adapter:** the existing `city_regions_points.py` still reads the older
  pooled 1,024-dimensional isolated vectors; its geography/capture grouping and map/report
  machinery may be reused, but its visual field cannot silently replace the exact token kernel.
  Specify and implement the link from Claude's authoritative token-kernel geometry to
  geographically adjacent place/capture observations, preserving independent-capture weighting,
  observed support and original token locations. Keep visual image communities distinct from
  contiguous geographic regions. This adapter remains unbuilt; a new input path alone is
  insufficient.
- **Geographic delivery:** preserve the national adaptive-unit and capture-point routes, and
  the separate municipal capture-point study. Follow the later 09-24 rulings: dense K ladder,
  every rung visible, uncertainty/stability/capture sensitivity as continuous columns, no revived
  valid-region or persistence admission gate. Compare national maps with STL and bioregions at
  every rung; STL is context rather than photographic ground truth and does not enter the city
  study. Publish maps, memberships, lineage links across scales and profiles tied to the same
  mask/metric/axis generation. Means and spatial summaries characterize regions; they must not
  silently become a substitute image geometry.
- **Conditional explanation after the first cards and maps:** reuse available local-axis code
  only after adapting its inputs to retained sparse tokens. Measure incremental held-out
  variation and photographically meaningful poles within visual contexts/geographic regions,
  with an accounting that does not add overlapping local explained-variance percentages.

**Takeover check:** inspect completed artifacts and provenance once, identify only missing
deliverables, and start at the first missing consumer. Limit verification to input alignment,
mask/support handling, metric handoff and any concrete numerical failure; avoid reopening the
accepted mask or launching a new broad methods/audit campaign. This entry is a plan, not a
scheduled takeover or authorization to compete with Claude's active compute.


## 0. Deferred scope after the 2026-09-22 reconciliation

Current release work, including record reconciliation, adaptive migration, captions, profiles and Atlas
adaptation, lives only in `CAMPAIGN_STATUS.md` R0–R6. Finished measurements live in RESULTS.
Items below are later work; this document is not a queue or launch instruction.

- **Names beyond measured terms** retain their existing user-approval condition. Descriptive rankings do not
  resolve validated atom naming; the current limitation is RESULTS §8c.
- **Lineage linking inside STL subtypes and scale-matched validation of coherent failure patches** remain open
  research questions (RESULTS §11 caveats).
- **Rung-selection alternatives** remain optional research; the registered persistence rule stands for the
  current regionalisation. Sweeps from older capture-key generations cannot certify a new map.
- **Independent LiDAR, field-model retraining and SLFM** retain their separate restart/design conditions.

## 0a. Finest-supported geographic regions (user objective, 2026-09-22)

**Objective:** no predetermined region size; retain the finest local subdivisions the evidence supports.
**State:** discussed, not registered or built. The corrected adaptive baseline is CAMPAIGN_STATUS R1.

The current national K ladder ends at 96, pools neighbouring cell means, and caps the draw at 120 frames
per cell. A fine support cell is not evidence for a distinct region at that size. Means can conceal
mixtures of visible elements. The corrected parser still assigns month-only/undated images individual
row keys: its split is not a drive-independent replication test for those images.

Proposed next design: inspect where corrected persistent regions hit the ladder ceiling; test local
subdivisions or an extended hierarchy with a stopping rule calibrated against the full search, including
false subdivisions in smooth and heterogeneous known-answer fields. Require capture-group/source
sensitivity, adequate independent support, boundary uncertainty and backbone reproducibility. Preserve
F3 cross-family versus FD within-DINO scope and RAW diagnostic status. Use existing embeddings and
converged element compositions as candidate complementary signals; register any changed representation,
weighting or null before production. Retain unresolved areas and parent regions instead of forcing detail.

Captions can characterise supported regions by measured terms and expose semantic mixtures; they need
not define boundaries. Later attention/depth descriptors may test arrangement within photographs, but
must demonstrate added regional information with their own validation. They do not supply more capture
visits or geographic coverage. Compare their incremental contribution after the corrected baseline,
rather than make completion of the whole attention lane a prerequisite for geographic discovery.

Trigger: corrected adaptive baseline and its support/ceiling audit; then register the extension and its
known-answer battery. Source: user question and scale clarification in the 2026-09-22 review task.

## 0a.1. Extensions beyond the initial DINO explanatory-axis instrument

The global instrument is now registered and implemented; its operational state belongs in
CAMPAIGN_STATUS and its contract in `dino_explanatory_axes_prereg.md`. It does not wait for
finished regional passes, new captions, attention or depth. Named-axis delivery and its initial
visual/source/stability characterization are active work in CAMPAIGN_STATUS, due 2026-09-25.
The common-frame comparison is now adopted and registered in `axis_frame_comparison_prereg.md`;
its operational state belongs in CAMPAIGN_STATUS. STL-guided existing-feature screening was
also authorized on 09-23 and is registered in `stl_visual_features_prereg.md`. Its active
evidence table belongs in CAMPAIGN_STATUS. The global atom assessment has also moved into
active implementation/run under `global_atom_landscape_prereg.md` after the user's same-day
full-resource instruction; its state is in CAMPAIGN_STATUS. The following remain later extensions:

- **Repair region-atom seed admission and establish current scene links (AUD F31):**
  the current `seed_stable` aggregate mixes atom namespaces across seeds; per-pair T1
  mappings must be persisted and composed in one reference seed, with a permuted-ID
  known-answer test and recertification. Current region-to-scene links were skipped by a
  stale hardcoded dictionary path. A repaired join must pin current scene/region dictionary
  generations, align frames and report direct correspondence. Neither missing product delays
  the STL table's separately identified, correctly mapped co-firing correspondence and visual
  review. No dictionary refit is required by these defects.
- **Landscape eligibility and capture sensitivity (required interpretation issue, user 09-23):**
  the initial illustrated review confirms enclosed roads, little-visible-landscape night views,
  apparatus and weather among selected extremes. Before treating conditional gains as landscape
  explanation, audit the existing content selector using representative, source/capture-stratified
  images, with separate boundary cases for tunnel interiors, open tunnel entrances, outdoor
  infrastructure, severe occlusion and limited visibility. Caption terms can nominate review
  cases but cannot be the sole scope classifier. Record retained/excluded/uncertain rows and
  coverage by source and geography. A landscape-visible refit requires a new pinned selector
  generation and its applicable certification; retain the existing raw-corpus result for comparison.
  Compare directions and reconstruction within sources and across independent captures/visits
  where those data exist, with source-balanced and capture-disjoint sensitivities. Source and
  geography may covary, so do not assume that regressing out source removes only apparatus.
  Treat illumination/weather/snow separately from persistent place character; do not discard
  all seasonal appearance. Check that captions describe content rather than boilerplate or
  guessed country names. The current renderer's manual review classes are a descriptive aid,
  not this new quantitative instrument. Trigger: displayed-exemplar audit and user observation;
  active dossier review continues in CAMPAIGN_STATUS without waiting for a corpus-wide refit.
  User clarification later on 09-23 identifies Mapillary as the main systematic dashcam
  component. Extend source-category comparisons to capture configurations within Mapillary,
  matched on place/STL where supported. Joint camera/sequence dependence and localized
  vehicle-region activation can supply capture evidence without requiring those artifacts
  to transfer to other providers. Do not treat all Mapillary-specific atoms as interference,
  or non-Mapillary images as clean labels. `camera_type=perspective` describes projection,
  not dashcam mounting; the available make/model/sequence fields require an explicit,
  reproducible capture-category mapping with unknowns retained. This extension is not yet
  registered, built or used for image filtering; existing photographs are interpretation
  evidence, not training labels. Provider and capture independence remain distinct checks.
  The subsequent methodological reassessment and preferred next experiment are in §0a.2.
- **Conditional explanatory coverage (next explanatory question, user reaffirmation 09-23):**
  measure additional DINO-native residual axes in visually defined subsets, then map their score,
  variance and reconstruction-gain fields on the adaptive partition. Compare geographic-region
  conditioning separately: geographic concentration cannot be inferred merely from fitting a
  direction inside a region. Distinguish globally missed, context-dependent and geographically
  concentrated structure by testing directions outside their discovery subset. Compare with
  adding global directions at equal per-image rank, and with matched partition controls; report
  total dictionary size, routing and regional-mean costs. Fit subset definitions, means, bases
  and caption rotations on training data; select depth/rank on validation; freeze before test.
  Existing full-data region maps support descriptive diagnostics but are not independently
  discovered held-out partitions. Unsupported subsets fall back to their parent/global frame.
  Recompute residuals after each accepted layer and evaluate one weighted reconstruction error
  against the original national baseline; do not sum overlapping local percentages. Keep
  regional mean shifts separate from axes. Report both geometric coverage and coverage of the
  reconstruction restricted to stable named components, without claiming the latter validates
  every visual attribute encoded along a direction. Target caption samples at residual poles,
  intermediate scores and diverse captures; reserve independent images for checking meanings.
  Link near-tied subspaces by principal angles without assigning unsupported axis identities.
  First comparison should add one conditional layer to the frozen global frame; deeper recursion
  follows only if that improves held-out coverage and interpretation. This extension is not yet
  registered, built or measured in the new variance-first frame; it runs alongside, rather than
  becoming a prerequisite for, delivery of the current named axes.
- **Within-image interpretation:** localize global directions using compatible native patch frames,
  DINO.txt and later attention/depth descriptors. Different model widths require a measured bridge;
  scene directions cannot simply be applied to an unrelated patch space.
- **Extended nuisance accounting:** repeat-capture and seasonal sensitivity across every
  explanatory frame, beyond the current delivery's initial source/pole characterization.
  The first instrument's spatial split is neither distance-buffered nor guaranteed drive-disjoint.
- **Alternative semantic objectives and complete language coverage:** compare further rotations or
  sparse frames only under a new registered selection rule; assess how later caption generations
  change pole readability. Do not choose methods or ranks on the final test set.

Trigger: inspect the initial held-out variance curves, stability and pole reports, then register
these extensions and their known-answer tests. These remain part of the user's multiscale objective;
software certification of the initial instrument is not completion of that whole objective.
Source: user clarification 2026-09-22 and build authorization 2026-09-23; DECISIONS §5.

## 0a.2. Landscape separation moved to a concrete design (2026-09-23)

The methodological reassessment is now specified in
[`landscape_content_separation_design.md`](landscape_content_separation_design.md).
The observed-crossing metadata audit is complete; the exact contrast calculator and full
capture-metadata preparation are in development. CAMPAIGN_STATUS owns execution and
RESULTS §3k owns measured feasibility. This is not yet a validated landscape filter.
Further appearance/localization work and its acceptance requirements are in that design,
with unbuilt status explicit, rather than duplicated here.

## 0b. Optional research from the 2026-09-17 review (still parked unless separately ruled)

Material: `v2/review_2026-09-17/research_review_material.md`. The original menu mixed later-completed checks with proposals. Unresolved research below remains parked; costs are old estimates, not queue commitments. Capture-key repair, current input identities and release integrity belong in CAMPAIGN_STATUS, not this menu.

| area | proposed | why | cost |
|---|---|---|---|
| Regions | Cross-axis-covariance GRF null, expected-false counts, source-stratified profiles | Optional statistical extensions; persistence/pseudo-drive sweeps already ran on earlier generations. Corrected adaptive release is separate. | Re-estimate if resumed |
| Cross-model matches | Within-backbone seed-ceiling normalization; within-5-km partial correlation; tier/prefix analyses | Frequency-decile reading exists (RESULTS §4); cross-family refits remain deferred (§0e) | Re-estimate after refits |
| Capture keys | contributor-identity badge (one Mapillary account ≈ 20 % of the corpus) with a leave-top-creator-out arm; one drive proxy across sources (Google: chained pano ids; Mapillary: provider sequence id) | confounds badged at drive level, not contributor level | 2–8 h per frame of regions |
| Dictionaries | a downstream metric (lineage recoverability from codes) beside FVU at the stopping point; subspace-level seed reproducibility reported; the 4×4 Layer-A comparison arms refit to convergence; nesting level per atom; threshold sensitivity of "seed-stable"; the random-dictionary baseline pushed through s39 and the seed matcher | reporting, plus one budget mismatch in a comparison arm | mostly CPU hours; 4×4 refit 15–25 GPU h |
| Naming | Held-out name recall and specificity beyond descriptive rankings | Replacement validation needs its own registered design; obsolete a0=n_ON proposal is not a current fix | Unpriced |
| Typology check | a distance-buffered spatial hold-out (5 / 10 km) beside the block hold-out | autocorrelation share of the recovery | 1 h per width |
| Further element representations | Native dictionary, object dictionary or an additional text-aligned witness | Later research only; removed SAM route is not queued by this table | Unpriced |

## 0c. Dense object labelling: earlier options, not the active attention design

User 2026-09-19 20:15, after the tier result: "is there some easy model/method that will basically identify and name
every object in all of the images?" then "Let's discuss on Tuesday night." No dense semantic-segmentation corpus pass was built or started under that proposal.
The later attention design and removal of SAM are in DECISIONS 09-21/22. These are historical proposals with unrenewed cost estimates; none instructs a segmentation restart.

| option | what it gives | measured / estimated cost | the open question |
|---|---|---|---|
| Panoptic segmentation, fixed taxonomy (Mask2Former or OneFormer on Mapillary Vistas 124 classes, or ADE20K 150) | a class label for every pixel of every frame; pooled to the 33×33 native lattice the seed lane already uses | 25–40 frames/s at 512 px on the 5090 → 115–185 GPU-h for 16,576,564 frames; 18 GB pooled (full resolution is terabytes, so pool) | the class list is imported from another dataset, not measured from this corpus — a different standing from the caption vocabulary, and the user's call against the no-prompts rule |
| Open-vocabulary detection with the project's OWN vocabulary (SAM 3 concept mode, already on disk at `EXTERNAL_4/hf_cache_main/hub/models--facebook--sam3`; or YOLO-World / OWLv2) queried with the 13,460 measured caption terms | reaches the lower tier and the long tail (`crisp white line`, `larch`) that a 150-class inventory cannot name | not priced; substantially heavier than the segmenter | requires an explicit ruling on query use plus its own registration and battery; measured vocabulary does not itself authorize prompts |
| Whole-image tagging (RAM++ and relatives) | frame-level tag lists | cheapest of the three | tags the tier captions already cover (§ the 2026-09-19 tier measurement), so it adds nothing where the gap is |

Neither replaces the dictionary: a segmenter can only find what its classes contain, the dictionary needs no taxonomy.
Evidence behind the tier framing: pole terms 98 % single-word at a median of 21,060 caption frames, atom terms 1.91
words at a median of 142; pole terms are a strict word-subset of atom terms 6,618 times against 16 the other way.

## 0d. Other monocular depth models (interest recorded 2026-09-21)

User, verbatim, relayed by the review session: **"for the record im interested in"** three depth models. Marigold v2 is
not installed or run and needs its own environment and the user's go with the full cost laid out first; MoGe-3 has since
had that go (depth reliability test, DECISIONS 2026-09-21 19:05 / 19:09); Depth Pro had it at 18:58 and was dropped at 19:24.

| model | source | note |
|---|---|---|
| Marigold v2 | https://huggingface.co/huawei-bayerlab/marigold-v2-0 | the non-DINO lineage check: Depth Anything V2 (used in the 48-photo depth look) is built on DINOv2, a sibling of the DINOv3 backbone under study |
| Apple Depth Pro | https://github.com/apple-aiml-research/ml-depth-pro | DROPPED from the attention lane's depth test 2026-09-21 19:24, user: "ok, get rid of apple depth pro in that case and focus on moge-3" (after MoGe-3 Table 1: Rel 15.0 / δ1 82.7 % vs Depth Pro 29.0 / 54.0 %); package and checkpoint removed; not installed |

MoGe-3 is developed work in the attention lane; its current state belongs in CAMPAIGN_STATUS and DECISIONS.

## 0e. Centred, rescaled refits of the AIM and V-JEPA2 scene dictionaries — decided in principle, not now (2026-09-21 20:18)

User, verbatim: **"we'll have to do centered rescaled refits on both vjepa and aim but not now."** Why: the dead-atom check
(`v2/review_2026-09-21/dead_atom_check.md`) found that 99.6 % (AIM) and 70.3 % (V-JEPA2) of each unit-norm embedding lies
along one common direction, so the part that varies between photos is small in scale and the recipe tuned on 7B never
rescales it; their dictionaries keep 1,951 / 3,502 live atoms of 32,768, leave the most structured residual, and AIM's
barely beats a 64-direction PCA. What a refit would change: subtract the corpus mean and rescale the centred rows to a fixed
norm before fitting (the usual SAE input convention), under a registered amendment of `v2/sae_fit_to_convergence_prereg.md`
with its own battery arm; seed 0 only unless the user asks for more. Cost, measured rates: AIM ≈ 26 min per epoch on the
4090, V-JEPA2 ≈ 9 min per epoch; a fit to convergence plus cooldown ≈ 60–80 epochs, so roughly 1–1.5 GPU-days (AIM) and
0.5 GPU-day (V-JEPA2), then corpus codes and the AIM / V-JEPA2 matches (CPU, ~3.5 h each). Trigger: the user's go; after the
scene caption backfill has the cards.

## 1. ⭐⭐⭐ SLFM — Swiss Landscape Foundation Model (terminal goal; HELD)

- **The design session itself.** Adversarial design pass + pre-registered evaluation protocol BEFORE any training; nothing (no dataloader, shard cache, smoke fit) may start until the user convenes it. Source: `v2/SLFM_SPEC.md` §5–7, memory `project_slfm`.
- **Q1–Q6 open design questions.** Scratch vs DINOv3-B init (provenance vs speed) · patch-distillation source (7B tokens vs own SSL objective) · ViT-B→L escalation gate · frozen A2 text embedder vs trained text head · corpus weighting (scene-dedup, lane balance — interacts with the registered estimand) · atlas host space (own patch tokens vs 7B; decide AFTER eval §4.6). Source: `SLFM_SPEC.md` §6.
- **Multi-teacher distillation student** (ViT-B/16, 256 px, bf16, DDP on 5090+4090) with the staged loss stack L1 embedding distillation → L2 SigLIP-style image↔location↔caption → L3 structured subspaces + source adversary → L4 optional MDN field head. Cost fact: teacher forwards are already on disk. Source: §3.
- **Data path**: corrected tars → 24-core decode → both GPUs; 256 px re-encoded shard cache (~1.5–2 TB, EXTERNAL_3/4 — storage to be remeasured against active corpus and attention products; old spatial allocation retired, `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §15.1) if measured decode <600 img/s. Source: §3.
- **Pre-registered eval = the certified apparatus**: continuum must reproduce in SLFM space (archipelago reading = training-artifact alarm); s07l teacher-affinity spread (teacher-collapse alarm); zone-tree AMI / axis recovery / field concordance; bidir metric suite ≥ phase-6; source-probe AUC + capture-leakage panel; SAE-fit sanity on own patch tokens. Plus a seventh panel — G-space concordance — once the spatial leg exists. Source: §4; `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §10.
- **Geometry as tiered decode targets** in SLFM (rotation-invariant channels for all frames; full-context 360° prediction as a probe reported as the increment over a location-only baseline; escalations: flow-matching head, HEALPix decoder). Prerequisite: spatial stage 5 shared-subspace analysis. Source: `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §10.
- **Named risks to budget for**: GPU contention with clustering/SAE lanes, teacher collapse, 256-vs-518 res-mismatch artifacts, schedule vs rigor (rigor wins — stated at registration). Source: §7.

## 2. Element Atlas: optional extensions beyond the current release

The patch dictionary and DINO.txt atom pass exist. Their current standing is in RESULTS; Atlas
implementation/registration gaps and the release dependency chain belong in CAMPAIGN_STATUS R5.

- **Additional cultural-geography layers:** decide source, vintage, licence, join and null before including
  Urban Portrait, language geography, BLN/ISOS or further territorial inventories. Availability is not inferred
  from an older design note; the current registration reports several as absent.
- **Alternative element granularity:** atom versus collapsed concept group changes the multiplicity family;
  it needs a separate scientific decision, not a display-only rename.
- **Within-frame localisation as additional geographic information:** establish whether it adds information
  beyond the frame coordinate before making that claim.
- **Public interaction and SLFM consumption** remain later contracts. Internal release first; website freeze stands.

## 4. Concept atlas (Goal 7, 2026-09-27): talked about, not developed

The first complete increment is in RESULTS (`concept_atlas/`). Talked about, not built:

- **Beyond the 256 leading directions:** concepts for the 257–1,024 tail (image-level term tables exist only for
  d1–256), for the support-adaptive lattice and the city windows, and for the leading local directions of the visual
  contexts (their characterization stage was never run).
- **A direct DINO.txt pass over the directions and regions:** the atlas derives their DINO.txt terms from the
  loading-weighted atom profile; scoring the per-image direction poles and the region cells against the text matrix
  directly would need a new GPU pass.
- **Image-mediated translation:** the caption stores are 98 % English; a multilingual caption store (the same
  photographs captioned in German, French and Italian under arm Ø) would let translation equivalence rest on
  photographs instead of a text-embedding model. Not started, by the directive's rule against new caption campaigns.
- **LABES French and Italian questionnaire wording** (not in the SPSS file) and the typology reports' descriptive
  prose (PDF; not digitized by rule) as further E / P phrase sources.
- **Concise names for the 8 regions and 15 direction poles without a named concept** need more captioned views of
  their photographs (the phase-1 remainder and the middle deciles are resumable in the same stores).

## 5. Attention scene-graph campaign (Goal 8, 2026-09-27/28): talked about, not developed

The measured eligibility audit, the paired input pilot, the MoGe-3 refine-1 pin and the readiness record are in RESULTS
and `v2/attention_campaign_readiness_20260927.md`. Talked about, not built:

- **The three open launch gates as code:** the native-row identity sidecar with the atom join for the extractor; the
  checkpointed full-population streaming DINO.txt reference (exactness, shard-order, resume and held-out brute-force
  batteries); the graph assembler with synthetic and real-shard identity, 8×8-to-33×33 overlap and resume batteries.
- **A finer independent-capture identity** (capture day or Mapillary sequence for every row) in place of the source ×
  month × camera badge that the metadata allows for all rows; the support curves would sharpen.
- **A graph-level place repeatability check** on the production graphs (the stage-1 proxy used direction scores).
- **Leakage-aware consumers:** the per-node non-E attention share is stored; a consumer rule for reading nodes with
  high leakage (or a leakage-weighted pooling) is not designed.
- **Fill families beyond the four tested** (inpainting, per-region mean) and the exterior plan's exact-pixel
  re-encoding audit remain untested; none is required by the pilot's outcome.
- **The road-surface ablation arm** of the exterior plan.

## 5b. Downstream instrument and training contract (Goal 9, 2026-09-28): talked about, not developed

- **Repeated-capture evidence set:** images of the same adaptive place from independent capture badges (and, where the
  provider gives it, the same pano / sequence), drawn from the U4E8 ledger, so that cross-capture consistency (instrument
  test, `unsupported` on the gallery) and objective O5 of the contract can be run. Trigger: a ruling on the extraction
  population; needs the extractor on those rows.
- **Human-judgment study** (perceived openness, enclosure, depth layering on photographs; in-place arm separate): the input
  contract and importer exist (`downstream/human_interface.py`); the study, its pilot-based sizing and consent process are
  not designed beyond the proposal in the contract. Trigger: user decision to collect judgments.
- **Teacher–student training** under `v2/attention_training_data_contract_20260928.md` (objectives O1–O6): not started;
  requires the national frozen DINO.txt reference, the repeated-capture set and an explicit training go.
- **Photograph → render transfer validation** for design-alternative comparison: a separate future problem, not assumed.
- **Finer-than-eight-part arrangement features from the stored 33 × 33 labels and cell depths** (the instrument reads them
  only for the recoverability diagnostics): a patch-level configuration family, if the eight-part summaries prove too
  coarse for a use.
- **Flexible learners** (gradient boosting, small set encoders) on the same folds: registered as a later pass only after the
  ridge ladder is read.

- **Phase 2 city harvest (user 2026-09-29 ~19:10):** the 2026-07 Mapillary census holds 418,805 images in the Zürich 5-km square
  and 15,121 in the Biel/Bienne 15-km square that are not in the corpus (321 k / 11 k from 2023 on). Harvest through the existing
  census/scrape lane, then the ingestion chain (crop fix, ViT-L patch stream, atom codes, exterior mask v1) and a second scene-graph
  generation merged as a new generation. Trigger: the phase-1 substrate complete.

- **Near-field depth ground truth (2026-09-30):** the certification kept pixel ground truth for 8 of 446 DIODE images and none
  below the LiDAR near range; a near-field check (0.5–3 m) needs a dataset with true near-field depth (indoor / handheld RGB-D)
  before any metric use of a 2 m boundary. Trigger: the first experiment showing the immediate range matters.
- **Correspondence across captures (2026-09-30):** sequence-adjacent Mapillary frames are the only independently supported
  correspondence; poses or matching would be needed for a shared structural component across providers. Not designed.
- **Patch-level tokens and per-head attention (2026-09-30):** the contract's cell tokens can be replaced by 33 × 33 patches (labels
  and cell depths exist); per-head part-to-part attention needs an extractor change.

- **Extractor abort on CUDA context loss (F41, 2026-09-30):** `scene_graph_pass.extract_shard` should raise on an AcceleratorError
  instead of marking rows failed, so a dead context never yields complete receipts; a code-generation change, to be made before the
  next extraction generation, not inside the running one.

## 3. Independent LiDAR leg: set aside

The user set the whole leg aside on 2026-09-21 and authorized removal of its data, records, atlas layer
and spatial environments; only the Utonia checkpoint remains alongside code and notes. The complete
ruling is in DECISIONS 09-21 21:31/22:33; historical measurements are in RESULTS §6.

**Trigger: an explicit user request to resume.** A restart requires re-acquisition and a new feasible storage,
environment and certification plan. Old throughput projections, stage statuses and open storage questions
are historical, not a current implementation plan. The retained design is `SPATIAL_ANALYSIS_DESIGN_DRAFT.md`.
Potential later stages remain independent G-space instruments, cross-modal concordance, interpretation
and SLFM supervision. The path-network extension stays parked. Image-derived depth in the attention lane
does not constitute an independent LiDAR representation.

## 4. Patch representation: optional follow-ons

- ~~Region axes on the 8×8 lattice and region↔term scoring~~ — DONE 2026-09-05/06 (RESULTS §8, §8c); the follow-ons still open are the **subspace-level cross-family standing of the 8×8 axes** (the registered direction map was uninformative by construction) and, if channel B stays empty after the hygiene re-run, a **targeted caption pass over region-atom firing frames** (same design as the zone-specific-atom pass).
- **Patch-SAE co-localization as an atlas language channel** (element ↔ caption term ↔ patch term agreement). Prerequisite: §2 patch-SAE path. Source: `CAMPAIGN_STATUS.md` 2026-09-02 13:00.
- **Patch-level geographic aggregation** — whether within-frame localization (e.g. elements systematically far from the camera) carries geographic information beyond frame coords; register only if it does. Source: `ELEMENT_ATLAS_SPEC.md` §7.3.
- **7B-token vs own-SSL patch distillation** for SLFM (Q2) — the 7B fit-sample 8×8 pass has landed (Layer-A views of the 4×4 frame). Source: `SLFM_SPEC.md` §6.

## 5. Language follow-ons (Rodewald request CLOSED 2026-08-23 — the vocabulary is the 31 registered indicators + the data-driven pole terms; nothing below waits on external terms)

- **WS3b formal external-variable probing on the v2 axes/archetypes** — per-axis regression on elevation/built density/distance-to-{urban, road, water, forest}/land cover/LABES; the language-free interpretation backbone, only "previewed" in v1 atlas tables. Source: `future_work.md` WS3b; `DEFERRED_BACKLOG.md` B3.
- **Classify emergent concepts against the 31 indicators AFTER THE FACT** (direction of inference is fixed: never define→detect→map); an indicatorless concept is a finding about the vocabulary. Open sub-questions: D2 authenticity = localizability-weighted + perceived VLM reading (weighting open — ask first; blocked on v2 s15); D4 weather/light residualized out of every indicator and reported as an explicitly PARTIAL ID_09 channel. Source: memory `project_indirect_indicators_deferred`; `v2/feature_indicator_map.md` (DRAFT, not agreed).
- **WS3d insertion arm** ("add the concept") — the ablation arm was delivered in v1; insertion is unbuilt; NOT_SUPPORTED names keep the "descriptive, not causally validated" caveat. Source: `future_work.md` WS3d; `DEFERRED_BACKLOG.md` D.
- **Contrastive zero-shot scoring over the indicator vocabulary** (SigLIP-class, same archetype sets) — formerly gated on the Rodewald list; now runnable against the 31 indicators if wanted. Source: `future_work.md` WS3c.
- **Dense-feature SAE for naming (DN-CBM-style auto-naming of atoms)** — optional; largely subsumed by the dino.txt bridge + patch SAEs. Source: `future_work.md` WS3c/WS3d.
- **Human-coding study linkage**: the parallel study codes participant statements with the same 31 indicators; triangulation (image-derived vs human-coded vs proxy) becomes possible only when coded statements exist. Source: `v2/design_indicator_proxies.md` preamble.

- **Recurring environmental features beyond linear axes (2026-09-05, ordered by the user; DRAFT design note
  `v2/regional_features_design_note.md`, briefs in `v2/research_briefs/`)** — sparse-atom regional test on place
  cells with ecology indicator statistics (IndVal.g A/B, equalised phi, combinations), dictionary completeness
  audit, naming hygiene (SpLiCE centering + hub null in channel B), co-activation families/motifs, local-geometry
  field + cross-modal agreement map, patch-level element mining; implemented S0/motif work is in RESULTS §3f; only unimplemented extensions, including shared-dictionary / matching-pursuit SAEs and diffusion neighbourhoods, remain here.

## 6. Clustering / statistics follow-ons
- **Smoothness-preserving null for the multi-scale reading (2026-09-09; blocks the significance layer of design-note Amendment 1)** —
  the block permutation fails both ways: peak z has no power (the marginal tail is preserved), concentration gives 22.5 % false
  positives (a smooth field's own autocorrelation is destroyed). Needed: Moran spectral randomisation (Wagner & Dray 2015) or
  variogram-matched Gaussian surrogates, with concentration measured relative to a matched-smoothness reference; the battery's four
  concentration arms (planted, smooth null, spiky null, global) must pass before the significance columns return.

- **Image-level known-answer control (Controls C→A→B)** — certifies the TRANSDUCTION (images→embeddings→verdict), not just vectors: C = in-corpus tunnel/gallery island check via TLM3D `kunstbaute` (hours); A = ~100k stratified Swiss + 6 alien classes ≈148k through the battery harness, all four instruments must flip; B = provider-matched alien-fraction dose-response → image-level MDE. Open decision first: 100k base composition (dedup-by-coords, one frame per location). Best run on the v2 extraction; nothing exists as a runnable module. Source: `graph_pipeline/image_level_control_spec.md`; `future_work.md` §2b; memory `project_image_level_control`.
- **Calibrate the two inactive s14 gates** (`spatial_coherence_min`, `geodata_purity_min`) from s13 null percentiles so the terminal s14 actually constrains candidates. Source: `DEFERRED_BACKLOG.md` B3; `config/candidate_signature_criteria_v2.yaml`.
- **Per-community local ID × s07h gate cross-tab** (high local dim + HDBSCAN-noise = quantified fragile gradient slice) and **s20 STL×scale interpretive fold-in**. Cheap, unrun on v2. Source: `DEFERRED_BACKLOG.md` B3.
- **Clustering calibration and leave-source-out extension.** The registered s07j graded profile and fixed-
  partition source-stratified recovery are complete (RESULTS §5). Still unbuilt: calibrate cross-backbone
  softmax responsibility against within-backbone nulls and seed ceilings, then recluster after holding out
  each source to test whether modes themselves reappear without that provider. Any Pareto tiers remain a
  descriptive extension; do not turn the completed components into a post-hoc scalar or candidate list.
- **s21 unequal-mass / anisotropic MDE extension** — the current bound covers equal-mass isotropic modes. Source: `DEFERRED_BACKLOG.md` D.
- **Representation fusion F0–F3** (7B × V-JEPA2/AIM: AJIVE gate → whitened concat → SNN-edge merge → learned tower fusion), a fourth comparison axis never crowned; F0 is the cheap go/no-go. Source: `bidirectional_model/fusion_spec.md`; `future_work.md` WS4.
- **Parked geometry items** listed in the §18/§19/§20 registers (B2, B6 σ-recal, M2(ii), alien-class control, macro-class read) — frozen under the 08-15 subquest freeze, never resumed. Source: `CAMPAIGN_STATUS.md` 2026-08-1x plan block.
- **Comparison of clustering across ontologies** (STL, Urban Portrait, …) at phase (3) and the "tests TBD — we will discuss when we get there" at phase (4) of the CORE-FIRST plan. Source: `CAMPAIGN_STATUS.md` 2026-08-01 user plan.

## 7. Bidirectional model — v2 retrain

- The retrain recipe (MDN calibration term + post-hoc σ temperature, phase-6c fold-in + eval pass, StabilityHead on) is designed: see `bidirectional_model/V2_RETRAIN_PLAN.md` (cite only; manual launch after the v2 clustering finish).
- **Not in that plan, still open**: RankHead/OrderedLatent adaptive-rank latent (needs the v2 s19 local-ID artifact + a decision that adaptive rank is a wanted deliverable); Phase D cross-backbone field benchmarks (same recipe on AIM/V-JEPA2 embeddings); Tier-C ℝ² conditional flow matching (escalation only, no code); F-1 `archregional4096` region-vs-type split of the arch subspace; nonlinear capture-source invariance (parked — linear nulling and phases 6/6b/6c failed); hyperbolic hierarchy (empirically deprioritized). Source: `DEFERRED_BACKLOG.md` B2/B3/D; memory `project_semantic_subspaces`.

## 8. Data / corpus

- **Off-road census cut**: SUPERSEDED — the take-all thinned expansion (D7, 6.65M downloaded) replaced the cut pick; census matrix survives only as a prioritization ordering (D11). No open work. Source: `v2/README.md` D7/D11; memory `project_mapillary_offroad_census`.
- **Locals-vs-tourists micro-study**: code launch-ready + selftested but DATA-GATED — the Tier-2 YFCC fetch (`fetch_grounding_data.py --only yfcc`) has never run; then analyses (a)–(d) on the 32-axis fields (relaxed mode primary, strict = Fischer-faithful sensitivity; Zurich the only Fischer-verified window). Also the Flickr 3.71M-photo tourists/locals use (metadata-only) at phase (4). Source: `v2/LOCALS_TOURISTS_STUDY.md`; `CAMPAIGN_STATUS.md` 2026-07-20 decision.
- **Indicator proxies (indirect route) — DEFERRED, revisit**: `s27_indicator_proxies` unbuilt (design: local embedding structure vs external proxies above a geography-only baseline; cell-mosaic null, n_eff, blocked CV, BH-FDR; pure-spatial-confound battery case is the real test). Group-A proxies (33/33, 4.66 GB) sit unconsumed on DISK_2. **Revisit when** any of: v2 s25/s26/s15/s16 fields exist; Leg-C probes fitted; human-coded statements arrive; the user asks about sense-of-place/social indicators. **Resume requires** user sign-off on the feature→indicator map, a PER-INDICATOR unit of analysis, and the confound-case battery. Also: reconcile `swiss_spatial_data_inventory.md` against `proxy_acquisition_report.md` §5 before resuming. Source: `v2/design_indicator_proxies.md`; `v2/indicator_derivation_plan.md`; memory `project_indirect_indicators_deferred`.
- **Urban Portrait layer** (ETH Studio Basel five-zone typology) as a second external validation layer and atlas cultural layer: extract → georeference → clip → GPKG (`build_urban_portrait_layer.py`), `s12c_urban_portrait.py` + s20-style battery, `config/urban_portrait_prereg.yaml` BEFORE any join; Gemeindetypologie 2012 as commune-exact companion; key test = Alpine Resorts vs Alpine Fallow Lands within matched STL strata. Nothing run. Source: `v2/urban_portrait_layer_memo.md`.
- **Flickr + Commons content gate at phase (4)** (`qc_archetype_images` semantic gate, off-road-weighted subset) and every gate run road-only vs +Flickr. Source: `CAMPAIGN_STATUS.md` 2026-07-20/08-01.
- **GBIF flora-teacher image download** (~66k imgs / ~10 GB; `download_flora_teacher_images.py` must be repointed to `flora.parquet`) — scheduled post-validation, not run. Source: `CAMPAIGN_STATUS.md` Post-validation §3.
- **Repeat-view routes for ID_17/ID_21** (Smapshot 6-DoF, LUBIS, Zeitreise) — change magnitude in embedding space; idea only. Source: `v2/indicator_derivation_plan.md` §1.

## 9. Webapp (FROZEN until v2 concludes; previously recorded exceptions only)

- **Full payload rebuild from `outputs_v2_*`** via `prepare_data.py`/`prepare_extras.py`: points.bin, rasters, axis maps and regions from the final adopted v2 generation instead of the v1 communities, archetypes only if re-derived, public docs re-authored from v2 findings (no port of v1 names/numbers). Source: `v2/PROGRAM_SPEC.md` WS-F; `CLAUDE.md`.
- **Predict view → v2 checkpoint of record** (post-retrain), with the dense p(location|image) raster returned only once properly tooled; optional transition/boundary-ness layer if StabilityHead ships. Source: `V2_RETRAIN_PLAN.md`; `CLAUDE.md` webapp.
- **Deeper analytical panels never built**: adaptive/local-dimension map from v2 s19, trace-through-the-stack mode, live learned-field query (location → expected signature), clusterability evidence inline, backbone toggle through the v2 alignment. Source: `future_work.md` WS5.
- **New layers as lanes land**: local axes per zone (s34), element-atlas plates (ID-first, uncertainty-faded, CH-occluded), G-space/spatial plates (stage 6), Urban Portrait statistics (overlay only if permitted). Source: §2–3, §8.

## 10. Housekeeping

- **v1 purge** (delete distorted crops/embeddings/caches; archive one compressed `outputs*`; Apple raw faces into faces-only tars first) — runs ONLY after WS-F gates pass + user go. Source: `CAMPAIGN_STATUS.md` Post-validation §1.
- **swissBOUNDARIES3D acquisition** — unblocks s17 Bezirk/BFS-Nr levels and `coverage_gap.py` v2. Source: `DEFERRED_BACKLOG.md` C.
- **F7 workspace hygiene**: clean commit; decide restore/remove of deleted `coding_agent_instructions.md`, `master_ingestion.py`; dead code `var_G` (`s19_unit_geometry.py:230`), `characterize_reorg._match_relabel` placeholder. Source: `DEFERRED_BACKLOG.md` A/D.

- **s32 block-permutation null, size-tolerant swap (raised 2026-09-04).** The deflated null swaps only exactly-equal-size 5 km blocks; at n = 1M only 25.5 % of rows can move (RESULTS §3 caveat). Options talked about, not built: swap within size BANDS (e.g. ±10 %) with row subsampling to the smaller block; or draw equal-size blocks as in s34. Would need a registered s32 amendment + battery re-certification; the null has never been the binding gate, so this is instrument hygiene, not a result change.

### 2026-09-05 — region axes follow-ups (talked about, not developed)
- **Subspace-level 8×8 ↔ 4×4 map.** The registered direction-cosine map between the 8×8 PCA loadings and the 4×4 MCCA axes is uninformative (median |cos| 0.18): the two bases are not axis-aligned. The right comparison is principal angles between the K-dim SPANS (or canonical correlation of the score matrices on the fit frames), which would also let 8×8 axes inherit cross-family standing at subspace level.
- **8×8 single-view ceiling.** K(0.8) hit 128 on both variants; the reproducibility rule keeps passing deep into a single model's spectrum. Either extend max_k until the curve turns (cheap, minutes) or register a second criterion for the single-view frame (e.g. cross-model containment via the 4×4 four-view frame), so the reported count has a meaning beyond 'reproducible PCA'.
- **`explained_frac_topK` relative to the full trace** (currently relative to the top-max_k eigenvalues; a reporting fix).
- **Corpus-wide axis-score storage policy** (fp16 at K(0.8) needs ~630 GB): int8 with per-region scale, restricted views/variants, or a lower bar — decided per the user's ruling of 2026-09-05; whatever is chosen should become the registered §6 of the region-axis prereg.


- **Selection-aware null for channel B (opened 2026-09-07).** The Amendment-2 bar compares a condition's mean centered cosine to sets of the same size drawn at RANDOM; atom/pole region sets are selected for co-activation and are far more homogeneous, so every condition clears the bar (32,762 / 32,762 atoms, median 3,606 terms each). Options to register: (a) a null over region sets matched on within-set coherence (mean pairwise cosine) rather than size only; (b) permuting term identity while holding the set fixed; (c) reporting the ranking without a significance claim (current state). Until one is registered, channel B's numbers are RANKINGS, and no "n significant terms" from it may be quoted.

## Place representation, after experiment 1 (2026-09-30; talked about, not developed)

- **Position-free content channel.** The aligned ViT vectors and the atom codes carry the patch position, so "content"
  is content-at-a-position (assessment §3). Options: atoms only; project the positional component out of the aligned
  vectors; or a content encoder trained without positions. Needed before arrangement can be tested beyond content cleanly.
- **Re-register arrangement sensitivity** against the composition-only control (measured 0.45 with a 0.00 control) rather
  than the inter-scene median, and register a content test that is not the inverse of the arrangement swap (content of
  another scene at the same layout).
- **Downstream instrument at city scale**: a column-projected, per-shard-filtered loader (the current one reads every
  shard's full tables before filtering; oom-killed twice on Biel alone). Then the eight-part retention comparator.
- **Latent pattern dictionary**: non-negative factorisation does not capture the signed latent (R² 0.12 / −0.01); a
  signed or clustering-based dictionary, or patterns on the relational summary only.
- **Ranges**: no measurable difference at Biel; keep as an optional input, not a structural claim, until a substrate with
  more near-field structure exists.
- **Capacity**: only the smallest configuration ran; d = 128 / 256 and K = 32–128 only if a re-registered test fails for
  capacity reasons.

## Biel 15 km visual, spatial, geographic and conceptual field (clarified 2026-10-14)

**2026-10-18 — observed-territory multiscale field extension: engineered the same day (Claude; built, certified, bounded-verified, not launched), repaired the same evening as generation r2 after the independent re-review (findings F1–F6) — `v2_data/biel_field_multiscale_20261018_r2/engineering_report.md`; execution state in CAMPAIGN_STATUS.** Built in r2 and therefore no longer listed here: the neighbour field's multi-neighbourhood training term (as the `neighbour_nbr` ablation), photograph relation profiles scored for every location law, and campaign-disjoint folds. Remaining undeveloped proposals: a distance-aware gate from the neighbour field to the atom field / marginal for extrapolation into unobserved districts (the stress test shows local laws lose to the blind law there); persistence across capture campaigns in a measurement space less sensitive to camera / season / provider; larger atom vocabularies only if the global word / analogue maps need them. Staged plan for the parts of the full visual-spatial-conceptual objective that r2 does not claim (talked about, not developed): (stage 2) explicit object-level relations BETWEEN photographs at a place (arrangement of the same elements across views and captures), which first needs established cross-capture correspondence (currently 8 verified pairs, unestablished); controls: blind, within-provider reassignment, other-campaign, shuffled element identity; a relation head on cached labels would train in minutes per epoch once correspondence exists, the correspondence itself is a separate instrument; (stage 3) a learned conceptual space with its own supervision instead of inherited DINO.txt similarity (measured terms verbatim, no invented names; new captioning or alignment would be a separate registered instrument; Commons titles only after a decision); controls: shuffled captions, a term-frequency baseline, the inherited DINO.txt baseline; captioning 220k rows is a multi-day GPU job; (stage 4) one unified space in which place, word and photograph queries are answered by the same learned representation rather than linked routes: encoder, place and concept trained jointly, needing stages 2 and 3 and an explicit decision for a joint training campaign (multi-day GPU), with the r2 frozen-encoder field as its baseline. Costs here are estimates, not measurements. The original proposal text follows:

**2026-10-18 — observed-territory multiscale field extension (proposal as written before engineering).** The adopted objective clarification is in DECISIONS. Recommend preserving the current campaign's source bindings and completing its authorized stages within its existing clock; adding epochs to the same objective does not introduce the proposed field-level targets. Reuse its visual/configuration representations and preserved comparators. The existing coordinate head already has multiscale Fourier inputs: the proposed change is explicit supervision and assessment of distributions of configurations across geographic neighbourhoods and scales, not merely adding GPS or more frequencies.

- **Measure the observed field first.** On the permitted train/development population, build capture-weighted empirical distributions of joint content/arrangement descriptors over overlapping geographic neighbourhoods at several resolutions. Keep photographic evidence, rare configurations, support, unknown capture identities and within-area variation. This is a descriptive reference and a spatial-kernel comparator, not independent validation. Treat measured camera locations as observation locations, not object coordinates; report road/capture coverage rather than claiming uniform area coverage. Select scale coverage from support and measured sensitivity; no illustrative radius is a scientific boundary.
- **Fit a separate, initially frozen-encoder field stage.** Candidate: sparse multiresolution spatial features with coarse context and local residual capacity, decoding to the same visual/configuration measurement space. Train against individual observations and neighbourhood distributions, retaining content-arrangement dependence and compatibility of coarse summaries with their constituent areas. A place supports multiple configurations. Broad similarity must not erase boundaries, local differences or distant analogues. Use geographic neighbourhoods as context, not automatic identical-scene positives. Compare with the existing coordinate head and the empirical spatial-kernel reference before adding complexity. Observation-conditioned networks ([Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html)) and trainable multiresolution spatial features ([Müller et al.](https://nvlabs.github.io/instant-ngp/)) are methodological precedents, not validation of this proposed Biel design or its runtime; neither package is adopted here.
- **Make persistence the main held-out check.** Split verified captures/sequences, retaining geographic support in the scored areas; exclude every target capture from context, aggregates, reference banks and fit/stop statistics. Keep stopping groups separate from scored groups. Unknown sequence independence remains unknown, and actual temporal change/viewpoint differences must not be forced to agree. Measure within-place distributions, between-place contrasts, geographic variation across distance/scale, configuration retention, rare cases and uncertainty, alongside the existing scores. Use independent-capture replication, a geography-blind comparator and within-source coordinate reassignment to distinguish useful landscape structure from capture-density artifacts. Cached production-encoder checks demonstrate field/readout performance only; foundation/adapter exposure remains disclosed. A claim about a wholly unseen trained pipeline requires separately controlled exposure. Whole-district holdouts stay a separate stress test; existing failures and capped runs remain in the record.
- **Retain connected language access and qualify it.** Link place/scale summaries to their actual configurations, image regions and measured DINO.txt terms. Additional conceptual learning requires verified paired descriptions or annotations; neither geographic aggregation nor inherited teacher terms certifies independent conceptual meaning. No invented names, Commons-title admission by default, or indiscriminate same-location image pairing.
- **Use evidence to decide any further fine-tuning.** Start with frozen visual codes to isolate the field-learning question and preserve content/arrangement. Only propose limited joint fine-tuning if the field-stage comparisons show the visual representation itself is the bottleneck. Certify synthetic mixtures, sharp transitions, sampling imbalance, target exclusion and scale aggregation, then measure full-population throughput before committing to a local campaign budget. Reuse caches, sparse neighbourhood indexing and minibatches; no dense all-pairs array, national integration, new teacher extraction or outer-test access. No <=72 h runtime claim is established by this proposal.

The [field design](biel_field_training_design_20261014.md) has an implemented first campaign; its execution state belongs in CAMPAIGN_STATUS and its measured outcomes in RESULTS. Remaining work includes the linked local tool, independently grounded language and cross-capture correspondence, and demonstrated geographic/configurational generalization. National integration is outside this continuation. Human conceptual/perceptual validation remains separate and unrun.

**2026-10-16 improvement proposal — engineered the same day and subsequently admitted to campaign 2.** Code, synthetic battery and bounded real-row checks: `v2_data/biel_field_engineering_20261016/engineering_report.md`; subsequent repairs, launched read-out comparisons and guarded fits belong in CAMPAIGN_STATUS, and accepted outcomes in RESULTS. The earlier ≤ 72 h plan is historical planning evidence, not a pending launch request. Remaining proposals include verified image/region text, human validation and the observed-territory extension above. The original proposal text below records its methodological reasoning; implemented items are not awaiting development:

- **Diagnose the representation before enforcing a spread threshold.** Inspect centered covariance/effective rank, decoder sensitivity, bounded pairwise distances and content/arrangement retrieval. Small coordinate spread with a successful learned decoder does not by itself establish loss of all scene information. Test explicit variance/covariance regularization together with fixed-teacher retention for a new joint generation; use capture-balanced statistics with adequate support rather than demanding full rank from a batch smaller than the code dimension. A spread increase alone is not success. [VICReg](https://arxiv.org/abs/2105.04906) supplies an anti-collapse precedent, not Biel validation.
- **Fit and calibrate a stable geographic readout first.** Cache clean codes of the preserved detached and frozen-control encoders, with row/capture/split identities, then compare a small registered set of geographic heads, spatial scales and variance settings. Give each head an independent validation stopping rule instead of assuming three final refit epochs suffice. Cached production-code holdouts test readout generalization only: their regions' images have already influenced the production adapter. Retain both raw-teacher and decoded-code nearest-capture references to expose decoder loss, and compare conditional and unconditional models in the same target space.
- **Align the training criterion with the predictive law.** The current likelihood is an ambient Gaussian mixture evaluated on fixed-norm codes; inference projects Gaussian samples back onto the sphere. Test a proper score on the actual projected/decoded distribution against fixed teacher targets, or a likelihood defined on the code's support. This mismatch is a candidate explanation for calibration problems, not a demonstrated cause. Any target compression is diagnostic, fitted only on training rows, with reconstruction loss and omitted variation reported; it does not replace native geometry.
- **Test a guarded joint alternative to raw latent-density maximization.** A candidate combines observed image/location alignment, explicit diversity/retention constraints and the existing visual/relational/language tasks, with the final probabilistic readout fitted on fixed codes. [GeoCLIP](https://arxiv.org/abs/2309.16020) is precedent for image/location alignment, not evidence for fine-scale Biel landscape structure. Preserve multimodal scenes at one location and distant visual analogues; nearby GPS is not proof of overlapping views, and alternative plausible locations are not automatically semantic negatives. Define these pairing/weighting rules before implementation. Compare against both the unchanged detached model and a regularization-only joint control so the source of a gain is identifiable.
- **Make configuration and geographic scale explicit targets of evaluation.** Retain the existing energy score; supplement its image-mean summary with supported element co-occurrences, directed relations, position-sensitive configuration measures, and geographic dependence across distances. Use bounded pairs, capture/provider controls and fixed teacher-derived targets. Test known synthetic changes in dependencies before adopting an additional score; [Scheuerer and Hamill](https://repository.library.noaa.gov/view/noaa/22327/) motivate dependence-sensitive scoring alongside energy scores. The current encoder already has multiscale coordinate features; their supported resolutions remain to be measured. Preserve observation-specific detail rather than treating everything unpredicted by coordinates as nuisance.
- **Keep independent confirmation and language grounding distinct.** Separate held-out captures from contiguous-territory generalization, use fold-specific adapters when claiming unseen-adapter territory, and disclose the frozen foundation's earlier exposure. Keep the outer test sealed during selection. Continue inherited DINO.txt access while building verified image/region/text evidence; Commons titles are not automatically visual descriptions, and relational phrases require observed or independently annotated support. No new extraction, national integration or paid compute follows from this proposal.

## Biel full-resolution pilot, surfaced 2026-09-30 (talked about, not developed)

- **KartaView** (CC-BY-SA street-level): the API needs a user-created key; add as a ledger stage once the key exists.
- **Patch-level exterior mask**: mask v1 is 8 × 8 cells; 12 % of E patches at 33 × 33 are boundary patches; a patch-level
  classifier (from the new atoms or the aligned tokens) would replace fractional support; versioned separately.
- **Cross-provider correspondence pairs** (Look Around / Street View / Streetside at the same position and heading, different
  dates): the independent support the persistence test lacks; derive from the ledger, check overlap, register the test
  (`biel_retrieval_evaluation_contract_20260930.md` §4).
- **Raw-token scope** (decision A of the contract) and **storage placement** for a token store above about 120 k images.
- **Panorama reprojection convention** for new Look Around / Street View downloads (headings, FOV) must match the corpus
  convention (`_proto_apple_reproject.py`, `_proto_google_reproject.py`) or be registered as a new crop version.
- **Pooling identity check** of native tokens against the certified 8 × 8 stream (the benchmark's index lookup did not
  resolve the sampled stems; required on the first production shard).
- **Street View historical captures**: the coverage tiles list the panoramas Google currently shows (41,000 in the square);
  each panorama's `historical` list (per-id lookup) would add earlier dates at the same positions; enrichment stage for the
  ledger, one Graph call per panorama.
- **Ridge below 1e-8 at 8,192 / 4,096 / 2,048 m (2026-10-10).** At 262-16 km the best accepted ridge is at the solver's floor (1e-12 to 1e-13; RESULTS 2026-10-10 07:19), so the adopted 2,048 m / 1e-8 head likely leaves fit unused. Refitting the three finest lengths needs large-route fits of the H200 class; not run, no decision taken.


## Place-level interpretation of direct visual recurrence (calibration not built)

The direct analogue-strength, geographic-breadth and national visual-analogue
dispersion instruments have moved to CAMPAIGN_STATUS and their completed
measurements to RESULTS. The user authorized a useful, explicitly defined mapped
heuristic without waiting for universal perceptual calibration. The national
heuristic compares like view counts and exposes retained support and sensitivity.
Remaining proposed work is broader perceptual calibration across view formats,
retained footprints and independently repeated captures. Preserve the
existing full visual geometry; do not silently use source ranks, norm correction,
an arbitrary component cut or the smoothed geographic expectation as a correction.
Missing or poor views must raise uncertainty rather than establish uniqueness.
Unequal numbers of distinct photographs at different locations remain an
opportunity effect even when exact duplicate captures do not inflate coverage.
Any scalar summary needs a declared interpretation and photographic validation,
without tuning toward an expected old-core/suburb ordering. Broader perceptual
sameness remains unvalidated; the national heuristic is a completed calculation,
with publication status in CAMPAIGN_STATUS. Further training
of the separate geographic predictor is set aside by the user; it is not a
prerequisite for this measurement work.

### Capture-native Swiss Manifold viewer (proposed, not built)

The completed visual-analogue instrument already scores each original capture at
its recorded coordinate. The current 3D interface instead renders 112,698 occupied
500 m display footprints, with height equal to each footprint's mean score.
An exact-point viewer could give each visible photograph its own height and support,
using tiled, progressively loaded records and zoom-dependent selection of actual
captures. Geographic tiles would be storage/index units, not estimated landscape
cells. A pixel-density budget and GPU rendering could replace loading every
photograph position and drawing/sorting all area stems on the main thread. Clicks
would resolve to the original capture ID and exact score; unsampled captures
would become available as the view narrows. Preserve the distinction between
point-level heights and the current area-level profile colours; a fully
point-native colour field would require a compact per-capture profile export and
measured colour-distance fidelity before adoption. No display sample size,
profile-sketch dimension, LOD threshold, or performance claim is selected yet.

## Candidate national formulation: independent observations of landscape structure

**Status: engineering and independent review authorized on 25 October; implementation/readiness are tracked in CAMPAIGN_STATUS. The revised design remains the governing proposal; no scientific experiment is launched.**

The consolidated proposal is [Learning landscape signatures through prediction](predictive_landscape_representation_design_brief_20261025.md). Its principal experiment predicts an independently recorded encounter from a compact setting representation, with a finite capacity comparison and controls for acquisition priors, pooled appearance, copying and wrong-place context. Within-panorama completion is a bounded mechanism check. Existing later-year Apple metadata and excluded cached crops provide a concrete starting point for recapture qualification and targeted acquisition; engineering counts and limits are in RESULTS. The proposed temporal dataset is separate from the frozen Apple-2021 generation. Depth and graph contributions remain empirical additions; complete 3D reconstruction is not a prerequisite. Physical-position, scale, temporal and national claims have separate evidence requirements.

The brief is the home for this proposal's rationale, model interfaces, initial comparisons and remaining design choices. Accepted data counts remain in RESULTS and its hashed feasibility receipt. Existing image-coordinate decoders, masked objectives and compact adapters are acknowledged as prior work; the completed joint-field comparison remains a comparator, not a new positive result. A finite experiment specification and resource estimate are still outstanding.

Adjacent methodological references retained from the discussion: [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) for dense predictive supervision; [VAR](https://arxiv.org/abs/2404.02905) for next-image-resolution prediction, which does not establish physical-scale prediction; [FlowAR](https://arxiv.org/abs/2412.15205) for autoregressive conditioning with flow matching. None is an adopted dependency. Conditional flow matching and conditional negative log likelihood are distinct losses. If implementation proceeds, preserve the exact feature-store contract: sampled Q64 cells are not a regular 8 × 8 grid, native and text-aligned comparisons need matched available features, and rotating all views and queries together preserves relative geometry rather than disrupting it.
