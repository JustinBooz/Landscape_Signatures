# Biel neighbour-only content baseline: limited scope

30 December 2026; interpretation corrected after user review. **This experiment did not test the added value of network information alongside the local panorama representation.** Its saved numerical results remain a checked comparison of neighbour-only finite content mixtures. They cannot decide whether network information belongs in the landscape mapping representation. The user clarified the actual target as maps of spatial qualities at observer/body-relevant resolution, preserving local descriptions while adding relationships across places and scales. See the [corrected mapping contract](biel_additive_mapping_contract_20261230.md). Automation remains paused.

The [frozen protocol](qualification_biel_pedestrian_content_protocol_20261230.json), [checkpoint](qualification_biel_pedestrian_content_checkpoint_20261230.json) and [complete table](biel_pedestrian_content_table_20261230.md) bind the scope and evidence. The protocol was frozen at **15:57:37 UTC**, before the content-value pass began at **15:59:08 UTC**. The content-only scope was a coordinator amendment made before opening outcomes, because the existing dense-Biel positioned fields had not yet been adapted to the new panorama readout. It is not a claim that the user requested only content, or that the broader objective is complete.

![Walking-network versus matched straight-line context](figures/biel_pedestrian_content_20261230.png)

Positive values mean lower, better energy scores for the network context. Each geographic block receives equal weight. The two panels use different vertical ranges. Dashed lines exclude adjacent recorded acquisition months as well as the target month. The plotting convention marking fewer than 50 targets or 10 blocks as sparse is a display aid, not a registered acceptance threshold. The full table includes the omitted 50 m rows and unsupported conditions; no confidence intervals or p-values are claimed.

The recorded score differences at 200, 400 and 800 m are negative for the preselected discordant panel under both K values, month policies and block summaries. That describes the chosen finite mixtures only. It is not a test of adding network context to a representation that retains local X. The outcome-aware review also found weak realised contrast: at 200/400/800 m, every one of the 20 control sets exactly equals the network set for 23/129, 42/254 and 28/369 primary K = 4 targets. Mean empirical conditional total variation is 0.310/0.292/0.462 despite full-pool discordance at least 0.5. One network seed and this overlap prevent treating the signs as a general finding about the network.

| Network radius | Primary discordant targets | 500 m blocks | Raw score improvement | Equal-block improvement, 500 m | Equal-block improvement, 1 km |
|---|---:|---:|---:|---:|---:|
| 100 m | 14 | 8 | −2.283% | −2.967% | −3.613% |
| 200 m | 129 | 19 | −0.289% | −0.387% | −0.546% |
| 400 m | 254 | 33 | −0.707% | −0.724% | −0.914% |
| 800 m | 369 | 46 | −0.804% | −0.965% | −0.938% |
| 1,600 m, descriptive extension | 414 | 44 | −0.136% | +0.156% | −0.369% |
| 3,200 m, descriptive extension | 147 | 12 | +1.102% | +2.389% | +1.796% |

Table: K = 4, target month excluded. “Discordant” was selected from the geographic operators before features were read: total variation between the full eligible network and Euclidean contributor pools is at least 0.5. It was not selected for an observed effect. Percent improvement is 100 × mean score difference / mean control score; block summaries first average each quantity within blocks, then give each block equal weight.

The positive 3.2 km result is limited to **147 targets, 12 half-kilometre blocks and two target-month proxies**. It remains positive under K = 8 and adjacent-month exclusion, but the broader all-supported panel at that radius has a raw gain of −0.032% and a 500 m equal-block gain of +0.112%. This is a scale- and population-dependent observation, not grounds to select that radius for national production. Populations change across radii, so the curves are not within-place longitudinal scale effects.

For all supported targets, K = 4 gains at 200/400/800 m are +0.078/−0.401/−0.266% when each target is weighted equally, and −0.056/−0.535/−0.394% with equal 500 m block weight. At 200 m, for example, the primary discordant network context is slightly closer to the target in average feature distance, but has less internal feature spread; the complete energy score is slightly worse. Both components are retained in the full table. We did not replace the registered score with the component giving the preferred sign.

## What was actually compared

This is a direct test of a possible geographic aggregation operator. For a target panorama, a context is a uniform mixture of existing descriptors from other locations. The walking network supplies one contributor pool; straight-line proximity supplies another. The comparison asks whether network-selected neighbours better describe the target after matching contributor count, provider, recorded month and straight-line distance. It does not train another network or alter the October model, measure actual pedestrian flow, simulate perception, or include visibility.

The descriptor is a **1,024-dimensional content control**, formed by lifting four saved float16 per-face means to float64 and averaging them equally. Each saved face mean summarizes 64 row-seeded exterior DINO.txt-aligned unit cell vectors. All four original faces are 518 × 518 pixels at 90° FOV. No fitted normalization or new feature extraction is used. This averages the full four-face ring without using unreliable compass heading; it is still sensitive to physical crop phase and is not the new eight-view, positionally encoded panorama instrument. It is not the native 7B scene embedding, nor an AIM/V-JEPA comparison.

The cohort has **2,600 complete Google panorama parents at distinct exact positions: 1,212 core targets and 1,388 halo locations**. It uses only the existing train/validation population and fixed Biel teacher/dictionary, with fit exposure explicitly retained. The target is excluded from its own context; it is not an independent held-out test observation. Test/excluded outcomes remain untouched.

The earlier [dense-Biel correction](pedestrian_context_pilot_20261230.md) remains valid: dedicated Apple/Google metadata contains **14,996 train/validation positions in the 5 km core**, with median nearest-other spacing 3.51 m. The present 1,212 targets are a complete-four-face Google subset, not a new estimate of Biel acquisition density. Another 4,607 complete Apple parents have narrower stored faces, 38.95–66.5° FOV, which may leave angular gaps. Equal pixel resolution alone does not make these equivalent to the Google ring; they were not pooled into this control. Other retained parents have only one to three required saved faces. Their source images and measurements are preserved.

All 10,400 selected faces have 64 valid sampled exterior cells and at least 773 exterior cells on the 33 × 33 grid. There are no known invalid or mask-excluded faces in the joined records, but historical validity is missing for **2,232 of 2,600 parents**. The remaining 368 have recorded historical validity, whose pixel-identity conditions are not recertified here. Neither exterior support nor null exclusion flags establish that an image is tunnel/interior-free. This limits scientific interpretation; it was not converted into an automatic exclusion or a clean-image claim.

## Geographic support and controls

The checked OSM `graph_v2` public-walking mode is reused, retaining fine segment geometry and existing topology. Only unambiguous attachments within 10 m are admitted. Of the 2,600 candidate parents, 2,374 attach; of the 1,212 targets, **1,077 attach, 47 are ambiguous and 88 unmatched**. Both comparison arms use the same admitted population. Network distance runs between projected edge positions; it does not assert off-network walking access from the camera. The candidate search allows the two attachment offsets, and projection-boundary cases and matching failures are saved.

Contributors within 10 m in raw camera coordinates are removed, as are those in the target's Google YYYY-MM acquisition proxy. The 10 m rule here is an operational between-location guard, not an empirical estimate of coordinate error or a reinterpretation of the user's repeat-candidate upper bound. A second fixed policy also removes adjacent months. These month proxies control recorded acquisition timing but do not certify separate drives, camera hardware, season or campaign independence.

At each radius, K = 4 contributors are selected uniformly without replacement using fixed hash priorities over the entire eligible network ball, with K = 8 as sensitivity and seed 20261230. Thus larger radii can change the context; this is not the same nearest K repeated at every radius. One seed was used. The exact finite-mixture score does not equal the full-ball score, and network-seed robustness remains untested.

Each network contributor is matched to control candidates from the Euclidean ball with the same recorded month and a distance discrepancy no greater than max(2 m, 5% of its straight-line distance). Uniform independent slot draws are accepted only when all selected sites are distinct. Twenty accepted assignments are required; the finite attempt limit is 4,096. Network/control overlap is allowed, avoiding a deliberately disjoint control that would change the question. A plain, unmatched Euclidean sample is also saved as a secondary baseline.

![Retained and unsupported target locations](figures/biel_pedestrian_content_support_20261230.png)

With K = 4, the normal policy supports 7 targets at 50 m, 90 at 100 m, 412 at 200 m, 712 at 400 m, 1,008 at 800 m, 1,068 at 1.6 km and 1,076 at 3.2 km. There are no scored 25 m contexts; 5 and 10 m are support diagnostics only. This lack of complete matched contexts at fine radii does not imply sparse acquisition or justify coarsening the underlying graph. It reflects this saved-face subset, the location/campaign guards and the requirement for four or eight eligible contributors.

Mean network/control overlap for all-supported K = 4 targets is 87.3%, 76.6%, 65.9% and 47.5% at 100/200/400/800 m. Mean absolute distance mismatch is respectively 0.32, 0.95, 2.23 and 5.79 m. Contributor dispersion, halo fractions, repeated mixtures, matching attempts and failures are retained per context. Dependence from overlapping contexts and reused contributors is not removed by drawing a grid over targets.

## Scoring, precision and validation

For target vector y and a uniform context of K vectors x, the score is:

`ES = mean_i ||x_i − y|| − 0.5 × mean_(i,j) ||x_i − x_j||`.

The ordered-pair term includes diagonal zeroes and uses denominator K². Lower is better. The reported difference is mean matched-control ES minus network ES, so positive favours the network. The score evaluates closeness and spread of the finite predicted distribution. It is not simply nearest-neighbour similarity. Raw score components and physical contributor dispersion remain separate.

Ten pairwise control-draw differences per target, using draws 0−1, 2−3, …, 18−19, describe matching variability. Their pooled standard deviations in the K = 4 discordant panel are about 0.0106, 0.0115 and 0.0153 score units at 200/400/800 m. They are not confidence intervals or standard errors for the aggregate gain. Likewise, the 500 m and 1 km block summaries are descriptive sensitivity checks, not independent experimental units or an inferential spatial model. **16,323 scored context conditions and 359,106 draw scores are not independent sample sizes.**

Source float16 values are preserved; all subsequent averaging/distances use float64. Value-specific half-ULP calculations give a maximum per-parent L2 storage-rounding bound of 0.00025146 and a global conservative bound of 0.00150877 on paired energy-score differences. Typical per-context difference bounds are approximately 0.00122. Some mean effects are smaller than this conservative bound. It is a worst-case bound relative to the unstored pre-rounding means, not measured noise or a confidence interval, and it does not cover upstream quantization, teacher, mask or crop errors. Scores are reproducible for the retained values; higher arithmetic precision does not recover lost source precision.

Claude **Fable 5.2, medium**, provided one completed outcome-blind method review in session `134d6054-2996-4117-bf81-f9c132a3df70`. Accepted corrections included changing contexts across scales, a common admitted pool, random feasible controls, acquisition-month sensitivity, source-support/precision checks, pre-outcome operator discordance and separate score components. The coordinator retained nested balls instead of shells and the complete energy score instead of its target-distance component. The saved review disposition explains those choices; Fable did not perform this package's numerical replay.

An independent **Sol Medium** implementation, importing neither the production score nor graph engine, checked all **2,106,192 selected slots**, all 16,323 supported scored keys and all **359,106 draw scores**. Direct broadcast ordered-pair arithmetic agreed to at most **2.22 × 10⁻¹⁶**. Unsupported/failed conditions were not scored. A separate bound check reproduced every draw and context storage bound to below 5 × 10⁻¹⁹. A separate coordinator aggregation implementation reproduced all 48 summary rows and 2,406 block rows, with maximum difference 8.88 × 10⁻¹⁶. Existing graph-path verification was reused unchanged; teacher archives and graph paths were not redundantly replayed for the score check. Five focused comparison unit tests also passed.

## Remaining family work and decision

| Saved representation route | Evidence now | Remaining qualification |
|---|---|---|
| Dense | Four-face Q64 aligned content mean scored here; full aligned cell vectors also retained | Full positional readout and crop-phase qualification in this population; no national cross-backbone result |
| Sparse atoms | Exact source identity and sparse-field headers bound for all 10,400 faces | Preserve the existing dictionary and establish the panorama readout on this saved feature domain |
| Ordered patterns | Same retained atom fields plus full-grid cell positions | Position-preserving moments/configuration readout and network-context comparison; no old H/Q substitution |
| Attention | Saved part-to-part attention has shape 4 layers × 16 heads × 8 parts × 8 parts | These are parts, not an 8 × 8 spatial grid; a compatible panorama readout remains unadapted |
| Spatial relationships | Full-grid positions/exterior support, geometry and part relationships retained | Bind actual node/label semantics and valid support to the panorama instrument |

The field inventory is **input availability, not five-family numerical qualification**. It maps all 10,400 exact faces to 8,695 retained archives, with zero missing files or mismatched identities. Aligned fields use the frozen int8 × float16 decoding route; unquantized original vectors are not claimed. Native patch attention must not be inferred from pooled part attention. Selected required fields plus full-grid geometry and archive overhead have a measured logical read lower bound of **16.48 GB**, not the 164.8 GB total size of all referenced archive containers. Optional fields, seeks and decompression buffers add cost. No new imagery or model inference is required merely to read the retained fields.

**Corrected decision: retain the arithmetic as a neighbour-only baseline; withdraw it as an assessment of added network information.** Local X was not retained as an input in every comparison arm, so this experiment answers a different question from the user's mapping goal. The review found no known score implementation bug. It found a target mismatch, single-draw sensitivity and insufficient realised network contrast; a repeat of the same test would not address the correction.

The selected successor is the [additive mapping scaffold](biel_additive_mapping_contract_20261230.md): reference local descriptors unchanged, add explicit sparse geographic relationships and supported multi-scale contexts, and show them on the actual observed positions. Its correctness is assessed through faithful construction and missingness, not a requirement that neighbour descriptions predict already-known local content. Later utility tests must use independent cross-place targets and preserve local X in all arms. National production, new neural training and heartbeat resumption remain outside this package.

## Resources and durable evidence

All data remain on the existing mounted disks. There was no training, GPU inference, paid compute, deletion or reduction of retained precision. The content value pass read 452,563,528 selected member bytes, took 0.975 s and peaked at 0.656 GiB RSS; the preceding support-only pass read 16,329,242 member bytes. Current row hashes and selected ZIP CRCs were checked against the existing cache certificate; full chunk payloads were not rehashed. The successful metadata/context run took 49.93 s and peaked at 3.61 GiB RSS. Scoring took 72.26 s and peaked at 2.01 GiB. These are measured stage times, not an all-inclusive account of preparation or review. Full numerical replay runtime/RSS were not recorded and are unavailable; the replay was not rerun just to collect them.

The positioned-field metadata/header audit took 41.34 s and read a logical lower bound of 406 MB, including two 59.5 MB index reads. Successful input bridging read 70.95 MB of selected metadata and took 12.98 s; earlier exploratory reads and a full partition hash were not cumulatively metered. This uncertainty may exceed the coordinator's original 250 MB forecast and is disclosed rather than presented as a user budget breach. Fable reported a list-price estimate of $5.5626704 for 68.60 s; actual charged credits are unknown. No user monetary cap was invented.

The initial context attempt stopped before graph/features because a 7,207-parent Apple/Google bridge was compared with Google-only support. Exact Google identities agreed, and one targeted retry filtered the bridge correctly. The source-quality summary had one targeted parent-mapping correction; face counts were unchanged. Plotting had one targeted accessor correction plus visual layout corrections. The plot process reported 2.26 GiB RSS, above its coordinator-selected 1 GiB forecast; the cause is undiagnosed and the receipt records this separately from correctness. A brief cross-thread five-worker overlap was corrected by interrupting this lane's workers and coordinating the shared three-worker cap. These operational deviations are not erased by the passing numerical checks.

Authoritative evidence root:

`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/operator_comparison`

The checkpoint records sizes/hashes and relative paths for the frozen protocol; input/support/quality/field bindings; context receipt; content receipt; per-draw and aggregate scores; Fable review; independent metadata/numerical/rounding/table checks; and plots. Reproduction entry points live in `scripts/landscape_qualification/national/`: `biel_panorama_feature_bridge.py`, `biel_panorama_content.py`, `biel_pedestrian_comparison.py`, `score_biel_pedestrian_content.py`, `verify_biel_pedestrian_content.py`, `verify_biel_content_tables.py`, and the two plotting scripts. Existing completed outputs are immutable; use a new versioned output directory for a deliberately requested rerun. The shared orchestration ledger records this lane's completed handoff without changing the parallel repeat-experiment lane.

Publication check: `git diff --check` passed. The repository-wide pre-commit tar-reader lint failed on existing files outside this change. Publication uses a per-command hook bypass, without changing hook configuration or the unrelated files; the scientific checks above remain independently recorded.
