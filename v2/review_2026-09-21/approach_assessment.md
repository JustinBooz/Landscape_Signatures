# Is the ViT-L native-seed + SAM 3 lane the best use of the tools? — assessment of 2026-09-21

Seventeen agents (5 lenses, 5 costed designs, 3 judges, 3 refuters, 1 synthesis); full per-agent record in
`approach_assessment_journal.jsonl`; exploratory pilot scripts in `pilots/`. Nothing here was applied; every change awaits the user.

## Answer

No. The front half is right and should be kept. It seeds every meaningful activation at 33x33 without storing embeddings, which is what you asked for on 2026-09-17, and it is certified: 438,425,674 seeds on 199,021 frames. The queued back half is not a good use of the tools:
- It would crash on frames with a single seed or run the machine out of memory.
- It stops at masked crops that nothing captions.
- It feeds two naming scripts that read the withdrawn validation file and use a statistic biased by how common a word is.

The deeper problem: no caption-based naming measure tried so far separates real atoms from random directions or clusters of look-alike crops once you account for how alike an atom's crops are (p = 0.68, small exploratory pilot). So neither square crops nor masked crops can validate an atom's name on their own. The better use of what we have: fix and hold the queue now; build scene structure on CPU from the existing native pass; give SAM a repaired, whole-frame role at a scale you choose; and register one atom-level held-out test before anything is called a validated name.

## Recommended path

1. Step 0: pipeline session, needs your go; this review changed nothing. Deadline: before the AIM fit unit stops, not Tuesday. seq-gpu1 is still at step [1], and AIM seed 0 was at epoch 55 with gain 0.00097 at 13:36 today (sae_scene_conv_aim_v2.log:715). The moment that unit goes inactive, [2], [3] and [3b] run on their own (_run_seq_gpu1.sh:24-47). Do not edit the running sequencer. Make the changes in the non-running drivers, or stop the unit and relaunch a new file.
2. 0a. Hold [3b]. As coded, s40b_sam3_masks.py cannot run on this machine:
- :248 raises ValueError on frames with one seed.
- :174-187 loads all 438M seeds plus a dict over all contrib files. That needs about 180-351 GB against 125 GB of RAM with no swap.
- :116-121 re-runs the image encoder for every box.
- _run_native_seeds.sh:35-41 calls it outside _gated_run.sh.
3. 0b. Hold and fix the s37c terms step and s37d before they run on the square crops. The s37c step is _run_region_crop_captions.sh:44-45; it is a bare python call, not memory-gated. The molmo2 captioning in [2] can go ahead. Fixes:
- Repoint source 2 to the channel-B ranking (atom_terms_channel_b.parquet) and label it 'ranking'. Today s37c:199 and s37d:126 read atom_terms_channel_b_validation.parquet (2026-09-20 07:03, the F26 rerun of the bar F20 withdrew), and s37d filters on r.validated.
- Replace the |z| maxT with the a0=n_ON prior (s37c:78). Use a symmetric low-mass prior, such as Haldane log-odds, with signed maxT. Signed maxT alone is not enough: a term already present in 60% of control crops can never reach z > 0.
- Make the presence matrices sparse or route them through _gated_run.sh. Estimated dense size is about 21-38 GB.
- Require agreement within each captioner family, not the union (s37c:223).
- Re-certify the battery, adding an arm with a planted common word.
4. 0c. Any early gemma4-only s37c/s37d run writes to a separate directory. Otherwise it creates REGION_CROP_TERMS_DONE.marker, which skips the two-family run and starts [3b].
5. Step 1: register the naming standard before any more looks at the data. The instrument text needs your approval. Contents:
- Fix the A5 extractor and the corrected statistic.
- Per atom, report number of distinctive terms, precision and lift. Place each inside a null band built from look-alike-crop clusters and random-dictionary atoms, matched on how alike the crops are and on crop count.
- Word names as 'describes this atom's top-crop set', never 'the atom's name'.
- Badge each with shell and specificity score, nuisance flag, single-drive flag, and the gemma4 refusal rate (about 19-20% of gemma4 crop captions).
- The gemma4 square-crop captions are now exploratory, because several pilots and a max-df filter were tuned on them. Confirm on molmo2 or on a sealed capture half.
6. Step 2: CPU only, while both cards are busy, through _gated_run.sh.
- Run the D3 sweep on the certified native pass: per-atom shape and instance proxies, and touching / containment / above-below relations against within-frame shuffle nulls.
- Build these on the multi-label bar-normalised map (a median of about 13 meaningful atoms per token). Do not use the stored top-1 labels33, which one atom dominates: atom 3213 takes 23-29% of tokens, verified by three judges.
- Report stability across raw, c/tau and rank normalisations.
- Badge the outputs '16-px footprints, not objects' (60% of components are singletons). Badge per-lineage composition as partly circular, since FD includes ViT-L CLS.
- Also compute and report the §7 orphan-energy trigger from contrib.npy. The proxy puts it near 0, but it is registered and was never computed.
- Measured cost: about 0.3-0.4 GB per shard and about 15-25 core-hours (estimate).
7. Step 3: first free GPU-1 slot. Honest budget and dates:
- molmo2's 4,894 missing control crops first (about 0.9 h; only 105 of 4,999 are captioned), then the rest of the 48,130 remainder (about 8.5 h).
- Then an out-of-pool random-dictionary crop arm from lattice8_vitl_m32768_k64_s0_random: about 9-14 card-h, plus about 4 h of frame extraction and an identity check.
- No result that needs both captioners arrives before about 24-25 Sep unless AIM seeds 1-2 are preempted (estimate).
8. Step 4: only this may be called a 'validated name'. Rebuild Amendment 4 (s37e) from the repos-40 journals and register a repaired version:
- The test: does the word predict where the atom fires, held out by 5-km block and by capture sequence? The word comes from crop terms via D3 coverage attribution, and optionally from the channel-B AUC as a second read.
- The bar is a random dictionary matched on size and cluster.
- Fix its censored-support cell, which excludes 89.1% of the core.
- State in advance that zero validated names is a possible outcome.
9. Step 5: SAM, repaired and whole-frame, at the scale you rule on.
- Rebuild s40b: encode each frame once (get_image_embeddings, modeling_sam3_tracker.py:834), batch the prompts, stream one shard at a time, and prompt per seed or with star grouping instead of the transitive union-find.
- Fix :248, the hard-coded 2,071 at :274 (the core is 3,348), the truncation of the pilot draw, and controls drawn from frames with no pixels.
- Write per-shard parquet on ext4, and re-certify the SAM battery (its sha changes).
- Run the pilot as a characterisation: mask-vs-footprint IoU by atom class, instances, and timings. Then run the whole-frame pass on the fit sample or the 100k scene sample (about 6-12 GPU-h estimated with cached encoder output). Do not make this conditional on square crops failing.
- Beside it, run a paired element-vs-context test on the same regions: square crop, footprint mask, SAM mask of the atom's own component, and context only. Draw regions by activation quantile, not top mass, and render controls the same way. Cost about 10-18 card-h. It informs your decision on the roughly 97 card-h masked-crop caption lane; it is not an automatic gate.
10. Step 6: rulings for Tuesday 2026-09-22, alongside FUTURE_WORK §0c.
- Scope of the corpus record, on corrected numbers: about 520 single-card hours, not 55 h; about 295-452 GB with a compact record, 877 GB as stored, not the 33 GB you were told.
- SAM's weight and scale.
- D4: measured terms as SAM 3 concept queries, in their registered form. That form is an agreement statistic only, never a seed, filter or name (prereg:100), unless you widen it.
- Exemplar mode: the processor inserts a hidden text string 'visual' (processing_sam3.py:288-289).
- Queue order relative to the roughly 80 h scene backfill that feeds the region profiles.
- Which naming product you want.
11. Step 7: documentation, via the pipeline session.
- RESULTS §8c still shows the 40-epoch channel A (14/32,685). The converged run is 20/32,727, all 'sky', with 126/510 poles.
- Prereg §3.12 says at least 5% of atoms diverge between encoder and decoder. Measured: 25.5% of all atoms and 83% of the core.
- The Matryoshka prefixes in region_sae_prereg.md:29 do not match the trainer (sae.py:126-132).
- FUTURE_WORK.md:29 and :40 contradict each other on the SAM 3 text arm.
- Find source files for the A-vs-B semantic-shuffle figures, which were not found in the docs, before citing them.
- Copy the scratchpad evidence scripts into the repo; a reboot wipes /tmp.

## Keep

- The certified native pass on /media/jubooz/EXTERNAL_3/v2_native_seeds/fit (seeds.npz 10.5 GB, contrib.npy 50.0 GB, labels33.npz 1.30 GB), plus tau.parquet and the seed-derivation rule. It is the only 33x33 scene data, and nothing consumes it yet.
- SAM 3 point/box mode through Sam3TrackerModel. It has no text path (checked), so it is clean under no-prompts. Its role becomes boundaries and instances, not the naming route.
- The square-crop store (319,876 crops; gemma4 complete; molmo2 271,746). Finish molmo2, controls first.
- Channel B as a ranking only. Treat its F26 'validated' file as void everywhere.
- The random dictionary lattice8_vitl_m32768_k64_s0_random as the bar for every naming statistic (the F20 lesson).
- The idea behind Amendment 4: held-out folds by place and capture, a matched random dictionary, and zero stated in advance as a possible outcome.
- The term-tier result (pole terms are a strict word-subset of atom terms 6,618 times, against 16 the other way) and your 'close enough' framing. Define any semantic match before looking at the data, with an atom-shuffle null.
- Staged sampling, and the rule that the corpus pass needs your go.

## Stop or hold

- seq-gpu1 [3b] starting _run_native_seeds.sh by itself (_run_seq_gpu1.sh:42-47). It would hit the out-of-memory path and the :248 crash, outside the memory-gated queue, while the AIM and V-JEPA2 fits are live.
- s37c terms (_run_region_crop_captions.sh:44-45) and s37d ([3]) as coded. They read the withdrawn file (s37c:199, s37d:126), use a prevalence-biased two-sided maxT (s37c:78) and build dense matrices outside the gate. The molmo2 captioning itself continues.
- The stage-A masked-crop caption lane (top 100 by mass, about 97 card-h). It stays held until the paired test exists and you decide.
- Quoting any named-count or 'validated / two-witness' figure as naming evidence. That includes this assessment's own proxies: 91%, about 590 names, 266 vs 4, 92.5% vs 58.3%. They depend on extractor and filter by up to 3x, their nulls are unmatched, or the gemma4 data had already been looked at.
- Using the stored labels33 top-1 map as a scene map or a source of SAM prompts.
- Any corpus-pass go on the 33 GB or 55 h figures.
- D4 (text queries), D2 (masks first, which reverses your 2026-09-17 ruling) and exemplar mode (hidden 'visual' text) until you rule on them.
- Amendment 4 as written, used as a gate in front of names. Its censored cell drops 89.1% of the core.
- Re-running channel A with a0=n_ON for the core. The core's median ON set is 7,390 frames, so the prior is not the cause.

## Decisions for the user

- Corpus 33x33 record. Options: a compact seed record plus a label map as a background lane (about 520 single-card hours unless the CPU work is parallelised; about 295-452 GB estimated, or about 108 GB for the label map alone), a larger stratified sample, or the fit sample only. Trade-off: full coverage against days of card time and most of a free drive.
- SAM's weight. Options: a repaired whole-frame pass over the fit sample or the 100k scene sample as a characterisation (about 6-12 GPU-h estimated), or a small pilot only. Trade-off: pixel boundaries and instances for scene structure against GPU time taken from the backfill.
- The masked-crop caption lane (about 97 card-h) after the paired element-vs-context test. Trade-off: possibly sharper names for compact atoms against grey-filled crops that captioners handle poorly, plus a large caption bill.
- Whether a context-keeping crop rendering (dimmed or blurred background) may be registered. Trade-off: captioners keep the context they need to recognise things, against an instrument change you must approve.
- D4: may measured terms, verbatim, be SAM 3 concept queries, and in which role? Options: the registered agreement statistic only, or a witness in certification. Trade-off: the one validation family with a published record of beating random directions, against 'a label list is a prompt' (DECISIONS 2026-09-17 10:00). Channel B already wraps the same terms in 80 CLIP templates, so the ruling covers both.
- Exemplar mode for multiple instances. Trade-off: prompt-free instance retrieval, except that the library inserts a fixed 'visual' text string.
- The naming product. Options: descriptive terms of each atom's top crops, placed in matched null bands (arrives soon), or validated atom names from the held-out test, where zero is a possible outcome. Trade-off: speed and coverage against a defensible claim.
- Queue order. The naming and SAM work (about 33-74 card-h estimated, plus about 6-12 h of SAM) can run before or after the roughly 80 h scene backfill that feeds the region profiles. Trade-off: earlier names against a later core deliverable.

## Cheapest test before spending

An element-vs-context dose-response test on data already on disk. CPU only, through _gated_run.sh, reading one shard at a time.
1. For about 300 core atoms, choose each atom's top crop term on one capture half using the gemma4 A5 terms.
2. On the other half, check whether that term's presence rises with the atom's bar-normalised native coverage inside its own crop window. Split coverage into terciles, rebuilt from contrib.npy. The fit-frame crop mapping is verified (frame_row = fit_idx).
3. Compare against decoy terms taken from other atoms, matched on prevalence, and tested on the same crops.

Because the crop set is held fixed, crop-set coherence cannot drive the result, and that coherence confound is what sank every count so far.

How to read it:
- Names rise with coverage and beat the decoys: the square crops already carry element words, and a SAM caption lane adds little for naming.
- Names are flat: they describe context. That tells you where masks could help, or that the atom is not an element.

Measured inputs support the design: an atom covers a median 40.8% of its own window (p10 0.087, p90 0.877) but is the c/tau top-1 atom on only about 6.4% of it. Estimated cost: a few CPU-hours, under 2 GB per worker. Caveat: the stored contributions deviate from the codes (home_norm_dev_p99 median 0.508).

## Confidence and caveats

High confidence on the code defects and the queue hazard. Several agents verified them independently, and I re-read the load-bearing lines today:
- s37c:78 uses np.abs(z_null).max(1).
- s37c:199 and s37d:126 read atom_terms_channel_b_validation.parquet (2026-09-20 07:03).
- In _run_seq_gpu1.sh, [2] runs s37c, [3] runs s37d and [3b] runs the SAM lane, all automatically after the AIM unit ends.
- At 13:46 seq-gpu1 was at [1], AIM seed 0 was at epoch 55 (gain 0.00097) with seeds 1-2 to follow, and 47 GB of RAM was available.

Moderate to low confidence on every naming rate:
- They come from small pilots in the /tmp scratchpad (80-300 atoms, one captioner family, 100-200 permutations).
- They swing up to 3x with the extractor and the max-df filter.
- They used gemma4 data that has now been looked at.
- The coherence-confound result (Mann-Whitney p = 0.68) comes from one pilot file with 80 atoms per arm.

Estimates, not measurements:
- SAM 3 costs are FLOP-based (±2x). SAM 3 has never run on a real photograph here.
- Storage and corpus-time projections extrapolate from measured fit-sample densities and rates.
- The GPU calendar extrapolates from the AIM fit's increment of about 2 h per 5 epochs.

Unresolved:
- The specificity count: repos-40 reported 3,027 with an unmatched control; a matched rerun gives 6,999.
- The A-vs-B semantic-shuffle figures (0.1216, z +0.8) were not found in the repo docs.
- The molmo2 count differs between CAMPAIGN_STATUS (271,978) and the jsonl scan (271,746).
- D3's coverage-ridge attribution is untested and may smear across atoms that fire together.

Scratchpad evidence (for example judge1_pilot_maxdf.py, judge3_null_check.py and the d3_* probes) lives under /tmp/claude-652631/-home-jubooz-landscape-signatures/d37f0411-181c-448e-af5c-41e4ba2a091e/scratchpad and is lost on reboot.
