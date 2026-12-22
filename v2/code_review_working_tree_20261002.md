# Code review of the uncommitted working tree: findings handed to the owning lanes

**2026-10-02 · REVIEW OUTPUT, NOT ACTED ON.** The user ran `/code-review` at about 14:24 in the multilevel-axes session; it
finished at about 15:25. It reviewed `git diff HEAD` (27 tracked code files, plus docs and webapp hunks). The multilevel
package `graph_pipeline/explanatory_axes/` is untracked and was therefore outside its scope. None of the findings concerns
the multilevel-axes lane (`mlaxes_20261002`), and that session changed none of the files below (lane ownership); the
findings are recorded here verbatim for the sessions that own those lanes. They were verified by the review's own
verifier agents, not re-verified by the multilevel session. Nothing here is a ruling or an accepted result.

## Review output (verbatim)

Scope: this branch has no upstream, and `main...HEAD` covers 401 commits and 1,224 files. HEAD itself is a 3-line docs commit. I therefore reviewed the uncommitted working-tree diff (`git diff HEAD`, 27 code files), plus the docs and webapp hunks for convention rules.

I ran ten finder angles, then one verifier per deduplicated candidate, then a gap sweep. Seventeen correctness findings survived verification, and the 15 most severe are below.

- **Refuted, not listed:** meta-less Leiden partitions (none exist on disk), the reproject_fix circuit-breaker trip (`None` is a random refusal there, never a cluster), the s30 preprocess-identity gap (not reachable from any driver), and the webapp verdict-split change (it still yields `continuum-leaning`).
- **Survived but cut by the cap:** the s30 two-lane completion race (plausible, needs a stalled lane) and the unguarded `json.loads` in `read_caption_classes` (the cache build fails first).
- **Confirmed convention issues, also cut because correctness findings outrank them:**
  - `CLAUDE.md` says the audit covers F1–F30, but it runs to F52, has two `## F40` headings and no F49.
  - `RESULTS.md` keeps superseded numbers marked void in the body instead of moving them to its voided-results section.
  - `FUTURE_WORK.md` lists experiment 2 as not implemented, while the same diff records it as built and run.
- **Confirmed cleanup, also cut:** the S37C-9 union gates test a copy of the union code (`_mini_prep`), not `prepare()`, and `s37d cmd_run` is covered by no battery arm.

```json
[
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s40_native_seeds.py",
    "line": 451,
    "summary": "G3 now gates an algebraic identity that cannot fail (P_OP[r] @ contributions_region_norm vs the same frame's pre[r,a]). The seeds, labels33 and contrib are built from the home-norm map `c` (line 440), whose deviation is no longer gated anywhere (gate at line 496).",
    "failure_scenario": "P_OP rows sum to 1 and both sides use the same x_tok and n_r, so identity_dev is about 1e-7 for any data. A deliberately wrong map gives the same value, while the registered cos statistic drops to about 0.02. The certified run (outputs_v2_vitl/native_seeds/certification.json) passed G3 at 9.3e-07 with home_norm_dev_p99 median 0.51 and max 0.92, and NATIVE_SEEDS_FIT_CERTIFIED.marker was written. The unchanged prereg (v2/native_decomposition_seeds_prereg.md:163) still defines G3 as the home-normalised map vs the stored pre-activation, cos >= 0.999 per frame. No amendment is recorded in DECISIONS."
  },
  {
    "file": "/home/jubooz/landscape_signatures/scripts/one_off/_run_region_crop_captions.sh",
    "line": 56,
    "summary": "Stage [5a] reuses discard candidates computed while molmo2 was provisional. s37c load_approval (s37c_region_crop_terms.py:536) checks only candidates_sha1 and never reads `provisional`, so stale candidates flow silently into the final registered run.",
    "failure_scenario": "terms/discard/discard_candidates_meta.json (2026-09-21) has molmo2 provisional=True with 105 of 4,999 controls captioned. After molmo2 completes and HOLD is released, [5a] skips because the parquet exists and the user approves the DRAFT, which carries the same sha. final_run_refusals checks only current caption coverage, so the run applies molmo2 discards drawn from about 2% of the controls. A scratch approval built from the on-disk DRAFT was accepted with 55 molmo2 discards. Terms that full coverage would propose cannot be added either: s37c:554 refuses non-candidates."
  },
  {
    "file": "/home/jubooz/landscape_signatures/scripts/one_off/_run_targeted_captions.sh",
    "line": 35,
    "summary": "post() now returns early when CAPTION_NOTIFY=0. die() (line 36) sends its ABORTED alert through post(), so muting progress notices also mutes failure alerts.",
    "failure_scenario": "_run_release_captions_p1.sh:6, _p2_chain.sh:32, _p2_subset.sh:33, _run_release_extract_repair.sh:33 and _run_exterior_v1_caption_chain.sh:4 export CAPTION_NOTIFY=0 and call this driver. Their ERR traps only log, and the p2 and repair drivers print 'done' even after a failed lane. A select, extract, identity-check or 'lane did not complete' failure in a release caption run now sends no push. At HEAD, die() always posted to WEBHOOK_URL."
  },
  {
    "file": "/home/jubooz/landscape_signatures/scripts/one_off/_run_region_crop_captions.sh",
    "line": 52,
    "summary": "Stage [5] exits 0 when HOLD_S37C_TERMS exists (line 52) or the approval yaml is missing (line 58). The caller _run_region_captions_conv.sh treats that as success, logs DONE and runs s37d outside the gated queue.",
    "failure_scenario": "HOLD_S37C_TERMS exists now. conv:24 continues, conv:26 runs s37d (it refuses: no s37c marker, 's37d rc!=0'), and conv:31 logs '=== CAPTION BACKFILL ... DONE ===' and exits 0 with no terms or precision produced. At HEAD the same state hit `|| die \"terms\"`, so the driver aborted with exit 1. When [5] does complete, s37d has already run gated at [5f] (line 65). conv:26 then reruns it in full outside _gated_run.sh, overwriting name_precision.parquet and its marker."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s08_medoids.py",
    "line": 138,
    "summary": "Medoid and UMAP outputs (cluster_medoids_res{r}.parquet, umap_sample_{n}k.parquet) are keyed by neither reduction tag nor k, and are skipped whenever the file exists (s08:138, s10:160). The diff's per-tag REF_K (s08:234, s10:143) makes that skip newly reachable for a second atom-token tag.",
    "failure_scenario": "outputs_v2_vitl_maskaware_regionmean_geometry already holds medoids and UMAP samples from the sketch2048_atomtoken_exact k50 run. A REFERENCE_ONLY step 8/10 for another *_atomtoken_exact tag in that directory now finds its k50 labels, logs '[CHECKPOINT] exists' and exits rc 0. s14 then joins the old tag's medoids onto the new tag's clusters (s14_final_assembly.py:546-550) with no error."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s04_faiss_knn.py",
    "line": 256,
    "summary": "_search_knn_checkpointed never deletes its progress receipt after renaming the partials to the finals (line 282). Resume consistency is enforced only by bare asserts (lines 256-257), so the documented rebuild path dead-ends.",
    "failure_scenario": "knn_progress_k100_native127.json (next_row == n) is on disk now. If the input mmap changes, the user follows the fingerprint error and deletes the finals, then the rerun dies with a messageless AssertionError: at 256 if the fingerprint changed, at 257 if it did not, because the partials were already renamed. A crash between the two os.replace calls at 282 ends the same way. All three cases were reproduced on a toy index. The tag cannot be recomputed until someone finds and deletes the receipt by hand. The sharded path deletes its scratch (lines 587-589)."
  },
  {
    "file": "/home/jubooz/landscape_signatures/scripts/one_off/_run_region_crop_captions.sh",
    "line": 61,
    "summary": "[5d] skips `s37c band` whenever band_meta.json exists. `s37c run` accepts a band only when its code, vocabulary, approval and random-set shas all match (band_status 803-832), so a stale band is never rebuilt and the driver dies at 'terms' on every rerun. The driver also has no battery stage.",
    "failure_scenario": "After the band is built, any of these changes triggers it: an edit to the approval yaml, a cache rebuild (_run_targeted_captions.sh:100-103 rebuilds the cache when a family lands late), or an edit to any CODE_FILES. Each rerun then skips [5c]/[5d], pays the gated prepare(), and fails final_run_refusals with 'band invalid: approval sha' (or vocabulary/code sha), then `die \"terms\"`. Nothing in the repo deletes stale band output or runs either battery, so the first code change after the 09-21 battery also kills [5d] with 'battery not passed for this code sha'."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s37c_region_crop_terms.py",
    "line": 119,
    "summary": "The modified tracked s37c imports at module level, and hashes into code_sha via CODE_FILES (line 141), two files git does not track: s37c_discard_candidates.py and s37c_random_band.py. The tracked _run_local_axes.sh:12 likewise calls the untracked scripts/one_off/local_axes_pass.py.",
    "failure_scenario": "All three show as '??' and none is gitignored. Committing only the tracked changes (`git commit -a`) gives a tree where importing s37c, and s37d through it, raises ModuleNotFoundError at line 119; this was reproduced from a git-archive tree. The stage-[5] driver and _run_local_axes.sh would call missing files, and the battery and marker code_sha pins could not be reproduced from the commit."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s08_medoids.py",
    "line": 234,
    "summary": "After config.py:352-358 sets REF_K=50 for *_atomtoken_exact tags, steps choose the reference k under different conditions. knn_k_values() and leiden_parallel use reference_only() or lean_comparison(); s05_graph.py:748 uses lean_comparison() only; the new s08:234 and s10:143 use reference_only() only.",
    "failure_scenario": "Under REFERENCE_ONLY=1, `run_pipeline.py --start 5` (s05 without --k) loads neighbors_k100_<tag>.npy, which does not exist (FileNotFoundError); the drivers work around this by passing --k 50 by hand. Under LEAN_COMPARISON=1, s05/s06 build k=50, but s08 logs 'Labels not found' and writes no medoids, and s10 falls back to random sampling with no leiden columns. Both exit rc 0."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s07l_geometry_concordance.py",
    "line": 114,
    "summary": "The new _variant_dir fallback (also s07n_geodesics.py:253) builds BASE_DIR/out_subdir without config.milestone_suffix(). config.py says every v2 out_subdir built outside config MUST carry that suffix.",
    "failure_scenario": "all_variant_output_dirs() returns only existing milestone-suffixed dirs. Under V2_MILESTONE=M3 (still on the ladder), a peer or isolated arm with no _M3 dir now resolves to the unsuffixed M1 directory instead of exiting 'has no output dir on disk'; an import check confirmed vitl_v2 resolves to outputs_v2_vitl under M2. s07l and s07n then compare across milestones, and s07l writes its results into the M1 dir (out_dir = _variant_dir(args.variant_a)). No generation guard checks milestones."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s37c_region_crop_terms.py",
    "line": 577,
    "summary": "The rewrite dropped HEAD's restriction to extracted crops (`S = S[S.crop_id.isin(M.crop_id[M.extracted])]` from images_manifest.parquet). prepare() now uses every sample row, including crops that have no image.",
    "failure_scenario": "On the current store, 126 selected crops (26 of them controls) were never extracted and can never be captioned. The final-run coverage gate (lines 898-901) therefore uses nc=4,999 and requires 4,900 captioned controls out of 4,973 captionable, refusing at 4,874-4,899, which HEAD accepted. The atom-level n_crops, n_sequences, top_sequence_share, underpowered and reason columns, and test_units' own-sequence exclusion, all count image-less crops."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s37c_region_crop_terms.py",
    "line": 787,
    "summary": "run_units' finally block calls pool.close(); pool.join() after a worker exception, instead of terminate(). imap_unordered has already queued every task, so the failure surfaces only after all remaining units have run.",
    "failure_scenario": "A unit raises, for example RuntimeError('capture_mix_only: live columns differ') at line 736 or a numpy error. A copy of run_units with 4 workers and 40 tasks of 0.5 s, where task 0 raises, let the exception out after 5.0 s; with terminate() it took 0.01 s. A failed final atom run (line 945) or band run (line 855) therefore reports only after the whole run's compute has been spent."
  },
  {
    "file": "/home/jubooz/landscape_signatures/scripts/one_off/_run_local_axes.sh",
    "line": 12,
    "summary": "The registered s34 local-axis driver (pyflakes, then s34 battery, then derive rungs A B C on CPU) was overwritten in place with an unrelated GPU lane, while the tracked waiter and the prereg still name this file as the s34 driver.",
    "failure_scenario": "_local_axes_waiter.sh:28-30 still hands this script to the 16G gated queue as the s34 lane, and v2/local_axis_discovery_prereg.md:107 names it as the s34 driver. Re-arming the waiter, or reproducing s34, now runs `local_axes_pass.py battery` ungated on GPU 1, then nested 48G gated passes over outputs_v2_vitl_sparse_atom_gram_20260925. Both lanes write to the same local_axes.log, and no script in the repo now runs the s34 lint, battery and derive sequence."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s37c_region_crop_terms.py",
    "line": 2235,
    "summary": "The certification battery includes a wall-clock gate (main_test_s <= 1.0 s, measured with time.time() in a single-threaded subprocess). battery_ok() gates the final band (line 840) and final run (line 891), so whether unchanged code certifies depends on host load.",
    "failure_scenario": "The stored battery measured 0.464 s. After any CODE_FILES edit the battery must be rerun. If the CPU pool is saturated at that point (the project keeps all lanes busy), the probe can exceed 1 s, write pass:false, and block [5d]/[5e] with 'battery not passed for this code sha' even though no statistic changed. The same code can flip between PASS and FAIL across reruns."
  },
  {
    "file": "/home/jubooz/landscape_signatures/graph_pipeline/s40d_segment_vs_square.py",
    "line": 19,
    "summary": "The registered stage-7 consumer s40d still reads the pre-rewrite schema: union_n_validated, union_n_validated_strict, union_reproduced, two_witness(_terms), and name_precision rows with source == 'source2' (line 18). None of these are written any more.",
    "failure_scenario": "The rewritten s37c writes {f}_n_distinctive*, {f}_terms_reproduced_across_capture_halves and {f}_agrees_with_channel_b_ranking*, and s37d writes source values 'channel_b_ranking' and 'crop_terms_half*'. Once both stores carry REGION_CROP_TERMS_DONE.marker and name_precision.parquet, line 18 selects 0 rows and line 19 raises KeyError; this was reproduced with synthetic new-schema parquets. It is dormant today: the segment store is absent, and audit F30 lists it as 'not fixed (moot)'."
  }
]
```

## Late verifier report on the cut `s30` two-lane completion finding (arrived 15:30, verbatim)

PLAUSIBLE
- The mechanism is real: no code enforces which lane completes the store. `scripts/one_off/_run_molmo2_split_after_gemma4.sh:43` launches the second lane with `--reverse` and no `--limit`, so both lanes run `graph_pipeline/s30_serve_lane.py:261-268` (`if not a.limit:` footer + `open(done_path, "w")`). The DONE check at `:189-190` runs only at lane start, and "still owns the store's completion" (split script `:14`) is only a comment.
- Late appends are real but small: where the lanes meet, up to one chunk (≤64 duplicate records) lands after the first lane's footer and DONE.json, and the other lane then adds a second footer and rewrites DONE.json. `n_captions` (`:266`) counts records, so duplicates inflate it. This is cosmetic: its readers are `prepare_dino_axis_caption_cache.py:31` (only `> 0`) and `audit_existing_caption_evidence.py:52` (an equality assert pinned to the main campaign store's 55971).
- The stale cache does not occur under normal timing. After the driver's lane exits, `_run_targeted_captions.sh:92` does `kill -- -$SRV; sleep 20`, then `legc_corpus_extract.py` (`:106`) runs for minutes and reads molmo2 last. The 09-15 fd_atoms build took 07:07:57 to 07:14:35 (`v2_data/logs/targeted_captions.log:3073,3087`). A 64-uid chunk drains in about 30-50 s, so the late records, second footer and DONE rewrite all precede the cache write.
- What would confirm it: the surviving lane's last chunk outlasting 20 s plus the extraction time. A hung vLLM server would do it: requests time out at 300 s (`s30_serve_lane.py:92`), so 64 uids at 6 workers take about 55 min, and even the error records bump the arm file's mtime. The cache would then be older than the arm file, and a relaunch exits at `_run_targeted_captions.sh:38-39` before the rebuild check at `:101`. That logic is unchanged in the working tree; the only diff to this driver is the `post()` notify guard.
- The named consumer is off: s37c's check (`s37c_region_crop_terms.py:450-452`) defaults to the region_crops store (`:122`), while the only `--reverse` launcher hardcodes fd_atoms (split script `:18`). On fd_atoms the same mtime rule lives in `s38d_fd_name_sheet.py:380-399` and the `_run_fd_name_sheet_after_backfill.sh` waiter.
- It has not happened yet: the reverse lane never started (0 "lane (reverse)" lines in `v2_data/logs/targeted_captions_molmo2_gpu0.log`, which ends 09-24 03:35 still waiting for gemma4). The fd_atoms store currently has no DONE.json for either family, no terms cache and no marker; both jsonl files were last written 09-24 03:50. The hazard applies to a resumed backfill.
- Search coverage: my first unbounded grep for `--reverse` was stopped at its time limit. A bounded search of all tracked and untracked `.sh`/`.py` files outside `tools/` completed and confirms the split script is the only `--reverse` launcher of `s30_serve_lane.py`.
