# Independent context and capture evidence for every region atom

Registered 2026-09-23 following the user's clarification that noisy DINO.txt rankings are
not a sufficient landscape signal and STL should supply the external anchor. This companion
uses no language predictor or word-based atom selection. All 32,768 atoms and all decoded
corpus frames enter. It supplies graded corroborating evidence, not semantic admission.

1. Count binary frame presence of every atom by source × STL category × spatial fold.
   Presence means at least one positive activation in a valid region; original patch decode
   failures and invalid/nonfinite norms are excluded. Include unknown STL and lake in the
   accounting, but evaluate landscape-type comparisons on types 1–38. Three folds are a
   fixed hash of the native adaptive-place ID; fit on folds 0/1 and evaluate on fold 2.
   These folds are place-disjoint, not geographically separated spatial blocks; nearby
   places may share landscape. Do not claim independence from spatial autocorrelation.
2. Compare held-out Brier loss for source-only and source+STL firing-rate predictors. Also
   compare STL-only and STL+source. Group rates have 20-observation shrinkage toward the
   corresponding training baseline. Only train/test-supported categories contribute.
   Report both fractional improvements, raw losses and support. A source-conditioned STL
   gain is evidence of context association; the reverse gain measures remaining capture
   dependence. Neither is a causal decomposition: geography and acquisition can covary.
3. Test STL-profile transfer into each omitted source: equal-source training means of STL
   rates (and source baselines), with the same shrinkage, then evaluate spatial fold 2 of
   the omitted source. Report all sources, supported counts and the equal-source mean.
   These are descriptive held-out effects, not permutation-calibrated p-values.
4. Select one decoded frame per adaptive place × source by minimum seeded SplitMix hash,
   independently of STL or atom activity. Keep full, untruncated binary atom presence for
   these frames. For each source pair and each spatial fold, compare the same atom's firing
   correlation at shared places against a different-place comparison matched on STL and
   source pair. The matched comparison uses a fixed random circular permutation within
   type, no fixed points; require both frames to share a known landscape type and at least
   two places in that stratum. Report pairs only with >=50 places; each atom needs >=5
   positive and >=5 negative observations on each side. Keep unsupported entries missing.
   The matched difference is a descriptive baseline, not a p-value. Publish each source
   pair/fold and median differences across supported source pairs per fold. Cell widths
   vary; these are observations of comparable places, not verified same-view repeat photos.

Ubiquitous landscape features, features within STL types, rare features and mixed atoms
remain eligible regardless of these scores. Capture apparatus can itself recur by place;
STL may covary with capture. Consequently none of the columns is a stand-alone landscape
classifier. Photographic localization remains necessary. Scene links and cross-backbone
agreement are additional corroboration, not a semantic veto. Preserve separate capture,
appearance and visible-landscape assessments. The supervised photographic screen is a
separate, first-generation instrument and must not be reported as certified meanings for
the whole dictionary.

Freeze canonical code/metadata/dictionary identities, preserve int64 place IDs, and write
atomic resumable 32-shard batches under the shared RAM gate. No dense frame/frame or
atom/atom products. Known-answer battery: dense presence oracle including repeated regional
firings, decoded-missing bias, invalid norms, source/type/fold accounting, chunk invariance,
STL-invariant reference selection, spatial fold separation, matched-pair derangement,
binary correlation oracle, constant/rare missingness, source-only synthetic null for STL
gain, recoverable STL synthetic alternative, and explicit input/output drift refusal.
