# Amendment 1 to the per-atom landscape-evidence synthesis: the screen-fixedness (F) input rule

Registered 2026-09-24 00:02 by the pipeline session, before the amended rule was run on real data and before any tier outcome
with the F arm had been read. Amends one input rule of `atom_landscape_evidence_synthesis_prereg.md` (§Per-atom quantities,
**F**; the L5 / K1 points are unchanged in form). The stage-2 index gains an identity guard. Everything else stands.

## What was found (from the finished scan `screen_fixedness/atoms.parquet`, 2026-09-23 23:58, marginal distributions only)

The registered rule took `screen_fixed_excess` from the heading-change ≥ 30° stratum when that stratum had ≥ 100 pairs and
otherwise from the all-pairs stratum. The two strata have different baselines: over consecutive frames about one second and
13 m apart with < 10° of heading change, the peak cell persists for nearly every atom (median real same-peak rate 0.587 over
the dictionary, shuffled null ≈ 0), because scene content itself persists over such a step; after a turn of ≥ 30° the median
real rate is 0.217. Mixing the two populations under one median / quartile cut makes the stratum, not the fixedness, decide
the point: 10,602 atoms qualified for the ≥ 30° stratum and 9,823 of them fell below the pooled median (the L5 point), while
7,702 of the 7,862 atoms at or above the pooled upper quartile (the K1 point) were all-pairs fallbacks. That is a support
artifact, and it was visible from the marginals before the final generation ran; the final generation with the registered
rule was stopped at 00:00 before it completed (no tier under it was read). The all-pairs stratum is not an informative
measure of fixedness at all, for the reason the scan's registration already states (persisting scene content raises real
over null in small-turn pairs).

## Amended rule

- `screen_fixed_excess` = real − shuffled-null same-peak rate pooled over the two turning strata `head_10_30` and `head_ge30`
  (pair-count-weighted; an 8 × 8 grid over a street-level field of view makes one cell roughly 11–15°, so a turn of ≥ 10°
  moves world content by about a cell or more while an element fixed to the screen stays put), **defined only when the pooled
  pair count is ≥ 50**; `screen_fixed_stratum = "head_ge10"`. Below 50 pairs the quantity is undefined (NaN), the atom takes
  no L5 and no K1 point, and carries the badge `screen-fixedness unmeasured`. `screen_cosine_excess` follows the same pooling.
- Reported beside it, never used by a rule: `screen_fixed_excess_ge30` (the ≥ 30° stratum alone, defined at ≥ 100 pairs) and
  `screen_fixed_excess_analytic` (real minus the analytic independent-peak null over the same pooled pairs), `screen_fixed_pairs`.
- Standings, the median cut for L5 and the upper-quartile cut for K1 are taken among assessable atoms with a defined value,
  as registered. The floor of 50 pairs gives a defined value for 29,927 of 32,768 atoms (91 %; at 100 pairs it would be
  22,551, 69 %); a binomial standard error of about 0.065 at 50 pairs sits below the interquartile spread of the pooled excess.
- The registered rule remains runnable as a comparison generation (`synthesize --f-rule registered --out …/evidence_synthesis_registered_F_rule`);
  its tier table is kept beside the final one and the disagreement between the two is reported in RESULTS §3l. Only the amended
  rule's generation is the final one in `evidence_synthesis/`.

## Stage-2 identity guard

Each `corpus/<stem>.done.json` and `corpus/complete.json` records the sha-256 of the `atoms.parquet` it was computed from; a
part is skipped only when that identity matches the current table, otherwise it is recomputed (the F17 rule: cached artifacts
carry their input identity).

## Battery additions (certified before the real run)

(k) an atom with fewer than 50 pooled turning pairs and a high all-pairs rate → F undefined, no L5 / K1 point, badge set, other
points unchanged; (l) the registered comparison rule reproduces the old assignment on the planted table; (m) a stage-2 part
written for a different `atoms.parquet` identity is recomputed, one with the same identity is skipped. The certificate carries
the code sha, the registration sha-256 and this amendment's sha-256.
