# Common caption control diagnostic

Use the pinned common-panel scores and payload-corrected captions. On saved folds
2/3 only, measure weighted point-biserial correlations of each axis score with
literal term presence. Keep caption models separate. Missing captions are missing,
never negative labels; empty term records (including unsupported structured responses)
are excluded rather than interpreted as negative. Duplicate model/UID rows are refused. These are retrospective
descriptions, not independent validation of the historical axis discovery.

Freeze terms before reading associations: dashboard, windshield, wiper, glare, blur,
blurry, tunnel, fog, night, snow, forest, tree, rock, building, field, water. These are
diagnostic probes, not an exhaustive vocabulary or ground truth. Snow and fog are
appearance; tunnel is scene content but may lack an exposed landscape; roads and
vehicles are not automatically excluded. Caption absence does not prove absence.

Report ordinary and source-centered weighted correlations. For the latter, subtract
source-specific weighted means from both score and term indicator, then calculate
correlation over residuals. This controls source mean differences only, not place,
season, creator or within-source capture effects. Require at least 30 positive and
30 negative captions overall to report coefficients; retain counts for unsupported
terms. A constant residual has undefined correlation. No hypothesis tests, purity
scores or fitted admission thresholds. Compare identical rows across filter arms.

Include all stored F3/FD columns with their original zero-based IDs and explicit
historical status caveat; they are not all accepted axes. ViT-L uses fixed full-
reconstruction K16 orientation. Implementation checks cover direct weighted moments,
source-mean removal, constants and missingness. Verify input receipt hashes and
save outputs in a separate generation. Successful execution does not certify names.
