# Biel joint visual / geographic field (generation 2026-10-21)

**Status: registered engineering recipe; implemented and certified on synthetic known answers, failure injection and bounded real-row
checks; the production run is NOT launched and NOT authorised.** Requested by the user on 2026-10-21 ("Please give Claude the engineering
task, review its work and suggest changes and improvements once it finishes, andd do that until it is ready for launch.") through the
contract `v2/biel_joint_field_engineering_plan_20261021.md` (sha256 f0489b9b...) and the handoff
`v2_data/biel_joint_field_engineering_20261021/task_prompt.txt` (sha256 e50220e2...). Configuration `config/biel_field_jf_recipe_20261021.json`;
code `graph_pipeline/attention_lane/biel_field_jf/` and `scripts/biel_field_jf/`; workflow root `v2_data/biel_joint_field_engineering_20261021/`
(design receipt, design report and its revision 2 after independent review r2, reviews acknowledged in `review_r1_ack.json` and
`review_r2_ack.json`, generations under `generations/rN/`). The accepted shared / campaign production (arm A) is read, never changed: its final
bundle is verified by digest before anything is reused.

## 1. Question

Does an explicit recurring geographic-contrast objective (arm B), and then a compact visual adapter trained jointly with the geographic field
(arm C), represent recurring differences between places in observed Biel better than the accepted shared / campaign field (arm A), without
losing photograph prediction? Within the 15 km Biel frame, on the five reused campaign-disjoint development folds; the sealed outer test is
never read. The 37 to 47 % predicted / observed contrast ratio of arm A is reported, never a target.

## 2. Arms and what each step compares

| arm | output layer (atom embeddings) | objective | the step from the previous arm |
|---|---|---|---|
| A | free (accepted field) | pointwise energy score + neighbourhood term + prior | authenticated reuse |
| B | free | A + recurring pair term at the selected weight | the objective (matched representation) |
| C_b | fixed band-PCA embeddings, factorised layer | B | the fixed band-derived embedding constraint: logits confined to span(E); a constrained output space, not an equivalent model or a rotation |
| C_f | fixed latents of the pretrained adapter (frozen) | B | the frozen pretrained representation as constructed: finer retained cells, encoder family and reconstruction pretraining together (no input-only claim) |
| C | the same adapter, trained jointly | B + reconstruction | joint training (matched: same inputs, encoder, initialisation, objective) |
| C_free, C_weak | as C, residual-free / 8 x weaker prior | as C | sensitivity siblings of the exported descriptive field |

## 3. Objective

Pointwise energy score over the fold's 4,096 real atoms (own-campaign masking, campaign-capped weights), the r3 neighbourhood term (lam 1),
the calibrated two-level prior (proximal step), unchanged from arm A. B adds the recurring pair term over fit photographs of different
campaign units in 10 separation bins (0 to 3,200 m and beyond; equal bin weights): each photograph's law is the campaign-MARGINAL
(unseen-campaign) mixture over its provider's other fit campaigns (own and partner excluded), so own codes, which can encode where a campaign
was, never enter; mu_ij = pibar_i' D pibar_j, estimated without bias by two independent campaign draws per photograph in the product form
(delta - mu1)(delta - mu2). Weight: lam_c(rho) = rho x the fit-only gradient-norm base rate, rho in {0.1, 0.3, 1, 3}; per protocol every
grid weight is fitted and rho* is chosen on the STOP campaigns only (admissible: best-epoch stop energy score <= arm A's + 0.002, arm A
re-scored and authenticated within 1e-4; rho* = the admissible weight with the lowest stop-pair score; ties to the smaller weight; none
admissible: the smallest weight, flagged). Every arm stops on arm A's rule (stop-campaign energy score); C adds beta x the reconstruction
fractions and passes the field's gradient to the adapter scaled by gamma = 0.1. Derivations and synthetic evidence: design report
sections 5 and 14.

## 4. Adapter (C_f, C)

Input: the 64 row-seeded exterior cells per photograph (unit DINO.txt-aligned 1,024-d vectors at their image positions, from the verified
teacher bundle via the derived int8 cell store) and the 42-d relation profile; nonlinear content / position fusion per token, two
transformer layers, attention pooling, a 256-d latent on a sphere of fixed radius 16 (the scale cannot shrink); decoders for bands, image,
relations and position-conditioned cells, each scored against FIXED targets as a fraction of its fit-row constant baseline. Pretraining per
fold on fit rows (stop rows for early stopping); C starts from it. Words stay inherited DINO.txt associations of measured cells.

## 5. Evaluation, tolerances and readings

Per fold on the scored campaigns: pointwise panels (E1), held-out photograph pairs of different and of the same unit (E2, E2s), recurring
node-pair contrasts at 50, 200 and 800 m (E3), area continuity (E4), in-sample description (E5), representation diagnostics for the C family
(E7: effective rank and relative spread, input sensitivity, reconstruction, an independent arrangement target, decoder amplification,
campaign-identity probe). Tolerances: T1 pooled pair score B_pp - A_pp upper bound < 0; T2 pointwise bands <= +0.002 and image / relations
within max(0.25 x |A_pp - r3|, 0.001); T3 pooled node-pair squared-error difference upper bound < 0; T4 Spearman ordering not worse by
more than 0.05 at every radius; R1 to R4 for C against C_f. Readings (review r2): pair prediction (T1, T2) and recurring-contrast fidelity
(T3 certified, T4) are separate statements; "the objective improves recurring geographic contrast" needs both; positive trainable
statements also need R1 to R4 explicitly true from finite measurements of both arms in every pooled fold. Unsupported, withheld or
uncalibrated endpoints fail closed and are named.

## 6. Uncertainty

Rows: 500 m block x campaign-unit product weights. Photograph pairs: dyadic block x unit, one namespace per factor. Per-fold node pairs:
node + dominant unit (certified, conservative). Pooled T3: 2 km blocks of both node centres + dominant units, physical across radii and
folds, certified end to end on overlapping-window worlds (`design/r2_closure/pooled_t3_calibration.json`); without that certification the
pooled interval is labelled uncalibrated. Ratios only with a positive, stable denominator. Every interval is conditional on the fitted
models; the reused folds are development comparisons.

## 7. Execution

Two lanes (4090: folds 0, 1, 3; 5090: folds 2, 4, the descriptive protocol, export, examples) under one persisted 24 h deadline; card stages
enter through the shared card locks with occupancy and host-memory admission and never pre-empt another lane; CPU stages under memory caps;
the launch wrapper refuses without a recorded user authorisation. Not engineered here: a view-conditioned observation mechanism (absolute
headings exist for 140,386 Apple and 393 Mapillary rows only), full-backbone tuning, paired text, a confirmatory untouched test.
