"""Contract parameters, resolved readings, pending amendments and numerical settings (generation mlaxes_20261002).

Sources: "amendment" = v2/multilevel_axis_amendment_20261002.md (Codex, 2026-10-02; governs wherever documents conflict);
"spec" = v2/multilevel_axis_model_design_20261001.md (sha256 88df9fdc... at handoff); "review" =
v2/multilevel_axis_plan_review_20261002.md; "contract" = v2/multilevel_axis_implementation_20261002.md, whose reading
ledger (ids R01...) states each quoted sentence, the adopted reading and the alternative. Order: amendment > contract
(supersession table) > review > spec.

Three kinds of setting are kept apart:
  CONTRACT  scientific parameters of the specification, each with its section; they define estimands.
  READINGS  resolutions of under-determined text, by ledger id; they define estimands too.
  PENDING   the four corrections of the plan review. Their design is recorded (the amendment; AMENDED below) and kept
            apart from the certification of its implementation (amendment §7: "Do not clear a pending flag merely because
            this document exists"). A stage that needs an item refuses in production (AmendmentPending) until the item is
            certified (its implementation passed the amended checks of amendment §6 on CPU and on the target card).
            Only the smoke generation may run an uncertified implementation, behind --placeholder-amendments; its
            products are labelled uncertified.
  NUMERICS  engineering choices (batch sizes, devices, reserves, threads); they never change an estimand.
"""
from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GP = REPO / 'graph_pipeline'
OO = REPO / 'scripts/one_off'
PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
SPEC = REPO / 'v2/multilevel_axis_model_design_20261001.md'
SPEC_SHA256_AT_HANDOFF = '88df9fdc3602be0b8c7a0f4df78e0b5281c48fd51ba2b562e846842c99489944'
REVIEW = REPO / 'v2/multilevel_axis_plan_review_20261002.md'
CONTRACT_DOC = REPO / 'v2/multilevel_axis_implementation_20261002.md'
AMENDMENT = REPO / 'v2/multilevel_axis_amendment_20261002.md'     # Codex, 2026-10-02: governs where documents conflict
GEN_PRODUCTION = 'mlaxes_20261002'
GEN_SMOKE = 'mlaxes_smoke'
GEN_SMOKE_CARD = 'mlaxes_smoke_card'     # the same smoke, run on the target card as the first step of a GPU segment
NS = 'mlaxes_20261002'          # hash namespace; shared by the smoke so its assignments are those of production (R51)
LOGS = REPO / 'v2_data/logs'
GPU_LOCKS = REPO / 'v2_data/gpu_locks'

BASE = GP / 'outputs_v2_vitl_sparse_atom_gram_20260925'
DESIGN = BASE / 'field_location_neighborhood_atlas_20261001/multilevel_design'
INPUTS = dict(
    archive=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925'),       # layout.json, complete.json, indptr.npy,
    mask_dir=GP / 'outputs_v2_vitl_exterior_mask_v1_20260925',                     # primary_bits.npy (1 = retained), invalid_bits.npy
    dictionary=GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv',  # params.pt; codes/{stem}.global_index.npy
    manifest=GP / 'outputs_v2_vitl/manifest.parquet',
    census=GP / 'outputs/mapillary_offroad_census/census_enriched.parquet',
    panel_frames=DESIGN / 'retained_qualification/frames.parquet',                 # the 512-photograph development panel
    warm_start=DESIGN / 'content_configuration_pilot/confidence/production_sparse_atoms_content_r64.npz',
    working_baseline=DESIGN / 'continuation/working_baseline.json',
    contexts=BASE / 'local_axes/contexts',                                           # 483 registered contexts (local extensions)
    national_axes=BASE / 'token_scores_r1024',                                       # national token-weighted exact PCA (comparator)
    national_gram=Path('/media/jubooz/DISK_3/v2_sparse_atom_gram_20260925'),
    concept_atlas=BASE / 'concept_atlas', release_terms=BASE / 'release_terms', external_evidence=BASE / 'external_evidence',
    caption_views=REPO / 'v2_data/caption_campaign/targeted/exterior_v1_existing/views.parquet',
    cls_store=GP / 'outputs_v2_vitl/cls_gather',
    dictionary_reference=GP / 'outputs_v2_vitl_exterior_v1_primary/contract.json',   # records the params.pt sha256
)
# R50: other inspected photograph sets, listed (never forced to development): path and the column with exact original rows
OTHER_PANEL_SETS = {
    'concept_atlas': (BASE / 'concept_atlas/concept_photos.parquet', 'original_global_index'),
    'direction_atlas_r256': (BASE / 'direction_atlas/photos/selection.json', 'original_global_index'),
    'direction_atlas_r1024': (BASE / 'direction_atlas_r1024/photos/selection.json', 'original_global_index'),
    'field_location_atlas_20261001': (BASE / 'field_location_atlas_20261001/extraction_receipts.json',
                                      'original_global_index'),
    'field_location_neighborhood_atlas_20261001': (BASE / 'field_location_neighborhood_atlas_20261001/'
                                                   'extraction_receipts.json', 'original_global_index'),
}
INPUT_SHA256 = dict(warm_start='e0169467caa99f9f9642f95b7fa3a1dae9a185cc856fe46d6dde54f3d5d6c3d6')

D_ATOMS = 32768
CELLS = 64
GRID = (8, 8)                    # cell = 8*row + column; bit c of the little-endian uint64 mask = cell c, 1 = retained
ROWS = 16576564

# ---------------------------------------------------------------------------------------------------------------- CONTRACT
def P(value, source, note=''):
    return dict(value=value, source=source, note=note)

CONTRACT = {
    # §3 observation, identity, equal-capture weighting
    'population_weight': P('equal_capture', 'spec §3; DECISIONS 2026-10-01 (user)',
                           'A[h]=(1/P)Σ_p(1/|V_p|)Σ_i(1/|E_i|)Σ_c h_ic; w_ic=1/(P|V_p||E_i|); C[g]=(1/P)Σ_p(1/|V_p|)Σ_i g_i'),
    'kappa_numerator': P(64, 'spec §4.2', 'κ_i = 64/|E_i|; the actual maximum cell count, not 64 independent measurements'),
    'token_normalisation': P('l2', 'spec §3', 'nonzero usable codes divided by their L2 norm; no atom whitening'),
    'zero_code_tokens': P('excluded_from_E_recorded', 'spec §3', 'retained zero-code vectors give no directional observation'),
    # §4 representation and objective
    'atom_dim': P(D_ATOMS, 'spec §3/§4.1', 'all 32,768 coordinates; inactive atoms of an observed token are measured zeros'),
    'grid_edges': P(112, 'spec §4.2', 'horizontal/vertical adjacencies, no left-right wrap; edges at unsupported positions omitted'),
    'alpha_grid': P([0.0, 0.25, 0.5, 1.0], 'spec §7'),
    'lambda_a_grid': P([1e-4, 1e-3, 1e-2, 1e-1, 1.0], 'spec §7'),
    'lambda_q_grid': P([1e-4, 1e-3, 1e-2, 1e-1, 1.0], 'spec §7'),
    'lambda_B_grid': P([0.0, 1e-3, 1e-2, 1e-1], 'spec §7'),
    'lambda_f_grid': P([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0], 'spec §7'),
    'penalty_start': P(dict(lambda_a=1e-2, lambda_q=1e-2, lambda_B=1e-2), 'spec §7'),
    'H_start': P(64, 'spec §7', 'append full-space residual directions, doubling H'),
    'Q_schedule': P([0, 4, 8, 16, 32, 64], 'spec §7', '0, then 4, 8, 16, ... independently of H'),
    'convergence_rel': P(1e-5, 'spec §7', 'relative J improvement < 1e-5 for 3 complete passes'),
    'convergence_passes': P(3, 'spec §7'),
    'max_passes': P(30, 'spec §7', 'recorded as unconverged if reached'),
    # §4.3 geography (implementation exists; production use waits on PENDING items)
    'kernel': P('matern32', 'spec §4.3', 'k_l(s,t)=(1+√3 r/l) exp(-√3 r/l), EPSG:2056'),
    'kernel_jitter': P(1e-6, 'spec §4.3'),
    'landmark_pool': P(8192, 'spec §4.3', 'unique training coordinates by deterministic uniform coordinate hash'),
    'landmarks_start': P(256, 'spec §4.3', 'farthest-point traversal; doubled for the approximation check'),
    'length_pairs': P(100000, 'spec §4.3', 'hashed random training-capture pairs'),
    'length_percentiles': P([10, 50, 90], 'spec §4.3'),
    # §5 uncertainty
    'quantile_tau': P(0.9, 'spec §5'),
    'quantile_l2': P(1e-3, 'spec §5', 'on standardized coefficients, intercept unpenalised'),
    'coverage_levels': P([0.5, 0.8, 0.9, 0.95], 'spec §5'),
    'bootstrap_resamples': P(1000, 'spec §5'),
    'comparison_interval': P(0.95, 'spec §5'),
    # §6 splits and tasks
    'capture_track_shares': P(dict(fit=0.70, selection=0.10, calibration=0.10, test=0.10), 'spec §6'),
    'S_withheld_fraction': P(0.25, 'spec §6'),
    'S_robustness_fraction': P(0.50, 'spec §6', 'final-winner robustness only'),
    # §7 capacity, tuning, promotion
    'dev_sample_captures': P(65536, 'spec §7'),
    'budget_gpu_hours': P(12.0, 'spec §7; contract R15', 'development fits and their evaluations, summed over cards'),
    'fidelity_target': P(0.95, 'spec §7 rule 6; review §2', 'numerical-fidelity target on the primary denominator (R12)'),
    'fidelity_sensitivity': P(0.90, 'spec §7 rule 6'),
    'Q_stop_failures': P(2, 'spec §7 rule 7'),
    # §8 axes
    'sign_rule': P('largest_abs_field_loading_positive', 'spec §8'),
    # §10 local extensions, language, cards
    'fdr_q': P(0.05, 'spec §10'),
    'card_groups_per_band': P(20, 'spec §10', 'illustration batch, not a discovery sample'),
    'local_ranks': P([1, 2, 4, 8, 16], 'spec §10', '1, 2, 4, ...; stop after two unsupported rungs'),
    # ---- amendment of 2026-10-02 (declared conventions with stated purposes, not empirical landscape boundaries)
    'objective': P('J = T + alpha (F_visual + beta F_geo)', 'amendment §1.1',
                   'F_visual = C[L_i(theta_i) + kappa_i theta^T Lambda theta] + lambda_B R(B); '
                   'F_geo = C[delta_i L_i(f(s_i))] + lambda_f sum_b ||U_b||^2; theta_i = (M_i + kappa_i Lambda)^-1 h_i'),
    'geo_data_weight': P('omega_delta', 'amendment §1.1', 'exactly omega_i delta_i: no kappa, error, source or cell-count factor'),
    'alpha_joint_grid': P([0.25, 0.5, 1.0], 'amendment §5.4'),
    'beta_grid': P([0.1, 1.0, 10.0], 'amendment §5.4', 'start at 1; beta = 0 controls; one decade extension at a winning edge'),
    'length_schedule': P(dict(lower='power of two bracketing the 10th percentile of positive nearest-other-group distances',
                              upper='power of two bracketing the 90th percentile of positive random-pair distances',
                              step='every octave', refine='half octaves around the selected length(s), once',
                              extension='one octave at a supported endpoint'), 'amendment §2.1'),
    'lambda_f_rule': P('decades from 10^(floor(log10(1/P_known)) - 1) through 10, plus the lambda_f_grid, deduplicated',
                       'amendment §2.1', 'the identical raw lambda_f is kept when landmarks are doubled'),
    'local_lattice_factor': P(16, 'amendment §2.2', 'window lattice spacing L = 16 l, anchored at (0, 0) in EPSG:2056'),
    'local_landmarks_start': P(32, 'amendment §2.2', 'farthest-point landmarks per window (all unique coordinates if fewer)'),
    'local_pool': P(8192, 'amendment §2.2', 'coordinate hashes per window; doubled when needed'),
    'audit_panel': P(65536, 'amendment §2.3', 'hash-drawn fit and selection captures of the coordinate audit'),
    'omitted_variance': P(dict(mean_max=0.01, mass_share=0.99, d_max=0.05), 'amendment §2.3',
                          'd_l(s) = 1 - sum_b ||phi_b,raw(s)||^2 on the fit audit panel'),
    'localization_probe': P(dict(phases=4096, displacements=[0.125, 0.25, 0.5, 1, 2, 4, 8], directions=16, max_abs=0.01),
                            'amendment §2.3', 'exact localized kernel against k_l; double L on failure'),
    'landmark_doubling_tol': P(0.001, 'amendment §2.3', '|dG|/D_G and prediction-change energy/D_G on selection'),
    'output_rank_start': P(8, 'amendment §2.4', 'r = min(8, H+Q), doubled up to H+Q; stop after two unsupported increments'),
    'fidelity_denominator': P('D_eval = A_eval||x - mu_eval||^2', 'amendment §3',
                              'the evaluated population\'s own capture-weighted global mean; never a scoring input'),
    'partial_fidelity': P(dict(tolerance=0.01, sensitivities=[0.0, 0.005]), 'amendment §3',
                          '(T - T_best)/D_eval when the .95 target cannot be reached within the budget'),
    'dependence_pilot': P(dict(panel='development sample', model='Q=0 PCA of the opposite half', lambda_a=0.01,
                               donors=[128, 64, 256], pairs_random=100000, pairs_near_max=100000, near_neighbors=64,
                               annulus_groups=200, corr_threshold=0.1, closing_annuli=3), 'amendment §4.2'),
    'block_rule': P(dict(side='B = max(10 km, 2 b)', sides=['B/2', 'B', '2B'], min_side_m=5000.0, origins=4,
                         envelope='minimum lower, maximum upper over the four origins'), 'amendment §4.2-4.3'),
    'inference_eligibility': P(dict(min_blocks=30, min_keff=30, max_block_share=0.10), 'amendment §4.3',
                               'with a resolved range and a nondegenerate resampling distribution'),
    'territories': P(dict(n=5, split='weighted quantile floor(k/2)/k along the longest populated extent',
                          purpose='geo-territory-role', roles=['validation', 'challenge', 'train', 'train', 'train']),
                     'amendment §4.4'),
}

# ---------------------------------------------------------------------------------------------------------------- READINGS
# Machine values of the adopted readings. The quoted sentence, the reading and the alternative of every id are in the
# contract's reading ledger; ids are stable. 'status' is 'adopted', 'provisional' (adopted now, revisable by a PENDING
# amendment) or 'pending' (the PENDING item governs; no value is used in production).
def R(value, status='adopted', note=''):
    return dict(value=value, status=status, note=note)

READINGS = {
    'R01_capture_key': R({'google': 'google:{pano_id}', 'apple': 'apple:{pano_id}', 'mapillary_pano': 'mapillary:{pano_id}',
                          'mapillary_pano_ch': 'mapillary:{pano_id}', 'mapillary_sequence': 'mapillary:{mapillary_image_id}',
                          'mapillary_expansion': 'mapillary:{mapillary_image_id}', 'flickr': 'flickr:{pano_id}',
                          'commons': 'commons:{pano_id}'}, note='ids parsed exactly as integers where numeric, never via float'),
    'R02_canonical_export': R('lowest_global_index_among_supported_else_lowest',
                              note='count of view slots where the choice matters is reported'),
    'R03_view_slot': R({'panorama': '{suffix}|{image_type}', 'mapillary_sequence': 'frame', 'mapillary_expansion': 'frame',
                        'flickr': 'image', 'commons': 'image'}),
    'R04_dependence_group': R(['parent', 'duplicate', 'census_sequence', 'sample_pair'],
                              note='union-find; badge (day x camera) and creator are diagnostics only'),
    'R05_identity_strata': R(['verified_sequence', 'pair_only', 'parent_only', 'image_fallback'],
                             note='strata never redefine the population: all eligible captures are primary for T, S, coverage '
                                  'and trade-offs; the verified stratum limits only the strongest independent-capture G claims'),
    'R06_support': R(dict(usable='retained & nonzero code', s_min_cells=2, low_support_views='ordinary supported views')),
    'R07_coordinate': R(dict(order=['own_manifest', 'census', 'pair_anchor'], repair_version='coordfix_v1'),
                        note='census position for mapillary_sequence pair-second frames without an own-coordinate export; '
                             'raw manifest coordinate kept beside the repaired one'),
    'R08_capture_track': R(dict(purpose='capture-track', key='group_key', panel='whole groups development-only, forced to fit')),
    'R09_dev_sample': R(dict(purpose='dev-sample', key='capture_key', population='supported fit captures', nested=True)),
    'R10_S_task': R(dict(withheld='max(1,(n+2)//4)', keep_at_least=1, min_cells=2, order='splitmix64 hash rank per view',
                         robustness='nested prefix of the same order, 50%, capped at n-1')),
    'R11_capacity_rung': R('smallest H on the full-fit PCA ladder whose selection retention reaches the fidelity target',
                           note='candidates compared at that H and its doubling'),
    'R12_coverage_denominator': R('capture_weighted_global_centred',
                                  note='A_sel||x-mu_train||^2 primary; positional-mean share disclosed; cell-centred and '
                                       'token-weighted curves are companions (review §6)'),
    'R13_alpha_role': R('order_step_4_and_around_winner', note='steps 1-3 run on the PCA basis (alpha=0)'),
    'R14_halves': R(dict(purpose='half', key='10-km block of the group coordinate median'), status='provisional',
                    note='subject to the dependence protocol (PENDING geographic_holdout_dependence)'),
    'R15_budget_meter': R('gpu_seconds_of_development_fits_and_evaluations_summed_over_cards'),
    'R16_test_access': R(['capture_track_test', 'geographic_challenge', 'source_transfer', 'language', 'local_extensions'],
                         note='each confirmation block read once after the claims freeze'),
    'R17_language': R('per (axis, term) ridge-logistic head with registered nuisance covariates; candidate = frozen pole '
                      'term confirmed at FDR 0.05; never "photographically reviewed"'),
    'R18_stored_scores': R('float16 scene coordinates plus an exact on-demand function'),
    'R19_axes_before_calibration': R('rotations, scales, signs frozen at the end of production_fit for the winner and each '
                                     'fallback; calibrate and final_test act on them; freeze seals (review §4)'),
    'R20_missing_support_predictors': R(['retained_fraction', 'log_condition', 'axis_leverage', 'axis_observed_energy',
                                         'cell_indicators_64_regularised', 'abs_score'], note='review §8'),
    'R21_rule6_clause': R('compression measurement beside a random family of equal rank; reproducibility = subspace stability '
                          'and held-out score correspondence, continuous (review §6)'),
    'R22_stability_conventions': R('squared cosine > 0.5 and interval overlap are reporting conventions; continuous stored'),
    'R23_arrangement_effect': R('gain over the same-capacity model with cell positions reassigned, on the registered refits'),
    'R24_Q_rung_test': R('against the incumbent rung; Q=0, parameter-matched H+ceil(HQ/512) and higher-H are architecture '
                         'comparisons'),
    'R25_step_acceptance': R('every solver step accepted only if the directly evaluated objective does not rise'),
    'R26_convergence_report': R('registered stall test plus stationarity residuals for W and B'),
    'R27_mask_matrices': R('deduplicated per batch and computed on the fly (identical results; full caching infeasible)'),
    'R28_B_update': R('majorise-minimise step on the centred whitened constraint set, accepted on the evaluated objective'),
    'R29_T_gate': R('R67_fidelity', status='amended', note='amendment §3 replaces spec §7 rule 1; no one-SE T envelope remains'),
    'R30_block_scheme': R('R73_dependence_pilot, R74_blocks_and_inference', status='amended', note='amendment §4.2-4.3'),
    'R31_geographic_track': R('R75_territories', status='amended', note='amendment §4.4'),
    'R32_geographic_heads': R('R68_objective, R70_lengths_and_ridge, R71_local_features, R72_output_rank', status='amended',
                              note='amendment §1-§2'),
    'R33_two_pcas': R(['cell_centred_S', 'global_centred_S_tot'], note='both from one weighted Gram, labelled'),
    'R34_ridge_zero_content': R('pseudoinverse equals identity for pure content; unidentified list empty by construction'),
    'R35_rule2_scope': R('rule 2 applied only among H >= H_dec'),
    'R36_adequate_Q0_control': R('lower-S of (H,0) and (2H,0), same alpha and head class; matched-H\' reported'),
    'R37_penalty_search': R('every visited alpha=0 cell from 0.01; two cycles; one x10 edge extension after cycle 2'),
    'R38_interpolation': R('one-at-a-time factor-of-two perturbations, report-only'),
    'R39_calibration_regression': R('per axis; leverage diagonal in axis coordinates; rerun at each level'),
    'R41_metric_I': R('reported, never a gate'),
    'R42_read_once': R('confirmation blocks under the claims-freeze hash, each read once'),
    'R43_local_pca': R('uncentred capture-weighted PCA of residuals outside W; matched-rank global comparator; m=966 tests'),
    'R46_cls': R('unavailable: no registered reviewed wholly admissible population'),
    'R47_production_stopping': R('rules 3, 4, 6 re-applied to production fits on selection data before the claims freeze'),
    'R48_second_initialisation': R('winner always; comparators of live claims budget-bounded'),
    'R49_legacy_split': R('manifest spatial_split carried as a diagnostic'),
    'R50_other_panels': R('80-photo audit and atlas photographs not forced to development; listed'),
    'R51_hashing': R(dict(H='uint64_be(sha256(f"{NS}|{purpose}|{key}")[:8])', u='H/2**64',
                          stream='splitmix64(salt ^ counter), salt=H(purpose,"")')),
    'R52_S_kappa': R('64/|context cells|'),
    'R53_group_key': R('"g:" + min(capture_key in component)'),
    'R54_zero_code': R('excluded from usable cells; counted with original magnitude'),
    'R55_missing_coordinates': R('f=0 with the loss term present; none in the current data'),
    'R56_sample_pair_edge': R('counts as a verified sequence relation'),
    'R57_badge_creator': R('diagnostics only'),
    'R58_panel_groups': R('whole dependence groups of the 512 panel photographs: development-only, forced to fit'),
    'R59_repeats': R('positive point estimate in both halves', status='provisional'),
    'R60_residual_operator': R('P_perp S P_perp at alpha>0 (literal reading)'),
    'R61_stall_alpha0': R(dict(rise_tol=1e-8, alpha0='J (= T) and the conditional F must both stall'),
                          note='a relative rise beyond rise_tol is a change, not a stall; R26 stationarity reported beside'),
    'R62_token_companion': R('token-weighted companion curves use the training token-weighted means for the reconstruction '
                             'and the denominator (spec §3 "with its own mean and denominator")'),
    'R63_capture_date': R('census captured_at for census-matched captures inside [2000-01-01, inventory as-of], else the '
                          'lowest-index row\'s manifest date; feeds season and badge diagnostics only'),
    'R64_badge_day': R('badge = source x capture day x camera make/model; rows without a known day (month resolution) get '
                       'no badge (-1)'),
    'R65_stratum_edges': R(dict(unmatched_expansion_frame='parent_only', matched_without_sequence_id='verified_sequence',
                                mixed_matched_unmatched='pair_only with mixed=True')),
    'R66_nonfinite_l2': R('a retained cell whose stored token L2 is not finite is an identity error (refused)'),
    # ---- amendment of 2026-10-02 (status 'amended': design recorded; production use needs the certified PENDING item)
    'R67_fidelity': R(dict(denominator='D_eval = A_eval||x - mu_eval||^2', target=0.95, sensitivity=0.90,
                           compatible='a candidate reaching the target itself, whatever its difference from PCA',
                           partial=dict(tolerance=0.01, sensitivities=[0.0, 0.005]),
                           framing_baseline='1 - A_eval||x - mu_c,train||^2 / D_eval'), status='amended',
                      note='amendment §3; R12 stays the pre-amendment ladder denominator of the moments.spectra receipt'),
    'R68_objective': R(dict(J='T + alpha (F_visual + beta F_geo)', theta='(M_i + kappa_i Lambda)^-1 h_i, no query GPS',
                            geo_weight='omega_i delta_i', head='sum_i omega delta phi phi^T U M_i + lambda_f U = sum_i omega '
                            'delta phi h_i^T, heads fitted jointly'), status='amended', note='amendment §1.1-1.2'),
    'R69_footprint_matched_scores': R(dict(view='V^T (R_E f - m) with R_E = (M_E + kappa_E Lambda)^-1 M_E',
                                           place='V^T (R_64 f - m)', fusion='(M_i + kappa_i Lambda)^-1 (h_i + kappa_i Lambda f)'),
                                      status='amended', note='amendment §1.3'),
    'R70_lengths_and_ridge': R('CONTRACT length_schedule and lambda_f_rule', status='amended', note='amendment §2.1'),
    'R71_local_features': R('CONTRACT local_lattice_factor, local_landmarks_start, local_pool, omitted_variance, '
                            'localization_probe, landmark_doubling_tol, audit_panel', status='amended', note='amendment §2.2-2.3'),
    'R72_output_rank': R('U_b = L_b D_b^T, D_b^T D_b = I_r; r from CONTRACT output_rank_start, doubled up to H+Q; at r = H+Q '
                         'it reproduces the unrestricted head', status='amended', note='amendment §2.4'),
    'R73_dependence_pilot': R('CONTRACT dependence_pilot; b = largest closed range over diagnostics, donor counts and pair '
                              'designs; unresolved if a nonconstant diagnostic does not close', status='amended',
                              note='amendment §4.2'),
    'R74_blocks_and_inference': R('CONTRACT block_rule and inference_eligibility; whole dependence groups by median '
                                  'coordinate; capture-weighted ratio block bootstrap; unresolved inference is reported, '
                                  'never a negative finding', status='amended', note='amendment §4.3'),
    'R75_territories': R('CONTRACT territories; geographic transfer is a separate fitting and selection experiment after the '
                         'first capture-track instrument', status='amended', note='amendment §4.4'),
    'R76_order': R('reuse preparation and moments; baseline spectra and dependence receipt; amended visual core and beta=0 '
                   'fits; full-fit head screening; joint alpha x beta; Q increments; axes and fallbacks before calibration; '
                   'corpus products', status='amended', note='amendment §5'),
    'R77_halves_kept': R('the existing 10-km group-median hash halves serve two deterministic training refits; never pooled '
                         'as independent trials nor used for a confidence interval', status='amended',
                         note='amendment §4.1; R14 keeps its recorded value as bound by the partitions receipt'),
}

# ---------------------------------------------------------------------------------------------------------------- PENDING
# Design values of the four items (amendment sections in order: §2, §3, §1, §4), by reference to CONTRACT / READINGS.
AMENDED = {
    'local_geographic_representation': dict(kind='local_nystrom_windows', section='§2', readings=['R70', 'R71', 'R72'],
                                            contract=['length_schedule', 'lambda_f_rule', 'local_lattice_factor',
                                                      'local_landmarks_start', 'local_pool', 'audit_panel', 'omitted_variance',
                                                      'localization_probe', 'landmark_doubling_tol', 'output_rank_start']),
    'fidelity_constraint': dict(kind='fixed_fidelity_target', section='§3', readings=['R67'],
                                contract=['fidelity_target', 'fidelity_sensitivity', 'fidelity_denominator', 'partial_fidelity']),
    'shrinkage_vs_geographic_weight': dict(kind='geo_predicts_observed_field', section='§1', geo_weight='omega_delta',
                                           readings=['R68', 'R69'], contract=['objective', 'geo_data_weight', 'alpha_joint_grid',
                                                                             'beta_grid']),
    'geographic_holdout_dependence': dict(kind='pilot_range_blocks_and_territories', section='§4',
                                          readings=['R73', 'R74', 'R75', 'R77'],
                                          contract=['dependence_pilot', 'block_rule', 'inference_eligibility', 'territories']),
}
_NEEDS = 'implementation certified by the amended checks (amendment §6) on CPU and on the target card'
# value: None until the implementation is certified (then the design values); design: recorded 2026-10-02 (amendment).
PENDING = {
    'local_geographic_representation': dict(review='§1', amendment='§2', value=None, certified=False,
        design=AMENDED['local_geographic_representation'],
        blocks=['every geographic head', 'joint geography', 'place_estimates'], needs=_NEEDS),
    'fidelity_constraint': dict(review='§2', amendment='§3', value=None, certified=False, design=AMENDED['fidelity_constraint'],
        blocks=['select: fidelity compatibility and the decisive capacity'], needs=_NEEDS),
    'shrinkage_vs_geographic_weight': dict(review='§3', amendment='§1', value=None, certified=False,
        design=AMENDED['shrinkage_vs_geographic_weight'], blocks=['joint objective with geography', 'head fitting'], needs=_NEEDS),
    'geographic_holdout_dependence': dict(review='§7', amendment='§4', value=None, certified=False,
        design=AMENDED['geographic_holdout_dependence'],
        blocks=['block scheme for every interval', 'geographic challenge', 'buffer'], needs=_NEEDS),
}


def certify_amendment(name, receipt):
    """Mark an item's implementation certified in this process (config is edited to make it permanent, with the
    certification receipt recorded in the reading ledger). Never called merely because the design exists."""
    PENDING[name].update(certified=True, value=dict(PENDING[name]['design'], certification=receipt))


class AmendmentPending(RuntimeError):
    pass


_AMENDMENTS_USED = {}           # name -> 'amended' | 'uncertified', recorded per process (one stage per CLI process)


def require_amendment(name, gen):
    """Design values of an amended item: certified (mode 'amended'), or uncertified in the smoke behind
    --placeholder-amendments (mode 'uncertified'), else refusal. The mode used is recorded for the stage receipt."""
    item = PENDING[name]
    if item['certified'] and item['value'] is not None:
        _AMENDMENTS_USED[name] = 'amended'
        return dict(item['value'], placeholder=False, certified=True)
    if gen.smoke and gen.placeholder_amendments:
        _AMENDMENTS_USED[name] = 'uncertified'
        return dict(item['design'], placeholder=True, certified=False)
    raise AmendmentPending(f'{name}: the design is recorded (amendment {item["amendment"]}); production waits for its '
                           f'{item["needs"]}')


def amendments_used():
    return dict(_AMENDMENTS_USED)


def amendments_recorded():
    """Certified items (production may use them)."""
    return {k: bool(v['certified'] and v['value'] is not None) for k, v in PENDING.items()}


def amendments_design_recorded():
    return {k: v['design'] is not None for k, v in PENDING.items()}


def amendment_sha256():
    return hashlib.sha256(AMENDMENT.read_bytes()).hexdigest() if AMENDMENT.exists() else None

# ---------------------------------------------------------------------------------------------------------------- NUMERICS
NUMERICS = dict(
    token_dtype='float32', accumulate_dtype='float64', orthonormality_tol=1e-12, constraint_tol=1e-10,
    gpu_names={0: '5090', 1: '4090'}, pair_budget=40_000_000, view_batch=8192, eval_batch=8192,
    cpu_threads=8, prep_threads=8, numba_threads=8,
    reserve_bytes={'out': 20 << 30, 'fast': 10 << 30, 'cold': 20 << 30},
    progress_every_s=30, checkpoint_every_s=600,
    gpu_idle_minutes=10, gpu_poll_s=30,
    # engine (model.py / fit.py): consistency tolerances and solver settings
    stream_rtol=1e-9, sb_rtol={'float64': 1e-9, 'float32': 1e-4, 'tf32': 1e-2}, row_block=2048,
    b_mm_iters=1000, b_mm_rel_stop=1e-12, init_B_oversample=8, init_B_iters=50, init_B_tol=1e-6,
)

# ---------------------------------------------------------------------------------------------------------------- generations
@dataclass
class Generation:
    name: str
    smoke: bool
    out: Path                     # receipts, progress, ledgers, configs, tables, report (ext4)
    fast: Path                    # subset archives and Gram matrices (ext4 NVMe)
    cold: Path                    # corpus score shards, archived Grams (exFAT: few large files, no symlinks)
    root_cap_bytes: int           # cap on what this generation writes under out (fit-half Grams, checkpoints, losses)
    row_parts: list | None = None # archive part indices included (None = all rows)
    population_captures: int | None = None   # smoke: hash-drawn supported captures retained
    atom_dim: int = D_ATOMS       # smoke compacts to the atoms with the largest summed activation of its fit stream (atom_map)
    dev_sample_captures: int = 65536
    H_rungs: list = field(default_factory=lambda: [64, 128, 256, 512, 1024, 2048, 4096])
    Q_rungs: list = field(default_factory=lambda: [0, 4, 8, 16, 32, 64])
    bench_H: list = field(default_factory=lambda: [64, 256, 1024, 2048])
    bench_Q: list = field(default_factory=lambda: [4, 16])
    placeholder_amendments: bool = False

    def dirs(self):
        return dict(out=self.out, fast=self.fast, cold=self.cold)


def generation(name, placeholder_amendments=False):
    if name == GEN_PRODUCTION:
        if placeholder_amendments:
            raise AmendmentPending('production configuration refuses --placeholder-amendments')
        return Generation(name=name, smoke=False, out=GP / 'outputs_v2_vitl_multilevel_axes_20261002',
                          fast=Path('/media/jubooz/DISK_2/v2_multilevel_axes_20261002'),
                          cold=Path('/media/jubooz/Data_1/v2_multilevel_axes_20261002'), root_cap_bytes=60 << 30)
    if name in (GEN_SMOKE, GEN_SMOKE_CARD):
        out = GP / ('outputs_v2_vitl_multilevel_axes_smoke' if name == GEN_SMOKE else 'outputs_v2_vitl_multilevel_axes_smoke_card')
        # two archive parts per source cohort (first and last part of each cohort), 2,000 hash-drawn captures
        parts = [0, 163, 164, 173, 174, 352, 353, 452, 453, 483, 484, 604, 605, 696, 697, 2027]
        return Generation(name=name, smoke=True, out=out, fast=out / 'fast', cold=out / 'cold', root_cap_bytes=8 << 30,
                          row_parts=parts, population_captures=2000, atom_dim=4096, dev_sample_captures=512,
                          H_rungs=[8, 16, 32], Q_rungs=[0, 2, 4], bench_H=[8, 16, 32], bench_Q=[2, 4],
                          placeholder_amendments=placeholder_amendments)
    raise ValueError(f'unknown generation {name}')


def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- bindings
# What each stage's receipt binds, by value (never by config.py's file hash): a change re-opens exactly the stages whose
# estimands it touches, so a recorded amendment leaves inventory, partitions, moments and benchmark valid unless it changes
# a reading they use (e.g. the provisional halves R14). Reading ids are matched by prefix ('R01' -> 'R01_capture_key').
# Stages not listed bind every CONTRACT parameter, every READING and every generation field. Pending amendments are bound
# with the mode the stage actually used (require_amendment records it): 'amended' (its recorded value) or 'placeholder'.
STAGE_BINDINGS = {
    'inventory': dict(contract=['population_weight', 'kappa_numerator', 'token_normalisation', 'zero_code_tokens',
                                'atom_dim', 'grid_edges', 'lambda_a_grid'],
                      readings=['R01', 'R02', 'R03', 'R04', 'R05', 'R06', 'R07', 'R51', 'R53', 'R54', 'R55', 'R56',
                                'R57', 'R58', 'R63', 'R64', 'R65', 'R66'], generation=[]),
    'partitions': dict(contract=['capture_track_shares', 'dev_sample_captures', 'S_withheld_fraction',
                                 'S_robustness_fraction', 'kappa_numerator'],
                       readings=['R08', 'R09', 'R10', 'R14', 'R50', 'R51', 'R52', 'R58'], generation=['dev_sample_captures']),
    'subsets': dict(contract=['atom_dim', 'token_normalisation'], readings=['R06'], generation=[]),
    'moments.accumulate': dict(contract=['population_weight', 'token_normalisation', 'atom_dim'], readings=['R12', 'R33'],
                               generation=[]),
    'moments.spectra': dict(contract=['fidelity_target', 'fidelity_sensitivity', 'H_start'],
                            readings=['R11', 'R12', 'R21', 'R33', 'R62'], generation=['H_rungs']),
    'benchmark': dict(contract=['convergence_rel', 'convergence_passes', 'max_passes', 'budget_gpu_hours'],
                      readings=['R13', 'R15', 'R25', 'R26', 'R27', 'R28', 'R61'],
                      generation=['H_rungs', 'Q_rungs', 'bench_H', 'bench_Q']),
}
_GEN_COMMON = ['name', 'smoke', 'row_parts', 'population_captures', 'atom_dim']
_GEN_ALL = _GEN_COMMON + ['dev_sample_captures', 'H_rungs', 'Q_rungs', 'bench_H', 'bench_Q']


def stage_binding(stage, gen, modes=None):
    """(values, sha256) bound by a stage receipt; modes = {pending name: 'amended' | 'placeholder'} actually used."""
    spec = STAGE_BINDINGS.get(stage)
    contract = CONTRACT if spec is None else {k: CONTRACT[k] for k in spec['contract']}
    readings = READINGS if spec is None else {k: v for k, v in READINGS.items() if k.split('_')[0] in spec['readings']}
    gfields = _GEN_ALL if spec is None else _GEN_COMMON + spec['generation']
    pending = {}
    for name, mode in sorted((modes or {}).items()):
        if mode not in ('amended', 'uncertified'):
            raise ValueError(f'unknown amendment mode {mode}')
        pending[name] = dict(mode=mode, value=PENDING[name]['design'])
    values = dict(ns=NS, spec_sha256_at_handoff=SPEC_SHA256_AT_HANDOFF, inputs={k: str(v) for k, v in INPUTS.items()},
                  input_sha256=INPUT_SHA256, other_panel_sets={k: [str(p), f] for k, (p, f) in OTHER_PANEL_SETS.items()},
                  generation={f: getattr(gen, f) for f in gfields},
                  contract=contract, readings=readings, pending=pending)
    if spec is None:                              # later stages bind the amendment text itself
        values['amendment_sha256'] = amendment_sha256()
    enc = json.dumps(values, sort_keys=True, separators=(',', ':'), default=str).encode()
    return values, _sha256_bytes(enc)


def contract_view(gen):
    """Everything that defines estimands for this generation (bound by every receipt)."""
    return dict(spec_sha256_at_handoff=SPEC_SHA256_AT_HANDOFF, ns=NS, contract=CONTRACT, readings=READINGS,
                pending={k: dict(review=v['review'], amendment=v['amendment'], design=v['design'], certified=v['certified'])
                         for k, v in PENDING.items()},
                amendment_sha256=amendment_sha256(), uncertified_allowed=bool(gen.placeholder_amendments),
                generation=dict(name=gen.name, smoke=gen.smoke, row_parts=gen.row_parts,
                                population_captures=gen.population_captures, atom_dim=gen.atom_dim,
                                dev_sample_captures=gen.dev_sample_captures, H_rungs=gen.H_rungs, Q_rungs=gen.Q_rungs),
                inputs={k: str(v) for k, v in INPUTS.items()}, input_sha256=INPUT_SHA256)


def resolved_config(gen):
    contract = contract_view(gen)
    numerics = dict(NUMERICS, dirs={k: str(v) for k, v in gen.dirs().items()}, root_cap_bytes=gen.root_cap_bytes,
                    bench_H=gen.bench_H, bench_Q=gen.bench_Q)
    enc = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), default=str).encode()
    return dict(contract=contract, numerics=numerics, stage_bindings=STAGE_BINDINGS,
                contract_sha256=_sha256_bytes(enc(contract)), numerics_sha256=_sha256_bytes(enc(numerics)),
                amendments_design_recorded=amendments_design_recorded(), amendments_certified=amendments_recorded())


def spec_status():
    """Current specification hash against the handoff hash (a change signals Codex's amendment may be recorded)."""
    h = hashlib.sha256(SPEC.read_bytes()).hexdigest()
    return dict(spec_sha256=h, changed_since_handoff=h != SPEC_SHA256_AT_HANDOFF, amendment_sha256=amendment_sha256())
