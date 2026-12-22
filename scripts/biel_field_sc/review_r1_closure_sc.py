#!/usr/bin/env python
"""The closure record of review r1 for the iteration-2 ready receipt: per finding, what was wrong, what changed (source files with sha256),
the battery tests that certify it (with their pass status read from the junit file), the generation's evidence files (with sha256) and the
reviewer's acceptance checks each one answers. Read-only over the generation; writes <gen>/review_r1_closure.json. Refuses (exit 1) unless
every listed test passed and every evidence file exists.
Usage: review_r1_closure_sc.py --gen <engineering generation>"""
import argparse, hashlib, json, sys, xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

REPO = Path('/home/jubooz/landscape_signatures'); PKG = 'graph_pipeline/attention_lane/biel_field_sc/'; SCR = 'scripts/biel_field_sc/'
FINDINGS = {
 'R1-1': dict(
  title='Residual uncertainty and shrinkage differentiated the wrong objective',
  summary='Curvature now comes from the exact Hessian of the pointwise energy-score term over ALL fit rows through the global centring '
          '(raw e_k: (1[k_i = k] - omega_k) U; raw mu_p: (1[p_i = p] - omega_p) U); the neighbourhood term is explicitly excluded and labelled; '
          'shrinkage values are labelled local curvature proxies (not measured fractions removed) everywhere; the block-clustered sandwich SDs are '
          'WITHHELD as unavailable (no calibrated estimator is certified) in residual payloads, evaluation summaries, export, query and reports.',
  changes=[PKG + 'scfield.py', PKG + 'stages.py', PKG + 'evaluate.py', PKG + 'query.py', 'config/biel_field_sc_recipe_20261020.json', 'v2/biel_field_shared_campaign_recipe_20261020.md'],
  tests=['test_curvature_matrix_equals_the_autograd_hessian_along_the_appearance_directions', 'test_residual_diagnostics_differentiate_the_all_row_centred_objective_for_campaign_and_provider_codes',
         'test_sparse_and_undated_campaigns_are_shrunk_and_no_uncertainty_is_claimed', 'test_infinite_prior_is_exactly_the_residual_free_field'],
  evidence=['certify/r1_acceptance_checks.json', 'engineering_report_tables.md'],
  acceptance={'autograd of the ALL-row centred objective for e_k and mu_p, several campaigns per provider, unbalanced weights, non-zero codes':
                  'test_residual_diagnostics_differentiate_the_all_row_centred_objective_...; the reviewer\'s own probe replayed in certify/r1_acceptance_checks.json (R1-1)',
              'neighbourhood term exercised or explicitly excluded from a narrowly labelled diagnostic': 'excluded and labelled (scfield.DIAGNOSTICS_DEFINITION, residual payload, export manifest, query, recipe section 4)',
              'cluster score covariance incl. indirect effects; sparse cases withheld': 'no sampling uncertainty is estimated: withheld as unavailable for every campaign (the reviewer\'s alternative)',
              'claimed intervals need known-answer evidence, otherwise unavailable / uncalibrated': 'no interval or SD is claimed; query, export and reports state "withheld: unavailable"'}),
 'R1-2': dict(
  title='Disconnected overlap components were presented as a supported shared field',
  summary='Every neighbourhood is decomposed within ONE overlap component (overlap.support_of, shared by the node files and every query route): '
          'main-component captures when present, other components observed only; one non-main component is component-specific and never ranked '
          'against the main component; several non-main components are withheld; weak (non-robust) bridges are labelled; cross-place word / photo '
          'rankings use only reported main-component nodes and count the rest; prior sensitivity is reported in every route; identification is '
          'qualified as conditional on modelling and local-distribution assumptions; exported nodes stay inside the 15 km frame.',
  changes=[PKG + 'overlap.py', PKG + 'query.py', PKG + 'stages.py', 'config/biel_field_sc_recipe_20261020.json', 'v2/biel_field_shared_campaign_recipe_20261020.md'],
  tests=['test_component_comparability_for_disconnected_groups_a_weak_bridge_and_a_well_overlapped_case', 'test_export_flags_agree_with_place_word_and_photo_routes_across_disconnected_components',
         'test_confounding_without_overlap_is_flagged_and_withheld', 'test_disconnected_overlap_is_counted_as_separate_components', 'test_export_and_query_round_trip_and_refuse_a_changed_file'],
  evidence=['certify/r1_acceptance_checks.json', 'engineering_report_tables.md'],
  acceptance={'disconnected multi-campaign groups, mixed-component radii, cross-component comparisons marked non-comparable or withheld': 'both component tests; the reviewer\'s layout replayed (R1-2)',
              'a confounded / weak bridge case and an ordinary well-overlapped case': 'weak bridge labelled, robust group reported (component test); confounding test',
              'place, word and photo routes agree with exported flags; observed fallback accessible': 'route-agreement test over every node of every scale of a synthetic export; real export comparability counts in T5'}),
 'R1-3': dict(
  title='The runtime forecast could silently remove scored evaluation and area work',
  summary='Required work is derived from the registration (campaign folds held out; descriptive_campaign the one declared descriptive protocol), '
          'never from a measurement; fit / stop / scored counts must be integer counts (scored = 0 only for descriptive_campaign) equal to the '
          'authenticated inputs identity, whose sha256 binds the measurement record; every plan protocol, fit and mandatory evaluation role must '
          'carry a positive cost; finalisation costs are labelled measured or transferred; the complete forecast is refreshed.',
  changes=[SCR + 'forecast_sc.py', SCR + 'timing_sc.py'],
  tests=['test_forecast_derives_required_work_from_the_registration_and_the_inputs_identity', 'test_forecast_fails_closed_on_missing_invalid_and_unpriced_timings'],
  evidence=['forecast_sc.json', 'certify/timing_measurements.json', 'certify/r1_acceptance_checks.json'],
  acceptance={'deleted / zero / negative / NaN / fractional / string scored counts of ANY fold refuse the forecast with and without area timing': '240 mutations in the test; the reviewer\'s mutations replayed on the real record (R1-3)',
              'every plan protocol and mandatory role has a cost; sizes match the inputs identity': 'forecast refuses unpriced roles and identity mismatches (test); forecast_sc.json protocol_sizes',
              'a valid complete record still produces the complete plan': 'forecast_sc.json (complete)'}),
 'R1-4': dict(
  title='Final completion and the pooled verdict were not authenticated on resume',
  summary='final.done is a hint: verify-final authenticates the whole final bundle (the pooled verdict bound to the planned fold set, recipe, code '
          'and inputs identity, all consumed hashes, and equal to its deterministic recomputation field by field; the production receipt bound to '
          'that verdict, the recipe and the code with verified lanes and unchanged certification references; the marker\'s digests); an '
          'unverifiable marker is retired and finalisation redone without retraining under the same persisted deadline.',
  changes=[PKG + 'release.py', SCR + 'biel_field_sc.py', SCR + '_run_sc.sh', SCR + 'mock_cli_sc.py', SCR + 'write_receipt_sc.py'],
  tests=['test_driver_final_done_is_a_hint_and_missing_or_changed_final_outputs_are_refinalised_under_the_same_deadline', 'test_verify_pooled_recomputes_the_verdict_and_refuses_every_changed_field_or_identity',
         'test_verify_final_authenticates_the_pooled_verdict_receipt_and_marker_together', 'test_driver_deadline_between_the_pooled_verdict_and_the_receipt_leaves_the_run_incomplete',
         'test_pooled_refuses_unauthenticated_folds_and_verify_pooled_detects_changes'],
  evidence=['certify/release_mutation_check.json', 'certify/r1_acceptance_checks.json'],
  acceptance={'corrupt / delete pooled.json and the receipt with a stale final.done: refuse or reconstruct and verify': 'driver test (deleted, corrupted, receipt removed, marker altered); the reviewer\'s probe replayed (R1-4)',
              'flip accepted, criteria, reading, consumed identities, completion and description hashes: rejected': 'recomputation test (fixtures) and pooled flips on real artefacts (release_mutation_check)',
              'clean second invocation idempotent, same deadline, no retraining': 'driver test (no new pooled verdict, same budget.json; complete fits are immutable)'}),
}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); a = ap.parse_args(); G = Path(a.gen); problems = []
    r = ET.parse(G / 'certify' / 'cpu_tests_sc.xml').getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    status = {c.get('name'): ('failed' if (c.find('failure') is not None or c.find('error') is not None) else ('skipped' if c.find('skipped') is not None else 'passed')) for c in s.iter('testcase')}
    out = dict(review='r1', review_path=str(REPO / 'v2_data/biel_shared_campaign_engineering_20261020/reviews/r1/review.json'), review_sha256='1e9e00cfcbc44dd4ae1151e8801dfcdace7b2aacd723d15ccab7f9b31cb624db',
               generation=str(G.resolve()), written=datetime.now().astimezone().isoformat(timespec='seconds'), findings={})
    acc = json.load(open(G / 'certify' / 'r1_acceptance_checks.json'))
    for fid, F in FINDINGS.items():
        tests = {t: status.get(t, 'absent') for t in F['tests']}; bad = [t for t, v in tests.items() if v != 'passed']
        ev = [dict(path=str((G / e).resolve()), sha256=sha(G / e)) for e in F['evidence'] if (G / e).exists()]; missing = [e for e in F['evidence'] if not (G / e).exists()]
        ok_acc = bool(acc['checks'][fid]['passed'])
        if bad or missing or not ok_acc: problems.append(f'{fid}: tests {bad}, missing evidence {missing}, replayed probe passed {ok_acc}')
        out['findings'][fid] = dict(title=F['title'], summary=F['summary'], status='closed_pending_review' if not (bad or missing or not ok_acc) else 'open',
                                    changes=[dict(path=c, sha256=sha(REPO / c)) for c in F['changes']], tests=tests, replayed_reviewer_probe_passed=ok_acc, evidence_files=ev, acceptance=F['acceptance'])
    (G / 'review_r1_closure.json').write_text(json.dumps(out, indent=1)); print(json.dumps({k: v['status'] for k, v in out['findings'].items()}))
    if problems: print('\n'.join(problems)); sys.exit(1)


if __name__ == '__main__':
    main()
