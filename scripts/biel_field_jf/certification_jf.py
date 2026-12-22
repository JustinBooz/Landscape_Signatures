#!/usr/bin/env python
"""The engineering generation's certification set and its validation, shared by the receipt writer, the readiness builder, the lane driver
and the launch wrapper (review r4: R4-1, R4-4). Every reference of EXPECTED must exist inside the generation and pass its SEMANTIC check
(a payload that records a failure is refused, not merely present); the generation's source manifest must match the files on disk and its
recipe copy must equal the recipe the run uses. Nothing here writes.
Usage: certification_jf.py --gen <generations/rN> [--recipe <json>] [--exclude name ...]   (exit 0 valid | 2 refused; JSON on stdout)
--exclude is for the engineering finalisation integration only (it produces three of the references it would otherwise need); the lane
driver accepts it only with BOUNDED_OK=1, which the launch wrapper refuses."""
import argparse, hashlib, json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path('/home/jubooz/landscape_signatures')
EXPECTED = dict(battery='certify/cpu_tests_jf.xml', release_mutation_check='certify/release_mutation_check.json', finalisation_timing='certify/finalisation_timing.json',
                gpu_usage='certify/gpu_usage.json', forecast='forecast_jf.json', timing_measurements='certify/timing_measurements.json', bounded_real_row_checks='certify/bounded_checks.json',
                review_r1_closure='review_r1_closure_checks.json', review_r2_closure='r2_closure.json', pooled_t3_calibration='pooled_t3_calibration.json', resume_check='certify/resume_check.json',
                card_steps='certify/card_steps.json', finalisation_integration='certify/finalisation_integration.json')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _pos(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def _all_true(d):
    if isinstance(d, dict): return bool(d) and all(_all_true(v) for v in d.values())
    return d is True


def same_forecast(a, b):
    """Exact structure with rounding tolerance for sums of serialized timings."""
    if isinstance(a, dict): return isinstance(b, dict) and set(a) == set(b) and all(same_forecast(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)): return isinstance(b, (tuple, list)) and len(a) == len(b) and all(same_forecast(x, y) for x, y in zip(a, b))
    if isinstance(a, float): return isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def junit(p):
    r = ET.parse(p).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    return dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), skipped=int(s.get('skipped', 0)), seconds=float(s.get('time')))


def semantic(name, p, cfg):
    """(ok, reason, summary) of one reference's content."""
    if name == 'battery':
        j = junit(p); return (j['tests'] > 0 and not (j['failures'] or j['errors'] or j['skipped'])), f'battery {j}', j
    j = json.load(open(p))
    if name == 'release_mutation_check':
        checks = j.get('checks') or {}; bad = [k for k, v in checks.items() if not (v.get('passed') is True or v.get('ok') is True)]
        ok = j.get('passed') is True and j.get('protected_unchanged') is True and (j.get('protected_files') or 0) > 0 and bool(checks) and not bad
        return ok, f'passed {j.get("passed")}, protected_unchanged {j.get("protected_unchanged")}, failing checks {bad}', dict(passed=j.get('passed'), checks=len(checks))
    if name == 'finalisation_timing':
        ok = all(_pos(j.get(k)) for k in ('pooled_seconds_one_fold', 'verify_pooled_seconds_one_fold', 'sha256_gb_per_s'))
        return ok, 'pooled / verification seconds and hashing rate must be positive and finite', {k: j.get(k) for k in ('pooled_seconds_one_fold', 'verify_pooled_seconds_one_fold', 'sha256_gb_per_s')}
    if name == 'gpu_usage':
        ok = isinstance(j.get('entries'), int) and j['entries'] >= 0 and isinstance(j.get('cumulative_gpu_minutes'), (int, float)) and math.isfinite(j['cumulative_gpu_minutes']) and j['cumulative_gpu_minutes'] >= 0
        return ok, 'ledger summary malformed', dict(entries=j.get('entries'), minutes=j.get('cumulative_gpu_minutes'))
    if name == 'forecast':
        ok = j.get('complete') is True and j.get('resources_fit') is True and _pos(j.get('end_to_end_hours'))
        return ok, f'complete {j.get("complete")}, resources_fit {j.get("resources_fit")}', {k: j.get(k) for k in ('complete', 'end_to_end_hours', 'within_budget', 'resources_fit')}
    if name == 'timing_measurements':
        ok = bool(j.get('inputs_identity_sha256')) and isinstance(j.get('provenance'), dict) and bool(j['provenance'])
        return ok, 'no inputs identity or no provenance labels', dict(reference_card=j.get('reference_card'))
    if name == 'bounded_real_row_checks':
        s = j.get('summary') or {}; rz = j.get('resume') or {}
        ok = (j.get('ok') is True and (s.get('evaluations') or 0) >= 1 and s.get('all_authenticated_in_bounded_mode') is True and s.get('all_refused_in_production') is True
              and s.get('all_fits_bounded') is True)
        return ok, f'ok {j.get("ok")}, summary {s}', s
    if name == 'review_r1_closure':
        return _all_true(j.get('passed')), 'a review r1 closure probe did not pass', dict(review=j.get('review'))
    if name == 'review_r2_closure':
        f = j.get('findings') or {}; ok = bool(f) and all(v.get('status') == 'closed_pending_review' for v in f.values())
        return ok, 'a review r2 finding is not closed', dict(findings=sorted(f))
    if name == 'pooled_t3_calibration':
        want = (cfg.get('evaluation', {}).get('pooled_t3') or {}).get('certification_sha256'); ok = want is not None and sha(p) == want
        return ok, 'the pooled T3 calibration differs from the recipe digest', dict(sha256=sha(p))
    if name == 'resume_check':
        d = j.get('max_abs_parameter_difference')
        ok = (j.get('same_binding') is True and j.get('same_keys') is True and j.get('bitwise_equal') is True and j.get('same_best_epoch') is True
              and isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d) and d == 0.0)
        return ok, f'resume not bitwise: difference {d}, bitwise {j.get("bitwise_equal")}, keys {j.get("same_keys")}, best epoch {j.get("same_best_epoch")}', dict(arm=j.get('arm'), device=j.get('device'), difference=d)
    if name == 'card_steps':
        s = j.get('summary') or {}; ok = isinstance(s.get('steps'), int) and s['steps'] > 0 and isinstance(s.get('card_minutes'), dict)
        return ok, 'card step summary malformed', dict(steps=s.get('steps'), card_minutes=s.get('card_minutes'))
    if name == 'finalisation_integration':
        ok = (j.get('ok') is True and j.get('final_bundle_verified') is True and _pos(j.get('final_path_seconds_per_fold'))
              and (j.get('refused_before_compute') or {}) and _all_true(j.get('refused_before_compute')))
        return ok, 'the real finalisation path did not reach a verified final bundle or a binding failure was not refused before compute', {k: j.get(k) for k in ('ok', 'final_bundle_verified', 'final_path_seconds_per_fold')}
    return False, f'unknown reference {name}', None


def manifest_ok(gen):
    m = json.load(open(Path(gen) / 'source_manifest.json')); bad = [f for f, h in m['files'].items() if not Path(f).exists() or sha(f) != h]
    return not bad, bad, m


def validate(gen, recipe=None, exclude=()):
    """{ok, refusals, references: {name: {path, sha256, summary}}} for the generation folder."""
    gen = Path(gen); recipe = Path(recipe or REPO / 'config/biel_field_jf_recipe_20261021.json'); refusals = []; refs = {}
    try: cfg = json.load(open(recipe))
    except (FileNotFoundError, ValueError) as e: return dict(ok=False, refusals=[f'recipe unreadable: {e}'], references={})
    rc = gen / 'recipe' / recipe.name
    if not rc.exists() or sha(rc) != sha(recipe): refusals.append(f'the run recipe {recipe} differs from the generation\'s recipe copy {rc}')
    try:
        ok, bad, _ = manifest_ok(gen)
        if not ok: refusals.append(f'the generation\'s source manifest no longer matches: {bad[:5]}{" ..." if len(bad) > 5 else ""}')
    except (FileNotFoundError, ValueError) as e: refusals.append(f'source manifest missing or unreadable: {e}')
    for name, rel in EXPECTED.items():
        if name in exclude: continue
        p = gen / rel
        if not p.exists(): refusals.append(f'{name} missing at {p}'); continue
        try: ok, why, summ = semantic(name, p, cfg)
        except Exception as e: ok, why, summ = False, f'unreadable: {type(e).__name__}: {e}', None
        if not ok: refusals.append(f'{name}: {why}')
        refs[name] = dict(path=str(p), sha256=sha(p), summary=summ, passed=bool(ok))
    if 'forecast' not in exclude and 'timing_measurements' not in exclude and 'forecast' in refs and 'timing_measurements' in refs:
        try:
            import forecast_jf as FC
            m = json.load(open(gen / EXPECTED['timing_measurements']))
            ip = Path(m['sources']['gen']) / 'inputs/identity.json'
            computed = FC.forecast(cfg, m, json.load(open(ip)), sha(ip))
            saved = json.load(open(gen / EXPECTED['forecast']))
            if not same_forecast(computed, saved): refusals.append('forecast differs from recomputation of the bound timing evidence')
        except Exception as e: refusals.append(f'forecast recomputation refused: {type(e).__name__}: {e}')
    return dict(ok=not refusals, refusals=refusals, references=refs, excluded=sorted(exclude), generation=str(gen), recipe=str(recipe))


def receipt_matches(gen, receipt, references):
    """The ready receipt must identify the exact same passing certification set."""
    expected = set(EXPECTED) | {'interval_certification'}
    actual = receipt.get('certification') or {}
    bad = []
    if set(actual) != expected: bad.append('receipt certification names differ from the required set')
    for name, ref in references.items():
        v = actual.get(name, {})
        if v.get('status') != 'populated' or v.get('sha256') != ref['sha256'] or Path(v.get('path', '')).resolve() != Path(ref['path']).resolve():
            bad.append(f'receipt certification {name} has stale/missing path, digest or status')
    v = actual.get('interval_certification', {})
    p = Path(v.get('path', ''))
    if v.get('status') != 'populated' or not p.is_file() or sha(p) != v.get('sha256'): bad.append('receipt interval certification differs')
    return bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--recipe'); ap.add_argument('--exclude', nargs='*', default=[]); a = ap.parse_args()
    bad = [x for x in a.exclude if x not in EXPECTED]
    if bad: print(json.dumps(dict(ok=False, refusals=[f'unknown exclusions {bad}']))); sys.exit(2)
    r = validate(a.gen, a.recipe, tuple(a.exclude)); print(json.dumps(dict(ok=r['ok'], refusals=r['refusals'], excluded=r['excluded']), indent=1)); sys.exit(0 if r['ok'] else 2)
