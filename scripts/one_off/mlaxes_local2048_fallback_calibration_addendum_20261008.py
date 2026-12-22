#!/usr/bin/env python3
"""Fallback-model calibration addendum (user 2026-10-07 20:33: "finish the primary ... queue the rest to start after it finishes").

Runs after the primary's release in the same chain. For each non-primary model of production/final.json it computes exactly
what calibrate.run computes per model (selection and calibration dataset passes, the tau = 0.9 quantile model, residual maxima
and the level offsets) and what final_test computes per calibrated model (simulated-mask coverage on the test block, read
as a continuation of the same frozen analysis through the store's own access guard). Everything is written to NEW files
(calibration/addendum_fallbacks_20261008/, confirmation/addendum_fallbacks_20261008/); calibration.json, confirmation.json,
freeze.json and every receipt stay byte-identical. Dataset shards pre-computed on the 4090 are reused by identity."""
import os, sys, json, time
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
LEVELS = [.5, .8, .9, .95]


def log(m): print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] fallback_addendum: {m}', flush=True)


def main():
    import torch; torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '16')))
    from explanatory_axes.multilevel import config as C, calibrate as CAL, evaluate as E
    from explanatory_axes.multilevel.store import Store, atomic_json, sha
    from explanatory_axes.multilevel.release_utils import open_confirmation
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=70 << 30); store = Store(gen)
    store.verify('freeze')                                   # the release is frozen; this addendum changes none of it
    final = json.loads((OUT / 'production' / 'final.json').read_text()); primary = final['primary']
    fallbacks = [k for k in final['models'] if k != primary]
    device = 'cuda'; cal_dir = OUT / 'calibration' / 'addendum_fallbacks_20261008'; conf_dir = OUT / 'confirmation' / 'addendum_fallbacks_20261008'
    cal_dir.mkdir(parents=True, exist_ok=True); conf_dir.mkdir(parents=True, exist_ok=True)
    results_path = cal_dir / 'calibration_fallbacks.json'; results = json.loads(results_path.read_text()) if results_path.exists() else {}
    coverage_path = conf_dir / 'coverage_fallbacks.json'; coverage = json.loads(coverage_path.read_text()) if coverage_path.exists() else {}
    log(f'primary {primary[:12]} (frozen); fallbacks {[k[:8] for k in fallbacks]}')
    for key in fallbacks:
        if key in results and key in coverage:
            log(f'{key[:12]}: already done'); continue
        t0 = time.time()
        selection = CAL.dataset(store, key, 'selection', device)
        calibration = CAL.dataset(store, key, 'calibration', device)
        model_path = cal_dir / f'{key}_quantile_0.9.npz'
        model, fit = CAL.fit_quantile(selection, model_path, device, tau=.9)
        ids, residual = CAL.residual_maxima(calibration, model)
        fits = {}
        for level in LEVELS:
            offset = np.quantile(residual, level, axis=0, method='higher')
            path = cal_dir / f'{key}_offset_{level}.npz'; np.savez(path, level=level, offset=offset)
            fits[str(level)] = dict(fit=fit, offsets=str(path), model=str(model_path), calibration_captures=len(ids))
        results[key] = dict(levels=fits, missing_support_status='empirically calibrated' if fit['converged'] else 'quantile optimization incomplete',
                            place_predictive_variation=dict(status='not applicable: no geographic head in this visual fallback'),
                            natural_mask_coverage='not guaranteed', addendum='fallback model calibrated after the primary release (user 2026-10-07 20:33)',
                            seconds=time.time() - t0)
        atomic_json(results_path, results); log(f'{key[:12]}: calibration done in {(time.time()-t0)/3600:.2f} h')
        # coverage on the test block: a continuation of the frozen final-test analysis (same stage, same claims freeze)
        open_confirmation(store, 'capture_track_test', 'final_test')
        record = CAL.dataset(store, key, 'test', device, 'final_test', 'capture_track_test')
        levels = {}
        for level, f in fits.items():
            m = dict(np.load(f['model'])); off = np.load(f['offsets'])['offset']; by = {}
            for treatment, label in [(None, 'both'), (0, 'empirical_footprint'), (1, 'count_matched_random')]:
                tids, res = CAL.residual_maxima(record, m, treatment=treatment)
                meta = E.capture_meta(store, tids, columns=('source_code',)); strata = {}
                for source in sorted(meta.source_code.unique()):
                    use = meta.source_code.to_numpy() == source
                    strata[str(source)] = dict(captures=int(use.sum()), capture_coverage=np.mean(res[use] <= off, axis=0).tolist())
                by[label] = dict(captures=len(tids), capture_coverage=np.mean(res <= off, axis=0).tolist(), by_source=strata)
            levels[level] = by
        coverage[key] = dict(levels=levels, status='empirical intact-reference simulated-mask coverage (addendum)', fit_status=results[key]['missing_support_status'])
        atomic_json(coverage_path, coverage); log(f'{key[:12]}: test coverage done')
    # the primary's deferred place-error calibration (user 2026-10-07 21:10): calibrate_model writes under calibration/place/<key>/ (not a
    # bound product of the frozen calibrate receipt); results and test coverage go to the addendum files.
    from explanatory_axes.multilevel import place_calibrate as PC
    cal_json = json.loads((OUT / 'calibration' / 'calibration.json').read_text())
    if str(cal_json.get(primary, {}).get('place_predictive_variation', {}).get('status', '')).startswith('deferred') and 'place_primary' not in results:
        t0 = time.time(); support = PC.training_support(store)
        place, pp = PC.calibrate_model(store, primary, device, support)
        results['place_primary'] = dict(model=primary, place_predictive_variation=place, products=[str(x) for x in pp], seconds=time.time() - t0,
                                        addendum='deferred place-error calibration of the primary (user 2026-10-07 21:10)')
        atomic_json(results_path, results); log(f'primary place-error calibration done in {(time.time()-t0)/3600:.2f} h')
        if any(place.get(ref, {}).get('levels') for ref in ('footprint', 'intact')):
            open_confirmation(store, 'capture_track_test', 'final_test')
            coverage['place_primary'] = PC.confirmation(store, primary, place, device, support); atomic_json(coverage_path, coverage)
            log('primary place-error coverage on the test block done')
    atomic_json(cal_dir / 'ADDENDUM_COMPLETE.json', dict(models=fallbacks, time=time.strftime('%Y-%m-%d %H:%M:%S'), code=sha(Path(__file__)),
                                                       note='separately versioned; receipts, calibration.json, confirmation.json and freeze.json untouched'))
    log('all fallback models calibrated and covered')


if __name__ == '__main__': main()
