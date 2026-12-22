#!/usr/bin/env python
"""Measured local execution budget for the next Biel field campaign (user ruling 2026-10-16: <= 72 h end to end on the local host). Reads the
measured timings of this generation (bounded 2,048-row heads, the 16,384-row timing stage, cache rates) and the preserved production fit timings,
and projects every proposed stage at a stated epoch CAP with margins. Projections are first-order (linear in rows) and conservative where
measured; a cap reached is reported as 'capped, not converged' by the campaign itself. Writes runtime_budget.json next to the plan."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.common import load_json, save_json, now

R = Path('/home/jubooz/landscape_signatures'); CAMP = R / 'v2_data/biel_field_campaign_20261015'
ROWS = dict(train=178684, val=41421, population=220105); FOLD_TRAIN_SIDE = {'capture_fold:0': 142917, 'territory_fold:0': 144181, 'region_fold:3': 141378}   # train side (fit + stop) per protocol, from the reviewer's feasibility note (fold sizes of the bound folds)
SCORED = {'readout_only': 41421, 'capture_fold:0': ROWS['train'] - 142917, 'territory_fold:0': ROWS['train'] - 144181, 'region_fold:3': ROWS['train'] - 141378}


def head_seconds_per_epoch(root, run, name):
    st = load_json(root / 'readout' / run / 'heads' / name / 'status.json'); return st['seconds'] / max(st['epochs_run'], 1), st['epochs_run']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(R / 'v2_data/biel_field_engineering_20261016_r3')); ap.add_argument('--cap-decoded', type=int, default=60); ap.add_argument('--cap-small', type=int, default=120); ap.add_argument('--k16-factor', type=float, default=2.5); ap.add_argument('--timing-run', default='timing16k')
    a = ap.parse_args(); out = Path(a.out); rec = dict(written=now(), basis='measured on the RTX 4090 of this host; first-order linear scaling in rows; caps are scope decisions, not convergence predictions')
    # 1. measured head costs: 2,048-row bounded runs (fit 1,846 + stop 202) and the 16,384-row timing stage (fit ~14,746 + stop ~1,638) when present
    m2k = {n: head_seconds_per_epoch(out, 'prod_geo_detached_bounded__readout_only', n) for n in ('incumbent_k8_ambient', 'decoded_k8', 'unconditional_k8_decoded', 'single_decoded')}
    rec['measured_2048_rows_seconds_per_epoch'] = {n: dict(seconds_per_epoch=v[0], epochs=v[1]) for n, v in m2k.items()}
    rows2k = 2048; m16 = {}
    if (out / 'readout' / a.timing_run / 'protocol.json').exists():
        for n in load_json(out / 'readout' / a.timing_run / 'protocol.json')['heads']:
            if (out / 'readout' / a.timing_run / 'heads' / n / 'status.json').exists(): m16[n] = head_seconds_per_epoch(out, a.timing_run, n)
        rec['timing_run'] = a.timing_run
        rec['measured_16384_rows_seconds_per_epoch'] = {n: dict(seconds_per_epoch=v[0], epochs=v[1]) for n, v in m16.items()}; rows16 = 16384 + 2048
    # per-row seconds per epoch: prefer the 16k measurement (8x the rows, fixed per-epoch overhead amortised); fall back to 2k
    def per_row(name, fallback=None):
        if name in m16: return m16[name][0] / rows16, '16k'
        if name in m2k: return m2k[name][0] / rows2k, '2k'
        return per_row(fallback)[0], f'from {fallback}'
    costs = {}
    for name, fb in (('decoded_k8', None), ('decoded_k16', 'decoded_k8'), ('decoded_k8_bands', 'decoded_k8'), ('incumbent_k8_ambient', None), ('single_decoded', None), ('unconditional_k8_decoded', 'decoded_k8')):
        c, src = per_row(name, fb)
        if name == 'decoded_k16' and src.startswith('from'): c *= a.k16_factor; src += f' x {a.k16_factor} (unmeasured K scaling)'
        costs[name] = dict(seconds_per_row_epoch=c, source=src)
    rec['per_row_epoch_costs'] = costs
    # 2. caches: measured first-chunk rate (includes reader start-up) and the steady reader rate measured 2026-10-14 (359 rows/s); use the first-chunk rate as the conservative figure
    man = load_json(out / 'cache/prod_geo_detached_bounded/manifest.json'); cache_rate = man['estimate']['rows_per_s']; bytes_per_row = man['estimate']['bytes_per_row']
    cache_h = ROWS['population'] / cache_rate / 3600; rec['cache'] = dict(rows_per_s_measured_first_chunk=cache_rate, rows_per_s_steady_reader_2026_10_14=359, hours_per_model_conservative=cache_h, hours_per_model_at_steady_rate=ROWS['population'] / 359 / 3600, gb_per_model=bytes_per_row * ROWS['population'] / 1e9)
    # 3. evaluation cost: measured bounded evaluation 512 rows with 4 heads in ~11 s (readout-evaluate stage wall time)
    eval_s_per_row_head = 11.0 / 512 / 4; rec['evaluation_seconds_per_row_head'] = eval_s_per_row_head
    # 4. production representation fits (preserved campaign): seconds per epoch including overhead at 178,684 rows
    fits = {r: load_json(CAMP / 'fits' / r / 'status.json') for r in ('prod_geo_detached', 'prod_frozen_v3_heads', 'prod_joint', 'prod_no_language_distillation')}
    rec['production_fits'] = {r: dict(epochs=s['epochs_run'], hours=s['seconds'] / 3600, seconds_per_epoch=s['seconds'] / s['epochs_run']) for r, s in fits.items()}
    # 5. stages at the stated caps (worst case = every head runs to its cap; patience may stop earlier)
    def head_hours(name, rows, cap): return costs[name]['seconds_per_row_epoch'] * rows * cap / 3600
    core = ('decoded_k8', 'incumbent_k8_ambient', 'unconditional_k8_decoded', 'single_decoded'); capof = lambda n: a.cap_decoded if n in ('decoded_k8', 'decoded_k16', 'decoded_k8_bands', 'unconditional_k8_decoded') else a.cap_small
    stages = {}
    stages['0_caches_and_diagnostics'] = dict(items='full code caches for prod_geo_detached and prod_frozen_v3_heads (one reader pass each) + diagnostics', hours_worst=2 * cache_h + 0.2, hours_likely=2 * ROWS['population'] / 359 / 3600 + 0.2, storage_gb=2 * rec['cache']['gb_per_model'])
    rows_ro = ROWS['train']; h1 = sum(head_hours(n, rows_ro, capof(n)) for n in core) * 2; e1 = 2 * SCORED['readout_only'] * len(core) * eval_s_per_row_head / 3600
    stages['1_core_readout_only'] = dict(items=f'{len(core)} core heads x 2 caches, readout_only (fit 90 % / stop 10 % of the 178,684 training rows by capture; scored = 41,421 validation rows); caps decoded {a.cap_decoded} / small {a.cap_small} epochs', head_fits=len(core) * 2, hours_worst=h1 + e1 + 0.3, training_hours_worst=h1, evaluation_hours=e1)
    h2 = 0.0; e2 = 0.0
    for prot, rows in FOLD_TRAIN_SIDE.items(): h2 += sum(head_hours(n, rows, capof(n)) for n in core) * 2; e2 += 2 * SCORED[prot] * len(core) * eval_s_per_row_head / 3600
    stages['2_heldout_folds_readout'] = dict(items=f'{len(core)} core heads x 2 caches x 3 fold protocols (capture_fold:0, territory_fold:0, region_fold:3) on the production caches: read-out generalisation only (the adapter saw the rows); scored = the held fold', head_fits=len(core) * 2 * 3, hours_worst=h2 + e2 + 0.5, training_hours_worst=h2, evaluation_hours=e2)
    # stage 3: two representation fits outside region fold 3 (detached + frozen-heads control), their caches and core read-outs
    sp_det = rec['production_fits']['prod_geo_detached']['seconds_per_epoch'] * (141378 / ROWS['train']); sp_ctl = rec['production_fits']['prod_frozen_v3_heads']['seconds_per_epoch'] * (141378 / ROWS['train'])
    fit3 = (sp_det * 40 + sp_ctl * 20) / 3600   # caps 40 / 20 epochs (the campaign stopped at 36 / 13 by patience)
    h3 = sum(head_hours(n, 141378, capof(n)) for n in core) * 2; e3 = 2 * SCORED['region_fold:3'] * len(core) * eval_s_per_row_head / 3600
    stages['3_unseen_adapter_region'] = dict(items='fit geo_detached and frozen_v3_heads OUTSIDE region fold 3 (--region-fold 3; caps 40 / 20 epochs, patience 8), chain evaluate / export / reproduce, caches of both fold adapters, core heads under region_fold:3: the only unseen-adapter territory claim', representation_fit_hours_worst=fit3, cache_hours=2 * cache_h, readout_hours_worst=h3 + e3, hours_worst=fit3 + 2 * cache_h + h3 + e3 + 0.5)
    opt = ('decoded_k16', 'decoded_k8_bands'); h4 = sum(head_hours(n, rows_ro, capof(n)) for n in opt) + sum(head_hours('decoded_k8', rows_ro, a.cap_decoded) for _ in range(4)) + sum(head_hours('single_decoded', rows_ro, a.cap_small) for _ in range(2))
    stages['4_optional_sensitivities'] = dict(items='on the better cache under readout_only only: K1, K4, K16, sigma tight / wide, coarse / fine scales, band target, ambient comparators (8 heads)', head_fits=8, hours_worst=h4 + SCORED['readout_only'] * 8 * eval_s_per_row_head / 3600, admitted_only_if='stages 0-3 finished inside 48 h')
    core_h = sum(stages[k]['hours_worst'] for k in ('0_caches_and_diagnostics', '1_core_readout_only', '2_heldout_folds_readout', '3_unseen_adapter_region')); margin = 4.0; reserve = 0.15 * core_h
    rec['stages'] = stages; rec['totals'] = dict(core_hours_worst=core_h, reporting_margin_hours=margin, contingency_reserve_hours=reserve, core_plus_margins_hours=core_h + margin + reserve, optional_hours_worst=stages['4_optional_sensitivities']['hours_worst'], budget_hours=72.0, fits_in_budget_without_optional=bool(core_h + margin + reserve <= 72.0), fits_in_budget_with_optional=bool(core_h + margin + reserve + stages['4_optional_sensitivities']['hours_worst'] <= 72.0))
    rec['exhaustive_grid_for_reference'] = dict(head_fits=112, note='14 heads x 2 caches x 4 protocols at >= 25 epochs is 36-290 h of training alone (reviewer); NOT asserted to fit 72 h; the plan above replaces it with a necessary core, matched controls, held-out confirmation and optional sensitivities')
    rec['host'] = dict(gpu='RTX 4090 24 GiB (the RTX 5090 carries the inspector and is not assumed), host RAM 125 GiB, root volume free ~187 GB; peak card memory measured 3.0 GB per fit, read-out evaluation batch 128 well under 24 GiB; caches on the root volume (3.6 GB each)')
    save_json(out / 'runtime_budget.json', rec); print(json.dumps({k: (round(v['hours_worst'], 1) if isinstance(v, dict) and 'hours_worst' in v else v) for k, v in stages.items()}, indent=1)); print('totals', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in rec['totals'].items()}); return 0


if __name__ == '__main__': sys.exit(main())
