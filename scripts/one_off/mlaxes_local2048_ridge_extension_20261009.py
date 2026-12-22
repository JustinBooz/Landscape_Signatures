#!/usr/bin/env python3
"""Extend the geographic head screen's ridge grid below 1e-8 (user 2026-10-09 23:2x: "I'd like both").

At every length of the screen the smallest registered ridge (1e-8) won, a boundary optimum. This fits the same heads (same frozen
visual state, same training and selection caches, same features, rank 8, same purpose and solver) at lambda_f = 1e-9 and 1e-10 for
262,144 .. 16,384 m. On this machine the dense route (4 GiB estimate) covers 262,144 / 131,072 / 65,536 m, whose statistics are already
local; 32,768 and 16,384 m route to the matrix-free large route (GEO_LARGE_LOCAL=1), attempted after them and recorded as unsearched if the
card refuses. 8,192 / 4,096 / 2,048 m (H200 large route, 1-2.6 h per fit there) are not attempted.

Each new fit goes through geo_route.fit_any -> geographic.head_fit (verified streamed residual acceptance, checkpointed statistics
and fit state, shared statistics beside the cache), into geographic_production/ridge_extension_20261009/. Its selection loss is
compared with the 1e-8 fit by the screen's own Comparisons (paired block bootstrap on verified captures; 'advance' = positive
gain) and recorded with G_verified / G_all exactly as the screen records them. Resumable: recorded fits are adopted by identity.
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
LENGTHS = [262144.0, 131072.0, 65536.0, 32768.0, 16384.0]; RIDGES = [10.0 ** -e for e in range(9, 15)]; LARGE = [8192.0, 4096.0, 2048.0]


def log(m): print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] ridge_extension: {m}', flush=True)


def main():
    import torch
    from explanatory_axes.multilevel import config as C, fit as F, geographic as GE, geo_route as RT, geo_heads as H
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install(); torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '8')))
    store = Store(replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=600 << 30))
    device = torch.device('cuda'); log(f'device {torch.cuda.get_device_name(0)}')
    vcfg = F.TrialConfig.from_dict(json.loads((OUT / 'production' / 'visual_production.json').read_text())['visual_nomination']['config'])
    frozen, _ = F.load_state(store, vcfg, device=device)
    provider = F.StoreProvider(store, fit_batch=1024, eval_batch=1024)
    train = GE.cache_for(store, frozen, vcfg, 'fit', provider); selection = GE.cache_for(store, frozen, vcfg, 'selection', provider)
    comparisons = GE.Comparisons(store, selection); base_rank = min(H.RANK_START, frozen.H + frozen.Q)
    D = OUT / 'geographic_production' / 'ridge_extension_20261009'; D.mkdir(parents=True, exist_ok=True)
    screen = {(r['lengths'][0], r['lambda_f']): r for r in json.loads((OUT / 'geographic_production' / 'head_screen' / 'ledger.json').read_text())
              if r.get('tag') == 'initial' and r.get('status') == 'converged'}
    ledger_path = D / 'ledger.json'; ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    done = {(r['length'], r['lambda_f']) for r in ledger if r.get('status') == 'converged'}
    for L in LENGTHS:
        ref = screen[(L, 1e-8)]; ref_loss = np.load(Path(ref['path']) / 'G.npy', mmap_mode='r')
        feat = None; prev_loss = ref_loss; prev_lam = 1e-8
        for lam in RIDGES:
            rec_row = next((r for r in ledger if r['length'] == L and r['lambda_f'] == lam), None)
            if (L, lam) in done:
                log(f'{L:.0f} m, lambda {lam:g}: recorded')
                this_loss = np.load(Path(rec_row['path']) / 'G.npy', mmap_mode='r')
                if 'against_previous' not in rec_row:                                           # rows of the first (fixed-grid) run
                    ev = comparisons.compare(this_loss, prev_loss)
                    rec_row['against_previous'] = dict(lambda_f=prev_lam, advance=ev['advance'], supported=ev['supported'], delta=ev['primary'].get('delta'),
                                                       lo=ev['primary'].get('lo'), hi=ev['primary'].get('hi'))
                    atomic_json(ledger_path, ledger); log(f"  over {prev_lam:g}: advance {ev['advance']} (supported {ev['supported']})")
                if not rec_row['against_previous']['advance']: break                            # interior optimum already found
                prev_loss = this_loss; prev_lam = lam; continue
            if rec_row is not None and rec_row.get('status') != 'converged' and rec_row.get('status') != 'unsearched_resource': break
            t0 = time.time()
            if feat is None: feat, _ = RT.feature_for_any(store, train, L, D / 'features' / str(L), device)
            key = GE.fit_key([L], [base_rank], lam, 'ridge_extension')
            try:
                heads, rec, loss = RT.fit_any(store, frozen, train, selection, [feat], [base_rank], lam, D / 'fits' / key)
            except (RT.LargeRouteUnavailable, MemoryError, torch.cuda.OutOfMemoryError) as error:
                row = dict(length=L, lambda_f=lam, key=key, status='unsearched_resource', reason=str(error)[:800], seconds=time.time() - t0)
                ledger = [r for r in ledger if not (r['length'] == L and r['lambda_f'] == lam)] + [row]; atomic_json(ledger_path, ledger)
                log(f'{L:.0f} m, lambda {lam:g}: not run on this card ({type(error).__name__}): {str(error)[:300]}'); torch.cuda.empty_cache(); break
            ev_mean = comparisons.compare(loss, selection.a['d1']); ev_ref = comparisons.compare(loss, ref_loss)
            ev_prev = ev_ref if prev_lam == 1e-8 else comparisons.compare(loss, prev_loss)
            known = comparisons.verified; Gv = float(np.asarray(loss)[known].mean()) if known.any() else None
            row = dict(length=L, lambda_f=lam, key=key, ranks=[base_rank], status=rec.get('solver_status', 'converged' if rec['solver_converged'] else 'numerically_incomplete'),
                       solver_converged=bool(rec['solver_converged']), G_verified=Gv, G_all=rec.get('G_all_known'), seconds=time.time() - t0,
                       reference=dict(lambda_f=1e-8, G_verified=ref.get('G_verified'), key=ref['key']),
                       against_1e8=dict(advance=ev_ref['advance'], supported=ev_ref['supported'], delta=ev_ref['primary'].get('delta'),
                                        lo=ev_ref['primary'].get('lo'), hi=ev_ref['primary'].get('hi'), inference=ev_ref['inference_scope']),
                       against_previous=dict(lambda_f=prev_lam, advance=ev_prev['advance'], supported=ev_prev['supported'], delta=ev_prev['primary'].get('delta'),
                                             lo=ev_prev['primary'].get('lo'), hi=ev_prev['primary'].get('hi')),
                       against_cell_mean=dict(advance=ev_mean['advance'], supported=ev_mean['supported']), path=str(D / 'fits' / key))
            ledger = [r for r in ledger if not (r['length'] == L and r['lambda_f'] == lam)] + [row]; atomic_json(ledger_path, ledger)
            log(f"{L:.0f} m, lambda {lam:g}: {row['status']} in {row['seconds'] / 60:.1f} min; G_verified {Gv:.5f} vs 1e-8 {ref.get('G_verified'):.5f}; "
                f"advance {row['against_1e8']['advance']} (supported {row['against_1e8']['supported']}); over {prev_lam:g}: advance {row['against_previous']['advance']} "
                f"(supported {row['against_previous']['supported']})")
            del heads; torch.cuda.empty_cache()
            if not row['solver_converged'] or not row['against_previous']['advance']: break                     # interior optimum or solver limit
            prev_loss = np.asarray(loss); prev_lam = lam
    summary = dict(lengths=LENGTHS, ridges=RIDGES, unsearched_large_route=dict(lengths=LARGE, reason='float64 large-route fits need the H200 class of card'),
                   boundary=[dict(length=r['length'], lambda_f=r['lambda_f'], status=r['status'], G_verified=r.get('G_verified'),
                                  advance_over_1e8=r.get('against_1e8', {}).get('advance'), supported_over_1e8=r.get('against_1e8', {}).get('supported'),
                                  advance_over_previous=r.get('against_previous', r.get('against_1e8', {})).get('advance'))
                             for r in ledger], finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    atomic_json(D / 'summary.json', summary); log('done')


if __name__ == '__main__':
    main()
