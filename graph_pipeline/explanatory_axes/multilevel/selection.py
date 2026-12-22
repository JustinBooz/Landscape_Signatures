"""Receipt-driven visual selection; amendment §§3–5. No calibration/test reads.

Development selection nominates full-training refits, not validated axis claims.
Unresolved dependence stays explicit; geographic comparisons are never silently
replaced by visual ones. Production reapplies these rules before claims freeze.
"""
from __future__ import annotations
import json
import math
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C, evaluate as EV, fit as F, search as S
from .store import atomic_json, require, log


def compatible(records, tolerance=.01, target=.95):
    """Fidelity target, or the registered partial rule at largest completed H."""
    rows = [r for r in records if r.get('converged') and all(
        r.get(k) is not None and np.isfinite(r[k]) for k in ('T', 'S', 'R_T', 'D_eval')) and r['D_eval'] > 0]
    require(bool(rows), 'No converged, evaluated candidates; no model can be selected.')
    den = rows[0]['D_eval']
    require(all(np.isclose(r['D_eval'], den, rtol=1e-8, atol=1e-12) for r in rows),
            'Candidate fidelity denominators differ; compare the identical evaluation population.')
    reached = [r for r in rows if r['R_T'] >= target]
    if reached:
        return reached, dict(fidelity_target_met=True, target=target, best_retention=max(r['R_T'] for r in rows))
    families={h:{bool(r['config']['Q']) for r in rows if r['config']['H']==h}
              for h in {r['config']['H'] for r in rows}}
    comparable=[h for h,f in families.items() if f=={False,True}]
    has_configuration=any(r['config']['Q'] for r in rows)
    h=max(comparable) if has_configuration and comparable else max(families)
    at = [r for r in rows if r['config']['H'] == h]
    best = min(r['T'] for r in at)
    return [r for r in at if (r['T'] - best) / den <= tolerance + 1e-12], dict(
        fidelity_target_met=False, target=target, capacity=h, T_best=best,
        D_eval=den, tolerance=tolerance, best_retention=max(r['R_T'] for r in at),
        comparable_capacities=sorted(comparable),
        incomplete_capacity_comparisons=sorted(hh for hh,f in families.items() if has_configuration and f!={False,True}),
        unsearched_capacity='Not evidence of absent dimensions')


def pair(store, a, b, design, metric='s'):
    x = EV.load_capture_losses(Path(a['dir']) / 'losses', 'selection', reference=False)
    y = EV.load_capture_losses(Path(b['dir']) / 'losses', 'selection', reference=False)
    require(np.array_equal(x.capture_id.to_numpy(), y.capture_id.to_numpy()), 'Selection capture IDs differ')
    require(np.array_equal(x.group_id.to_numpy(), y.group_id.to_numpy()), 'Selection group IDs differ')
    meta = EV.capture_meta(store, x.capture_id.to_numpy(), columns=('creator_id',))
    return EV.paired_bootstrap(x[metric].to_numpy(), y[metric].to_numpy(), x.group_id.to_numpy(),
                              design, creator=meta.creator_id.to_numpy(), purpose='final-selection-' + metric)


def nominate(store, records, design, tolerance=.01):
    eligible, fidelity = compatible(records, tolerance)
    best = min(eligible, key=lambda r: (r['S'], r['hash']))
    comparisons, tied = {}, [best]
    for r in eligible:
        if r['hash'] == best['hash']:
            continue
        p = pair(store, r, best, design)
        comparisons[r['hash']] = p
        # Paired one-SE S envelope; descriptive if the frozen dependence range is unresolved.
        if p['se'] is not None and r['S'] - best['S'] <= p['se']:
            tied.append(r)
    winner = min(tied, key=lambda r: (S.n_par(r['config']['H'], r['config']['Q'], store.gen.atom_dim), r['S'], r['hash']))
    return winner, dict(fidelity=fidelity, best_S=best['hash'], eligible=[r['hash'] for r in eligible],
                       within_one_SE=[r['hash'] for r in tied], comparisons=comparisons,
                       inference=design.describe(), nomination_only=True)


def plan_refits(winner, content, D):
    """Full-fit winner/comparators and two deterministic refits; preserve every hyperparameter."""
    w = F.TrialConfig.from_dict(winner['config'])
    c = F.TrialConfig.from_dict(content['config'])
    roles = [('candidate', w), ('content_fallback', c)]
    if w.Q:
        roles += [('parameter_matched_content', replace(w, H=S.matched_H(w.H, w.Q, D), Q=0, alpha=0,
                                                       init='closed_form').canonical()),
                  ('adequate_larger_content', replace(c, H=max(c.H, 2*w.H), init='closed_form').canonical()),
                  ('position_reassigned', replace(w, reassign_positions=True).canonical())]
    out = []
    for role, cfg in roles:
        streams = ('fit', 'fitA', 'fitB') if role in ('candidate', 'content_fallback', 'position_reassigned') else ('fit',)
        for stream in streams:
            cc = replace(cfg, stream=stream).canonical()
            require(cc.H <= D, f'Comparator H={cc.H} exceeds full atom dimension {D}')
            out.append(dict(role=role, stream=stream, config=cc.as_dict(), hash=cc.hash()))
    return out


def records_from_ledger(store):
    ledger = pd.read_parquet(S.search_dir(store) / 'ledger.parquet')
    records, seen = [], set()
    # Sensitivity rows remain reported; they are not an undeclared expanded search.
    for _, row in ledger.iterrows():
        h = row['hash']
        if not isinstance(h, str) or h in seen or row['block'] == 'B6':
            continue
        seen.add(h)
        p = F.trial_dir(store,h) / 'done.json'
        if not p.exists():
            continue
        raw = json.loads(p.read_text())
        cfg = F.TrialConfig.from_dict(raw['config'])
        r = F.trial_record(store, cfg)
        if r is None or cfg.reassign_positions or not cfg.visual:
            continue
        rec = S.summary_of(dict(r, dir=str(p.parent)))
        rec['config'] = cfg.as_dict()
        if rec['converged'] and rec['evaluated']:
            records.append(rec)
    return records


def run(store, args):
    t0 = time.time()
    for gate in ('fidelity_constraint', 'geographic_holdout_dependence'):
        C.require_amendment(gate, store.gen)
    for stage in ('development_fit', 'fidelity', 'dependence'):
        store.verify(stage)
    records = records_from_ledger(store)
    design = EV.block_design(store)
    winner, decision = nominate(store, records, design)
    controls = [r for r in records if r['config']['Q'] == 0 and r['config']['alpha'] == 0]
    require(bool(controls), 'A converged content fallback is required before full refits')
    content, fallback_decision = nominate(store, controls, design)
    sensitivities = {}
    for tol in (0., .005):
        wr, de = nominate(store, records, design, tolerance=tol)
        sensitivities[str(tol)] = dict(hash=wr['hash'], fidelity=de['fidelity'])
    out = dict(generation=store.gen.name, winner=winner, content_fallback=content, decision=decision,
               fallback_decision=fallback_decision, partial_sensitivities=sensitivities,
               frontier=records, production_plan=plan_refits(winner, content, store.gen.atom_dim),
               geography='Pending full-fit head screening and joint comparison; this is visual nomination only',
               claims_frozen=False, calibration_accessed=False, test_accessed=False)
    p = store.out / 'selection' / 'selection.json'
    atomic_json(p, out)
    store.write_receipt('select', [p], started=t0,
                        split_sha256=store.read_receipt('partitions')['split_sha256'],
                        counts=dict(candidates=len(records), refits=len(out['production_plan'])),
                        extra=dict(nomination_only=True, geography_pending=True))
    log('select', f"visual nomination H={winner['config']['H']} Q={winner['config']['Q']}; "
                  f"{len(out['production_plan'])} full/half refit roles queued")
    return out
