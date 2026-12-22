"""Plan lines, lane verification, the pooled verdict over the registered tolerances, its authentication and the final bundle (design
section 9; arm A's release design with the joint field's criteria).

Pooled statistics (each recomputed deterministically by verify_pooled from the authenticated per-fold payloads):
  T1  held-out photograph-pair score B_pp - A_pp over pairs of different units, every (fold, separation bin) cell weighted equally;
      dyadic block x unit product weights (blocks are physical across folds; held-out units are fold-specific)
  T2  pointwise ES B_pp - A_pp in bands / image / relations over every held-out row (capture weights); block x unit product weights
  T3  node-pair recurring contrasts: (pred_B - obs)^2 - (pred_A - obs)^2 over supported node pairs (folds with support), every (fold, radius)
      cell weighted equally; PHYSICAL factors shared across radii and folds (spatial blocks of the node centres, dominant campaign units:
      review r2, R2-3); the interval passes only under the registered end-to-end calibration (t3_calibration), else it is labelled
      uncalibrated and fails closed
  T4  Spearman(observed, predicted) per radius, pooled over the supported folds (descriptive)
  the same for C_b - B (the fixed band-derived embedding constraint), C_f - C_b (the frozen pretrained representation: inputs, encoder
  and pretraining together) and C - C_f (joint training, matched), and R1 to R4 from the representation summaries (fail closed)
Every interval carries its status; a withheld or unavailable interval fails its criterion closed (never read as a pass)."""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .common import code_hashes, digest, sha_file, sha_array, save_json, load_json, now
from . import stages as ST, evaluate as EV, contrast as K

COMPARISONS = (('B', 'A'), ('C_b', 'B'), ('C_f', 'C_b'), ('C', 'C_f'), ('C', 'A'))


def plan_lines(cfg, lane):
    """(kind, group, stage, args) in execution order from the recipe plan."""
    L = cfg['plan']['lanes'][lane]; out = [('required', 'setup', st, ()) for st in L.get('setup', [])]
    for p in L['protocols']:
        g = p['protocol']
        for st in p.get('pre', []): out.append(('required', g, st, ('--protocol', g)))
        for arm in p.get('arms', []): out.append(('required', g, 'select', ('--protocol', g)) if arm == 'select' else ('required', g, 'fit', ('--protocol', g, '--arm', arm)))
        if p.get('evaluate', True) and g.startswith('campaign_fold:'): out.append(('required', g, 'evaluate', ('--protocol', g)))
    for st, *args in L.get('post', []): out.append(('required', 'post', st, tuple(args)))
    return out


def _check(cfg, out, st, args, production):
    a = dict(zip(args[0::2], args[1::2])); p = a.get('--protocol'); rd = ST.run_dir(out, p) if p else None
    try:
        if st == 'cells':
            from . import cells as CE
            j = load_json(Path(cfg['cells']['store']) / 'identity.json'); return (j.get('status') == 'complete' and not (production and j.get('bounded'))), dict(rows=j.get('rows'))
        if st == 'inputs': return (Path(out) / 'inputs' / 'identity.json').exists(), dict(protocols=len(load_json(Path(out) / 'inputs' / 'identity.json')['protocols']))
        if st == 'pairs': j = load_json(rd / 'pairs' / 'pairs.json'); return j.get('status') == 'complete' and all(sha_file(rd / 'pairs' / f'{k}.npz') == v['npz_sha256'] for k, v in j['sets'].items()), dict(sets=sorted(j['sets']))
        if st == 'lambda': j = load_json(rd / 'lambda.json'); return bool(j.get('lam_c_base') is not None and np.isfinite(j['lam_c_base']) and j['lam_c_base'] > 0), dict(lam_c_base=j['lam_c_base'])
        if st == 'select':
            j = load_json(rd / 'selection.json'); f = rd / 'fits' / f"B_rho{float(j['rho']):g}"; fs = load_json(f / 'status.json')
            ok = fs.get('status') == 'complete' and j['grid'][f"{float(j['rho']):g}"]['binding'] == fs['binding'] and sha_file(f / 'field_model.pt') == fs['field_model_sha256']
            return ok, dict(rho=j['rho'], admissible=j['admissible'], flagged=j['flagged'])
        if st == 'pretrain':
            j = load_json(rd / 'adapter' / 'status.json'); ok = j.get('status') == 'complete' and sha_file(rd / 'adapter' / 'field_model.pt') == j['field_model_sha256'] and not (production and j.get('bounded'))
            return ok, dict(stopped_by=j.get('stopped_by'), epochs_run=j.get('epochs_run'), bounded=j.get('bounded'))
        if st == 'fit':
            j = load_json(rd / 'fits' / a['--arm'] / 'status.json'); f = rd / 'fits' / a['--arm']
            res_ok = (not ST.ARMS[a['--arm']]['residual']) or sha_file(f / 'residuals.npz') == j['residuals_npz_sha256']
            ok = j.get('status') == 'complete' and sha_file(f / 'field_model.pt') == j['field_model_sha256'] and res_ok and not (production and j.get('bounded'))
            return ok, dict(stopped_by=j.get('stopped_by'), epochs_run=j.get('epochs_run'), best_epoch=j.get('best_epoch'), bounded=j.get('bounded'))
        if st == 'evaluate':
            ok, info, c = EV.authenticate_evaluation(out, p, production); return ok, info if not ok else dict(arms=sorted(c['fits']))
        if st == 'export':
            m = Path(out) / 'export' / args[-1] / 'manifest.json'; return m.exists() and not (production and load_json(m).get('bounded')), dict(manifest=str(m))
        if st == 'examples': return (Path(out) / 'export' / args[-1] / 'examples.json').exists(), {}
    except (FileNotFoundError, KeyError, ValueError) as e: return False, f'{type(e).__name__}: {e}'
    return False, f'unknown stage {st}'


def verify(cfg, out, lane, production=True):
    rec = dict(lane=lane, production=production, required=[], ok=True, written=now())
    for kind, g, st, args in plan_lines(cfg, lane):
        ok, info = _check(cfg, out, st, args, production); rec['required'].append(dict(group=g, stage=st, args=list(args), ok=bool(ok), info=info))
        if not ok: rec['ok'] = False
    rec['missing_required'] = [f"{i['stage']} {' '.join(i['args'])}: {i['info']}" for i in rec['required'] if not i['ok']]; rec['code'] = code_hashes(); return rec


# ------------------------------------------------------------------------------------------------------------------- pooled verdict
def _load_fold(out, p, production):
    ok, info, c = EV.authenticate_evaluation(out, p, production)
    if not ok: raise ValueError(f'{p} refused for pooling: {info}')
    ev = ST.run_dir(out, p) / 'evaluation'
    with np.load(ev / 'rows.npz') as z: rows = {k: z[k] for k in z.files}
    parts = {}
    for f in (ev / 'parts').glob('*.npz'):
        if f.stem.startswith(('pairs_', 'recurring_')):
            with np.load(f) as z: parts[f.stem] = {k: z[k] for k in z.files}
    return rows, parts, load_json(ev / 'scores.json'), c


def ok_upper(iv, thr, strict=True):
    """A criterion on an interval's upper bound: only an interval with status 'ok' can pass; withheld, unavailable or unsupported fail closed."""
    if iv.get('status') != 'ok' or iv.get('hi') is None: return False
    return iv['hi'] < thr if strict else iv['hi'] <= thr


def _finite(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


REP_CHECKS = dict(R1=('effective_rank_scored', 'relative_spread_scored'), R2=('independent_cells_fraction',), R3=('campaign_probe.accuracy',), R4=('decoder_amplification',))


def _value(d, key):
    cur = d
    for k in key.split('.'):
        if not isinstance(cur, dict) or k not in cur: return None
        cur = cur[k]
    return float(cur) if _finite(cur) else None


def representation_verdict(rep, A, folds=None):
    """R1 to R4 per fold from the folds' representation summaries ({protocol: {arm: summary}}). A check is True or False only when every
    measurement it needs is finite for BOTH arms (C and C_f); otherwise it is None with the missing measurements named. all_hold requires
    every check explicitly True in EVERY pooled fold: a missing, null or nonfinite value of either arm, or an absent fold, fails the
    combined claim closed (review r2, R2-2)."""
    folds = sorted(rep) if folds is None else list(folds); R_ = {}
    for p in folds:
        rr = rep.get(p) or {}; c_, f_ = rr.get('C'), rr.get('C_f')
        if not isinstance(c_, dict) or not isinstance(f_, dict): R_[p] = dict(status='unavailable', reason='C or C_f representation summary absent', **{k: None for k in REP_CHECKS}); continue
        out = dict(status='complete', missing={}, values=dict(C=c_, C_f=f_))
        for name, keys in REP_CHECKS.items():
            vc = [_value(c_, k) for k in keys]; vf = [_value(f_, k) for k in keys]
            miss = [f'{arm}.{k}' for arm, vs in (('C', vc), ('C_f', vf)) for k, v in zip(keys, vs) if v is None]
            if miss: out[name] = None; out['missing'][name] = miss; continue
            if name == 'R1': out[name] = bool(vc[0] >= A['R1_rank_fraction'] * vf[0] and vc[1] >= A['R1_rank_fraction'] * vf[1])
            elif name == 'R2': out[name] = bool(vc[0] - vf[0] <= A['R2_margin'])
            elif name == 'R3': out[name] = bool(vc[0] <= vf[0] + A['R3_margin'])
            else: out[name] = bool(vc[0] <= A['R4_factor'] * vf[0])
        if out['missing']: out['status'] = 'incomplete'
        R_[p] = out
    return dict(per_fold=R_, folds=folds, all_hold=bool(folds) and all(R_[p].get(k) is True for p in folds for k in REP_CHECKS),
                rule='every check explicitly true from finite measurements of both arms in every pooled fold; missing, null, nonfinite or absent evidence fails the combined claim closed')


def node_blocks(e, n, side_m):
    """Physical spatial blocks of node centres (LV95 metres): identical across radii, folds and grids."""
    return (np.floor(np.asarray(e, np.float64) / side_m).astype(np.int64) * 1000003 + np.floor(np.asarray(n, np.float64) / side_m).astype(np.int64))


def pooled_t3(cells, a, b, design, Bn, seed):
    """The pooled recurring node-pair comparison (T3): every (fold, radius) cell weighted equally, the mean of (pred_a - obs)^2 -
    (pred_b - obs)^2 over supported node pairs, resampled over PHYSICAL factors shared across radii and folds (review r2, R2-3): the spatial
    blocks of both node centres (side design['block_m'], one namespace for both endpoints) and the dominant campaign units of both nodes (one
    namespace). No node index is identified across grids, and copies of one physical panel at several radii keep its width. cells: list of
    (z, supported mask) with z the evaluation's recurring record (pred_<law>_pp, obs, dom_a / dom_b, ca_e / ca_n / cb_e / cb_n)."""
    v, wt, ba, bb, ua, ub = [], [], [], [], [], []
    for z, su in cells:
        e = (z[f'pred_{a}_pp'][su] - z['obs'][su]) ** 2 - (z[f'pred_{b}_pp'][su] - z['obs'][su]) ** 2
        v.append(e); wt.append(np.full(len(e), 1.0 / len(e))); bm = float(design['block_m'])
        ba.append(node_blocks(z['ca_e'][su], z['ca_n'][su], bm)); bb.append(node_blocks(z['cb_e'][su], z['cb_n'][su], bm)); ua.append(z['dom_a'][su]); ub.append(z['dom_b'][su])
    if not v: return dict(status='unavailable', reason='no supported node pair (fold 0 has a single held-out unit)', lo=None, hi=None, estimate=None)
    C = np.concatenate
    return K.multiway_bootstrap(C(v), {'block': [C(ba), C(bb)], 'unit': [C(ua), C(ub)]}, C(wt), Bn, seed)


def t3_calibration(cfg):
    """The registered end-to-end calibration of the pooled T3 design (review r2, R2-3): certified only when the file exists, equals its
    registered digest and certifies the registered design in every calibration world that formed intervals."""
    E = cfg['evaluation']; T = E.get('pooled_t3') or {}; p = T.get('certification'); out = dict(design=T.get('design'), block_m=T.get('block_m'), certified=False)
    if not p: return dict(out, reason='no calibration registered')
    from .common import resolve
    f = resolve(p)
    if not Path(f).exists() or sha_file(f) != T.get('certification_sha256'): return dict(out, reason='calibration file missing or differs from its registered digest', file=str(f))
    j = load_json(f); worlds = j.get('worlds', {}); ok = [w for w, v in worlds.items() if (v.get('designs', {}).get(T['design']) or {}).get('intervals')]
    cert = bool(ok) and all(worlds[w]['designs'][T['design']].get('certified') for w in ok) and (j.get('invariance', {}).get(T['design']) or {}).get('radius_order_invariant') is True
    return dict(out, certified=cert, file=str(f), sha256=sha_file(f), worlds_with_intervals=ok, reason=None if cert else 'the registered design is not certified in every calibration world')


def _state(c):
    iv = c.get('interval') or {}
    if c.get('passed'): return 'holds'
    if iv.get('status') in ('unavailable', 'unsupported') or iv.get('status') is None: return 'unsupported (' + str(iv.get('reason')) + ')'
    if iv.get('status') != 'ok': return 'withheld (' + str(iv.get('reason')) + ')'
    if c.get('calibration', {}).get('certified') is False: return 'uncalibrated (' + str(c['calibration'].get('reason')) + ')'
    return 'fails'


def readings_of(res):
    """Scoped readings (review r2, R2-1): held-out pair prediction (T1 and T2) and recurring-contrast fidelity (T3 with a certified pooled
    interval, and the ordering criterion T4) are SEPARATE statements; the combined recurring-geographic-contrast statement needs both; the
    trainable statements additionally need every representation check (R1 to R4) explicitly true. Failed, unsupported, withheld and
    uncalibrated endpoints are named; a negative or mixed outcome never weakens a criterion."""
    def part(c):
        pair = bool(c['T1']['passed'] and c['T2']['passed']); rec = bool(c['T3']['passed'] and c['T4']['passed'])
        pp = 'held-out photograph-pair prediction improves without loss of photograph prediction (T1 and T2 hold)' if pair else f"pair prediction NOT established (T1 {_state(c['T1'])}; T2 {'holds' if c['T2']['passed'] else 'fails or withheld'})"
        t4 = 'holds' if c['T4']['passed'] else ('fails at ' + ', '.join(r for r, v in c['T4']['per_radius'].items() if v is False) if any(v is False for v in c['T4']['per_radius'].values()) else 'unavailable')
        rc = 'recurring node-pair contrast fidelity improves (T3, certified pooled interval) with the ordering kept (T4)' if rec else f"recurring-contrast fidelity NOT established (T3 {_state(c['T3'])}; T4 {t4})"
        return pair, rec, pp, rc
    BA = res['comparisons']['B_vs_A']; CF = res['comparisons']['C_vs_C_f']; rep = res['representation']
    p1, r1, pp1, rc1 = part(BA); p2, r2, pp2, rc2 = part(CF)
    obj = ('the objective improves recurring geographic contrast: pair prediction AND recurring-contrast fidelity (T1 to T4 hold for B vs A)' if p1 and r1 else
           'the objective improves held-out pair prediction only; recurring geographic contrast is NOT established' if p1 else
           'the objective improves recurring-contrast fidelity only; pair prediction is NOT established' if r1 else 'NOT established for B vs A')
    rep_s = 'representation checks R1 to R4 hold explicitly in every pooled fold' if rep['all_hold'] else 'representation checks NOT established (a check fails or its evidence is missing, null, nonfinite or absent)'
    tr = ('the trainable representation adds: pair prediction AND recurring-contrast fidelity (T1 to T4 hold for C vs C_f) with R1 to R4' if p2 and r2 and rep['all_hold'] else
          'joint training improves held-out pair prediction with R1 to R4; recurring geographic contrast is NOT established for C vs C_f' if p2 and rep['all_hold'] else
          'joint training improves recurring-contrast fidelity with R1 to R4; pair prediction is NOT established for C vs C_f' if r2 and rep['all_hold'] else
          'NOT established for C vs C_f' + ('' if rep['all_hold'] else ' (representation checks not established)'))
    return dict(objective=dict(pair_prediction=pp1, recurring_contrast=rc1, statement=obj), trainable=dict(pair_prediction=pp2, recurring_contrast=rc2, representation=rep_s, statement=tr),
                attribution='B -> C_b: the fixed band-derived embedding constraint (a constrained output space, not an equivalent model); C_b -> C_f: the frozen pretrained representation (inputs, encoder and reconstruction pretraining together); C_f -> C: joint training (matched)',
                note='criteria are reported in full; a negative or mixed outcome never weakens them; the capture-clustered contrast ratio is reported, never targeted')


def pooled_compute(cfg, rsha, out, production=True):
    A = cfg['acceptance']; E = cfg['evaluation']; Bn, seed = E['bootstrap'], E['seed']; folds = list(cfg['plan']['final']['pooled']); data = {p: _load_fold(out, p, production) for p in folds}
    res = dict(acceptance_rule=A, acceptance_rule_digest=digest(A), recipe_sha256=rsha, folds=folds, comparisons={}, representation={}, consumed={p: dict(complete_json_sha256=sha_file(ST.run_dir(out, p) / 'evaluation' / 'complete.json'), rows_npz_sha256=c['rows_npz_sha256'], parts=c['parts']) for p, (r_, pt, s_, c) in data.items()},
               code=code_hashes(), written=None)
    ident = Path(out) / 'inputs' / 'identity.json'; res['inputs_identity_sha256'] = sha_file(ident) if ident.exists() else None
    # T2 rows
    R = {k: np.concatenate([d[0][k] for d in data.values()]) for k in set.intersection(*[set(d[0]) for d in data.values()])}
    if production and len(np.unique(R['rows'])) != len(R['rows']): raise ValueError('a row is scored twice across the campaign folds')
    margins = {}
    for sp in ('image', 'rel'):
        key = 'es_image' if sp == 'image' else 'es_rel'
        if f'A_pp__{key}' in R and f'r3_multires__{key}' in R:
            b0 = K.multiway_bootstrap(R[f'A_pp__{key}'] - R[f'r3_multires__{key}'], {'block': [R['block']], 'unit': [R['unit']]}, R['weight'], Bn, seed)
            margins[sp] = max(A['margin_fraction'] * abs(b0['estimate']), A['margin_floor'])
    def row_diff(a, b, key): return K.multiway_bootstrap(R[f'{a}_pp__{key}'] - R[f'{b}_pp__{key}'], {'block': [R['block']], 'unit': [R['unit']]}, R['weight'], Bn, seed) if f'{a}_pp__{key}' in R and f'{b}_pp__{key}' in R else dict(status='unavailable', reason=f'{a} or {b} absent', lo=None, hi=None, estimate=None)
    # T1 pairs (different units), equal weight per (fold, bin) cell
    P = [(p, d[1]['pairs_eval_diff']) for p, d in data.items() if 'pairs_eval_diff' in d[1] and len(d[1]['pairs_eval_diff'].get('i', []))]
    def pair_diff(a, b):
        recs = [(p, z) for p, z in P if f'S_{a}_pp' in z and f'S_{b}_pp' in z]
        if not recs: return dict(status='unavailable', reason='no held-out pair of different units', lo=None, hi=None, estimate=None)
        v, wt, bi, bj, ui, uj = [], [], [], [], [], []
        for p, z in recs:
            cell = z['bin'].astype(np.int64); cnt = np.bincount(cell); v.append(z[f'S_{a}_pp'] - z[f'S_{b}_pp']); wt.append(1.0 / cnt[cell]); bi.append(z['block_i']); bj.append(z['block_j']); ui.append(z['unit_i']); uj.append(z['unit_j'])
        return K.multiway_bootstrap(np.concatenate(v), {'block': [np.concatenate(bi), np.concatenate(bj)], 'unit': [np.concatenate(ui), np.concatenate(uj)]}, np.concatenate(wt), Bn, seed)
    # T3 / T4 recurring node pairs, equal weight per (fold, radius) cell; node ids made unique per (fold, radius)
    def node_records(a):
        out_ = []
        for fi, (p, d) in enumerate(data.items()):
            for r in E['recurring_radii_m']:
                z = d[1].get(f'recurring_r{r:g}')
                if z is None or not len(z.get('a', [])) or f'pred_{a}_pp' not in z: continue
                su = z['supported'].astype(bool)
                if su.any(): out_.append((z, su))
        return out_
    cal = t3_calibration(cfg)
    def node_diff(a, b):
        recs = [(z, su) for z, su in node_records(a) if f'pred_{b}_pp' in z]
        if not recs: return dict(status='unavailable', reason='no supported node pair (fold 0 has a single held-out unit)', lo=None, hi=None, estimate=None)
        if any(k not in z for z, su in recs for k in ('ca_e', 'ca_n', 'cb_e', 'cb_n')): return dict(status='unavailable', reason='node centres absent from the recurring records', lo=None, hi=None, estimate=None)
        return pooled_t3(recs, a, b, cfg['evaluation']['pooled_t3'], Bn, seed)
    def spearman(a):
        out_ = {}
        for r in E['recurring_radii_m']:
            o, q = [], []
            for p, d in data.items():
                z = d[1].get(f'recurring_r{r:g}')
                if z is None or not len(z.get('a', [])) or f'pred_{a}_pp' not in z: continue
                su = z['supported'].astype(bool); o.append(z['obs'][su]); q.append(z[f'pred_{a}_pp'][su])
            out_[str(r)] = float(spearmanr(np.concatenate(o), np.concatenate(q)).correlation) if o and len(np.concatenate(o)) > 2 else None
        return out_
    for a, b in COMPARISONS:
        t1 = pair_diff(a, b); t2 = dict(bands=row_diff(a, b, 'es_bands'), image=row_diff(a, b, 'es_image'), rel=row_diff(a, b, 'es_rel')); t3 = node_diff(a, b); sa, sb = spearman(a), spearman(b)
        t4 = {r: (None if sa[r] is None or sb[r] is None else bool(sa[r] >= sb[r] - A['spearman_tolerance'])) for r in sa}
        crit = dict(T1=dict(interval=t1, passed=ok_upper(t1, 0.0)), T2=dict(intervals=t2, margins=margins, passed=bool(ok_upper(t2['bands'], A['bands_margin'], False) and all(ok_upper(t2[sp], margins.get(sp, A['margin_floor']), False) for sp in ('image', 'rel')))),
                    T3=dict(interval=t3, calibration=cal, passed=bool(ok_upper(t3, 0.0) and cal['certified'])), T4=dict(spearman=dict(a=sa, b=sb), per_radius=t4, passed=bool(t4) and all(v is True for v in t4.values())))
        res['comparisons'][f'{a}_vs_{b}'] = crit
    # representation (R1 to R4) per fold from the scores
    res['representation'] = representation_verdict({p: d[2].get('representation', {}) for p, d in data.items()}, A, folds)
    res['readings'] = readings_of(res)
    return res


def _canon(x): return json.dumps(json.loads(json.dumps(x, default=str)), sort_keys=True)


def pooled_stage(cfg, rsha, out, log, production=True):
    res = pooled_compute(cfg, rsha, out, production); res['written'] = now(); save_json(Path(out) / 'pooled' / 'pooled.json', res)
    log('pooled: ' + json.dumps(res['readings'])); return 0


def verify_pooled(cfg, out, production=True, rsha=None):
    out = Path(out)
    try: c = load_json(out / 'pooled' / 'pooled.json')
    except (FileNotFoundError, ValueError): return False, 'pooled verdict missing or unreadable'
    if c.get('acceptance_rule_digest') != digest(cfg['acceptance']): return False, 'the acceptance rule changed after pooling'
    if c.get('folds') != list(cfg['plan']['final']['pooled']): return False, 'pooled verdict covers another fold set'
    if rsha is not None and c.get('recipe_sha256') != rsha: return False, 'pooled verdict binds another recipe'
    if production and c.get('code') != code_hashes(): return False, 'pooled verdict binds different code'
    ident = out / 'inputs' / 'identity.json'
    if c.get('inputs_identity_sha256') != (sha_file(ident) if ident.exists() else None): return False, 'pooled verdict binds another inputs identity'
    try: r = pooled_compute(cfg, c.get('recipe_sha256'), out, production)
    except ValueError as e: return False, f'recomputation refused: {e}'
    for k in ('comparisons', 'representation', 'readings', 'consumed', 'folds'):
        if _canon(r[k]) != _canon(c.get(k)): return False, f'pooled field {k} differs from its recomputation'
    return True, dict(folds=len(c['folds']), recomputed=True, readings=c['readings'])


def final_marker_path(out): return Path(out) / 'logs' / 'final.done'


def verify_final(cfg, out, rsha, production=True, check_marker=True):
    out = Path(out); ok, info = verify_pooled(cfg, out, production, rsha)
    if not ok: return False, f'pooled: {info}'
    rp = out / 'engineering_receipt.json'
    try: rc = load_json(rp)
    except (FileNotFoundError, ValueError): return False, 'final receipt missing or unreadable'
    pooled_sha = sha_file(out / 'pooled' / 'pooled.json'); rel = rc.get('release') or {}
    if production and rc.get('mode') != 'production': return False, 'the receipt is not a production receipt'
    if (rel.get('pooled') or {}).get('sha256') != pooled_sha: return False, 'the receipt was written for another pooled verdict'
    if (rc.get('recipe') or {}).get('sha256') != rsha: return False, 'the receipt binds another recipe'
    if production:
        from .common import REPO, SCRIPTS
        expected_scripts = {str(p.relative_to(REPO)): sha_file(p) for p in sorted(SCRIPTS.glob('*')) if p.suffix in ('.py', '.sh')}
        expected_code = dict(package_and_dependencies=code_hashes(), scripts=expected_scripts)
        if rc.get('code') != expected_code: return False, 'the receipt binds different code'
    ver = rel.get('verification') or {}
    if production and (not ver or not all(v.get('ok') for v in ver.values())): return False, 'the receipt does not record verified lanes'
    if check_marker:
        try: mk = load_json(final_marker_path(out))
        except (FileNotFoundError, ValueError): return False, 'final.done missing or unreadable'
        if mk.get('pooled_sha256') != pooled_sha or mk.get('receipt_sha256') != sha_file(rp): return False, 'final.done does not match the final bundle'
    return True, dict(pooled=info, pooled_sha256=pooled_sha, receipt_sha256=sha_file(rp))


def write_final_marker(out):
    out = Path(out); save_json(final_marker_path(out), dict(pooled_sha256=sha_file(out / 'pooled' / 'pooled.json'), receipt_sha256=sha_file(out / 'engineering_receipt.json'), written=now(), note='a hint only: completion is decided by release.verify_final'))
