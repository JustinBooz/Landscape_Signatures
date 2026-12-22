"""Release semantics (the r3 rules, this generation's artefacts): ONE plan executed by the driver and checked by the verifier; completion
verified from the artefacts themselves (never from markers); evaluations authenticated through their completion records; a persisted
deadline budget; the pooled acceptance stage over the five campaign folds.

  plan_lines(cfg, lane)         'required|optional <group> <stage> [args]' in execution order (a failed required stage skips the rest of its group)
  authenticate_evaluation       payload digests, rows actually scored, protocol rows vs the bound inputs identity, atoms (r3 or own), every fit
                                consumed (model, binding, residual diagnostics) and the r3 baseline payloads consumed, all still as recorded
  verify(cfg, out, lane)        every required artefact complete, digest-checked, written by the current code; evaluations unbounded with a
                                panel for every required fit; optional outcomes listed, never required
  pooled_stage                  the FROZEN acceptance rule (recipe 'acceptance') on the five authenticated campaign-fold evaluations; descriptive
                                pooling over folds: intervals are conditional on the five fitted models (500 m row blocks of the pooled rows),
                                folds are not replicates, and no interval is formed from fold means or overlapping map nodes
  verify_pooled                 the pooled verdict is bound to the planned fold set, recipe, code and inputs identity, every payload it consumed
                                still authenticates with its recorded hashes, and the verdict equals its deterministic RECOMPUTATION field by
                                field (review r1, R1-4)
  verify_final                  the whole final bundle: verify_pooled, the production receipt (bound to that pooled verdict, the recipe and the
                                code, every certification reference unchanged, verified lanes) and the final.done marker's digests; final.done
                                alone is only a hint"""
from pathlib import Path
import numpy as np, torch
from .common import R3_OUT, save_json, load_json, sha_file, sha_array, now, code_hashes, digest


def model_cap(path):
    """(bounded, epochs_cap) recorded INSIDE a fit's model file (sha-bound wherever it is consumed): the root of a fit's epoch-cap label."""
    ck = torch.load(path, map_location='cpu', weights_only=False); return ck.get('bounded'), ck.get('epochs_cap')
from biel_field_ms_r3 import release as R3R

budget = R3R.budget   # the r3 persisted deadline (written once at the first lane start; extending it is an explicit edit)
LAW_OF_FIT = dict(control=('control',), sc=('sc_pp', 'sc_any', 'sc_shared'), sc_free=('free',), sc_weak=('weak_pp', 'weak_shared'))


def tag(protocol): return protocol.replace(':', '_')


def plan_lines(cfg, lane):
    L = cfg['plan']['lanes'][lane]; out = []
    for s in L['setup']: out.append(('required', 'setup', s, ()))
    for p in L['protocols']:
        g = p['protocol']
        for s in p.get('pre', []): out.append(('required', g, s, ('--protocol', g)))
        for v in p['required_fits']: out.append(('required', g, 'fit', ('--protocol', g, '--variant', v)))
        for v in p.get('optional_fits', []): out.append(('optional', g, 'fit', ('--protocol', g, '--variant', v)))
        out.append(('required', g, 'evaluate', ('--protocol', g)))
    for item in L['post']:
        if item[0] == 'export': out.append(('required', 'post', 'export', ('--protocol', item[1], '--export-name', item[2])))
        elif item[0] == 'examples': out.append(('required', 'post', 'examples', ('--export-name', item[1])))
        else: raise ValueError(f'unknown post stage {item}')
    return out


def authenticate_evaluation(out, protocol, production=True):
    """(ok, info, record) for runs/<protocol>/evaluation, from its completion record."""
    rd = Path(out) / 'runs' / tag(protocol); ev = rd / 'evaluation'
    try: c = load_json(ev / 'complete.json')
    except FileNotFoundError: return False, 'no completion record (evaluation incomplete)', None
    if c.get('status') != 'complete' or c.get('protocol') != protocol: return False, 'completion record of another protocol or incomplete', c
    if sha_file(ev / 'rows.npz') != c['rows_npz_sha256']: return False, 'rows.npz differs from the digest written at completion', c
    if sha_file(ev / 'scores.json') != c['scores_json_sha256']: return False, 'scores.json differs from the digest written at completion', c
    if c.get('description_npz_sha256') is not None and sha_file(ev / 'description_rows.npz') != c['description_npz_sha256']: return False, 'description_rows.npz differs from the digest written at completion', c
    with np.load(ev / 'rows.npz') as z: rows = np.asarray(z['rows'], np.int64)
    if sha_array(rows) != c['evaluated_rows_sha256']: return False, 'rows.npz holds other rows than the evaluation scored', c
    if production and c.get('bounded'): return False, f"bounded evaluation ({c.get('evaluated_rows')} rows)", c
    try: ident = load_json(Path(out) / 'inputs' / 'identity.json')['protocols'][protocol]
    except (FileNotFoundError, KeyError): return False, 'protocol absent from the bound inputs identity', c
    if any(ident.get(f'{k}_rows_sha256') != v for k, v in c['protocol_rows'].items()): return False, 'protocol rows differ from the bound inputs identity', c
    if production:
        exp = c['protocol_rows']['scored'] if ident['sizes']['scored'] else c['protocol_rows']['stop']
        if c['evaluated_rows_sha256'] != exp: return False, "evaluated rows are not the protocol's full evaluated set", c
    adir = (R3_OUT if c['atoms']['source'] == 'r3' else Path(out)) / 'runs' / tag(protocol) / 'atoms'
    try: am = load_json(adir / 'atoms.json')
    except FileNotFoundError: return False, 'atoms record missing', c
    if am.get('binding') != c['atoms']['binding'] or am.get('atoms_npz_sha256') != c['atoms']['npz_sha256'] or sha_file(adir / 'atoms.npz') != c['atoms']['npz_sha256']: return False, 'atoms changed after the evaluation consumed them', c
    for v, f in c['fits'].items():
        try: st = load_json(rd / 'fits' / v / 'status.json')
        except FileNotFoundError: return False, f'fit {v} consumed by the evaluation is missing', c
        if st.get('binding') != f['binding'] or st.get('field_model_sha256') != f['model_sha256'] or sha_file(rd / 'fits' / v / 'field_model.pt') != f['model_sha256']: return False, f'fit {v} changed after the evaluation consumed it', c
        if f.get('residuals_npz_sha256') is not None and sha_file(rd / 'fits' / v / 'residuals.npz') != f['residuals_npz_sha256']: return False, f'residual diagnostics of {v} changed after the evaluation consumed them', c
        if production and (st.get('bounded') or st.get('epochs_cap') is None): return False, f"fit {v} is a bounded engineering fit (epoch cap {st.get('epochs_cap')})", c
        if production:
            mb, mc = model_cap(rd / 'fits' / v / 'field_model.pt')
            if mb is not False or mc != st.get('epochs_cap'): return False, f"fit {v}: its model file records a bounded engineering fit (epoch cap {mc}) whatever its status says", c
    if c.get('r3'):
        e3 = R3_OUT / 'runs' / tag(protocol) / 'evaluation'
        if sha_file(e3 / 'complete.json') != c['r3']['evaluation_complete_sha256'] or sha_file(e3 / 'rows.npz') != c['r3']['rows_npz_sha256']: return False, 'the r3 baseline payload changed after the evaluation consumed it', c
    return True, dict(rows=c['evaluated_rows'], fits=sorted(c['fits'])), c


def _check(out, stage, args, production, code=None):
    a = dict(zip(args[0::2], args[1::2])); out = Path(out); p = a.get('--protocol'); rd = out / 'runs' / tag(p) if p else None
    def stale(j): return code is not None and j.get('code') is not None and j['code'] != code
    try:
        if stage == 'inputs':
            j = load_json(out / 'inputs' / 'identity.json'); sc = out / 'inputs' / 'capture_time_sidecar.parquet'; m = load_json(sc.with_suffix('.json')); vs = out / 'inputs' / 'view_sidecar.parquet'
            if sha_file(sc) != m['sidecar_sha256']: return False, 'sidecar differs from its recorded sha256'
            if sha_file(vs) != j['view_sidecar']['sha256']: return False, 'view sidecar differs from its recorded sha256'
            if stale(j): return False, 'inputs bound by different code'
            return True, dict(protocols=len(j.get('protocols', {})))
        if stage == 'overlap':
            j = load_json(rd / 'overlap' / 'overlap.json')
            if j.get('status') != 'complete' or sha_file(rd / 'overlap' / 'overlap.npz') != j.get('overlap_npz_sha256'): return False, 'overlap incomplete or changed'
            if stale(j): return False, 'overlap built by different code'
            return True, dict(campaigns=j.get('campaigns'))
        if stage == 'atoms':
            if p.startswith('campaign_fold:'):
                j = load_json(R3_OUT / 'runs' / tag(p) / 'atoms' / 'atoms.json'); ident = load_json(out / 'inputs' / 'identity.json')['protocols'][p]['r3']
                ok = j.get('binding') == ident['atoms_binding'] and sha_file(R3_OUT / 'runs' / tag(p) / 'atoms' / 'atoms.npz') == ident['atoms_npz_sha256']
                return ok, ('r3 atoms (authenticated)' if ok else 'r3 atoms changed since the inputs were bound')
            j = load_json(rd / 'atoms' / 'atoms.json')
            if j.get('status') != 'complete' or sha_file(rd / 'atoms' / 'atoms.npz') != j.get('atoms_npz_sha256'): return False, 'atoms incomplete or changed'
            if stale(j): return False, 'atoms built by different code'
            return True, dict(M=j.get('M'))
        if stage == 'fit':
            f = rd / 'fits' / a['--variant']; j = load_json(f / 'status.json')
            if j.get('status') != 'complete': return False, f'status {j.get("status")}'
            if sha_file(f / 'field_model.pt') != j.get('field_model_sha256'): return False, 'field_model.pt differs from its recorded sha256'
            if j.get('residuals_npz_sha256') is not None and sha_file(f / 'residuals.npz') != j['residuals_npz_sha256']: return False, 'residuals.npz differs from its recorded sha256'
            if (f / 'fit_record.json').exists() and stale(load_json(f / 'fit_record.json')): return False, 'fit built by different code'
            if production and (j.get('bounded') or j.get('epochs_cap') is None): return False, f"bounded engineering fit (epoch cap {j.get('epochs_cap')}): refused in production"
            if production and model_cap(f / 'field_model.pt') != (False, j.get('epochs_cap')): return False, 'bounded engineering fit (its model file records an engineering epoch cap): refused in production'
            return True, dict(stopped_by=j.get('stopped_by'), epochs_run=j.get('epochs_run'), best_epoch=j.get('best_epoch'), epochs_cap=j.get('epochs_cap'))
        if stage == 'evaluate':
            ok, info, c = authenticate_evaluation(out, p, production)
            if not ok: return False, info
            j = load_json(rd / 'evaluation' / 'scores.json')
            if stale(j) or (code is not None and c.get('code') != code): return False, 'evaluation written by different code'
            return True, dict(rows=j.get('rows'), law_names=sorted(j.get('laws', {})))
        if stage == 'export':
            d = out / 'export' / a['--export-name']; m = load_json(d / 'manifest.json'); bad = [n for n, s in m['files'].items() if sha_file(d / n) != s]
            if stale(m): return False, 'export written by different code'
            if production and m.get('bounded') is not False: return False, 'export built from bounded engineering fits (or a manifest without the label): refused in production'
            if production:
                Fd = torch.load(d / 'fields.pt', map_location='cpu', weights_only=False)
                if any(Fd.get(v, {}).get('bounded') is not False or Fd.get(v, {}).get('epochs_cap') != r.get('epochs_cap') for v, r in m['fits'].items()): return False, 'export fields record bounded engineering fits: refused in production'
            return (not bad), (f'changed files {bad}' if bad else dict(files=len(m['files'])))
        if stage == 'examples':
            j = load_json(out / 'export' / a['--export-name'] / 'examples.json'); m = load_json(out / 'export' / a['--export-name'] / 'manifest.json')
            if j.get('manifest_sha256') != sha_file(out / 'export' / a['--export-name'] / 'manifest.json'): return False, 'examples were written against another export'
            return ('written' in j), dict(places=len(j.get('places', [])), campaigns=len(j.get('campaigns', [])))
    except FileNotFoundError as e: return False, f'missing: {e.filename}'
    except Exception as e: return False, f'{type(e).__name__}: {e}'
    return False, f'unknown stage {stage}'


def verify(cfg, out, lane, production=True):
    rec = dict(lane=lane, production=production, required=[], optional=[], ok=True, written=now()); lines = plan_lines(cfg, lane); req = {}; code = code_hashes() if production else None
    for kind, g, st, args in lines:
        if st == 'fit' and kind == 'required': a = dict(zip(args[0::2], args[1::2])); req.setdefault(a['--protocol'], []).append(a['--variant'])
    for kind, g, st, args in lines:
        ok, info = _check(out, st, args, production, code); item = dict(group=g, stage=st, args=list(args), ok=bool(ok), info=info)
        if ok and st == 'evaluate':
            p = dict(zip(args[0::2], args[1::2]))['--protocol']; miss = [f'{v}:{l}' for v in req.get(p, []) for l in LAW_OF_FIT[v] if l not in info['law_names']]
            if miss: item.update(ok=False, info=f'evaluation lacks panels of required fits {miss}')
            else: item['info'] = {k: v for k, v in info.items() if k != 'law_names'}
        rec['required' if kind == 'required' else 'optional'].append(item)
        if kind == 'required' and not item['ok']: rec['ok'] = False
    rec['missing_required'] = [f"{i['stage']} {' '.join(i['args'])}: {i['info']}" for i in rec['required'] if not i['ok']]
    rec['optional_absent'] = [f"{i['stage']} {' '.join(i['args'])}: {i['info']}" for i in rec['optional'] if not i['ok']]
    rec['code'] = code_hashes(); return rec


# ------------------------------------------------------------------------------------------------------------------ pooled acceptance
def _bb(values, blocks, weights, n, seed):
    from biel_field_ms_r3.evaluate import bb
    return bb(values, blocks, weights, n, seed)


def _canon(x):
    """The value exactly as save_json stores it (numpy scalars and arrays included), for field-by-field comparison."""
    import json
    return json.dumps(json.loads(json.dumps(x, default=str)), sort_keys=True)


def pooled_stage(cfg, rsha, out, log, production=True):
    """Compute the pooled verdict and write it (pooled/pooled.json)."""
    res = pooled_compute(cfg, rsha, out, production); res['written'] = now(); save_json(Path(out) / 'pooled' / 'pooled.json', res)
    log(f"pooled: accepted={res['accepted']}; {res['reading']}"); return 0


def pooled_compute(cfg, rsha, out, production=True):
    """The frozen acceptance rule on the pooled campaign-fold evaluations (recipe 'acceptance'; its digest is recorded and re-checked). Pure:
    returns the verdict without writing (deterministic: fixed bootstrap seed), so verification can recompute it."""
    A = cfg['acceptance']; E = cfg['evaluation']; Bn, seed = E['bootstrap'], E['seed']; out = Path(out); folds = cfg['plan']['final']['pooled']; consumed = {}; R = []; Sx = {}
    for p in folds:
        ok, info, c = authenticate_evaluation(out, p, production)
        if not ok: raise ValueError(f'{p} refused for pooling: {info}')
        ev = out / 'runs' / tag(p) / 'evaluation'; consumed[p] = dict(rows_npz_sha256=c['rows_npz_sha256'], scores_json_sha256=c['scores_json_sha256'], description_npz_sha256=c.get('description_npz_sha256'), complete_json_sha256=sha_file(ev / 'complete.json'),
                                                                     evaluated_rows_sha256=c['evaluated_rows_sha256'], fits={v: f['model_sha256'] for v, f in sorted(c['fits'].items())})
        with np.load(ev / 'rows.npz') as z: R.append({k: z[k] for k in z.files})
        Sx[p] = load_json(ev / 'scores.json')
    keys = set.intersection(*[set(r) for r in R]); P = {k: np.concatenate([r[k] for r in R]) for k in keys}
    if production and len(np.unique(P['rows'])) != len(P['rows']): raise ValueError('a row is scored twice across the campaign folds')
    D = []
    for p in folds:
        dn = out / 'runs' / tag(p) / 'evaluation' / 'description_rows.npz'
        with np.load(dn) as z: D.append({k: z[k] for k in z.files})
    dk = set.intersection(*[set(d) for d in D]); PD = {k: np.concatenate([d[k] for d in D]) for k in dk}
    w, blk = P['weight'], P['block']; res = dict(acceptance_rule=A, acceptance_rule_digest=digest(A), recipe_sha256=rsha, folds=folds, rows=int(len(P['rows'])), criteria={}, attribution={}, display_unweighted={}, per_fold={}, per_provider={}, written=None)
    def diff(a, b, sp):
        ka = [k for k in (f'{a}__es_{sp}',) + ((f'{a}__es_img',) if sp == 'image' else ()) if k in P]; kb = [k for k in (f'{b}__es_{sp}',) + ((f'{b}__es_img',) if sp == 'image' else ()) if k in P]
        if not ka or not kb: raise ValueError(f'pooled rows lack {a} or {b} in {sp}')
        return P[ka[0]] - P[kb[0]]
    def crit(name, a, b, sp, rule, thr=0.0):
        d = diff(a, b, sp); iv = _bb(d, blk, w, Bn, seed); uw = _bb(d, blk, None, Bn, seed)
        passed = (iv['hi'] < thr) if rule == 'upper_below' else (iv['hi'] <= thr)
        res['display_unweighted'][name] = uw; return dict(comparison=f'{a} - {b}', space=sp, rule=f'{rule} {thr:+.5f}', interval=iv, passed=bool(passed))
    res['criteria']['E1_primary'] = crit('E1_primary', 'sc_pp', 'r3_multires', 'bands', 'upper_below')
    fold_iv = {p: Sx[p]['paired'].get('sc_pp_minus_r3_multires__bands') for p in folds}; worse = [p for p, iv in fold_iv.items() if iv is None or iv['lo'] > 0]
    res['criteria']['U1_no_fold_worse'] = dict(rule='no fold whose sc_pp - r3_multires band interval lies entirely above zero', per_fold=fold_iv, worse=worse, passed=not worse)
    res['criteria']['P0_beyond_provider'] = crit('P0_beyond_provider', 'sc_pp', 'blind_provider', 'bands', 'upper_below')
    for name, sp in (('P1_content', 'image'), ('P2_relations', 'rel')):
        base = _bb(diff('r3_multires', 'r3_blind', sp), blk, w, Bn, seed); margin = max(A['margin_fraction'] * abs(base['mean']), A['margin_floor'])
        res['criteria'][name] = dict(crit(name, 'sc_pp', 'r3_multires', sp, 'upper_at_most', margin), margin=dict(value=margin, rule=f"max({A['margin_fraction']} x |pooled r3_multires - r3_blind| ({base['mean']:+.5f}), {A['margin_floor']})"))
    radii = [r for r in E['area_radii_m'] if all(str(r) in Sx[p]['area'] and 'contrasts' in Sx[p]['area'][str(r)] and Sx[p]['area'][str(r)]['contrasts'].get('pairs', 0) >= A['min_contrast_pairs'] for p in folds)]
    p3 = dict(rule=f"at every area radius with >= {A['min_contrast_pairs']} contrast pairs in every fold: mean over folds of Spearman(held-out, sc_pp contrasts) >= that of r3_multires - {A['spearman_tolerance']}, and the mean over folds of the sc_pp / held-out mean-contrast ratio >= {A['contrast_ratio_fraction']} x that of r3_multires (descriptive; no interval)",
              radii=radii, per_radius={}, passed=bool(radii))
    for r in radii:
        C = [Sx[p]['area'][str(r)]['contrasts'] for p in folds]; sp_t = float(np.mean([c['spearman_held_vs_sc_pp'] for c in C])); sp_b = float(np.mean([c['spearman_held_vs_r3_multires'] for c in C]))
        ra_t = float(np.mean([c['mean']['sc_pp'] / c['mean']['held'] for c in C])); ra_b = float(np.mean([c['mean']['r3_multires'] / c['mean']['held'] for c in C]))
        ok = (sp_t >= sp_b - A['spearman_tolerance']) and (ra_t >= A['contrast_ratio_fraction'] * ra_b); p3['per_radius'][str(r)] = dict(spearman_sc_pp=sp_t, spearman_r3_multires=sp_b, ratio_sc_pp=ra_t, ratio_r3_multires=ra_b, passed=bool(ok)); p3['passed'] = p3['passed'] and ok
    if not radii: p3['status'] = 'not evaluable: no radius with enough contrast pairs in every fold (acceptance fails closed)'
    res['criteria']['P3_between_place_variation'] = p3
    blind_ref = 'r3_blind_capture'; d1 = {}
    for sp in ('bands', 'image', 'rel'):
        ka, kb = f'sc_full_capture__es_{sp}', f'{blind_ref}__es_{sp}'
        if ka not in PD or kb not in PD: d1[sp] = dict(passed=False, status='description panel missing'); continue
        iv = _bb(PD[ka] - PD[kb], PD['block'], PD['weight'], Bn, seed); d1[sp] = dict(interval=iv, passed=bool(iv['hi'] < 0))
    res['criteria']['D1_description'] = dict(rule='in-sample (fit rows, own capture masked): the shared + own-campaign law beats the location-blind law in bands, image and relations (upper bound < 0)', spaces=d1, passed=all(v['passed'] for v in d1.values()))
    for name, a, b, sp in (('A1_vs_control', 'sc_pp', 'control', 'bands'), ('A2_vs_residual_free', 'sc_pp', 'free', 'bands'), ('A3_location_only', 'sc_any', 'r3_multires', 'bands'), ('control_vs_atom', 'control', 'r3_multires', 'bands'),
                           ('free_vs_control', 'free', 'control', 'bands'), ('shared_vs_atom', 'sc_shared', 'r3_multires', 'bands'), ('weak_vs_registered', 'weak_pp', 'sc_pp', 'bands'), ('atom_vs_blind', 'r3_multires', 'r3_blind', 'bands')):
        try: d = diff(a, b, sp)
        except ValueError as e: res['attribution'][name] = dict(status=str(e)); continue
        res['attribution'][name] = dict(comparison=f'{a} - {b}', space=sp, weighted=_bb(d, blk, w, Bn, seed), unweighted=_bb(d, blk, None, Bn, seed))
    pv = P.get('stratum__provider')
    if pv is not None:
        d = diff('sc_pp', 'r3_multires', 'bands')
        for x in np.unique(pv): m = pv == x; res['per_provider'][str(int(x))] = dict(rows=int(m.sum()), E1_mean=float(np.sum(d[m] * w[m]) / np.sum(w[m])))
    for p in folds: res['per_fold'][p] = {k: Sx[p]['paired'].get(k) for k in ('sc_pp_minus_r3_multires__bands', 'sc_pp_minus_control__bands', 'sc_pp_minus_free__bands', 'sc_any_minus_r3_multires__bands', 'sc_pp_minus_blind_provider__bands')}
    names = ('E1_primary', 'U1_no_fold_worse', 'P0_beyond_provider', 'P1_content', 'P2_relations', 'P3_between_place_variation', 'D1_description'); acc = all(res['criteria'][n]['passed'] for n in names)
    def below(n): x = res['attribution'].get(n, {}).get('weighted'); return bool(x and x['hi'] < 0)
    if not acc: reading = 'NOT ACCEPTED: the frozen criteria are not all met (reported in full; the criteria are not weakened)'
    elif below('A1_vs_control') and below('A2_vs_residual_free'): reading = 'ACCEPTED: held-out-campaign prediction improves over the atom baseline beyond balancing (control) and beyond the residual-free limit (the campaign residuals add measurably)'
    elif below('A1_vs_control'): reading = 'ACCEPTED: improves beyond balancing, but not beyond the residual-free limit: the gain comes from cross-campaign (own-campaign-masked) fitting with balancing; the residuals add nothing measurable'
    else: reading = 'ACCEPTED on the primary endpoint, but not beyond the balancing-only control: the improvement is explained by campaign balancing'
    ident = Path(out) / 'inputs' / 'identity.json'
    res.update(accepted=bool(acc), reading=reading, caveat='The campaign folds are development comparisons already inspected in r3, not an untouched confirmatory test; folds and metrics are not independent replicates; intervals are conditional on the five fitted models.',
               consumed=consumed, inputs_identity_sha256=sha_file(ident) if ident.exists() else None, code=code_hashes(), written=None)
    return res


def verify_pooled(cfg, out, production=True, rsha=None):
    """(ok, info): the pooled verdict exists and is bound to the planned fold set (exact order), the acceptance rule, the recipe (rsha), the code
    (production) and the inputs identity; every consumed evaluation still authenticates with ALL its recorded hashes; and the stored verdict
    equals its recomputation from those payloads field by field (criteria, accepted, reading, attribution, per-fold and per-provider tables)."""
    out = Path(out); folds = list(cfg['plan']['final']['pooled'])
    try: c = load_json(out / 'pooled' / 'pooled.json')
    except FileNotFoundError: return False, 'pooled verdict missing'
    except ValueError: return False, 'pooled verdict unreadable'
    if c.get('acceptance_rule_digest') != digest(cfg['acceptance']): return False, 'the acceptance rule changed after pooling'
    if c.get('folds') != folds or sorted(c.get('consumed', {})) != sorted(folds): return False, f"pooled verdict covers another fold set ({c.get('folds')}; planned {folds})"
    if rsha is not None and c.get('recipe_sha256') != rsha: return False, 'pooled verdict bound to another recipe'
    if production and c.get('code') != code_hashes(): return False, 'pooled verdict written by different code'
    ident = out / 'inputs' / 'identity.json'
    if c.get('inputs_identity_sha256') != (sha_file(ident) if ident.exists() else None): return False, 'the inputs identity changed after pooling'
    for p in folds:
        d = c['consumed'][p]; ok, info, rec = authenticate_evaluation(out, p, production)
        if not ok: return False, f'{p}: {info}'
        now_ = dict(rows_npz_sha256=rec['rows_npz_sha256'], scores_json_sha256=rec['scores_json_sha256'], description_npz_sha256=rec.get('description_npz_sha256'), complete_json_sha256=sha_file(out / 'runs' / tag(p) / 'evaluation' / 'complete.json'),
                    evaluated_rows_sha256=rec['evaluated_rows_sha256'], fits={v: f['model_sha256'] for v, f in sorted(rec['fits'].items())})
        if _canon(now_) != _canon(d): return False, f'{p}: a consumed payload or its completion / description record changed after pooling'
    try: res = pooled_compute(cfg, c.get('recipe_sha256'), out, production)
    except ValueError as e: return False, f'the verdict cannot be recomputed: {e}'
    skip = {'written'} | (set() if production else {'code'})
    diff = sorted(k for k in set(res) | set(c) if k not in skip and _canon(res.get(k)) != _canon(c.get(k)))
    if diff: return False, f'the stored verdict differs from its recomputation in {diff}'
    return True, dict(folds=len(folds), accepted=c.get('accepted'), recomputed=True)


def final_marker_path(out): return Path(out) / 'logs' / 'final.done'


def verify_final(cfg, out, rsha, production=True, check_marker=True):
    """(ok, info) for the whole final bundle (review r1, R1-4): verify_pooled; the production receipt is bound to that pooled verdict, the recipe
    and the code, records verified lanes, and every certification reference it populated is unchanged; with check_marker, final.done records
    the digests of exactly this pooled verdict and receipt. A marker alone proves nothing."""
    out = Path(out); ok, info = verify_pooled(cfg, out, production, rsha)
    if not ok: return False, f'pooled: {info}'
    rp = out / 'engineering_receipt.json'
    try: rc = load_json(rp)
    except FileNotFoundError: return False, 'final receipt missing'
    except ValueError: return False, 'final receipt unreadable'
    pooled_sha = sha_file(out / 'pooled' / 'pooled.json'); rel = rc.get('release') or {}
    if production and rc.get('mode') != 'production': return False, 'the receipt is not a production receipt'
    if (rel.get('pooled') or {}).get('sha256') != pooled_sha: return False, 'the receipt was written for another pooled verdict'
    if (rc.get('recipe') or {}).get('sha256') != rsha: return False, 'the receipt binds another recipe'
    if production and (rc.get('code') or {}).get('package_and_dependencies') != code_hashes(): return False, 'the receipt binds different code'
    for name, ref in sorted((rc.get('certification') or {}).items()):
        if ref.get('status') == 'populated' and (not Path(ref['path']).exists() or sha_file(ref['path']) != ref.get('sha256')): return False, f'certification reference {name} changed since the receipt'
    ver = rel.get('verification') or {}
    if production and (not ver or not all(v.get('ok') for v in ver.values())): return False, 'the receipt does not record verified lanes'
    if check_marker:
        try: mk = load_json(final_marker_path(out))
        except (FileNotFoundError, ValueError): return False, 'final.done missing or unreadable'
        if mk.get('pooled_sha256') != pooled_sha or mk.get('receipt_sha256') != sha_file(rp): return False, 'final.done does not match the final bundle'
    return True, dict(pooled=info, pooled_sha256=pooled_sha, receipt_sha256=sha_file(rp))


def write_final_marker(out):
    """final.done = the digests of the verified pooled verdict and receipt (written only after verify_final passes without the marker)."""
    out = Path(out); save_json(final_marker_path(out), dict(pooled_sha256=sha_file(out / 'pooled' / 'pooled.json'), receipt_sha256=sha_file(out / 'engineering_receipt.json'), written=now(),
                                                            note='a hint only: completion is decided by release.verify_final on the final bundle'))
