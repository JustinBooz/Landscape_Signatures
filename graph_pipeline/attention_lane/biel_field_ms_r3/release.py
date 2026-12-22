"""Release semantics of the production run (review F6): ONE plan that the driver executes and the verifier checks, completion verified
from the artefacts themselves (never from markers), a persisted deadline budget, and the cross-protocol comparison.

  plan_lines(cfg, lane)   'required|optional <group> <stage> [args]' lines in execution order (setup group first; a failed required stage
                          skips the rest of its group; a failed setup stage skips the lane)
  verify(cfg, out, lane)  every required artefact of the lane exists, is complete, matches its recorded sha256 / binding and (production) is
                          unbounded; evaluations hold a panel for every required fit; optional outcomes are listed, not required
  budget(out, hours)      the generation's deadline: written ONCE (first lane start) and read by every later invocation, retry and lane;
                          extending it is a deliberate edit of budget.json (an authorisation decision), never automatic
  compare_stage           capture folds vs campaign folds, pooled over folds (each development row is scored once per family): per-row
                          paired differences and the distance / provider standardised comparison (evaluate.matched_across)
  authenticate_evaluation (review R4-2) an evaluation is accepted only through its completion record: the row-score payload and summary match
                          the digests written at completion, the rows it holds are the rows it scored, the protocol's row identities match the
                          bound inputs identity, and the atoms and fits it consumed are still the ones on disk (digest and binding)"""
import fcntl, json, os, time
from pathlib import Path
import numpy as np
from .common import save_json, load_json, sha_file, sha_array, now, code_hashes


def tag(protocol): return protocol.replace(':', '_')


def plan_lines(cfg, lane):
    L = cfg['plan']['lanes'][lane]; out = []
    for s in L['setup']: out.append(('required', 'setup', s, ()))
    for p in L['protocols']:
        g = p['protocol']; out.append(('required', g, 'atoms', ('--protocol', g)))
        for v in p['required_fits']: out.append(('required', g, 'fit', ('--protocol', g, '--variant', v)))
        for v in p['optional_fits']: out.append(('optional', g, 'fit', ('--protocol', g, '--variant', v)))
        out.append(('required', g, 'evaluate', ('--protocol', g)))
    for item in L['post']:
        if item[0] == 'export': out.append(('required', 'post', 'export', ('--protocol', item[1], '--variant', item[2], '--export-name', item[3])))
        elif item[0] == 'examples': out.append(('required', 'post', 'examples', ('--export-name', item[1])))
        else: raise ValueError(f'unknown post stage {item}')
    return out


def completion_record(folder, protocol, pr, scored_rows, bounded, atoms_manifest, fit_statuses, cert_rec, code):
    """The record an evaluation writes LAST (review R4-2)."""
    folder = Path(folder)
    return dict(status='complete', protocol=protocol, bounded=bool(bounded), rows_npz_sha256=sha_file(folder / 'rows.npz'), scores_json_sha256=sha_file(folder / 'scores.json'),
                evaluated_rows_sha256=sha_array(np.asarray(scored_rows, np.int64)), evaluated_rows=int(len(scored_rows)),
                protocol_rows=dict(fit=pr['fit_rows_sha256'], stop=pr['stop_rows_sha256'], scored=pr['scored_rows_sha256']),
                atoms=dict(binding=atoms_manifest['binding'], npz_sha256=atoms_manifest['atoms_npz_sha256']),
                fits={v: dict(binding=st['binding'], model_sha256=st.get('field_model_sha256')) for v, st in sorted(fit_statuses.items())},
                interval_certification=cert_rec.get('sha256'), code=code, written=now())


def authenticate_evaluation(out, protocol, production=True):
    """(ok, info, record) for runs/<protocol>/evaluation, from its completion record (review R4-2)."""
    rd = Path(out) / 'runs' / tag(protocol); ev = rd / 'evaluation'
    try: c = load_json(ev / 'complete.json')
    except FileNotFoundError: return False, 'no completion record (evaluation incomplete, or written before completion records existed)', None
    if c.get('status') != 'complete' or c.get('protocol') != protocol: return False, 'completion record of another protocol or incomplete', c
    if sha_file(ev / 'rows.npz') != c['rows_npz_sha256']: return False, 'rows.npz differs from the digest written at evaluation completion', c
    if sha_file(ev / 'scores.json') != c['scores_json_sha256']: return False, 'scores.json differs from the digest written at evaluation completion', c
    with np.load(ev / 'rows.npz') as z: rows = np.asarray(z['rows'], np.int64)
    if sha_array(rows) != c['evaluated_rows_sha256']: return False, 'rows.npz holds other rows than the evaluation scored', c
    if production and c.get('bounded'): return False, f"bounded evaluation ({c.get('evaluated_rows')} rows)", c
    try: ident = load_json(Path(out) / 'inputs' / 'identity.json')['protocols'][protocol]
    except (FileNotFoundError, KeyError): return False, 'protocol absent from the bound inputs identity', c
    if any(ident.get(f'{k}_rows_sha256') != v for k, v in c['protocol_rows'].items()): return False, 'protocol rows differ from the bound inputs identity', c
    if production:
        exp = c['protocol_rows']['scored'] if ident['sizes']['scored'] else c['protocol_rows']['stop']
        if c['evaluated_rows_sha256'] != exp: return False, 'evaluated rows are not the protocol\'s full scored set', c
    try: am = load_json(rd / 'atoms' / 'atoms.json')
    except FileNotFoundError: return False, 'atoms record missing', c
    if am.get('binding') != c['atoms']['binding'] or am.get('atoms_npz_sha256') != c['atoms']['npz_sha256']: return False, 'atoms changed after the evaluation consumed them', c
    if sha_file(rd / 'atoms' / 'atoms.npz') != c['atoms']['npz_sha256']: return False, 'atoms.npz differs from the digest the evaluation consumed', c
    for v, f in c['fits'].items():
        try: st = load_json(rd / 'fits' / v / 'status.json')
        except FileNotFoundError: return False, f'fit {v} consumed by the evaluation is missing', c
        if st.get('binding') != f['binding'] or st.get('field_model_sha256') != f['model_sha256']: return False, f'fit {v} changed after the evaluation consumed it', c
    return True, dict(rows=c['evaluated_rows'], fits=sorted(c['fits'])), c


def _check(out, stage, args, production, code=None):
    """(ok, info) for one plan line; with `code` (production), an artefact that recorded a different code identity is refused (stale code)."""
    a = dict(zip(args[0::2], args[1::2])); out = Path(out); p = a.get('--protocol'); rd = out / 'runs' / tag(p) if p else None
    def stale(j): return code is not None and j.get('code') is not None and j['code'] != code
    try:
        if stage == 'inputs':
            j = load_json(out / 'inputs' / 'identity.json'); sc = out / 'inputs' / 'capture_time_sidecar.parquet'; m = load_json(sc.with_suffix('.json'))
            if sha_file(sc) != m['sidecar_sha256']: return False, 'sidecar differs from its recorded sha256'
            return True, dict(protocols=len(j.get('protocols', {})))
        if stage == 'ladder': j = load_json(out / 'ladder' / 'ladder.json'); return ('written' in j), 'ladder.json'
        if stage == 'atoms':
            j = load_json(rd / 'atoms' / 'atoms.json')
            if stale(j): return False, 'atoms built by different code'
            if j.get('status') != 'complete': return False, f"atoms status {j.get('status')}"
            if sha_file(rd / 'atoms' / 'atoms.npz') != j.get('atoms_npz_sha256'): return False, 'atoms.npz differs from its recorded sha256'
            return True, dict(M=j.get('M'))
        if stage == 'fit':
            f = rd / 'fits' / a['--variant']; j = load_json(f / 'status.json')
            if j.get('status') != 'complete': return False, f'status {j.get("status")}'
            if sha_file(f / 'field_model.pt') != j.get('field_model_sha256'): return False, 'field_model.pt differs from its recorded sha256'
            if (f / 'fit_record.json').exists() and stale(load_json(f / 'fit_record.json')): return False, 'fit built by different code'
            return True, dict(stopped_by=j.get('stopped_by'), epochs_run=j.get('epochs_run'), best_epoch=j.get('best_epoch'))
        if stage == 'evaluate':
            ok, info, c = authenticate_evaluation(out, p, production)
            if not ok: return False, info
            j = load_json(rd / 'evaluation' / 'scores.json')
            if stale(j) or (code is not None and c.get('code') != code): return False, 'evaluation written by different code'
            return True, dict(scored_rows=j.get('scored_rows'), laws=len(j.get('laws', {})), law_names=sorted(j.get('laws', {})))
        if stage == 'export':
            d = out / 'export' / a['--export-name']; m = load_json(d / 'manifest.json'); bad = [n for n, s in m['files'].items() if sha_file(d / n) != s]
            return (not bad), (f'changed files {bad}' if bad else dict(files=len(m['files'])))
        if stage == 'examples': j = load_json(out / 'export' / a['--export-name'] / 'examples.json'); return ('written' in j), dict(places=len(j.get('places', [])))
    except FileNotFoundError as e: return False, f'missing: {e.filename}'
    except Exception as e: return False, f'{type(e).__name__}: {e}'
    return False, f'unknown stage {stage}'


def verify(cfg, out, lane, production=True):
    """Verification of a lane from its artefacts. Required fits must also appear as panels in their protocol's evaluation (an evaluation
    that silently skipped a required fit fails)."""
    rec = dict(lane=lane, production=production, required=[], optional=[], ok=True, written=now())
    lines = plan_lines(cfg, lane); req_fits = {}; code = code_hashes() if production else None
    for kind, g, st, args in lines:
        if st == 'fit' and kind == 'required': a = dict(zip(args[0::2], args[1::2])); req_fits.setdefault(a['--protocol'], []).append(a['--variant'])
    for kind, g, st, args in lines:
        ok, info = _check(out, st, args, production, code); item = dict(group=g, stage=st, args=list(args), ok=bool(ok), info=info)
        if ok and st == 'evaluate':
            p = dict(zip(args[0::2], args[1::2]))['--protocol']; miss = [v for v in req_fits.get(p, []) if f'field_{v}' not in info['law_names']]
            if miss: item.update(ok=False, info=f'evaluation lacks panels of required fits {miss}')
            else: item['info'] = {k: v for k, v in info.items() if k != 'law_names'}
        rec['required' if kind == 'required' else 'optional'].append(item)
        if kind == 'required' and not item['ok']: rec['ok'] = False
    rec['missing_required'] = [f"{i['stage']} {' '.join(i['args'])}: {i['info']}" for i in rec['required'] if not i['ok']]
    rec['optional_absent'] = [f"{i['stage']} {' '.join(i['args'])}: {i['info']}" for i in rec['optional'] if not i['ok']]
    rec['code'] = code_hashes(); return rec


def budget(out, hours):
    """The generation deadline, persisted once (first call) under a lock; later calls return the stored record unchanged."""
    p = Path(out) / 'budget.json'; p.parent.mkdir(parents=True, exist_ok=True)
    with open(Path(out) / '.budget.lock', 'w') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        if p.exists(): return load_json(p)
        t0 = time.time(); b = dict(started_unix=t0, started=now(), hours=float(hours), deadline_unix=t0 + 3600.0 * float(hours),
                                   note='written once at the first lane start; every invocation, retry and lane reads it; extending it is an explicit edit (authorisation), never automatic')
        save_json(p, b); return b


def compare_stage(cfg, out, log, family_a='capture_fold', family_b='campaign_fold', production=True):
    """Pooled over the folds of each family. Every development row is scored exactly once per family (both families partition the
    development rows), so the per-row paired difference of (law a - law b) between families is defined on the same photographs."""
    from .evaluate import matched_across
    E = cfg['evaluation']; out = Path(out); fams = {}; consumed = {}
    for fam in (family_a, family_b):
        R = []
        for k in range(5):
            # review R4-2: a fold's rows are pooled only after they authenticate against their completion record; the digests consumed are recorded
            ok, info, c = authenticate_evaluation(out, f'{fam}:{k}', production)
            if not ok: raise ValueError(f'{fam}:{k} refused for comparison: {info}')
            f = out / 'runs' / f'{fam}_{k}' / 'evaluation' / 'rows.npz'; consumed[f'{fam}:{k}'] = dict(rows_npz_sha256=c['rows_npz_sha256'], complete_json_sha256=sha_file(f.parent / 'complete.json'))
            R.append(dict(np.load(f)))
        keys = set.intersection(*[set(r) for r in R]); fams[fam] = {k: np.concatenate([r[k] for r in R]) for k in keys}
        if production and len(np.unique(fams[fam]['rows'])) != len(fams[fam]['rows']): raise ValueError(f'{fam}: a row is scored twice across folds')
    A, B = fams[family_a], fams[family_b]; comps = E['matched_comparisons']; res = dict(families=[family_a, family_b], rows=dict(A=int(len(A['rows'])), B=int(len(B['rows']))), written=None)
    res['standardised'] = matched_across(A, B, comps, E['matched_distance_edges_m'])
    common, ia, ib = np.intersect1d(A['rows'], B['rows'], return_indices=True); res['paired_rows'] = dict(rows=int(len(common)))
    edges = E['matched_distance_edges_m']; dbin = np.digitize(B['covariate__nearest_fit_m'][ib], edges)
    for a, b in comps:
        for sp, ka in (('bands', 'es_bands'), ('rel', 'es_rel')):
            xa, xb = f'{a}__{ka}', f'{b}__{ka}'
            if xa not in A or xb not in A or xa not in B or xb not in B: continue
            dA = (A[xa] - A[xb])[ia]; dB = (B[xa] - B[xb])[ib]; ok = np.isfinite(dA) & np.isfinite(dB); w = B['weight'][ib]
            res['paired_rows'][f'{a}_minus_{b}__{sp}'] = dict(rows=int(ok.sum()), capture_family=float(np.sum(dA[ok] * w[ok]) / np.sum(w[ok])), campaign_family=float(np.sum(dB[ok] * w[ok]) / np.sum(w[ok])),
                                                              by_campaign_family_nearest_fit_bin={str(int(x)): dict(rows=int((ok & (dbin == x)).sum()), capture_family=float(np.sum((dA * w)[ok & (dbin == x)]) / max(np.sum(w[ok & (dbin == x)]), 1e-12)),
                                                                                                                    campaign_family=float(np.sum((dB * w)[ok & (dbin == x)]) / max(np.sum(w[ok & (dbin == x)]), 1e-12))) for x in np.unique(dbin)})
    res['note'] = 'DESCRIPTIVE: pooled fold panels; per-row paired differences on the same photographs; standardisation re-weights the capture family cells (nearest-fit distance bin x provider match) to the campaign family shares'
    res['consumed'] = consumed; res['written'] = now(); res['code'] = code_hashes(); save_json(out / 'runs' / f'compare_{family_a}__{family_b}.json', res); log(f'compare written: {family_a} vs {family_b}'); return 0


def verify_compare(out, family_a='capture_fold', family_b='campaign_fold', production=True):
    """(ok, info): the cross-family comparison exists and every fold payload it consumed still authenticates with the digests it recorded."""
    try: c = load_json(Path(out) / 'runs' / f'compare_{family_a}__{family_b}.json')
    except FileNotFoundError: return False, 'comparison missing'
    for p, d in c.get('consumed', {}).items():
        ok, info, rec = authenticate_evaluation(out, p, production)
        if not ok: return False, f'{p}: {info}'
        if rec['rows_npz_sha256'] != d['rows_npz_sha256']: return False, f'{p}: rows changed after the comparison consumed them'
    if len(c.get('consumed', {})) != 10: return False, f"comparison consumed {len(c.get('consumed', {}))} of 10 fold payloads"
    return True, dict(folds=len(c['consumed']))
