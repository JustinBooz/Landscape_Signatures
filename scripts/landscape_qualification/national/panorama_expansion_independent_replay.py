#!/usr/bin/env python3
"""Independent CPU replay of the expanded panorama-repeat cohort.

Reads a diagnostics JSON (graph/feature/core bindings) and recomputes all
numbers from the saved FP32 per-view descriptors in numpy FP64. Imports no
production analyzer. Descriptive only: no p-values, no intervals; 5 km
components and date-campaign proxies are grouping keys, not independent units.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, hashlib, io, json, math, resource, signal, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

TOL = 1e-10
DIMS = {'dino': 4096, 'aim': 4096, 'vjepa2': 1664}   # native dims fixed by protocol
CPU_S, WALL_S, DESC_MAX = 180, 360, 544 * 2**20
SALT = 'repeat-control-20261229'
PRIOR_DEFAULT = Path(__file__).resolve().parent.parent / 'prior_effect_exposed_captures.json'
UNCHECKED_BY_DESIGN = [
    'image pixel bytes are not rehashed (images bound only via flat-manifest SHA and feature-manifest image_sha256)',
    'encoder inference/preprocessing/weights are not re-executed; descriptors are taken as saved',
    'visual audit labels and pixel-QC flags are taken as bound; photographs are not re-inspected',
    'metadata eligibility (>=365 d gap, <=10 m offsets, territory/site exclusions, STL mapping, 3-per-cell allocation order) is not re-derived',
    'primary/secondary allocation labels are taken from the SHA-bound selections; only graph grouping by them is checked',
    'core rows are checked where present; absence of non-phase0 core rows for an arm is counted, not judged',
    'component/campaign/STL/year/region groupings are proxies; no independence, p-value or CI is evaluated or implied',
]


class Abort(Exception):
    pass


class Checker:
    def __init__(self):
        self.n = Counter(); self.maxerr = defaultdict(float); self.fail = []; self.nfail = 0
        self.unresolved = []; self.bytes = 0; self.desc_bytes = 0; self.hash = {}

    def bad(self, cat, where, msg):
        self.nfail += 1
        if len(self.fail) < 60: self.fail.append(f'{cat}|{where}|{msg}'[:300])

    def eq(self, cat, where, got, exp):
        self.n[cat] += 1
        if got != exp: self.bad(cat, where, f'got {str(got)[:90]} expected {str(exp)[:90]}')
        return got == exp

    def num(self, cat, where, got, exp):
        self.n[cat] += 1
        if exp is None or got is None:
            if got is not exp: self.bad(cat, where, f'None mismatch got {got} expected {exp}')
            return
        if isinstance(got, bool) or not isinstance(got, (int, float)) or not math.isfinite(got) or not math.isfinite(exp):
            self.bad(cat, where, f'non-finite/non-numeric got {got!r} expected {exp!r}'); return
        e = abs(float(got) - float(exp))
        if e > self.maxerr[cat]: self.maxerr[cat] = e
        if e > TOL: self.bad(cat, where, f'abs error {e:.3e}')

    def read(self, path, desc=False):
        b = Path(path).read_bytes(); self.bytes += len(b)
        if desc:
            self.desc_bytes += len(b)
            if self.desc_bytes > DESC_MAX: raise Abort('descriptor read budget 544 MiB exceeded')
        return b

    def sha(self, path):
        p = str(Path(path).resolve())
        if p not in self.hash: self.hash[p] = hashlib.sha256(self.read(p)).hexdigest()
        return self.hash[p]

    def bind(self, cat, where, b):
        try: return self.eq(cat, where, self.sha(b['path']), b['sha256'])
        except OSError as e:
            self.n[cat] += 1; self.bad(cat, where, f'unreadable {e}'); return False

    def jload(self, path):
        return json.loads(self.read(path).decode())


def metric(a, b):
    """C, D and the identity residual for two FP64 difference vectors."""
    c = float(np.dot(a, b)); d = (float(np.dot(a, a)) + float(np.dot(b, b))) / 2.0
    r = a - b; res = float(np.dot(r, r)) / 2.0
    return c, d, res


def cosd(x, y):
    den = math.sqrt(float(np.dot(x, x))) * math.sqrt(float(np.dot(y, y)))
    return None if den == 0 else 1.0 - float(np.dot(x, y)) / den


def summ(rows):
    comp = defaultdict(list)
    for r in rows: comp[r['component']].append(r)
    C = math.fsum(r['C'] for r in rows); D = math.fsum(r['D'] for r in rows)
    ca = {}
    for k, v in comp.items():
        cc = math.fsum(r['C'] for r in v); dd = math.fsum(r['D'] for r in v)
        ca[k] = {'n': len(v), 'C': cc, 'D': dd, 'alignment': cc / dd if dd > 0 else None}
    fin = [v['alignment'] for v in ca.values() if v['alignment'] is not None]
    return {'n': len(rows), 'sum_C': C, 'sum_D': D, 'pooled_alignment': C / D if D > 0 else None,
            'component_count': len(ca), 'components': ca,
            'equal_component_alignment': math.fsum(fin) / len(fin) if fin else None,
            'positive_C': sum(r['C'] > 0 for r in rows), 'undefined_components': len(ca) - len(fin)}


def check_summary(K, cat, where, got, rows):
    exp = summ(rows)
    if not isinstance(got, dict): K.n[cat] += 1; K.bad(cat, where, 'summary missing'); return
    for f in ('n', 'component_count', 'positive_C', 'undefined_components'):
        K.eq(cat, f'{where}.{f}', got.get(f), exp[f])
    for f in ('sum_C', 'sum_D', 'pooled_alignment', 'equal_component_alignment'):
        K.num(cat, f'{where}.{f}', got.get(f), exp[f])
    gc = {x.get('component'): x for x in got.get('component_alignments', [])}
    if K.eq(cat, f'{where}.components', sorted(map(str, gc)), sorted(map(str, exp['components']))) and len(gc) == len(got.get('component_alignments', [])):
        for k, e in exp['components'].items():
            K.eq(cat, f'{where}.comp_n', gc[k].get('n'), e['n'])
            for f in ('C', 'D', 'alignment'): K.num(cat, f'{where}.comp.{f}', gc[k].get(f), e[f])


def components(quartets):
    """Connected components over shared 5 km cells / acquisition sequences; label = min quartet id."""
    tok = defaultdict(list)
    for q in quartets:
        for c in q['cells_5km']: tok[('cell', tuple(c))].append(q['quartet_id'])
        for s in q.get('acquisition_sequences', []) or []:
            if s: tok[('sequence', q.get('provider'), str(s))].append(q['quartet_id'])
    adj = defaultdict(set)
    for ids in tok.values():
        for i in ids[1:]: adj[ids[0]].add(i); adj[i].add(ids[0])
    lab = {}
    for q in quartets:
        s = q['quartet_id']
        if s in lab: continue
        seen = {s}; stack = [s]
        while stack:
            for y in adj[stack.pop()]:
                if y not in seen: seen.add(y); stack.append(y)
        m = min(seen)
        for y in seen: lab[y] = m
    return lab


def scan_forbidden(K, obj, where):
    """No non-null p-value/CI fields anywhere in a result document."""
    stack = [obj]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            for k, v in o.items():
                lk = str(k).lower()
                if ('p_value' in lk or 'pvalue' in lk or 'confidence' in lk or lk.endswith('_ci') or 'p_or_ci' in lk) and not lk.startswith('no_'):
                    K.eq('no_p_or_ci', f'{where}.{k}', v, None)
                elif isinstance(v, (dict, list)): stack.append(v)
        elif isinstance(o, list): stack.extend(x for x in o if isinstance(x, (dict, list)))


def run(K, diag_path, prior_path):
    import torch
    torch.set_num_threads(1)
    diag = K.jload(diag_path)
    K.eq('schema', 'diagnostics', diag.get('schema'), 'panorama_expansion_diagnostics_v1')
    K.eq('schema', 'effect_based_selection_or_stopping', diag.get('effect_based_selection_or_stopping'), False)
    scan_forbidden(K, diag, 'diagnostics')
    K.bind('binding_sha', 'diagnostics.source', diag['source'])
    K.bind('binding_sha', 'features', diag['features'])
    for b in diag['graphs'] + diag['validated_core_results']: K.bind('binding_sha', b['path'], b)
    graphs = [(b, K.jload(b['path'])) for b in diag['graphs']]
    K.eq('graph_membership', 'unique label/allocation', len({(g['label'], g['allocation']) for _, g in graphs}), len(graphs))

    # ---------- graph bindings, membership, eligibility ----------
    flat = {}; sel_all = {}; qc = {}; labels = {}; done_sel = set(); all_sel_q = []; selected = {}
    for gb, g in graphs:
        gname = f"{g['label']}__{g['allocation']}"
        K.eq('schema', gname, g.get('schema'), 'panorama_repeat_metadata_graph_v1')
        K.eq('schema', gname + '.new_effects_read', g.get('new_effects_read'), False)
        ib = g['input_bindings']
        for k, b in ib.items(): K.bind('binding_sha', f'{gname}.{k}', b)
        for need in ('flat_manifest', 'visual_audit', 'diagnostics_source', 'preparer'):
            K.eq('graph_binding_present', f'{gname}.{need}', need in ib, True)
        K.eq('binding_sha', gname + '.diagnostics_source==diagnostics.source', ib['diagnostics_source']['sha256'], diag['source']['sha256'])
        core_src = Path(ib['preparer']['path']).with_name('panorama_repeat_analysis.py')
        try: K.eq('binding_sha', gname + '.source_sha256', K.sha(core_src), g['source_sha256'])
        except OSError: K.unresolved.append(f'{gname}: core analyzer source not readable for SHA check')
        for line in K.read(ib['flat_manifest']['path']).decode().splitlines():
            if not line.strip(): continue
            r = json.loads(line); key = (r['capture_key'], r['variant'], r['phase'], int(r['view_index']))
            if key in flat and flat[key] != r: K.bad('flat', str(key), 'conflicting bound image row')
            flat[key] = r
        for k in sorted(ib):
            p = ib[k]['path']
            if k.startswith('selection_') and p not in done_sel:
                done_sel.add(p)
                for q in K.jload(p)['quartets']:
                    if q['quartet_id'] in sel_all: K.bad('graph_membership', q['quartet_id'], 'duplicate quartet id across selections')
                    sel_all[q['quartet_id']] = q; all_sel_q.append(q)
            if k.startswith('pixel_qc_') and p not in done_sel:
                done_sel.add(p)
                for r in K.jload(p)['rows']: qc[(r['capture_key'], r['variant'], r['phase'])] = r
        for r in K.jload(ib['visual_audit']['path'])['captures']: labels[r['capture_key']] = r
    views = defaultdict(set)
    for (k, v, ph, i) in flat: views[(k, v, ph)].add(i)
    variants0 = defaultdict(set)
    for (k, v, ph) in views:
        if ph == 'phase0': variants0[k].add(v)
    comp = components(all_sel_q)
    allkeys = [k for q in all_sel_q for k in q['keys']]
    K.eq('graph_membership', 'selection capture disjointness', len(allkeys), len(set(allkeys)))
    covered = set()
    for gb, g in graphs:
        gname = f"{g['label']}__{g['allocation']}"
        cohort = [q for q in all_sel_q if (q['label'], q['allocation']) == (g['label'], g['allocation'])]
        exc = {e['quartet_id']: e for e in g['excluded_quartets']}
        sq = {q['quartet_id']: q for q in g['selected_quartets']}
        K.eq('graph_membership', gname + '.selected+excluded==cohort', sorted(list(sq) + list(exc)), sorted(q['quartet_id'] for q in cohort))
        roster = {p['id']: p for p in g['roster']}
        edges = {e['quartet_id']: (gg, e) for gg in g['graphs'] for e in gg['selected_edges']}
        K.eq('graph_membership', gname + '.edges==selected', sorted(edges), sorted(sq))
        K.eq('graph_membership', gname + '.roster==2*selected', len(roster), 2 * len(sq))
        for q0 in cohort:
            qid = q0['quartet_id']; covered.add(qid)
            if (g['label'], g['allocation']) != (q0['label'], q0['allocation']): K.bad('graph_membership', qid, 'label/allocation')
            disp = [labels.get(k, {}).get('disposition') for k in q0['keys']]
            ext = all(d == 'exterior' for d in disp)
            var = None; mag = None; p45 = None
            if ext:
                common = set.intersection(*[variants0[k] for k in q0['keys']])
                if len(common) == 1:
                    var = next(iter(common))
                    full = all(views[(k, var, 'phase0')] == {0, 1, 2, 3} and (k, var, 'phase0') in qc for k in q0['keys'])
                    if not full: K.bad('graph_membership', qid, 'incomplete phase0 views or QC'); continue
                    mag = any(qc[(k, var, 'phase0')]['any_magenta_glitch'] for k in q0['keys'])
                    p45 = all(views.get((k, var, 'phase45'), set()) == {0, 1, 2, 3} and (k, var, 'phase45') in qc
                              and not qc[(k, var, 'phase45')]['any_magenta_glitch'] for k in q0['keys'])
                else:
                    K.bad('graph_membership', qid, 'no unique common variant'); continue
            expect_sel = ext and not mag
            K.eq('exterior_eligibility', qid, qid in sq, expect_sel)
            if qid in exc:
                K.eq('exclusion_reason', qid, exc[qid].get('reason'), 'visual_eligibility' if not ext else 'magenta_corruption')
            if qid not in sq or not expect_sel: continue
            q = sq[qid]
            K.eq('quartet_membership', qid, {k: v for k, v in q.items() if k not in ('component', 'variant', 'phase45_clean')},
                 {k: v for k, v in q0.items() if k not in ('component', 'variant', 'phase45_clean')})
            K.eq('quartet_membership', qid + '.keys4', len(set(q['keys'])), 4)
            K.eq('quartet_membership', qid + '.variant', q['variant'], var)
            K.eq('quartet_membership', qid + '.phase45_clean', q['phase45_clean'], p45)
            K.eq('component', qid, q['component'], comp[qid])
            K.eq('quartet_membership', qid + '.cells', sorted({(math.floor(e / 5000), math.floor(n / 5000)) for e, n in q['place_centers_EN']} - {tuple(c) for c in q['cells_5km']}), [])
            gg, e = edges.get(qid, (None, None))
            if gg is None: continue
            arm = q['provider'] + ('_same_month' if q['same_calendar_month'] else '_other_month')
            K.eq('roster_edge', qid + '.group', [gg['arm'], gg['variant'], gg['stratum'], gg['scale']],
                 [arm, var, [q['stl_type'], *q['datepair'], q['provider'], var], q['scale']])
            K.eq('roster_edge', qid + '.places', [e['place_a'], e['place_b'], e['distance_m']], [qid + ':0', qid + ':1', q['distance_m']])
            for i in range(2):
                p = roster.get(f'{qid}:{i}', {})
                K.eq('roster_edge', f'{qid}:{i}', [p.get('a'), p.get('b'), p.get('variant'), p.get('dependency_component'), p.get('phase45_clean')],
                     [q['keys'][2 * i], q['keys'][2 * i + 1], var, comp[qid], p45])
            selected[qid] = q
        for gg in g['graphs']: K.eq('roster_edge', gname + '.edge_count', gg.get('selected_edge_count'), len(gg['selected_edges']))
    K.eq('graph_membership', 'every selection quartet belongs to exactly one graph cohort', len(covered), len(all_sel_q))

    # ---------- fresh / pilot-adjacent ----------
    selkeys = {k for q in selected.values() for k in q['keys']}
    try:
        prior = K.jload(prior_path); pk = set(prior['capture_keys'])
        K.eq('fresh_pilot', 'prior capture count', len(pk), prior.get('capture_count'))
        K.eq('fresh_pilot', 'no prior-scored capture in new cohort', sorted(selkeys & pk), [])
        K.bind('binding_sha', 'prior.source_graph', prior['source_graph'])
        pg = K.jload(prior['source_graph']['path'])
        cells = {(math.floor(p['midpoint_EN'][0] / 5000), math.floor(p['midpoint_EN'][1] / 5000))
                 for p in pg['roster'] if p['a'] in pk and p['b'] in pk}
        if not cells: raise KeyError('no prior place cells')
        for qid, q in selected.items():
            own = {tuple(c) for c in q['cells_5km']} | {(math.floor(e / 5000), math.floor(n / 5000)) for e, n in q['place_centers_EN']}
            K.eq('fresh_pilot', qid + '.fresh_area label', q['label'] == 'fresh_area', not (own & cells))
    except (OSError, KeyError, TypeError, IndexError) as e:
        K.unresolved.append(f'fresh/pilot-adjacent 5 km classification not independently verified ({type(e).__name__}: {e})')

    # ---------- feature manifest ----------
    fman = K.jload(diag['features']['path']); frows = fman['rows'] if isinstance(fman, dict) else fman
    fidx = {}
    for r in frows:
        key = (r['model'], r['capture_key'], r['variant'], r['phase'], int(r['view_index']))
        if key in fidx: K.bad('feature_manifest', str(key), 'duplicate row')
        fidx[key] = r
    models = sorted({k[0] for k in fidx})
    K.eq('feature_manifest', 'models known', [m for m in models if m not in DIMS], [])
    cache = {}

    def mean(model, key, var, phase):
        ck = (model, key, var, phase)
        if ck in cache: return cache[ck]
        acc = np.zeros(DIMS[model], dtype=np.float64)
        for i in range(4):
            r = fidx.get((model, key, var, phase, i)); f = flat.get((key, var, phase, i))
            if r is None or f is None: raise Abort(f'missing feature/flat row {ck} v{i}')
            uid = f'{key}|{var}|{phase}|v{i}'
            ok = (r['uid'] == uid and r['image_sha256'] == f['sha256'] and int(r['model_dim']) == DIMS[model]
                  and Path(r['image_path']).resolve() == Path(f['path']).resolve())
            K.eq('descriptor_manifest_join', uid, ok, True)
            raw = K.read(r['feature_path'], desc=True)
            K.eq('descriptor_sha', f'{model}|{uid}', hashlib.sha256(raw).hexdigest(), r['feature_sha256'])
            sraw = K.read(r['feature_sidecar_path'])
            K.eq('sidecar_sha', f'{model}|{uid}', hashlib.sha256(sraw).hexdigest(), r['feature_sidecar_sha256'])
            sc = json.loads(sraw.decode())
            K.eq('sidecar_identity', f'{model}|{uid}', [sc.get('uid'), sc.get('input_sha256'), sc.get('version_key')], [uid, f['sha256'], r['version_key']])
            pl = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
            x = pl.get('feature') if isinstance(pl, dict) else None
            good = (x is not None and isinstance(x, torch.Tensor) and pl.get('uid') == uid and int(pl.get('dim', -1)) == DIMS[model]
                    and x.ndim == 1 and x.numel() == DIMS[model] and x.dtype == torch.float32
                    and str(pl.get('dtype')).replace('torch.', '') == 'float32')
            K.eq('descriptor_uid_dim_fp32', f'{model}|{uid}', good, True)
            if not good: raise Abort(f'descriptor payload invalid {model}|{uid}')
            v = x.numpy().astype(np.float64)
            nrm = math.sqrt(float(np.dot(v, v)))
            K.eq('descriptor_unit_norm', f'{model}|{uid}', bool(np.isfinite(v).all()) and 0.99 <= nrm <= 1.01, True)
            acc += v
        cache[ck] = acc / 4.0          # no renormalisation of the mean
        return cache[ck]

    def vec(model, key, var, phase):
        if phase == 'eight_view': return (mean(model, key, var, 'phase0') + mean(model, key, var, 'phase45')) / 2.0
        return mean(model, key, var, 'phase0' if phase == 'phase0_paired' else phase)

    def quartet(model, q, phase):
        ck = ('q', model, q['quartet_id'], phase)
        if ck not in cache:
            va, vb, wa, wb = [vec(model, k, q['variant'], phase) for k in q['keys']]
            da, db = va - wa, vb - wb; c, d, res = metric(da, db)
            K.num('residual_identity', f"{model}|{q['quartet_id']}|{phase}", (d - c) - res, 0.0)
            cache[ck] = {'C': c, 'D': d, 'res': res, 'da': da, 'db': db, 'component': q['component'],
                         'same': (cosd(va, vb) + cosd(wa, wb)) / 2, 'diff': (cosd(va, wa) + cosd(vb, wb)) / 2}
        return cache[ck]

    # ---------- core results ----------
    by_graph_sha = {gb['sha256']: g for gb, g in graphs}; seen_core = set()
    for cb in diag['validated_core_results']:
        core = K.jload(cb['path']); cname = Path(cb['path']).parent.name
        K.eq('schema', cname, core.get('schema'), 'panorama_repeat_fp64_contrasts_v1')
        K.eq('binding_sha', cname + '.features', core['features_manifest']['sha256'], diag['features']['sha256'])
        K.eq('core_complete', cname + '.missing_phase0', core.get('missing_phase0'), [])
        scan_forbidden(K, {k: v for k, v in core.items() if k in ('results', 'aggregates')}, cname)
        g = by_graph_sha.get(core['graph']['sha256'])
        if g is None: K.bad('binding_sha', cname, 'core result graph not among diagnostics graphs'); continue
        seen_core.add(core['graph']['sha256'])
        rows = {}
        for r in core['results']:
            rk = (r['model'], r['arm'], r['variant'], json.dumps(r['stratum'], sort_keys=True), r['scale'], r['phase'])
            if rk in rows: K.bad('core_rows', str(rk), 'duplicate row')
            rows[rk] = r
        agg = defaultdict(list); absent = 0
        for model in models:
            for gg in g['graphs']:
                qs = [selected[e['quartet_id']] for e in gg['selected_edges'] if e['quartet_id'] in selected]
                for phase in ('phase0', 'phase0_paired', 'phase45', 'eight_view'):
                    rk = (model, gg['arm'], gg['variant'], json.dumps(gg['stratum'], sort_keys=True), gg['scale'], phase)
                    r = rows.pop(rk, None)
                    if r is None:
                        if phase == 'phase0': K.bad('core_rows', str(rk), 'phase0 core row missing')
                        else: absent += 1
                        continue
                    use = [q for q in qs if phase == 'phase0' or q['phase45_clean']]
                    K.eq('core_rows', f'{rk}.counts', [r['measured_edges'], r['missing_edges'], r['graph_edges']], [len(use), len(qs) - len(use), len(qs)])
                    ge = {(e['place_a'], e['place_b']): e for e in r['edges']}
                    K.eq('core_rows', f'{rk}.edge set', sorted(ge), sorted((q['quartet_id'] + ':0', q['quartet_id'] + ':1') for q in use))
                    mine = []
                    for q in use:
                        m = quartet(model, q, phase); mine.append((q, m)); agg[(model, gg['arm'], gg['variant'], gg['scale'], phase)].append((q, m, rk[3]))
                        e = ge.get((q['quartet_id'] + ':0', q['quartet_id'] + ':1'))
                        if e is None: continue
                        w = f"{cname}|{model}|{q['quartet_id']}|{phase}"
                        K.eq('core_edge_identity', w, [e['captures'], e['dependency_components'], e['matched_stratum']], [q['keys'], [q['component']] * 2, gg['stratum']])
                        K.num('core_edge_C', w, e['C'], m['C']); K.num('core_edge_D', w, e['D'], m['D'])
                        K.num('core_edge_C_over_D', w, e['C_over_D'], m['C'] / m['D'] if m['D'] > 0 else None)
                        K.num('core_edge_residual', w, e['decomposition_residual'], m['res'])
                        K.num('core_edge_residual', w, e['decomposition_error'], 0.0)
                        K.num('core_edge_cosdist', w, e['same_place_cosdist_mean'], m['same'])
                        K.num('core_edge_cosdist', w, e['different_place_cosdist_mean'], m['diff'])
                    sc = math.fsum(m['C'] for _, m in mine); sd = math.fsum(m['D'] for _, m in mine)
                    K.num('core_row_sums', str(rk), r['sum_C'], sc); K.num('core_row_sums', str(rk), r['sum_D'], sd)
                    K.num('core_row_sums', str(rk), r['alignment'], sc / sd if sd > 0 else None)
        K.eq('core_rows', cname + '.unexpected rows', sorted(map(str, rows))[:5], [])
        K.n['core_nonphase0_rows_absent_not_judged'] += absent
        ga = {}
        for a in core['aggregates']: ga[(a['model'], a['arm'], a['variant'], a['scale'], a['phase'])] = a
        K.eq('core_aggregates', cname + '.cells', sorted(map(str, ga)), sorted(map(str, agg)))
        for ak, ent in agg.items():
            a = ga.get(ak)
            if a is None: continue
            w = f'{cname}|{ak}'

            def tot(e2):
                sc = math.fsum(m['C'] for _, m, _ in e2); sd = math.fsum(m['D'] for _, m, _ in e2)
                return [len(e2), sc, sd, sc / sd if sd > 0 else None]
            for got, exp in zip([a['measured_edges'], a['sum_C'], a['sum_D'], a['alignment']], tot(ent)): K.num('core_aggregates', w, got, exp)
            K.num('core_aggregates', w + '.same', a.get('equal_contrast_same_place_cosdist_mean'), math.fsum(m['same'] for _, m, _ in ent) / len(ent) if ent else None)
            K.num('core_aggregates', w + '.diff', a.get('equal_contrast_different_place_cosdist_mean'), math.fsum(m['diff'] for _, m, _ in ent) / len(ent) if ent else None)
            K.eq('core_aggregates', w + '.distinct', [a.get('distinct_captures'), a.get('distinct_places'), a.get('distinct_dependency_components')],
                 [len({k for q, _, _ in ent for k in q['keys']}), 2 * len(ent), len({q['component'] for q, _, _ in ent})])
            found = set()
            for val in a.values():
                if not (isinstance(val, list) and val and isinstance(val[0], dict)): continue
                if 'excluded_component' in val[0]:
                    found.add('c'); K.eq('core_leave_out', w + '.components', sorted(x['excluded_component'] for x in val), sorted({q['component'] for q, _, _ in ent}))
                    for x in val:
                        for got, exp in zip([x['remaining_edges'], x['sum_C'], x['sum_D'], x['alignment']], tot([z for z in ent if z[0]['component'] != x['excluded_component']])): K.num('core_leave_out', w, got, exp)
                elif 'excluded_matched_stratum' in val[0]:
                    found.add('s'); K.eq('core_leave_out', w + '.strata', sorted(json.dumps(x['excluded_matched_stratum'], sort_keys=True) for x in val), sorted({z[2] for z in ent}))
                    for x in val:
                        st = json.dumps(x['excluded_matched_stratum'], sort_keys=True)
                        for got, exp in zip([x['remaining_edges'], x['sum_C'], x['sum_D'], x['alignment']], tot([z for z in ent if z[2] != st])): K.num('core_leave_out', w, got, exp)
            if ent: K.eq('core_leave_out', w + '.lists present', sorted(found), ['c', 's'])
    K.eq('binding_sha', 'core result per graph', sorted(seen_core), sorted(by_graph_sha))

    # ---------- diagnostics cells ----------
    dres = {}
    for r in diag['results']:
        dk = (r['label'], r['allocation'], r['model'], r['provider'], r['scale'], r['variant'], r['phase'])
        if dk in dres: K.bad('diag_cells', str(dk), 'duplicate cell')
        dres[dk] = r
    expected = defaultdict(list)
    for gb, g in graphs:
        for q in g['selected_quartets']:
            if q['quartet_id'] not in selected: continue
            for model in models:
                for phase in ['phase0'] + (['phase45', 'eight_view'] if q['phase45_clean'] else []):
                    expected[(g['label'], g['allocation'], model, q['provider'], q['scale'], q['variant'], phase)].append(q)
    K.eq('diag_cells', 'cell set', sorted(map(str, dres)), sorted(map(str, expected)))
    for dk, qs in expected.items():
        r = dres.get(dk)
        if r is None: continue
        model, phase = dk[2], dk[6]; w = '|'.join(map(str, dk))
        rows = []; qm = {}
        for q in qs:
            m = quartet(model, q, phase)
            row = {'C': m['C'], 'D': m['D'], 'quartet_id': q['quartet_id'], 'component': q['component'], 'stl_type': q['stl_type'],
                   'campaign': q['provider'] + ':' + ':'.join(q['datepair']), 'year_a': q['datepair'][0][:4], 'year_b': q['datepair'][1][:4],
                   'regions_50km': sorted({f'{math.floor(e / 50000)}:{math.floor(n / 50000)}' for e, n in q['place_centers_EN']}),
                   'both_offsets_le3m': max(q['repeat_offsets_m']) <= 3, 'same_calendar_month': q['same_calendar_month'],
                   'same': m['same'], 'diff': m['diff'], 'res': m['res']}
            rows.append(row); qm[q['quartet_id']] = (q, m, row)
        gr = {x['quartet_id']: x for x in r['rows']}
        K.eq('diag_repeat_rows', w + '.row set', [len(r['rows']), sorted(gr)], [len(rows), sorted(qm)])
        for row in rows:
            x = gr.get(row['quartet_id'])
            if x is None: continue
            ww = f"{w}|{row['quartet_id']}"
            K.num('diag_row_C', ww, x['C'], row['C']); K.num('diag_row_D', ww, x['D'], row['D'])
            K.num('diag_row_alignment', ww, x['alignment'], row['C'] / row['D'] if row['D'] > 0 else None)
            K.num('diag_row_residual', ww, x['half_squared_difference'], row['res']); K.num('diag_row_residual', ww, x['algebraic_identity_error'], abs((row['D'] - row['C']) - row['res']))
            K.num('diag_row_cosdist', ww, x['same_place_cosdist'], row['same']); K.num('diag_row_cosdist', ww, x['different_place_cosdist'], row['diff'])
            K.eq('diag_row_keys', ww, [x[f] for f in ('component', 'stl_type', 'campaign', 'year_a', 'year_b', 'regions_50km', 'both_offsets_le3m', 'same_calendar_month')],
                 [row[f] for f in ('component', 'stl_type', 'campaign', 'year_a', 'year_b', 'regions_50km', 'both_offsets_le3m', 'same_calendar_month')])
        check_summary(K, 'diag_summary', w + '.repeat', r['repeat'], rows)
        K.eq('diag_cosdist_count', w, r['same_place_farther_count'], sum(x['same'] > x['diff'] for x in rows))
        K.eq('diag_support_lists', w, [r['STL_types'], r['campaign_proxies']], [sorted({x['stl_type'] for x in rows}), sorted({x['campaign'] for x in rows})])
        for field in ('component', 'campaign', 'stl_type', 'year_a', 'year_b', 'regions_50km'):
            reg = field == 'regions_50km'
            vals = sorted({v for x in rows for v in x[field]} if reg else {x[field] for x in rows})
            got = r['leave_group_out'].get(field, [])
            if not K.eq('diag_leave_group_out', f'{w}.{field}.values', [x.get('excluded') for x in got], vals): continue
            for x in got:
                check_summary(K, 'diag_leave_group_out', f"{w}.{field}", x, [y for y in rows if (x['excluded'] not in y[field] if reg else y[field] != x['excluded'])])
        for field in ('both_offsets_le3m', 'same_calendar_month'):
            sub = r['subsets'].get(field, {})
            K.eq('diag_subsets', f'{w}.{field}.keys', sorted(sub), ['False', 'True'])
            for val in (False, True): check_summary(K, 'diag_subsets', f'{w}.{field}.{val}', sub.get(str(val)), [y for y in rows if y[field] == val])
        # deterministic cyclic donor control
        order = sorted(qs, key=lambda q: hashlib.sha256((SALT + q['quartet_id']).encode()).hexdigest())
        ctrl = []; paired = []; donors = []
        for i, q in enumerate(order):
            for step in range(1, len(order)):
                z = order[(i + step) % len(order)]
                if (z['stl_type'] == q['stl_type'] and z['datepair'] == q['datepair'] and z['component'] != q['component']
                        and z['provider'] == q['provider'] and z['variant'] == q['variant'] and z['scale'] == q['scale']):
                    c, d, res = metric(qm[q['quartet_id']][1]['da'], qm[z['quartet_id']][1]['db'])
                    K.num('residual_identity', f"{w}|control|{q['quartet_id']}", (d - c) - res, 0.0)
                    ctrl.append({'C': c, 'D': d, 'res': res, 'component': q['component'], 'quartet_id': q['quartet_id'], 'donor_id': z['quartet_id']})
                    paired.append(qm[q['quartet_id']][2]); donors.append(z['quartet_id']); break
        mc = r['mismatched_place_control']; gc = {x['quartet_id']: x for x in mc['rows']}
        K.eq('control_donors', w + '.assignment', [(x['quartet_id'], x['donor_id']) for x in mc['rows']], [(x['quartet_id'], x['donor_id']) for x in ctrl])
        K.eq('control_reuse_unmatched', w, [mc['unmatched'], mc['donor_use_counts'], mc['exchangeable_null']], [len(rows) - len(ctrl), dict(Counter(donors)), False])
        for x in ctrl:
            y = gc.get(x['quartet_id'])
            if y is None: continue
            K.eq('control_donors', w + '.component', y['component'], x['component'])
            K.num('control_row_C', w, y['C'], x['C']); K.num('control_row_D', w, y['D'], x['D'])
            K.num('control_row_alignment', w, y['alignment'], x['C'] / x['D'] if x['D'] > 0 else None)
            K.num('control_row_residual', w, y['half_squared_difference'], x['res'])
        check_summary(K, 'control_summary', w + '.control', mc['control'], ctrl)
        check_summary(K, 'control_summary', w + '.paired', mc['paired_same_queries'], paired)
        # within-visit phase agreement
        if phase == 'phase0':
            pr = []
            for q in qs:
                if not q['phase45_clean']: continue
                for visit, (i, j) in (('A', (0, 2)), ('B', (1, 3))):
                    x = mean(model, q['keys'][i], q['variant'], 'phase0') - mean(model, q['keys'][j], q['variant'], 'phase0')
                    y = mean(model, q['keys'][i], q['variant'], 'phase45') - mean(model, q['keys'][j], q['variant'], 'phase45')
                    c, d, res = metric(x, y)
                    K.num('residual_identity', f"{w}|phase|{q['quartet_id']}{visit}", (d - c) - res, 0.0)
                    pr.append({'C': c, 'D': d, 'res': res, 'component': q['component'], 'quartet_id': q['quartet_id'], 'visit': visit})
            pa = r.get('within_visit_phase_agreement')
            if pa is None: K.n['phase_agreement'] += 1; K.bad('phase_agreement', w, 'block missing'); continue
            gp = {(x['quartet_id'], x['visit']): x for x in pa['rows']}
            K.eq('phase_agreement', w + '.row set', [len(pa['rows']), sorted(gp), pa['mathematical_ceiling']], [len(pr), sorted((x['quartet_id'], x['visit']) for x in pr), False])
            for x in pr:
                y = gp.get((x['quartet_id'], x['visit']))
                if y is None: continue
                K.num('phase_agreement_C', w, y['C'], x['C']); K.num('phase_agreement_D', w, y['D'], x['D'])
                K.num('phase_agreement_alignment', w, y['alignment'], x['C'] / x['D'] if x['D'] > 0 else None)
                K.num('phase_agreement_residual', w, y['half_squared_difference'], x['res'])
            check_summary(K, 'phase_agreement_summary', w, pa['summary'], pr)
        else:
            K.eq('phase_agreement', w + '.absent for non-phase0', 'within_visit_phase_agreement' in r, False)
    return {'graphs': len(graphs), 'models': models, 'selected_quartets': len(selected), 'selected_captures': len(selkeys),
            'diagnostics_cells': len(expected), 'descriptor_means': sum(1 for k in cache if k[0] != 'q')}


def selftest():
    rng = np.random.default_rng(0); worst = 0.0
    for dim in (1664, 4096):
        for _ in range(50):
            v = rng.standard_normal((4, 4, dim)).astype(np.float32)
            v /= np.linalg.norm(v, axis=-1, keepdims=True)
            m = v.astype(np.float64).sum(axis=1) / 4.0
            da, db = m[0] - m[2], m[1] - m[3]; c, d, res = metric(da, db)
            ref = (np.linalg.norm(da) ** 2 + np.linalg.norm(db) ** 2) / 2
            worst = max(worst, abs((d - c) - res), abs(d - ref), abs(c - float((da * db).sum())))
            assert abs(cosd(da, da)) < 1e-12 and abs(cosd(da, -da) - 2) < 1e-12
    rows = [{'C': 1.0, 'D': 2.0, 'component': 'a'}, {'C': -1.0, 'D': 4.0, 'component': 'b'}, {'C': 0.0, 'D': 0.0, 'component': 'c'}]
    s = summ(rows)
    assert s['pooled_alignment'] == 0.0 and s['equal_component_alignment'] == 0.125 and s['undefined_components'] == 1 and s['positive_C'] == 1
    qs = [{'quartet_id': 'a', 'cells_5km': [[1, 1]]}, {'quartet_id': 'b', 'cells_5km': [[1, 1], [2, 2]]}, {'quartet_id': 'c', 'cells_5km': [[2, 2]]}, {'quartet_id': 'd', 'cells_5km': [[9, 9]]}]
    assert components(qs) == {'a': 'a', 'b': 'a', 'c': 'a', 'd': 'd'}
    print(json.dumps({'selftest': 'ok' if worst <= TOL else 'FAIL', 'max_error': worst})); return 0 if worst <= TOL else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--diagnostics', type=Path); ap.add_argument('--out', type=Path)
    ap.add_argument('--prior-exposed', type=Path, default=PRIOR_DEFAULT)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    if not a.diagnostics or not a.out: ap.error('--diagnostics and --out are required')
    if a.out.exists(): raise SystemExit('Output exists; refuse overwrite')

    def stop(sig, frame): raise Abort('CPU limit 180 s exceeded' if sig == signal.SIGXCPU else 'wall limit 360 s exceeded')
    signal.signal(signal.SIGXCPU, stop); signal.signal(signal.SIGALRM, stop)
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_S, CPU_S + 20)); signal.alarm(WALL_S)
    t0, c0 = time.perf_counter(), time.process_time()
    K = Checker(); info = {}; complete = False
    try:
        info = run(K, a.diagnostics, a.prior_exposed); complete = True
    except Abort as e:
        K.unresolved.append(f'aborted before completion: {e}; all later checks are unchecked')
    except Exception as e:  # schema surprise: reported, never converted into a pass
        K.unresolved.append(f'aborted on {type(e).__name__}: {str(e)[:200]} (line {sys.exc_info()[2].tb_lineno if sys.exc_info()[2] else "?"}); later checks unchecked')
        tb = sys.exc_info()[2]
        while tb and tb.tb_next: tb = tb.tb_next
        if tb: K.unresolved.append(f'innermost line {tb.tb_lineno}')
    signal.alarm(0)
    ok = complete and K.nfail == 0 and not K.unresolved and sum(K.n.values()) > 0 and info.get('selected_quartets', 0) > 0
    out = {'schema': 'panorama_expansion_independent_replay_v1', 'status': 'PASS' if ok else ('FAIL' if K.nfail else 'INCOMPLETE'),
           'complete': complete, 'tolerance': TOL, 'diagnostics': {'path': str(a.diagnostics.resolve()), 'sha256': K.hash.get(str(a.diagnostics.resolve())) or hashlib.sha256(a.diagnostics.read_bytes()).hexdigest()},
           'replay_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'scope': info,
           'checked_counts': dict(sorted(K.n.items())), 'max_errors': {k: v for k, v in sorted(K.maxerr.items())},
           'failure_count': K.nfail, 'failures': K.fail, 'unresolved': K.unresolved, 'unchecked_by_design': UNCHECKED_BY_DESIGN,
           'cost': {'cpu_seconds': time.process_time() - c0, 'wall_seconds': time.perf_counter() - t0, 'bytes_read': K.bytes, 'descriptor_bytes_read': K.desc_bytes},
           'limits': {'cpu_seconds': CPU_S, 'wall_seconds': WALL_S, 'descriptor_bytes': DESC_MAX, 'threads': 1},
           'population_p_or_ci': None, 'independence_claimed_for_components_or_campaign_proxies': False}
    with open(a.out, 'x') as f: f.write(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'status': out['status'], 'checks': sum(K.n.values()), 'failures': K.nfail, 'unresolved': len(K.unresolved), 'out': str(a.out)}))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
