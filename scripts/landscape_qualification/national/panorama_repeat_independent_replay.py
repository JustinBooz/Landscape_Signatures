#!/usr/bin/env python
"""Independent numerical replay of panorama repeat FP64 contrast results.

Usage: replay.py --results PATH --out PATH [--graph PATH] [--graph-sha256 HEX]
Does not import or invoke the production analyzer. Models are taken from the
results file (model_dimensions), so an AIM-only results file replays AIM only.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, hashlib, io, json, math, resource, sys, time
from collections import Counter, defaultdict
import numpy as np
import torch
torch.set_num_threads(1)

TOL = 1e-10
CPU_LIMIT_S, WALL_LIMIT_S, FEATURE_BYTE_LIMIT = 180.0, 360.0, 256 * 2**20
FROZEN_GRAPH_SHA = 'd96256fcbfa6e6f5b66edc10c447778bc229a564fd2a4f71de0fb42e5dea70d6'
T0, C0 = time.time(), time.process_time()


def sha_file(path):
    h = hashlib.sha256(); n = 0
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b); n += len(b)
    return h.hexdigest(), n


class Ledger:
    def __init__(self):
        self.count = Counter(); self.fail = Counter(); self.disc = []
        self.max_abs = defaultdict(float); self.max_rel = defaultdict(float)

    def ok(self, cat, cond, detail=None):
        self.count[cat] += 1
        if not cond:
            self.fail[cat] += 1
            if len(self.disc) < 60:
                self.disc.append({'category': cat, 'detail': detail})
        return bool(cond)

    def num(self, cat, reported, mine, where=None):
        if reported is None or mine is None:
            return self.ok(cat, reported is None and mine is None,
                           {'where': where, 'reported': reported, 'replayed': mine})
        a = abs(float(reported) - float(mine))
        r = a / max(abs(float(reported)), abs(float(mine)), 1e-300)
        self.max_abs[cat] = max(self.max_abs[cat], a)
        if a > 0:
            self.max_rel[cat] = max(self.max_rel[cat], r)
        good = math.isfinite(a) and (a <= TOL or r <= TOL)
        return self.ok(cat, good, {'where': where, 'reported': reported, 'replayed': mine, 'abs': a, 'rel': r})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--graph', default=None, help='override; default results.graph.path')
    ap.add_argument('--graph-sha256', default=FROZEN_GRAPH_SHA)
    args = ap.parse_args()
    L = Ledger(); notes = []; unresolved = []

    res_sha, res_bytes = sha_file(args.results)
    R = json.load(open(args.results))
    graph_path = args.graph or R['graph']['path']
    g_sha, g_bytes = sha_file(graph_path)
    L.ok('binding.graph_sha_frozen', g_sha == args.graph_sha256, {'got': g_sha})
    L.ok('binding.graph_sha_in_results', R['graph']['sha256'] == g_sha, R['graph']['sha256'])
    G = json.load(open(graph_path))
    man_path = R['features_manifest']['path']
    m_sha, m_bytes = sha_file(man_path)
    L.ok('binding.features_manifest_sha', m_sha == R['features_manifest']['sha256'], {'got': m_sha})
    M = json.load(open(man_path))
    models = sorted(R['model_dimensions'])
    dims = {m: int(R['model_dimensions'][m]) for m in models}

    # ---- feature catalog index: exact (model, capture_key, variant, phase, view_index)
    def vidx(row):
        if 'view_index' in row and row['view_index'] is not None:
            return int(row['view_index'])
        return int(str(row['uid']).rsplit('|', 1)[1].lstrip('v'))
    cat = {}; per_model = Counter()
    for row in M['rows']:
        per_model[row['model']] += 1
        if row['model'] not in dims:
            continue
        k = (row['model'], row['capture_key'], row['variant'], row['phase'], vidx(row))
        L.ok('catalog.unique_key', k not in cat, k)
        cat[k] = row
    for m in models:
        L.ok('catalog.rows_per_model_1356', per_model[m] == 1356, {m: per_model[m]})
    bound = {b['path']: b for b in R.get('feature_file_bindings', [])}

    used = {}; fbytes = [0]; fmt = Counter()

    def view(model, cap, variant, phase, i):
        k = (model, cap, variant, phase, i)
        if k in used:
            return used[k][0]
        row = cat.get(k)
        if row is None:
            return None
        raw = open(row['feature_path'], 'rb').read()
        fbytes[0] += len(raw)
        if fbytes[0] > FEATURE_BYTE_LIMIT:
            raise RuntimeError('feature read budget exceeded')
        h = hashlib.sha256(raw).hexdigest()
        L.ok('feature.sha_vs_manifest', h == row['feature_sha256'], row['feature_path'])
        b = bound.get(row['feature_path'])
        L.ok('feature.sha_vs_results_binding', b is not None and b['sha256'] == h and b['bytes'] == len(raw),
             row['feature_path'])
        obj = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        if isinstance(obj, dict):
            fmt['dict'] += 1
            for kk in ('uid',):
                if kk in obj:
                    L.ok('feature.embedded_uid', obj[kk] == row['uid'], row['uid'])
            ts = [v for v in obj.values() if torch.is_tensor(v)]
            L.ok('feature.single_tensor_in_dict', len(ts) == 1, row['feature_path'])
            obj = ts[0]
        else:
            fmt['tensor'] += 1
        good = torch.is_tensor(obj) and obj.dtype == torch.float32 and obj.ndim == 1 \
            and obj.numel() == dims[model] and int(row.get('model_dim', dims[model])) == dims[model]
        L.ok('feature.fp32_1d_native_dim', good, {'path': row['feature_path'], 'shape': list(obj.shape), 'dtype': str(obj.dtype)})
        v = obj.numpy().astype(np.float64)
        L.ok('feature.finite', bool(np.isfinite(v).all()), row['feature_path'])
        used[k] = (v, row['feature_path'], float(np.sqrt(v @ v)))
        return v

    dcache = {}

    def desc(model, cap, variant, phase):
        """FP64 mean of stored native view vectors, no renormalisation."""
        k = (model, cap, variant, phase)
        if k in dcache:
            return dcache[k]
        if phase in ('phase0', 'phase0_paired'):
            want = [('phase0', i) for i in range(4)]
        elif phase == 'phase45':
            want = [('phase45', i) for i in range(4)]
        elif phase == 'eight_view':
            want = [(p, i) for p in ('phase0', 'phase45') for i in range(4)]
        else:
            want = None
        out = None
        if want:
            vs = [view(model, cap, variant, p, i) for p, i in want]
            if all(v is not None for v in vs):
                out = np.sum(np.stack(vs), axis=0, dtype=np.float64) / float(len(vs))
        dcache[k] = out
        return out

    def cosd(x, y):
        return 1.0 - float(x @ y) / (math.sqrt(float(x @ x)) * math.sqrt(float(y @ y)))

    # ---- frozen graph structures
    roster = {r['id']: r for r in G['roster']}
    caproster = {c['key']: c for c in G['capture_roster']}
    gkey = lambda o: (o['arm'], o['variant'], o['scale'], json.dumps(o['stratum']))
    graphs = {}
    for gr in G['graphs']:
        L.ok('graph.unique_graph_key', gkey(gr) not in graphs, gkey(gr))
        graphs[gkey(gr)] = gr
    sel_total = sum(len(gr['selected_edges']) for gr in G['graphs'])
    L.ok('graph.selected_edges_19', sel_total == 19 == G['counts']['selected_edges'], sel_total)
    sel_caps = set()
    for gr in G['graphs']:
        for e in gr['selected_edges']:
            for p in (e['place_a'], e['place_b']):
                sel_caps.update((roster[p]['a'], roster[p]['b']))
    tun = sorted(c for c in sel_caps if caproster[c].get('visual_tunnel_classification') != 'no')
    L.ok('graph.zero_selected_tunnel_captures', not tun, tun)

    def supported45(gr, e):
        return all(gr['variant'] in caproster[c].get('phase45_qc_clean_variants', [])
                   for p in (e['place_a'], e['place_b']) for c in (roster[p]['a'], roster[p]['b']))

    def replay_edge(model, gr, e, phase):
        pa, pb = roster[e['place_a']], roster[e['place_b']]
        caps = [pa['a'], pa['b'], pb['a'], pb['b']]
        d = [desc(model, c, gr['variant'], phase) for c in caps]
        if any(x is None for x in d):
            return None
        iA, iB, jA, jB = d
        dA, dB = iA - jA, iB - jB
        C = float(dA @ dB); D = (float(dA @ dA) + float(dB @ dB)) / 2.0
        diff = dA - dB; resid = float(diff @ diff) / 2.0
        return {'captures': caps, 'C': C, 'D': D, 'C_over_D': (C / D if D > 0 else None),
                'decomposition_residual': resid, 'decomposition_error': abs(D - C - resid),
                'same_place_cosdist_mean': (cosd(iA, iB) + cosd(jA, jB)) / 2.0,
                'different_place_cosdist_mean': (cosd(iA, jA) + cosd(iB, jB)) / 2.0,
                'dependency_components': [e['component_a'], e['component_b']],
                'acquisition_sequence_pairs': [pa.get('acquisition_sequence_pair'), pb.get('acquisition_sequence_pair')],
                'distance_m': e['distance_m'], 'place_a': e['place_a'], 'place_b': e['place_b'],
                'matched_stratum': gr['stratum'], 'eligible': bool(pa.get('eligible')) and bool(pb.get('eligible'))}

    # ---- result rows
    L.ok('results.no_population_p_or_ci_flag', R.get('no_population_p_or_ci') is True)
    L.ok('results.missing_phase0_empty', R.get('missing_phase0') == [], R.get('missing_phase0'))
    groups = defaultdict(list); rows_seen = Counter(); nonempty_rows = 0; edge_rows = 0
    sel_phase0 = Counter(); rows_by_phase = Counter()
    for row in R['results']:
        if time.process_time() - C0 > CPU_LIMIT_S - 10 or time.time() - T0 > WALL_LIMIT_S - 20:
            unresolved.append('budget exhausted before all result rows replayed'); break
        model, phase = row['model'], row['phase']
        where = [model, phase, row['arm'], row['variant'], row['scale'], row['stratum']]
        L.ok('row.model_known', model in dims, where)
        rk = (model, phase) + gkey(row)
        rows_seen[rk] += 1; rows_by_phase[(model, phase)] += 1
        L.ok('row.unique', rows_seen[rk] == 1, where)
        L.ok('row.no_p_ci', row.get('population_p_value') is None and row.get('population_confidence_interval') is None, where)
        gr = graphs.get(gkey(row))
        if not L.ok('row.graph_match', gr is not None, where):
            continue
        L.ok('row.eligible_places', row['eligible_places'] == gr['eligible_places'], where)
        if phase == 'phase0':
            expect = list(gr['selected_edges'])
        else:
            expect = [e for e in gr['selected_edges'] if supported45(gr, e)]
            L.ok('row.phase45_support_count_vs_graph', len(expect) == gr['phase45_selected_edges'],
                 {'where': where, 'derived': len(expect), 'graph': gr['phase45_selected_edges']})
        L.ok('row.graph_edges', row['graph_edges'] == len(expect), {'where': where, 'reported': row['graph_edges'], 'expected': len(expect)})
        L.ok('row.measured_edges', row['measured_edges'] == len(row['edges']) == len(expect),
             {'where': where, 'reported': row['measured_edges'], 'expected': len(expect)})
        L.ok('row.missing_edges_zero', row['missing_edges'] == 0 == row['graph_edges'] - row['measured_edges'], where)
        exp = {(e['place_a'], e['place_b']): e for e in expect}
        L.ok('row.edge_membership', sorted(exp) == sorted((e['place_a'], e['place_b']) for e in row['edges']), where)
        mine = []
        for re_ in row['edges']:
            ge = exp.get((re_['place_a'], re_['place_b']))
            if ge is None:
                continue
            me = replay_edge(model, gr, ge, phase)
            w = where + [re_['place_a'], re_['place_b']]
            if not L.ok('edge.no_missing_views', me is not None, w):
                continue
            edge_rows += 1
            if phase == 'phase0':
                sel_phase0[model] += 1
            for f in ('captures', 'dependency_components', 'acquisition_sequence_pairs', 'matched_stratum'):
                L.ok('edge.' + f, re_[f] == me[f], {'where': w, 'reported': re_[f], 'expected': me[f]})
            L.ok('edge.places_eligible', me['eligible'], w)
            L.ok('edge.four_distinct_captures', len(set(me['captures'])) == 4, w)
            for f in ('C', 'D', 'C_over_D', 'decomposition_residual', 'same_place_cosdist_mean',
                      'different_place_cosdist_mean', 'distance_m'):
                L.num('edge.' + f, re_[f], me[f], w)
            L.ok('edge.decomposition_error_small', abs(re_['decomposition_error']) <= TOL and me['decomposition_error'] <= TOL,
                 {'where': w, 'reported': re_['decomposition_error'], 'replayed': me['decomposition_error']})
            mine.append(me)
        sc = math.fsum(e['C'] for e in mine); sd = math.fsum(e['D'] for e in mine)
        L.num('row.sum_C', row['sum_C'], sc, where); L.num('row.sum_D', row['sum_D'], sd, where)
        L.num('row.alignment', row['alignment'], (sc / sd if sd > 0 else None), where)
        if row['edges']:
            nonempty_rows += 1
        groups[(model, row['arm'], row['variant'], row['scale'], phase)].extend(mine)
    for m in models:
        L.ok('selected19_phase0_per_model', sel_phase0[m] == 19, {m: sel_phase0[m]})
    # every graph with selected edges must have a phase0 row for every model
    for k, gr in graphs.items():
        if gr['selected_edges']:
            for m in models:
                L.ok('graph.selected_graph_has_phase0_row', rows_seen[(m, 'phase0') + k] == 1, [m, k])
    graphs_without_rows = sum(1 for k in graphs for m in models[:1] if rows_seen[(m, 'phase0') + k] == 0)

    # ---- aggregates
    def summ(edges):
        sc = math.fsum(e['C'] for e in edges); sd = math.fsum(e['D'] for e in edges)
        return sc, sd, (sc / sd if sd > 0 else None)
    agg_seen = set(); nonempty_aggs = 0
    for a in R['aggregates']:
        k = (a['model'], a['arm'], a['variant'], a['scale'], a['phase'])
        where = list(k)
        L.ok('agg.unique', k not in agg_seen, where); agg_seen.add(k)
        L.ok('agg.no_p_ci', a.get('population_p_value') is None and a.get('population_confidence_interval') is None, where)
        edges = groups.get(k, [])
        L.ok('agg.measured_edges', a['measured_edges'] == len(edges), {'where': where, 'reported': a['measured_edges'], 'replayed': len(edges)})
        sc, sd, al = summ(edges)
        L.num('agg.sum_C', a['sum_C'], sc, where); L.num('agg.sum_D', a['sum_D'], sd, where)
        L.num('agg.alignment', a['alignment'], al, where)
        L.num('agg.same_place_cosdist_mean', a['equal_contrast_same_place_cosdist_mean'],
              (math.fsum(e['same_place_cosdist_mean'] for e in edges) / len(edges) if edges else None), where)
        L.num('agg.different_place_cosdist_mean', a['equal_contrast_different_place_cosdist_mean'],
              (math.fsum(e['different_place_cosdist_mean'] for e in edges) / len(edges) if edges else None), where)
        cc = Counter(c for e in edges for c in e['captures'])
        pc = Counter(p for e in edges for p in (e['place_a'], e['place_b']))
        comps = sorted({c for e in edges for c in e['dependency_components']})
        seqs = {json.dumps(z) for e in edges for z in e['acquisition_sequence_pairs'] if z}
        for f, v in (('distinct_captures', len(cc)), ('distinct_places', len(pc)), ('distinct_dependency_components', len(comps)),
                     ('distinct_known_acquisition_sequence_pairs', len(seqs)),
                     ('shared_captures_across_strata', sorted(c for c, n in cc.items() if n > 1)),
                     ('shared_places_across_strata', sorted(p for p, n in pc.items() if n > 1))):
            L.ok('agg.' + f, a[f] == v, {'where': where, 'reported': a[f], 'replayed': v})
        loo = {x['excluded_component']: x for x in a['leave_one_local_dependency_component']}
        L.ok('loo_component.set', sorted(loo) == comps and len(loo) == len(a['leave_one_local_dependency_component']), where)
        for c in comps:
            if c not in loo:
                continue
            rem = [e for e in edges if c not in e['dependency_components']]
            s = summ(rem); w = where + [c]
            L.ok('loo_component.remaining_edges', loo[c]['remaining_edges'] == len(rem), w)
            L.num('loo_component.sum_C', loo[c]['sum_C'], s[0], w); L.num('loo_component.sum_D', loo[c]['sum_D'], s[1], w)
            L.num('loo_component.alignment', loo[c]['alignment'], s[2], w)
        los = {json.dumps(x['excluded_matched_stratum']): x for x in a['leave_one_matched_stratum']}
        strata = sorted({json.dumps(e['matched_stratum']) for e in edges})
        L.ok('loo_stratum.set', sorted(los) == strata and len(los) == len(a['leave_one_matched_stratum']), where)
        for st in strata:
            if st not in los:
                continue
            rem = [e for e in edges if json.dumps(e['matched_stratum']) != st]
            s = summ(rem); w = where + [st]
            L.ok('loo_stratum.remaining_edges', los[st]['remaining_edges'] == len(rem), w)
            L.num('loo_stratum.sum_C', los[st]['sum_C'], s[0], w); L.num('loo_stratum.sum_D', los[st]['sum_D'], s[1], w)
            L.num('loo_stratum.alignment', los[st]['alignment'], s[2], w)
        if edges:
            nonempty_aggs += 1
    for k, edges in groups.items():
        if edges:
            L.ok('agg.every_nonempty_group_reported', k in agg_seen, list(k))

    # ---- auxiliary norm tables (all reported rows; loads any bound captures outside selected edges)
    aux_skipped = 0
    for x in R.get('mean_norms', []):
        k = (x['model'], x['capture_key'], x['variant'], x['phase'])
        if desc(*k) is None:
            aux_skipped += 1; continue
        L.num('aux.mean_norm', x['norm'], math.sqrt(float(dcache[k] @ dcache[k])), list(k))
    for x in R.get('phase_sensitivity', []):
        a = desc(x['model'], x['capture_key'], x['variant'], 'phase0')
        b = desc(x['model'], x['capture_key'], x['variant'], 'phase45')
        if a is None or b is None:
            aux_skipped += 1; continue
        w = [x['model'], x['capture_key'], x['variant']]
        L.num('aux.phase0_norm', x['phase0_norm'], math.sqrt(float(a @ a)), w)
        L.num('aux.phase45_norm', x['phase45_norm'], math.sqrt(float(b @ b)), w)
        L.num('aux.phase0_phase45_l2', x['phase0_phase45_l2'], math.sqrt(float((a - b) @ (a - b))), w)
    vn = {}
    for m in models:
        ns = [v[2] for k, v in used.items() if k[0] == m]
        vn[m] = [min(ns), max(ns)] if ns else None
        rr = R.get('view_norm_ranges', {}).get(m)
        if ns and rr:
            L.num('aux.view_norm_min', rr[0], vn[m][0], m); L.num('aux.view_norm_max', rr[1], vn[m][1], m)
    used_paths = {v[1] for v in used.values()}
    L.ok('binding.used_files_equal_results_feature_bindings', used_paths == set(bound),
         {'used_not_bound': len(used_paths - set(bound)), 'bound_not_used': len(set(bound) - used_paths)})

    cpu = time.process_time() - C0; wall = time.time() - T0
    L.ok('resources.within_limits', cpu <= CPU_LIMIT_S and wall <= WALL_LIMIT_S and fbytes[0] <= FEATURE_BYTE_LIMIT, [cpu, wall, fbytes[0]])
    total = sum(L.count.values()); failed = sum(L.fail.values())
    self_sha, _ = sha_file(os.path.abspath(__file__))
    out = {
        'schema': 'independent_panorama_repeat_numerical_replay_v1',
        'models_replayed': models, 'model_dimensions': dims,
        'bindings': {'results': {'path': os.path.abspath(args.results), 'sha256': res_sha, 'bytes': res_bytes},
                     'graph': {'path': graph_path, 'sha256': g_sha, 'bytes': g_bytes},
                     'features_manifest': {'path': man_path, 'sha256': m_sha, 'bytes': m_bytes},
                     'replay_py': {'path': os.path.abspath(__file__), 'sha256': self_sha},
                     'feature_files_rehashed': len(used_paths),
                     'feature_files_sha256_of_sorted_path_sha_list': hashlib.sha256('\n'.join(
                         sorted(v[1] + ' ' + cat[k]['feature_sha256'] for k, v in used.items())).encode()).hexdigest()},
        'tolerance': {'rule': 'abs<=1e-10 or rel<=1e-10 (FP64)', 'value': TOL},
        'checks_total': total, 'checks_failed': failed,
        'checks_by_category': {k: {'n': L.count[k], 'failed': L.fail[k]} for k in sorted(L.count)},
        'max_abs_error': {k: L.max_abs[k] for k in sorted(L.max_abs)},
        'max_rel_error': {k: L.max_rel[k] for k in sorted(L.max_rel)},
        'max_abs_error_overall': max(L.max_abs.values(), default=0.0),
        'max_rel_error_overall': max(L.max_rel.values(), default=0.0),
        'discrepancies': L.disc, 'discrepancies_listed_cap': 60,
        'coverage': {'result_rows': len(R['results']), 'nonempty_result_rows_replayed': nonempty_rows, 'edge_rows_replayed': edge_rows,
                     'rows_by_model_phase': {'|'.join(k): v for k, v in sorted(rows_by_phase.items())},
                     'aggregates': len(R['aggregates']), 'nonempty_aggregates_replayed': nonempty_aggs,
                     'selected_phase0_edges_per_model': dict(sel_phase0), 'graph_selected_edges': sel_total,
                     'graph_selected_distinct_captures': len(sel_caps),
                     'graphs_in_frozen_graph': len(graphs), 'graphs_without_phase0_result_row_all_zero_selected': graphs_without_rows,
                     'aux_rows_skipped_missing_views': aux_skipped,
                     'feature_container_format': dict(fmt), 'replayed_view_norm_ranges': vn},
        'resources': {'cpu_s': round(cpu, 3), 'wall_s': round(wall, 3), 'threads': 1,
                      'max_rss_mib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                      'feature_bytes_read': fbytes[0], 'feature_mib_read': round(fbytes[0] / 2**20, 3),
                      'dense_pair_matrices': False, 'network': False, 'gpu': False},
        'notes': notes, 'unresolved': unresolved,
        'verdict': ('PASS' if failed == 0 and not unresolved else 'FAIL_OR_PARTIAL') +
                   f': {total} checks, {failed} failed, models {models}',
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1, sort_keys=False)
    print(json.dumps({k: out[k] for k in ('verdict', 'checks_total', 'checks_failed', 'max_abs_error_overall',
                                           'max_rel_error_overall', 'resources', 'coverage', 'unresolved')}, indent=1))
    print('FAILED_BY_CATEGORY', {k: v for k, v in L.fail.items()})
    print('DISC_SAMPLE', json.dumps(L.disc[:6])[:2500])
    return 0 if failed == 0 and not unresolved else 1


if __name__ == '__main__':
    sys.exit(main())
