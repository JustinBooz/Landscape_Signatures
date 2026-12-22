"""Known-answer graph fixtures, retrieval negative controls and an independent check of the transport / score arithmetic (CPU, synthetic).

Run: /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q scripts/biel_visual_graph/tests"""
import json, sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_visual_graph import graph as G, retrieval as RT

D = 1024


def feats(seed, k):
    g = np.random.default_rng(seed); F = g.normal(size=(k, D)); return F / np.linalg.norm(F, axis=1, keepdims=True)


def row(slot_map, F, support=None, noise=0.0, seed=0, rel=None):
    """A synthetic teacher row: slot_map (33, 33) ints (-1 = off support), F[slot] the slot's direction."""
    s = np.asarray(slot_map).reshape(-1); g = np.random.default_rng(seed); v = np.zeros((1089, D), np.float32)
    on = s >= 0; v[on] = F[s[on]] + noise * g.normal(size=(on.sum(), D)); v[~on] = g.normal(size=((~on).sum(), D))
    q, _ = RT.quantize(v / np.linalg.norm(v, axis=1, keepdims=True))
    sup = np.where(on, 1.0, 0.0) if support is None else np.asarray(support, np.float64).reshape(-1)
    t = dict(al_q=q, support33=sup, slot=np.where(sup >= 0.5, s, -1), E=np.ones(64, bool), U=np.zeros(64, bool), C=np.zeros(64, bool), invalid=np.zeros(64, bool))
    if rel is not None: t.update(rel)
    return t


def rgraph(t):
    g = G.build(t); idx, a, cen, A = G.retrieval_nodes(g['_table'], None, g['counts']['retained_cells']); q, s = RT.quantize(g['_features'][idx])
    return RT.Graph(RT.dequantize(q, s), a, cen, [g['nodes'][i]['id'] for i in idx], A), g


def halves(top, bottom):
    m = np.full((33, 33), bottom); m[:16] = top; return m


F2 = feats(1, 8)


def test_swapped_locations_keep_content_and_lose_arrangement():
    A, _ = rgraph(row(halves(0, 1), F2)); B, _ = rgraph(row(halves(0, 1)[::-1], F2))   # same parts, same masses, swapped places
    aa, ab = RT.match(A, A), RT.match(A, B)
    assert abs(aa['content'] - ab['content']) < 1e-6                   # same ingredients
    assert ab['position'] < aa['position'] - 0.4                        # physical rearrangement lowers the spatial score
    assert ab['combined'] < aa['combined'] - 0.15


def test_reflection_is_not_an_invariance_unless_requested():
    m = np.zeros((33, 33), int); m[:, :11] = 0; m[:, 11:] = 1; m[20:, 25:] = 2     # asymmetric layout
    A, _ = rgraph(row(m, F2)); R, _ = rgraph(row(m[:, ::-1], F2))
    base, refl = RT.match(A, R), RT.match(A.transformed('reflect_lr'), R)
    assert base['position'] < RT.match(A, A)['position'] - 0.2
    assert abs(refl['position'] - RT.match(A, A)['position']) < 0.02 and abs(refl['content'] - base['content']) < 1e-6


def test_shuffled_positions_control_lowers_arrangement():
    m = np.zeros((33, 33), int); m[:11] = 0; m[11:22, :16] = 1; m[11:22, 16:] = 2; m[22:] = 3
    A, _ = rgraph(row(m, F2)); S, ok = A.shuffled()
    assert ok and RT.match(S, A)['arrangement'] < RT.match(A, A)['arrangement'] - 0.2 and abs(RT.match(S, A)['content'] - RT.match(A, A)['content']) < 1e-6


def test_clustered_versus_separated_edges():
    m1 = np.full((33, 33), 0); m1[10:14, 10:14] = 1; m1[10:14, 14:18] = 2            # adjacent blobs
    m2 = np.full((33, 33), 0); m2[10:14, 2:6] = 1; m2[10:14, 26:30] = 2               # separated blobs
    g1, g2 = G.build(row(m1, F2)), G.build(row(m2, F2))
    e1 = {(e['a'], e['b']): e for e in G.build(row(m1, F2), edges='all')['edges']['items']}; e2 = {(e['a'], e['b']): e for e in G.build(row(m2, F2), edges='all')['edges']['items']}
    assert e1[('c1.0', 'c2.0')]['adjacent'] and e1[('c1.0', 'c2.0')]['gap_cells'] == 0 and e1[('c1.0', 'c2.0')]['contact_edges'] == 4
    assert not e2[('c1.0', 'c2.0')]['adjacent'] and e2[('c1.0', 'c2.0')]['gap_cells'] == 20
    assert e2[('c1.0', 'c2.0')]['horizontal'] == 'left_of' and e2[('c1.0', 'c2.0')]['vertical'] == 'level'
    assert all('overlap' not in e for e in e1.values())                                 # disjoint components never overlap


def test_small_and_disconnected_occurrences_are_kept():
    m = np.full((33, 33), 0); m[5, 5] = 3; m[20:24, 20:24] = 3; m[30, 1] = 4
    g = G.build(row(m, F2)); ids = {n['id']: n for n in g['nodes']}
    assert ids['c3.0']['n_cells'] == 1 and ids['c3.1']['n_cells'] == 16 and ids['c4.0']['n_cells'] == 1   # single cells stay nodes
    p33 = [p for p in g['parts'] if p['id'] == 'p3.3'][0]
    assert p33['n_components'] == 2 and not p33['connected'] and set(p33['children']) == {'c3.0', 'c3.1'}
    assert g['counts']['single_cell_components'] == 2


def test_repeated_textures_are_separate_occurrences():
    m = np.zeros((33, 33), int)
    for r in range(33):
        for c in range(33): m[r, c] = ((r // 3) + (c // 3)) % 2
    g = G.build(row(m, F2)); assert g['counts']['components'] > 100            # each square of the checkerboard is its own node


def test_mask_holes_split_components_and_carry_exclusion():
    m = np.zeros((33, 33), int); sup = np.ones((33, 33)); sup[:, 15:18] = 0.2
    t = row(m, F2, support=sup); t['C'] = np.zeros(64, bool); t['C'][G.DOM8[np.flatnonzero(sup.reshape(-1) < 0.5)]] = True
    g = G.build(t)
    assert g['counts']['components'] == 2 and g['counts']['retained_cells'] == 33 * 30
    ex = np.array(g['grid']['exclusion_of_cell']).reshape(33, 33); assert set(np.unique(ex[:, 15:18]).tolist()) <= {1, 4} and (ex[:, :15] == 0).all()


def test_missing_relations_stay_missing():
    m = halves(0, 1); g = G.build(row(m, F2)); assert g['part_relations']['items'] == [] and 'unavailable' in g['part_relations']['status']
    n = 56; rel = dict(rel_depth=np.full(n, -1), rel_occl=np.full(n, -1), rel_touch=np.full(n, -1), pair_attention=np.full(n, np.nan, np.float32))
    rel['rel_depth'][G.KPOS[(0, 1)]] = 0; rel['rel_touch'][G.KPOS[(0, 1)]] = 1
    g2 = G.build(row(m, F2, rel=rel)); it = {(x['a'], x['b']): x for x in g2['part_relations']['items']}
    assert it[('p3.0', 'p3.1')]['relative_depth'] == 'a_nearer' and it[('p3.0', 'p3.1')]['touch'] is True and it[('p3.0', 'p3.1')]['occlusion'] is None
    assert it[('p3.0', 'p3.2')]['relative_depth'] is None and it[('p3.0', 'p3.2')]['missing'] and it[('p3.0', 'p3.2')]['attention_a_to_b'] is None


def test_storage_order_does_not_change_the_graph():
    m = np.zeros((33, 33), int); m[:, 10:] = 1; m[25:, :5] = 2; t = row(m, F2); t2 = dict(t, al_q=np.asfortranarray(t['al_q']))
    assert json.dumps(G.public(G.build(t))) == json.dumps(G.public(G.build(t2)))
    A, _ = rgraph(t); perm = np.random.default_rng(3).permutation(len(A.a)); P = RT.Graph(A.F[perm], A.a[perm], A.x[perm], [A.ids[i] for i in perm], A.A)
    for k in ('content', 'position', 'relations', 'combined'): assert abs(RT.match(A, A)[k] - RT.match(P, A)[k]) < 1e-6 and abs(RT.match(A, A)[k] - RT.match(A, P)[k]) < 1e-6   # HiGHS feasibility tolerance 1e-7


def test_evidence_reconstructs_every_score():
    rng = np.random.default_rng(5)
    for s in range(6):
        m1 = rng.integers(0, 8, size=(11, 11)).repeat(3, 0).repeat(3, 1); m2 = rng.integers(0, 8, size=(11, 11)).repeat(3, 0).repeat(3, 1)
        A, _ = rgraph(row(m1, F2, noise=0.3, seed=s)); B, _ = rgraph(row(m2, F2, noise=0.3, seed=s + 10))
        for scope in ('whole', 'subgraph'):
            q = A if scope == 'whole' else RT.Graph(A.F[:3], A.a[:3], A.x[:3], A.ids[:3])
            m = RT.match(q, B, scope, want_evidence=True); r = m['evidence']['reconstruction']
            assert abs(r['content'] - m['content']) < 1e-9 and abs(r['position'] - m['position']) < 1e-9 and abs(r['relations'] - m['relations']) < 1e-9
            assert abs((r['content'] + (r['position'] + r['relations']) / 2) / 2 - m['combined']) < 1e-9


def _flow_objective(cost, a_cells, b_cells):
    """Independent exact transport: networkx min-cost flow on the integer cell masses (supplies a_i * sum(b), demands b_j * sum(a))."""
    import networkx as nx
    Sa, Sb = int(sum(a_cells)), int(sum(b_cells)); g = nx.DiGraph()
    for i, x in enumerate(a_cells): g.add_node(('a', i), demand=-int(x) * Sb)
    for j, y in enumerate(b_cells): g.add_node(('b', j), demand=int(y) * Sa)
    for i in range(len(a_cells)):
        for j in range(len(b_cells)): g.add_edge(('a', i), ('b', j), weight=int(round(cost[i, j] * 1e6)))
    flow = nx.min_cost_flow(g); tot = Sa * Sb
    return sum(flow[('a', i)][('b', j)] * cost[i, j] for i in range(len(a_cells)) for j in range(len(b_cells))) / tot


def test_transport_matches_independent_min_cost_flow():
    rng = np.random.default_rng(7)
    for s in range(5):
        k, m = rng.integers(2, 7), rng.integers(2, 7); ac, bc = rng.integers(2, 40, size=k), rng.integers(2, 40, size=m)
        F, Gf = feats(100 + s, k), feats(200 + s, m); Gf[0] = F[0]
        q = RT.Graph(F, ac / 200.0, rng.random((k, 2)), list(range(k))); r = RT.Graph(Gf, bc / 200.0, rng.random((m, 2)), list(range(m)))
        c, p = RT.similarities(q, r)
        for cost in (1 - c, 1 - c * p):
            T = RT.transport(cost, q.a / q.a.sum(), r.a / r.a.sum())
            assert abs(float((T * cost).sum()) - _flow_objective(cost, ac, bc)) < 1e-5


def test_relation_term_matches_brute_force_loops():
    rng = np.random.default_rng(11); q = RT.Graph(feats(1, 5), rng.random(5) + .1, rng.random((5, 2)), list(range(5))); r = RT.Graph(feats(1, 6)[[0, 1, 2, 3, 4, 0]], rng.random(6) + .1, rng.random((6, 2)), list(range(6)))
    c, p = RT.similarities(q, r); w = q.a / q.a.sum(); T = RT.transport(1 - c * p, w, r.a / r.a.sum()); v, _, _ = RT.relation_term(T, c, q.x, r.x, w)
    num = den = 0.0
    for i in range(5):
        for k in range(5):
            if i == k: continue
            den += w[i] * w[k]
            for j in range(6):
                for l in range(6):
                    d = (q.x[k] - q.x[i]) - (r.x[l] - r.x[j]); num += T[i, j] * T[k, l] * c[i, j] * c[k, l] * np.exp(-(d @ d) / (2 * RT.SIGMA ** 2))
    assert abs(v - num / den) < 1e-12


def test_subgraph_scope_prefers_the_same_place():
    m = np.zeros((33, 33), int); m[2:8, 2:8] = 5; m[25:31, 25:31] = 6
    A, g = rgraph(row(m, F2)); ids = [n['id'] for n in g['nodes']]; F = g['_features']
    sel = [ids.index('c5.0'), ids.index('c6.0')]; sub = RT.Graph(F[sel], np.array([36, 36]) / 1089, np.array([[g['nodes'][i]['centroid']['row'], g['nodes'][i]['centroid']['col']] for i in sel]), [ids[i] for i in sel])
    m2 = np.zeros((33, 33), int); m2[2:8, 25:31] = 5; m2[25:31, 2:8] = 6; B, _ = rgraph(row(m2, F2))
    same, moved = RT.match(sub, A, 'subgraph'), RT.match(sub, B, 'subgraph')
    assert same['content'] > 0.9 and abs(same['content'] - moved['content']) < 1e-6 and same['arrangement'] > moved['arrangement'] + 0.3


def test_missing_correspondences_reduce_support():
    A, _ = rgraph(row(halves(0, 1), F2)); C, _ = rgraph(row(halves(2, 3), F2))      # unrelated content
    m = RT.match(A, C); assert m['content'] < 0.2 and m['combined'] < 0.2
