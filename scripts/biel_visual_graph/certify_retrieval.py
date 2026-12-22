"""Retrieval and model-map controls on the registered panel (engine, no HTTP). Engineering compliance only: no human semantic validation and no
claim that graph retrieval is better than content retrieval.

  1  modes: top-20 overlap between content / arrangement / combined; positions-shuffled and reflected queries lower arrangement scores
  2  shortlist recall: exhaustive stage-2 scoring of EVERY eligible reference for a bounded query panel (6 rows, forked workers) against the
     K = 100 / 300 / 1000 shortlists (recall of the exhaustive top 10 / 20 / 50 per mode)
  3  duplicates / captures: same-capture results in the top 20 when exclusion is off; capture-diverse composition
  4  candidate-budget sensitivity (K) and node-budget sensitivity (16 / 24 / 32 nodes, recomputed from stored features for the candidates)
  5  pairs with comparable ingredients but different layouts: results whose content rank is high and arrangement rank low (identities listed)
  6  model: alternate Q64 selections (seed rows + 1..8) -> latent cosine, shared prototypes, Spearman of 200 m shared masses over rankable nodes;
     opposing views of one capture; unknown campaign/provider law present; withheld nodes carry no shared value
  7  frame: outside-frame search and model map return 'unavailable'; model inputs carry no coordinates by construction
  -> <workflow>/evidence/retrieval_controls.json"""
import json, os, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path[:0] = ['/home/jubooz/landscape_signatures/graph_pipeline/attention_lane', str(Path(__file__).parent)]
from biel_visual_graph import graph as G, retrieval as RT, modelinput as MI, index as IX
from biel_visual_graph.common import WF, save_json, now, load_json, code_hashes
import engine as EN

_E = None; _Q = None


def _init(q): global _Q; _Q = q


def _score_slice(a_b):
    a, b = a_b; out = np.zeros((b - a, 3), np.float32)
    for k, i in enumerate(range(a, b)):
        m = RT.match(_Q, _E.index.graph(i)); out[k] = (m['content'], m['arrangement'], m['combined'])
    return a, out


def exhaustive(E, q, procs=16):
    global _E; _E = E; n = E.index.n; step = 4096; parts = [(a, min(a + step, n)) for a in range(0, n, step)]; S = np.zeros((n, 3), np.float32)
    with get_context('fork').Pool(procs, initializer=_init, initargs=(q,)) as pool:
        for a, out in pool.imap_unordered(_score_slice, parts): S[a:a + len(out)] = out
    return S


def topk(scores, rows, elig, k): idx = np.flatnonzero(elig); o = np.lexsort((rows[idx], -scores[idx])); return idx[o[:k]]


def main():
    E = EN.Engine(); panel = load_json(WF / 'panel.json'); rows = E.refs.row.values; out = dict(written=None, code=code_hashes(), panel_digest=panel['digest']); t0 = time.time()
    # 1 + 3 + 5: modes and controls on every panel row
    modes = []
    for r in panel['rows']:
        q = dict(image=r['reference_id']); res = {}
        for mode in ('combined', 'content', 'arrangement', 'positions_shuffled'):
            s = E.search(q, mode=mode); res[mode] = [i for i, _, _ in s['_rows']]
            if mode == 'combined': base = s; arr_true = np.mean([m['arrangement'] for _, m, _ in s['_rows'][:20]])
            if mode == 'positions_shuffled': arr_shuf = np.mean([m['arrangement'] for _, m, _ in s['_rows'][:20]])
        refl = E.search(q, mode='combined', transform='reflect_lr'); arr_refl = np.mean([m['arrangement'] for _, m, _ in refl['_rows'][:20]])
        noex = E.search(q, mode='combined', exclude_same_capture=False); cap = int(E.capture[E.ref_pos(r['reference_id'])])
        same_cap_top20 = sum(1 for i, _, _ in noex['_rows'][:20] if int(E.capture[i]) == cap)
        crank = {i: k for k, i in enumerate(res['content'])}; arank = {i: k for k, i in enumerate(res['arrangement'])}
        layout_diff = [dict(reference_id=E.refs.observation_id.values[i], content_rank=crank[i] + 1, arrangement_rank=arank.get(i, 999) + 1) for i in res['content'][:10] if arank.get(i, 999) >= 100][:3]
        div = E.page(base['search_id'], 1, 20, 'capture_diverse'); raw = E.page(base['search_id'], 1, 20, 'raw')
        modes.append(dict(stratum=r['stratum'], reference_id=r['reference_id'], top20_overlap=dict(content_vs_combined=len(set(res['content'][:20]) & set(res['combined'][:20])), arrangement_vs_combined=len(set(res['arrangement'][:20]) & set(res['combined'][:20])), content_vs_arrangement=len(set(res['content'][:20]) & set(res['arrangement'][:20]))),
                          mean_top20_arrangement=dict(true=float(arr_true), positions_shuffled=float(arr_shuf), reflected=float(arr_refl)), same_capture_in_top20_when_not_excluded=same_cap_top20,
                          capture_diverse_page1_captures=len({x['image']['capture'] for x in div['results']}), raw_page1_captures=len({x['image']['capture'] for x in raw['results']}), comparable_ingredients_different_layout=layout_diff, stage2_seconds=base['timings']['stage2_s']))
    out['modes_and_controls'] = dict(rows=modes, shuffled_lower_share=float(np.mean([m['mean_top20_arrangement']['positions_shuffled'] < m['mean_top20_arrangement']['true'] for m in modes])),
                                     reflected_lower_share=float(np.mean([m['mean_top20_arrangement']['reflected'] < m['mean_top20_arrangement']['true'] for m in modes])))
    # 2 + 4: exhaustive recall and budget sensitivity on 6 queries
    rec = []
    for r in panel['rows'][:6]:
        i = E.ref_pos(r['reference_id']); q = E.index.graph(i); elig = np.ones(E.index.n, bool); elig[i] = False; elig &= E.capture != E.capture[i]
        t1 = time.time(); S = exhaustive(E, q); ex_s = time.time() - t1; s1 = E.index.content @ E.index.content[i]
        row = dict(reference_id=r['reference_id'], exhaustive_seconds=round(ex_s, 1), recall={})
        for mi_, mode in enumerate(('content', 'arrangement', 'combined')):
            truth = {k: set(topk(S[:, mi_], rows, elig, k).tolist()) for k in (10, 20, 50)}
            for K in (100, 300, 1000):
                short = set(topk(s1, rows, elig, K).tolist()); row['recall'][f'{mode}@K{K}'] = {f'top{k}': len(truth[k] & short) / k for k in truth}
        base = {K: [x for x in topk(np.where(np.isin(np.arange(E.index.n), topk(s1, rows, elig, K)), S[:, 2], -9), rows, elig, 20).tolist()] for K in (100, 300, 1000)}
        row['candidate_budget_top20_overlap'] = {f'K{a}_vs_K1000': len(set(base[a]) & set(base[1000])) for a in (100, 300)}
        rec.append(row); print('recall', r['stratum'], row['recall']['combined@K300'], flush=True)
    out['shortlist_recall'] = rec
    nb = []
    for r in panel['rows'][:6]:
        i = E.ref_pos(r['reference_id']); cand = [x for x, _, _ in E.search(dict(image=r['reference_id']))['_rows'][:100]]
        def graphs(budget, minc, pos):
            t = E.bundle.teacher_row(int(rows[pos]), light=True); s33 = t['support33'] >= .5; lab, tab = G.components(t['slot'], s33); idx, a, cen, A = G.retrieval_nodes(tab, None, int(s33.sum()), budget, minc)
            F = G.node_features(G.unit(t['al_q']), [tab[j][2] for j in idx]); qq, qs = RT.quantize(F); return RT.Graph(RT.dequantize(qq, qs), a, cen, [str(j) for j in idx], A)
        tops = {}
        for budget, minc in ((16, 2), (24, 2), (32, 2), (24, 3)):
            qg = graphs(budget, minc, i); sc = [(RT.match(qg, graphs(budget, minc, c))['combined'], int(rows[c]), c) for c in cand]; tops[f'{budget}/{minc}'] = [c for _, _, c in sorted(sc, key=lambda x: (-x[0], x[1]))[:20]]
        nb.append(dict(reference_id=r['reference_id'], top20_overlap_vs_24_2={k: len(set(v) & set(tops['24/2'])) for k, v in tops.items()}))
    out['node_budget_sensitivity'] = dict(rows=nb, note='re-ranking of the same 100 candidates with other node budgets / minimum sizes (recomputed from stored features)')
    # 6: model controls
    mc = []
    for r in panel['rows']:
        i = E.ref_pos(r['reference_id']); row = int(rows[i]); t = E.bundle.teacher_row(row, light=True); base_inp = E.inputs.inputs(i); e0 = E.mm.latent(base_inp); n0, _ = E.mm.prototypes(e0)
        nd = E.q.nodes[200.0]; ok = E.mm.ok[200.0]; m0 = (np.isin(nd['shared_atoms'], n0) * nd['shared_weights']).sum(1)[ok]
        der_cells = dict(e_cell=t['support33'] >= .5); alt = []
        for k in range(1, 9):
            cells, okc = MI.select_cells(row + k, der_cells['e_cell']); q8 = np.asarray(t['al_q'])[cells].astype(np.float32); u = q8 / np.maximum(np.linalg.norm(q8, axis=1, keepdims=True), 1e-12) * okc[:, None]
            pos = (np.stack([cells // 33, cells % 33], 1) / 32).astype(np.float16).astype(np.float32); inp = dict(u=u, pos=pos, ok=okc, rel=base_inp['rel'])
            e = E.mm.latent(inp); nk, _ = E.mm.prototypes(e); mk = (np.isin(nd['shared_atoms'], nk) * nd['shared_weights']).sum(1)[ok]
            from scipy.stats import spearmanr
            alt.append(dict(seed_offset=k, latent_cos=float(e @ e0 / np.linalg.norm(e) / np.linalg.norm(e0)), prototypes_shared=int(len(set(nk.tolist()) & set(n0.tolist()))), map_spearman=float(spearmanr(m0, mk).statistic)))
        mc.append(dict(stratum=r['stratum'], reference_id=r['reference_id'], alternate_selections=alt, latent_cos_min=min(a['latent_cos'] for a in alt), prototypes_shared_min=min(a['prototypes_shared'] for a in alt), map_spearman_min=min(a['map_spearman'] for a in alt)))
    caps = {}
    for r in panel['rows']:
        if r['stratum'].startswith('repeated_capture'): caps.setdefault(r['capture'], []).append(r)
    opp = []
    for c, rs in caps.items():
        if len(rs) < 2: continue
        a, b = E.ref_pos(rs[0]['reference_id']), E.ref_pos(rs[1]['reference_id']); ea, eb = E.mm.latent(E.inputs.inputs(a)), E.mm.latent(E.inputs.inputs(b)); na, _ = E.mm.prototypes(ea); nb_, _ = E.mm.prototypes(eb)
        opp.append(dict(capture=int(c), views=[rs[0]['reference_id'], rs[1]['reference_id']], latent_cos=float(ea @ eb / np.linalg.norm(ea) / np.linalg.norm(eb)), prototypes_shared=int(len(set(na.tolist()) & set(nb_.tolist()))),
                        graph_combined=float(RT.match(E.index.graph(a), E.index.graph(b))['combined'])))
    mm = E.model_map(dict(image=panel['rows'][0]['reference_id']), 200.0); wh = [n for n in mm['nodes'] if n['withheld']]
    out['model_controls'] = dict(alternate_selections=mc, opposing_views=opp, unknown_campaign_provider_present=all(n['unknown_campaign_provider'] is not None for n in mm['nodes'] if not n['withheld']),
                                 withheld_nodes=len(wh), withheld_have_no_shared=all(n['shared'] is None and n['unknown_campaign_provider'] is None for n in wh), nodes=len(mm['nodes']), rankable=sum(n['rankable'] for n in mm['nodes']))
    # 7: frame
    far = [2500000, 1100000, 2510000, 1110000]; s = E.search(dict(image=panel['rows'][0]['reference_id']), bbox=far); m = E.model_map(dict(image=panel['rows'][0]['reference_id']), 200.0, far)
    out['frame'] = dict(search_outside=s['status'], model_map_outside=m['status'], model_input_keys=sorted(E.inputs.inputs(0).keys()), coordinates_in_model_input=any(k in E.inputs.inputs(0) for k in ('coords', 'e', 'n', 'lv95', 'lat', 'lon')))
    out['written'] = now(); out['seconds'] = round(time.time() - t0, 1); save_json(WF / 'evidence/retrieval_controls.json', out)
    print(json.dumps({k: (v if k in ('frame',) else '...') for k, v in out.items()}, indent=1)); print('shuffled lower share', out['modes_and_controls']['shuffled_lower_share'], 'reflected lower share', out['modes_and_controls']['reflected_lower_share'])


if __name__ == '__main__': main()
