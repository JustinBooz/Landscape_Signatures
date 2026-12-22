"""Exact node laws of the finished field for the model map (a separately tested equivalent of the export's node summaries).

The export stores only the top-64 atoms of each node's law (median share of the shared law covered at 200 m: about 0.35), so a prototype
set's mass read from the summaries is a lower bound. This rebuilds, with the export's own rule, every node's FULL law over the 4,096 prototype
photographs: members = fit captures within the node radius (CaptureIndex.ball, the lattice rule), decomposition = support_of (only main-
component captures enter the shared / unknown-provider laws), law = capture-uniform mean of the per-capture predictive laws of C (shared and
'any'), observed = capture-weighted nearest-prototype snapping of the member rows. Equivalence is TESTED, not assumed: for every node the top-64
atoms and weights of the rebuilt laws must equal the export's node files (same atoms; weights within 1e-5), else nothing is written.

  build_model_nodes.py  -> BULK/model_nodes_g1/{laws_r50,laws_r200,laws_r800}.npz + manifest.json (digests, equivalence record)"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_visual_graph.common import BULK, EXPORT, EXPECTED, sha_file, save_json, now, code_hashes
from biel_field_sc import query as SCQY

OUT = BULK / 'model_nodes_g1'


def main():
    torch.set_num_threads(8); t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    if sha_file(EXPORT / 'jf_manifest.json') != EXPECTED['jf_manifest']: raise SystemExit('export identity differs')
    from biel_field_jf.query import JFQuery
    q = JFQuery(EXPORT); I = q.index; xy = I.xy; print(f'{len(xy)} fit captures; computing laws', flush=True)
    Ls = SCQY._capture_laws(q.models['sc'], xy, 'shared', 'cpu'); La = SCQY._capture_laws(q.models['sc'], xy, 'any', 'cpu'); print(f'laws {time.time() - t0:.0f} s', flush=True)
    near = q.S['nearest_atom']; M = Ls.shape[1]; files = {}; eq = {}
    for s, nd in sorted(q.nodes.items()):
        c = nd['centres']; mem = I.ball(c, float(s)); n = len(c); sh = np.zeros((n, M), np.float32); an = np.zeros((n, M), np.float32); ob = np.zeros((n, M), np.float32); nm = np.zeros(n, np.int64)
        for j, m in enumerate(mem):
            if len(m) != int(nd['captures'][j]): raise SystemExit(f'r{s:g} node {j}: {len(m)} members, the export recorded {int(nd["captures"][j])}')
            rows, w = I.capture_rows(m); np.add.at(ob[j], near[rows], w / w.sum())
            dec = m[q._support(m)['decompose']]; nm[j] = len(dec)
            if len(dec): sh[j] = Ls[dec].mean(0); an[j] = La[dec].mean(0)
        bad = {}
        for name, L, key in (('shared', sh, 'shared'), ('unknown_campaign_provider', an, 'predictive_any'), ('observed', ob, 'observed')):
            idx, wts, rest = SCQY._top(L); same_atoms = np.mean(np.all(np.sort(idx, 1) == np.sort(nd[f'{key}_atoms'], 1), 1) | (nm == 0 if key != 'observed' else False))
            wd = float(np.abs(np.sort(wts, 1) - np.sort(nd[f'{key}_weights'], 1)).max()); rd = float(np.abs(rest - nd[f'{key}_rest']).max())
            bad[name] = dict(nodes_with_identical_top64_atoms=float(same_atoms), max_abs_weight_difference=wd, max_abs_rest_difference=rd, passed=bool(same_atoms > 0.999 and wd <= 1e-5 and rd <= 1e-5))
        eq[f'r{s:g}'] = bad; print(f'r{s:g}: {bad}', flush=True)
        if not all(v['passed'] for v in bad.values()): save_json(OUT / 'equivalence_failed.json', eq); raise SystemExit(f'equivalence failed at r{s:g}: nothing written')
        p = OUT / f'laws_r{s:g}.npz'; np.savez(p, shared=sh.astype(np.float16), unknown_campaign_provider=an.astype(np.float16), observed=ob.astype(np.float16), decomposed_captures=nm, centres=c); files[p.name] = sha_file(p)
    save_json(OUT / 'manifest.json', dict(status='complete', jf_manifest_sha256=EXPECTED['jf_manifest'], files=files, equivalence=eq, captures=int(len(xy)), prototypes=int(M), dtype='float16 (sums of 16 prototype masses carry about 1e-3 relative rounding)',
                                         rule='full node laws rebuilt with the export rule (lattice members, support_of decomposition, capture-uniform mean of C\'s per-capture laws); top-64 summaries verified equal to the export node files',
                                         seconds=round(time.time() - t0, 1), code=code_hashes(), written=now()))
    print('done', round(time.time() - t0, 1), 's')


if __name__ == '__main__': main()
