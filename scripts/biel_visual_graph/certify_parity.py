"""Stored-feature versus fresh-extraction parity on the admitted card (design_receipt.parity_tolerances, registered before this run).

For the first panel row of each stratum and both rows of one repeated capture (<= 12 rows) the teacher worker re-extracts the archived photograph
three ways: 'frozen' (the extraction's read_image and row metadata), 'upload_decode' (the stored JPEG bytes through the upload decode, archived
row metadata) and 'upload_contract' (upload decode AND upload metadata: unknown FOV, no gravity record, fresh national-dictionary mask). Each
is compared with the stored bundle row: canonical pixels, al cosine, 8 x 8 mask flags (with threshold margins of flipped cells), support33,
Biel codes, layer-12 partition (adjusted Rand index), relation profile, the C latent with IDENTICAL (cached) cells and the 16 nearest
prototypes, and the whole-scene combined ranking (top-50 Jaccard, stored graph vs fresh graph, same index).

  certify_parity.py [--cards 1] [--max-rows 12]   -> <workflow>/evidence/parity.json"""
import argparse, json, subprocess, sys, time, select
from pathlib import Path
import numpy as np
sys.path[:0] = ['/home/jubooz/landscape_signatures/graph_pipeline/attention_lane', str(Path(__file__).parent)]
from biel_visual_graph import archive as AR, modelinput as MI, graph as G, retrieval as RT, index as IX
from biel_visual_graph.common import WF, BULK, save_json, now, load_json, code_hashes
import jobs as JB

TOL = dict(al_median=0.9995, al_p1=0.995, mask_agree=0.97, mask_margin=0.05, codes_jaccard=0.9, ari=0.9, profile_l1=0.10, latent_cos=0.99, prototypes_shared=12, top50_jaccard=0.5)


class Worker:
    def __init__(self, cards):
        self.p = subprocess.Popen([JB.ATTENTION_PY, str(JB.WORKER), '--cards', cards, '--linger', '600'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(BULK / 'parity_worker.stderr.log', 'ab'), text=True, bufsize=1)
        self.ready = json.loads(self.read(600))
        if self.ready.get('event') != 'ready': raise SystemExit(f'worker not ready: {self.ready}')

    def read(self, t):
        r, _, _ = select.select([self.p.stdout], [], [], t)
        if not r: raise TimeoutError('worker timeout')
        return self.p.stdout.readline()

    def run(self, **job):
        self.p.stdin.write(json.dumps(job) + '\n'); self.p.stdin.flush(); return json.loads(self.read(300))

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=120)


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    m = (a >= 0) & (b >= 0); return float(adjusted_rand_score(a[m], b[m])) if m.any() else None


def compare(stored, fresh, der_s, der_f):
    deq = lambda q, s: q.astype(np.float32) * s.astype(np.float32)[:, None]
    a, b = deq(stored['al_q'], stored['al_s']), deq(fresh['al_q'], fresh['al_s']); m = stored['support33'] >= .5
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12); cr = cos[m]
    flags = {k: float((stored[k] == fresh[k]).mean()) for k in ('E', 'U', 'C', 'invalid')}; flip = ~((stored['E'] == fresh['E']) & (stored['U'] == fresh['U']) & (stored['C'] == fresh['C']))
    sc = np.asarray(fresh['recomputed_mask_scores'], np.float32)[flip]; margins = []
    for n, l in sc: margins.append(float(min(abs(l - 2 / 3), abs(n - 0.10), abs(n - 0.20))) if np.isfinite(n) and np.isfinite(l) else None)
    same_e = np.array_equal(stored['E'], fresh['E']); jac = []
    for c in np.flatnonzero(m)[::7]:
        A = set(stored['biel_atom_ids'][c][stored['biel_atom_values'][c] > 0].tolist()); Bb = set(fresh['biel_atom_ids'][c][fresh['biel_atom_values'][c] > 0].tolist()); jac.append(len(A & Bb) / max(len(A | Bb), 1))
    ls, lf = np.where(stored['labels'][1] == 255, -1, stored['labels'][1]).astype(int), np.where(fresh['labels'][1] == 255, -1, fresh['labels'][1]).astype(int)
    p_s, _ = MI.profile(der_s); p_f, _ = MI.profile(der_f)
    return dict(al_cos_median=float(np.median(cr)), al_cos_p1=float(np.percentile(cr, 1)), al_cos_min=float(cr.min()), mask_agreement=flags, mask_flipped_cells=int(flip.sum()), flipped_margins=margins,
                support33_identical_where_E_identical=(bool(np.array_equal(stored['support33'], fresh['support33'])) if same_e else None), codes_jaccard_median=float(np.median(jac)) if jac else None,
                ari_layer12=ari(ls, lf), status_stored='measured', status_fresh=fresh.get('status'), profile_l1=float(np.abs(p_s - p_f).sum()))


def verdict(c, lat):
    ok = dict(al=c['al_cos_median'] >= TOL['al_median'] and c['al_cos_p1'] >= TOL['al_p1'], mask=min(c['mask_agreement'].values()) >= TOL['mask_agree'] and all(m is not None and m <= TOL['mask_margin'] for m in c['flipped_margins']),
              support33=c['support33_identical_where_E_identical'] in (True, None), codes=(c['codes_jaccard_median'] or 0) >= TOL['codes_jaccard'], partition=(c['ari_layer12'] or 0) >= TOL['ari'], profile=c['profile_l1'] <= TOL['profile_l1'],
              latent=lat['latent_cos'] >= TOL['latent_cos'] and lat['prototypes_shared'] >= TOL['prototypes_shared'], retrieval=lat['top50_jaccard'] >= TOL['top50_jaccard'])
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cards', default='1'); ap.add_argument('--max-rows', type=int, default=12)
    ap.add_argument('--by-label', action='store_true', help='first row per full stratum label (provider:x, term:y, ...) not yet in --done'); ap.add_argument('--done'); ap.add_argument('--out', default='parity.json'); a = ap.parse_args()
    import torch; torch.set_num_threads(4)
    panel = load_json(WF / 'panel.json'); seen, pick = set(), []
    for r in panel['rows']:
        s = r['stratum'].split(':')[0]
        if s == 'repeated_capture':
            if not any(p['stratum'].startswith('repeated_capture') for p in pick) or (pick and pick[-1]['stratum'] == r['stratum']): pick.append(r)
        elif s not in seen: seen.add(s); pick.append(r)
    if a.by_label:
        done = {x['panel']['position'] for x in load_json(a.done)['per_row']} if a.done else set(); labs, pick = set(), []
        for r in panel['rows']:
            lab = r['stratum'] if not r['stratum'].startswith(('weak_support', 'sparse_support', 'repeated_capture')) else r['stratum'].split(':')[0]
            if lab not in labs and r['position'] not in done: labs.add(lab); pick.append(r)
            elif lab not in labs: labs.add(lab)
    pick = pick[:a.max_rows]
    I = IX.Index(verify=False); B = AR.Bundle(index_npz=BULK / 'bundle_index.npz'); X = MI.Archived(); rmap = json.load(open(BULK / 'receipt_by_npz_sha.json'))
    from biel_field_jf.query import JFQuery
    from biel_visual_graph import maps as MP
    from biel_visual_graph.common import EXPORT
    import certify_stored_route as SR
    q = JFQuery(EXPORT); mm = MP.ModelMap(q); out_dir = BULK / 'parity'; out_dir.mkdir(exist_ok=True)
    t0 = time.time(); W = Worker(a.cards); per = []
    for r in pick:
        i, row = r['position'], r['row']; keys = ['al_q', 'al_s', 'support33', 'labels', 'cell_depth', 'cell_valid', 'cell_normals', 'biel_atom_ids', 'biel_atom_values', 'node_dist', 'node_tier', 'pp', 'E', 'U', 'C', 'invalid', 'recomputed_mask_scores']
        st = B.npz_row(row, keys); meta = SR.receipt_row(B, row, rmap); st_res = dict(st, camera=meta['camera'], status='measured'); der_s = MI.derive(st_res, source=r['provider'])
        rec = dict(panel=r, routes={})
        for route, job in (('frozen', dict(kind='archived')), ('upload_decode', dict(kind='archived_as_upload')), ('upload_contract', dict(kind='archived_as_upload', as_upload_metadata=True))):
            d = out_dir / f'{r["reference_id"][:16]}_{route}'; ans = W.run(job=f'parity-{route}', observation_id=r['reference_id'], out=str(d), **job)
            if ans.get('status') != 'complete': rec['routes'][route] = dict(answer=ans); continue
            fr = dict(np.load(d / 'teacher.npz')); fm = json.loads((d / 'teacher.json').read_text()); fr_res = dict(fr, camera=fm.get('camera'), status=fm.get('status')); der_f = MI.derive(fr_res, source=r['provider'])
            c = compare(st, fr, der_s, der_f)
            inp_s = X.inputs(i); cells = inp_s['cells']; okc = inp_s['ok']; v = fr['al_q'][cells].astype(np.float32); u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12) * okc[:, None]
            inp_f = dict(u=u, pos=inp_s['pos'], ok=okc, rel=MI.profile(der_f)[0].astype(np.float32))
            e_s, e_f = mm.latent(inp_s), mm.latent(inp_f); ns, _ = mm.prototypes(e_s); nf, _ = mm.prototypes(e_f)
            gs = I.graph(i); gf_full = G.build(AR.worker_row(fr_res, der_f)); idx, am, cen, A = G.retrieval_nodes(gf_full['_table'], None, gf_full['counts']['retained_cells']); qq, qs = RT.quantize(gf_full['_features'][idx])
            gf = RT.Graph(RT.dequantize(qq, qs), am, cen, [gf_full['nodes'][j]['id'] for j in idx], A)
            img_f = G.unit(fr['al_q'])[fr['support33'] >= .5].mean(0); img_f /= np.linalg.norm(img_f)
            def top50(g, qv):
                elig = np.ones(I.n, bool); elig[i] = False; elig &= I.refs.capture.values != I.refs.capture.values[i]; pool = np.flatnonzero(elig)
                cand = pool[np.argsort(-(I.content[pool] @ qv), kind='stable')[:300]]; sc = [(RT.match(g, I.graph(int(k)))['combined'], int(I.refs.row.values[k]), int(k)) for k in cand]
                return [k for _, _, k in sorted(sc, key=lambda x: (-x[0], x[1]))[:50]]
            t_s, t_f = top50(gs, I.content[i]), top50(gf, img_f.astype(np.float16).astype(np.float32))
            lat = dict(latent_cos=float(e_s @ e_f / np.linalg.norm(e_s) / np.linalg.norm(e_f)), prototypes_shared=int(len(set(ns.tolist()) & set(nf.tolist()))), top50_jaccard=len(set(t_s) & set(t_f)) / len(set(t_s) | set(t_f)))
            rec['routes'][route] = dict(compare=c, model_and_retrieval=lat, verdict=verdict(c, lat), decode=fm.get('decode'), teacher_seconds=fm.get('teacher_seconds'))
        per.append(rec); print(r['stratum'], {k: (all(v['verdict'].values()) if 'verdict' in v else v) for k, v in rec['routes'].items()}, flush=True)
    W.close()
    summ = {route: dict(rows=sum(1 for x in per if route in x['routes'] and 'verdict' in x['routes'][route]), all_pass=sum(1 for x in per if 'verdict' in x['routes'].get(route, {}) and all(x['routes'][route]['verdict'].values())),
                        failing_checks={k: sum(1 for x in per if 'verdict' in x['routes'].get(route, {}) and not x['routes'][route]['verdict'][k]) for k in ('al', 'mask', 'support33', 'codes', 'partition', 'profile', 'latent', 'retrieval')})
            for route in ('frozen', 'upload_decode', 'upload_contract')}
    save_json(WF / 'evidence' / a.out, dict(selection='first row per full stratum label, excluding rows of ' + str(a.done) if a.by_label else 'first row per stratum prefix + both rows of one repeated capture',check='stored vs fresh parity', tolerances=TOL, registered='design_receipt.json parity_tolerances (before this run)', card=W.ready.get('card'), worker_load_seconds=W.ready.get('load_seconds'),
                                                 summary=summ, seconds=round(time.time() - t0, 1), per_row=per, code=code_hashes(), written=now()))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__': main()
