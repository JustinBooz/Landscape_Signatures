"""Stored-route certification: an archived row's STORED teacher outputs run through the upload route (frozen teacher_adapter.one_tensors with
the bundle's place_model snapshot -> query_cells with the bundle row as seed -> part_geometry -> relation_profiles; cell vectors from the stored
al_q) must reproduce (a) the bundle's derived arrays and (b) the cached model input bit for bit, and give the identical C latent on the CPU
(design_receipt.parity_tolerances.stored_route). Rows: the registered panel plus 40 seeded reference rows.

  certify_stored_route.py [--extra 40]   -> <workflow>/evidence/stored_route.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_visual_graph import archive as AR, modelinput as MI, maps as MP, index as IX
from biel_visual_graph.common import WF, BULK, EXPORT, save_json, now, load_json, code_hashes

DERIVED_KEYS = ('e_cell', 'part_labels', 'pair_a', 'pair_b', 'rel_depth', 'rel_occl', 'rel_touch', 'tier', 'normal', 'horizon')


def receipt_row(bundle, r, rmap):
    f = bundle.files[int(bundle.file_of[r])]; sha = Path(f).stem; rec = json.load(open(rmap[sha])); k = int(bundle.array_row[r])
    meta = rec['rows'][k]
    if meta['observation_id'] != bundle.obs[r]: raise ValueError('receipt row order differs')
    return meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--extra', type=int, default=40); a = ap.parse_args(); torch.set_num_threads(4)
    I = IX.Index(verify=False); B = AR.Bundle(index_npz=BULK / 'bundle_index.npz'); X = MI.Archived(); rmap = json.load(open(BULK / 'receipt_by_npz_sha.json'))
    from biel_field_jf.query import JFQuery
    q = JFQuery(EXPORT); mm = MP.ModelMap(q)
    panel = load_json(WF / 'panel.json'); pos = [r['position'] for r in panel['rows']]; g = np.random.default_rng(7); pos += [int(x) for x in g.choice(I.n, a.extra, replace=False) if int(x) not in pos]
    der_full = {k: np.load(f'/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy/derived/{k}.npy', mmap_mode='r') for k in DERIVED_KEYS}
    out = []; t0 = time.time()
    for i in pos:
        r = int(I.refs.row.values[i]); meta = receipt_row(B, r, rmap); keys = ['al_q', 'al_s', 'support33', 'labels', 'cell_depth', 'cell_valid', 'cell_normals', 'biel_atom_ids', 'biel_atom_values', 'node_dist', 'node_tier', 'pp']
        z = B.npz_row(r, keys); res = dict(z, camera=meta['camera'], status=meta['status'])
        der = MI.derive(res, source=I.refs.provider.values[i])
        dchk = {k: bool(np.array_equal(np.asarray(der[k]), np.asarray(der_full[k][r]))) for k in DERIVED_KEYS}
        mi = MI.model_input(z['al_q'], der, r); ar = X.inputs(i)
        ichk = dict(cells=bool(np.array_equal(mi['cells'], ar['cells'])), ok=bool(np.array_equal(mi['ok'], ar['ok'])), u=bool(np.array_equal(mi['u'], ar['u'])), pos=bool(np.array_equal(mi['pos'], ar['pos'])),
                    rel_max_abs=float(np.abs(mi['rel'] - ar['rel']).max()))
        e1, e2 = mm.latent(mi), mm.latent(ar); out.append(dict(position=i, row=r, reference_id=I.refs.observation_id.values[i], derived=dchk, input=ichk, latent_identical=bool(np.array_equal(e1, e2)), latent_max_abs=float(np.abs(e1 - e2).max())))
    ok_der = all(all(x['derived'].values()) for x in out); ok_in = all(x['input']['cells'] and x['input']['ok'] and x['input']['u'] and x['input']['pos'] and x['input']['rel_max_abs'] <= 1e-6 for x in out); ok_lat = all(x['latent_identical'] for x in out)
    rec = dict(check='stored route', rows=len(out), derived_arrays_identical=ok_der, model_input_identical=ok_in, latent_identical=ok_lat, passed=bool(ok_der and ok_in and ok_lat),
               failures=[x for x in out if not (all(x['derived'].values()) and x['input']['u'] and x['input']['pos'] and x['input']['rel_max_abs'] <= 1e-6 and x['latent_identical'])][:10],
               derived_mismatch_counts={k: int(sum(not x['derived'][k] for x in out)) for k in DERIVED_KEYS}, tolerance='bitwise for cells / validity / unit vectors / positions; relation profile <= 1e-6; latent identical (CPU, same threads)',
               seconds=round(time.time() - t0, 1), code=code_hashes(), written=now(), per_row=out)
    save_json(WF / 'evidence/stored_route.json', rec); print(json.dumps({k: v for k, v in rec.items() if k not in ('per_row', 'code', 'failures')}, indent=1))


if __name__ == '__main__': main()
