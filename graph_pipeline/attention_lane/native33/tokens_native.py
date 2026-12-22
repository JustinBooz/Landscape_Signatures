"""Arm D token dataset (contract §5): the native 33 x 33 patches of the matched rows as 1,089 tokens per image, in the place
model's token format written as one .npy per key (memory-mapped by `dataset.load_memmap_cache`; `memmap_manifest.json` lists
the keys), plus a per-row `grid` = 33. Identity / camera / part-attention fields copied from the 8 x 8 cache by global_index.
Per patch: aligned token = the stored int8 token (no pooling); atoms = top-32 of the dictionary's code of the L2-normalised
token (`--dict region8` for a cost smoke, `--dict biel33` for the registered arm D); e_cell = support >= SUPPORT_MIN; log depth
= log of the store's 33 x 33 MoGe depth where valid (>= 0.5), dispersion 0 (one patch), validity = the patch's validity; tier
by the registered rule; normal class per patch from the store's normals; horizon per patch row; parts = the store's patch
labels per layer (255 -> -1). Output on an SSD: al_q is 30,000 x 1,089 x 1,024 int8 = 33 GB.
"""
import argparse, json, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path('/home/jubooz/landscape_signatures'); LANE = REPO / 'graph_pipeline/attention_lane'
sys.path[:0] = [str(LANE / 'native33'), str(LANE / 'place_model'), str(LANE), str(REPO / 'graph_pipeline'), str(REPO / 'scripts/archive_ingestion'), str(REPO / 'scripts/one_off')]
from crop_cache import ROOT, OUT
import dataset as D8
from tokens_cells import DICTS, load_dictionary, encode_atoms, EXP2_TOKENS, TOPK
TOK = OUT / 'tokens'; G = 33; NP = G * G; VERSION = 'place_tokens_native33_v1_20261001'
def log(m): print(f'[tokens-native {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dict', required=True, choices=list(DICTS)); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda'); ap.add_argument('--limit-shards', type=int, default=0); a = ap.parse_args()
    import torch, corpus_pass as CP
    from scene_graph_pass import SUPPORT_MIN
    from extract_native33 import store_geometry_map
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); smin = SUPPORT_MIN * 255; dsha = hashlib.sha256(Path(DICTS[a.dict]).read_bytes()).hexdigest(); p = load_dictionary(a.dict, a.device); geo = store_geometry_map()
    shards = [q for q in sorted(TOK.glob('biel_crops*.npz')) if not q.name.endswith('.tmp.npz')]
    if a.limit_shards: shards = shards[:a.limit_shards]
    gis = [np.load(q)['global_index'] for q in shards]; n_tot = int(sum(len(g) for g in gis)); biel_gi = set(int(g) for g in np.concatenate(gis))
    c8 = D8.load_cache(EXP2_TOKENS, city_filter=biel_gi); pos8 = {int(g): i for i, g in enumerate(c8['global_index'])}; log(f'{len(shards)} shards, {n_tot} rows; 8x8 cache rows {len(pos8)}; dictionary {a.dict} {dsha[:12]}')
    man = out / 'memmap_manifest.json'
    if man.exists() and json.loads(man.read_text()).get('dictionary_sha256') == dsha and json.loads(man.read_text()).get('rows') == n_tot: log('exists; nothing to do'); return 0
    mm = lambda name, shape, dt: np.lib.format.open_memmap(out / f'{name}.npy', mode='w+', dtype=dt, shape=shape)
    al_q = mm('al_q', (n_tot, NP, 1024), np.int8); al_s = mm('al_s', (n_tot, NP), np.float16); atoms_id = mm('atoms_id', (n_tot, NP, TOPK), np.int32); atoms_act = mm('atoms_act', (n_tot, NP, TOPK), np.float16)
    small = dict(e_cell=np.zeros((n_tot, NP), bool), atoms_mass_kept=np.zeros((n_tot, NP), np.float16), atoms_count=np.zeros((n_tot, NP), np.int16), logd=np.full((n_tot, NP), np.nan, np.float32), disp=np.zeros((n_tot, NP), np.float32), valid_share=np.zeros((n_tot, NP), np.float32), normal_class=np.full((n_tot, NP), 4, np.int8), horizon=np.full((n_tot, NP), 3, np.int8), tier=np.full((n_tot, NP), 3, np.int8), parts=np.full((n_tot, 4, NP), -1, np.int8), grid=np.full(n_tot, G, np.int16))
    ident = {k: [] for k in ('global_index', 'image_uid', 'place', 'source', 'capture_date', 'easting', 'northing', 'array_row', 'sample_key', 'camera', 'pp', 'pp_sd', 'cls_part', 'nonE', 'cnt')}
    r0 = 0; t0 = time.time(); keep_all = []
    for sp in shards:
        with np.load(sp) as zf: z = {k: zf[k] for k in ('global_index', 'al_q', 'al_s', 'support33', 'cell_depth', 'cell_valid', 'geometry_reused')}
        n = len(z['global_index']); sl = slice(r0, r0 + n); al_q[sl] = z['al_q']; al_s[sl] = z['al_s']; e = z['support33'] >= smin; small['e_cell'][sl] = e
        ids, acts, mass, cnt = encode_atoms(p, (z['al_q'].reshape(-1, 1024).astype(np.float32) * z['al_s'].reshape(-1).astype(np.float32)[:, None]), a.device, batch=8192)
        ids = ids.reshape(n, NP, TOPK); acts = acts.reshape(n, NP, TOPK); ids[~e] = -1; acts[~e] = 0; atoms_id[sl] = ids; atoms_act[sl] = acts; small['atoms_mass_kept'][sl] = mass.reshape(n, NP); small['atoms_count'][sl] = cnt.reshape(n, NP)
        d = z['cell_depth'].reshape(n, NP); v = z['cell_valid'].reshape(n, NP); fin = np.isfinite(d) & (d > 0) & (v >= 0.5); small['logd'][sl] = np.where(fin, np.log(np.where(fin, d, 1.0)), np.nan); small['valid_share'][sl] = v.astype(np.float32)
        small['horizon'][sl] = 3; cache = {}; side = {}
        for i, gi in enumerate(z['global_index']):
            g = geo.get(int(gi)); j = pos8.get(int(gi)); row = r0 + i
            if g is None or g[1] < 0 or j is None or not z['geometry_reused'][i]: keep_all.append(False); continue
            keep_all.append(True); zs = cache.get(g[0]) or np.load(g[0]); cache[g[0]] = zs
            if len(cache) > 3: cache.pop(next(iter(k for k in cache if k != g[0])))
            ar = g[1]; up = None; hrow = None
            try:
                scp = str(Path(g[0]).with_name(Path(g[0]).name.replace('.npz', '.sidecar.parquet')))
                if scp not in side: side[scp] = pd.read_parquet(scp, columns=['array_row', 'camera_json']).set_index('array_row').camera_json.to_dict()
                cj = json.loads(side[scp][ar]); up = cj.get('gravity_up'); hrow = cj['cy_crop'] if cj.get('level_by_construction') else None
            except Exception: pass
            nrm = np.asarray(zs['cell_normals'][ar], np.float64).reshape(-1, 3); nok = np.isfinite(nrm).all(1) & (np.linalg.norm(nrm, axis=1) > 0.5); cls = np.full(NP, 4, np.int8)
            if nok.any(): cls[nok] = CP.orientation_classes(nrm[nok], CP.orientation_frame(np.asarray(up, float)) if up is not None else None)
            small['normal_class'][row] = cls
            if hrow is not None: top = (np.arange(NP) // G) * 518 / G; bottom = top + 518 / G; small['horizon'][row] = np.where(bottom < hrow, 0, np.where(top > hrow, 1, 2)).astype(np.int8)
            known = bool(zs['fov_known'][ar]); dm = np.exp(small['logd'][row]); t = np.asarray(CP.node_tiers(np.where(np.isfinite(dm), dm, np.inf), known)) - 1; small['tier'][row] = np.where(np.isfinite(dm), np.clip(t, 0, 2), 3).astype(np.int8)
            lab = np.asarray(zs['labels'][ar]).astype(np.int16); small['parts'][row] = np.where(lab == 255, -1, lab).astype(np.int8)
            ident['global_index'].append(int(gi))
            for k in ('image_uid', 'place', 'source', 'capture_date', 'easting', 'northing', 'array_row', 'sample_key', 'camera', 'pp', 'pp_sd', 'cls_part', 'nonE', 'cnt'): ident[k].append(c8[k][j])
        r0 += n; log(f'{sp.stem}: {n} rows, cumulative {r0}/{n_tot}, {(time.time() - t0) / 60:.1f} min')
    keep = np.array(keep_all); assert keep.all(), f'{int((~keep).sum())} rows without store geometry or 8x8 row (not expected on the identity-verified subset)'
    for arr in (al_q, al_s, atoms_id, atoms_act): arr.flush(); del arr
    for k, v in small.items(): np.save(out / f'{k}.npy', v)
    for k, v in ident.items(): np.save(out / f'{k}.npy', np.asarray(v, dtype=object) if k in ('image_uid', 'source', 'capture_date', 'sample_key') else np.asarray(v))
    keys = ['al_q', 'al_s', 'atoms_id', 'atoms_act'] + list(small) + list(ident)
    man.write_text(json.dumps(dict(version=VERSION, rows=n_tot, grid=G, keys=keys, memmap_keys=['al_q', 'al_s', 'atoms_id', 'atoms_act'], dictionary=a.dict, dictionary_sha256=dsha, verification_sha256=D8.sha_file(ROOT / 'verify_complete.json'), written=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=1)); log('DONE'); return 0


if __name__ == '__main__': sys.exit(main())
