"""Token datasets for arms B / C of the matched comparison (contract §5): 11 x 11 cells of 3 x 3 native patches pooled from the
native 33 x 33 store, in the place model's token format (dataset.py, VERSION place_tokens_v2) plus a per-row `grid` = 11, so
`run_experiment2.py` runs unchanged with `model.set_grid(11)`. Identical rows and identity fields to the 8 x 8 dataset
(copied from the experiment-2 token cache by global_index: place, capture date, coordinates, camera, part attention).
  arm B  --dict region8 : the existing 8 x 8 region dictionary (`lattice8_vitl_m32768_k64_s0_conv`) applied to the pooled cells
  arm C  --dict biel33  : the new Biel native-token dictionary applied to the SAME pooled cells (C - B isolates the dictionary)
Per cell: aligned token = mean of the 9 dequantised patch tokens (re-quantised int8 + scale); atoms = top-32 of the dictionary's
BatchTopK code of the L2-normalised pooled token (k = the dictionary's k); e_cell = mean patch support >= SUPPORT_MIN; log depth /
dispersion / validity from the store's 33 x 33 MoGe depth (area-weighted, the 8 x 8 rule); tier by the registered rule; normal
class and horizon relation as the 8 x 8 builder; parts = majority part label per cell per layer.
"""
import argparse, json, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path('/home/jubooz/landscape_signatures'); LANE = REPO / 'graph_pipeline/attention_lane'
sys.path[:0] = [str(LANE / 'native33'), str(LANE / 'place_model'), str(LANE), str(REPO / 'graph_pipeline'), str(REPO / 'scripts/archive_ingestion'), str(REPO / 'scripts/one_off')]
from crop_cache import ROOT, OUT
import dataset as D8
TOK = OUT / 'tokens'; G33, CROP, GC, TOPK = 33, 518, 11, D8.TOPK_ATOMS
EXP2_TOKENS = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/place_model/tokens_scene_graph_cities_U8E8_20260929'
DICTS = {'region8': REPO / 'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt', 'biel33': OUT / 'dictionary/biel_native33_m32768_k64_s0_conv/params.pt'}
VERSION = 'place_tokens_native33_cells11_v1_20260930'
def log(m): print(f'[tokens-cells {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def cell_overlap_11():
    """(1089 patches, 121 cells) 0/1 membership (33 = 3 x 11: every patch lies in exactly one cell) and patch areas."""
    W = np.zeros((G33 * G33, GC * GC)); A = np.full(G33 * G33, (CROP / G33) ** 2)
    for py in range(G33):
        for px in range(G33): W[py * G33 + px, (py // 3) * GC + px // 3] = 1.0
    return W, A


def cell_geometry(cell_depth, cell_valid, cell_normals, W, A, up, horizon_row):
    """dataset.cell_geometry generalised to N = W.shape[1] cells on a GC x GC grid."""
    import corpus_pass as CP
    N = W.shape[1]; d = np.asarray(cell_depth, np.float64).ravel(); v = np.asarray(cell_valid, np.float64).ravel(); fin = np.isfinite(d) & (d > 0) & (v >= 0.5)
    WA = W * A[:, None]; area = WA.sum(0); valid_area = (WA * fin[:, None]).sum(0); ld = np.where(fin, np.log(np.where(fin, d, 1.0)), 0.0)
    logd = np.where(valid_area > 0, (WA * (ld * fin)[:, None]).sum(0) / np.maximum(valid_area, 1e-9), np.nan); m2 = np.where(valid_area > 0, (WA * ((ld ** 2) * fin)[:, None]).sum(0) / np.maximum(valid_area, 1e-9), np.nan)
    disp = np.sqrt(np.maximum(m2 - logd ** 2, 0)); valid_share = valid_area / np.maximum(area, 1e-9); ok = valid_share >= 0.5; logd = np.where(ok, logd, np.nan); disp = np.where(ok, disp, np.nan)
    n = np.asarray(cell_normals, np.float64).reshape(-1, 3); nok = np.isfinite(n).all(1) & (np.linalg.norm(n, axis=1) > 0.5); classes = np.full(len(n), 4, np.int8)
    if up is not None and nok.any(): classes[nok] = CP.orientation_classes(n[nok], CP.orientation_frame(np.asarray(up, float)))
    elif nok.any(): classes[nok] = CP.orientation_classes(n[nok], None)
    ncls = np.full(N, 4, np.int8)
    for c in range(N):
        w = WA[:, c] * nok
        if w.sum() >= 0.5 * area[c]:
            counts = np.bincount(classes[nok], weights=w[nok], minlength=5)[:4]; ncls[c] = int(counts.argmax()) if counts.max() > 0.5 * w.sum() else 4
    hz = np.full(N, 3, np.int8)
    if horizon_row is not None:
        top = (np.arange(N) // GC) * CROP / GC; bottom = top + CROP / GC; hz = np.where(bottom < horizon_row, 0, np.where(top > horizon_row, 1, 2)).astype(np.int8)
    return logd.astype(np.float32), disp.astype(np.float32), valid_share.astype(np.float32), ncls, hz


def part_of_cells(labels, W, A):
    N = W.shape[1]; out = np.full((labels.shape[0], N), -1, np.int8); WA = W * A[:, None]
    for li in range(labels.shape[0]):
        lab = np.asarray(labels[li]).astype(int)
        for c in range(N):
            w = WA[:, c]; m = (lab != 255) & (w > 0)
            if not m.any(): continue
            counts = np.bincount(lab[m], weights=w[m], minlength=8); out[li, c] = int(counts.argmax())
    return out


def load_dictionary(name, device):
    import torch; p = torch.load(DICTS[name], map_location=device, weights_only=False); return {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in p.items()}


def encode_atoms(p, X, device, batch=4096):
    """top-32 (ids, activations, mass kept, count) of the dictionary code of L2-normalised rows X (n, 1024)."""
    import torch
    from interrogation import sae as SAE
    ids = np.full((len(X), TOPK), -1, np.int32); acts = np.zeros((len(X), TOPK), np.float16); mass = np.zeros(len(X), np.float16); cnt = np.zeros(len(X), np.int16)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            x = torch.from_numpy(np.asarray(X[s:s + batch], np.float32)).to(device); x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-9); z = SAE.sae_encode(p, x)
            v, i = torch.topk(z, TOPK, dim=1); tot = z.sum(1); nz = (z > 0).sum(1)
            ids[s:s + batch] = i.cpu().numpy(); acts[s:s + batch] = v.cpu().numpy().astype(np.float16); mass[s:s + batch] = (v.sum(1) / tot.clamp(min=1e-9)).cpu().numpy().astype(np.float16); cnt[s:s + batch] = nz.cpu().numpy().astype(np.int16)
    ids[acts <= 0] = -1; acts[acts <= 0] = 0
    return ids, acts, mass, cnt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dict', required=True, choices=list(DICTS)); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda'); ap.add_argument('--shards', default=''); a = ap.parse_args()
    import torch, corpus_pass as CP
    from scene_graph_pass import SUPPORT_MIN
    from extract_native33 import store_geometry_map
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); W, A = cell_overlap_11(); smin = SUPPORT_MIN * 255; dsha = hashlib.sha256(Path(DICTS[a.dict]).read_bytes()).hexdigest()
    p = load_dictionary(a.dict, a.device); geo = store_geometry_map(); ver = json.loads((ROOT / 'verify_complete.json').read_text()); assert ver.get('complete'); vsha = D8.sha_file(ROOT / 'verify_complete.json')
    biel_gi = set(int(g) for sp in sorted(TOK.glob('biel_crops*.npz')) if not sp.name.endswith('.tmp.npz') for g in np.load(sp)['global_index'])   # only the matched rows (the full 8x8 cache of every city cost 16 GB of RAM, 2026-10-01 01:10)
    c8 = D8.load_cache(EXP2_TOKENS, city_filter=biel_gi); pos8 = {int(g): i for i, g in enumerate(c8['global_index'])}; log(f'8x8 token cache: {len(pos8)} rows; dictionary {a.dict} sha {dsha[:12]}')
    shards = sorted([q for q in TOK.glob('biel_crops*.npz') if not q.name.endswith('.tmp.npz')])
    if a.shards: lo, hi = a.shards.split(':'); shards = shards[int(lo or 0):int(hi) if hi else None]
    for sp in shards:
        of = out / (sp.stem + '.tokens.npz')
        if of.exists():
            z = np.load(of, allow_pickle=True)
            if str(z['version']) == VERSION and str(z['dictionary_sha256']) == dsha: continue
        with np.load(sp) as zf: z = {k: zf[k] for k in ('global_index', 'al_q', 'al_s', 'support33', 'cell_depth', 'cell_valid', 'geometry_reused')}   # materialised once
        n = len(z['global_index']); t0 = time.time(); pooled = np.zeros((n, GC * GC, 1024), np.float32)
        for s0 in range(0, n, 250):                                                                    # bounded memory: 250 rows of dequantised patches at a time (2.2 GB)
            al = z['al_q'][s0:s0 + 250].astype(np.float32) * z['al_s'][s0:s0 + 250].astype(np.float32)[..., None]; pooled[s0:s0 + 250] = np.einsum('pc,npd->ncd', W, al) / 9.0
        del al
        s = np.abs(pooled).max(-1) / 127.0; s = np.where(s > 0, s, 1.0); al_q = np.clip(np.round(pooled / s[..., None]), -127, 127).astype(np.int8); al_s = s.astype(np.float16)
        e_cell = ((z['support33'].astype(np.float32) @ W) / 9.0 >= smin)                                # mean patch support
        ids, acts, mass, cnt = encode_atoms(p, pooled.reshape(-1, 1024), a.device); atoms_id = ids.reshape(n, GC * GC, TOPK); atoms_act = acts.reshape(n, GC * GC, TOPK); atoms_mass = mass.reshape(n, GC * GC); atoms_cnt = cnt.reshape(n, GC * GC)
        atoms_id[~e_cell] = -1; atoms_act[~e_cell] = 0
        logd = np.full((n, GC * GC), np.nan, np.float32); disp = np.full((n, GC * GC), np.nan, np.float32); vsh = np.zeros((n, GC * GC), np.float32); ncls = np.full((n, GC * GC), 4, np.int8); hz = np.full((n, GC * GC), 3, np.int8); tier = np.full((n, GC * GC), 3, np.int8); parts = np.full((n, 4, GC * GC), -1, np.int8)
        keep = np.ones(n, bool); cache = {}; side = {}
        for i, gi in enumerate(z['global_index']):
            g = geo.get(int(gi)); j = pos8.get(int(gi))
            if g is None or g[1] < 0 or j is None or not z['geometry_reused'][i]: keep[i] = False; continue
            zs = cache.get(g[0]) or np.load(g[0]); cache[g[0]] = zs
            if len(cache) > 3: cache.pop(next(iter(k for k in cache if k != g[0])))
            ar = g[1]; cam = c8['camera'][j]; up = None; hrow = None
            try:
                scp = str(Path(g[0]).with_name(Path(g[0]).name.replace('.npz', '.sidecar.parquet')))
                if scp not in side: side[scp] = pd.read_parquet(scp, columns=['array_row', 'camera_json']).set_index('array_row').camera_json.to_dict()   # one read per store file, not per row
                cj = json.loads(side[scp][ar]); up = cj.get('gravity_up'); hrow = cj['cy_crop'] if cj.get('level_by_construction') else None
            except Exception: pass
            ld, dp, vs, nc, h = cell_geometry(z['cell_depth'][i], z['cell_valid'][i], zs['cell_normals'][ar], W, A, up, hrow); logd[i], disp[i], vsh[i], ncls[i], hz[i] = ld, dp, vs, nc, h
            known = bool(zs['fov_known'][ar]); dm = np.exp(ld); t = np.asarray(CP.node_tiers(np.where(np.isfinite(dm), dm, np.inf), known)) - 1; tier[i] = np.where(np.isfinite(dm), np.clip(t, 0, 2), 3).astype(np.int8)
            parts[i] = part_of_cells(zs['labels'][ar], W, A)
        jj = np.array([pos8[int(g)] for g in z['global_index'][keep]]); sel = np.flatnonzero(keep)
        rec = dict(version=np.array(VERSION), verification_sha256=np.array(vsha), stem=np.array(sp.stem), dictionary=np.array(a.dict), dictionary_sha256=np.array(dsha), grid=np.full(len(sel), GC, np.int16),
                   global_index=z['global_index'][sel].astype(np.int64), image_uid=c8['image_uid'][jj], place=c8['place'][jj], source=c8['source'][jj], capture_date=c8['capture_date'][jj], easting=c8['easting'][jj], northing=c8['northing'][jj], array_row=c8['array_row'][jj], sample_key=c8['sample_key'][jj],
                   e_cell=e_cell[sel], atoms_id=atoms_id[sel], atoms_act=atoms_act[sel], atoms_mass_kept=atoms_mass[sel], atoms_count=atoms_cnt[sel], al_q=al_q[sel], al_s=al_s[sel], logd=logd[sel], disp=disp[sel], valid_share=vsh[sel], normal_class=ncls[sel], horizon=hz[sel], tier=tier[sel], parts=parts[sel], camera=c8['camera'][jj],
                   pp=c8['pp'][jj], pp_sd=c8['pp_sd'][jj], cls_part=c8['cls_part'][jj], nonE=c8['nonE'][jj], cnt=c8['cnt'][jj])
        tmp = of.with_name(of.name + '.tmp.npz'); np.savez_compressed(tmp, **rec); os.replace(tmp, of)
        log(f'{sp.stem}: {len(sel)}/{n} rows ({int((~keep).sum())} without store geometry or 8x8 row), E cells mean {e_cell[sel].mean():.3f}, {time.time() - t0:.0f} s')
    log('DONE'); return 0


if __name__ == '__main__': sys.exit(main())
