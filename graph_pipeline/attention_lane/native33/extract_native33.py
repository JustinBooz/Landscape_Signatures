"""Stage 2: native 33 x 33 ViT-L tokens (aligned DINO.txt-head tokens and raw backbone tokens) for the crop cache, in the
certified stream extractor's own tower, decode and quantisation (`extract_vitl_patch_stream`), one cache shard at a time,
written atomically with rows.json last (contract `vitl-native33-int8-maxabs-v1`).
Per row: al_q/al_s (1089 x 1024 int8, per-token max-abs scale fp16), raw_q/raw_s (same; decision A: kept for every matched
row, since these rows are the fit sample and the evaluation rows of arms A-D), global (2048 fp16), cls_raw (1024 fp16),
pixel_sha256 of the CHW uint8 crop (identity), jpeg_sha256, support33 (uint8/255: fractional overlap of each patch with the
exterior cells of mask v1), boundary33 (E patch with a non-E 4-neighbour), and the city store's MoGe-3 33 x 33 depth /
validity copied ONLY where the store's pixel_sha256 equals ours (geometry_reused per row; otherwise NaN, to be recomputed).
`--certify`: on one shard, fp32 reference vs tf32 vs bf16 (per-token cosine; the rule: 0.1st percentile >= 0.999), pixel
identity share against the city store, int8 fidelity; the fastest passing precision is written to run_manifest.json and used
by every later shard. Resume: a shard is done when its rows.json records N rows, the contract, the model shas and the
precision decision.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion')); sys.path.insert(0, str(REPO / 'graph_pipeline')); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane')); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane/native33'))
from crop_cache import ROOT, OUT, CROPS, matched_rows, cached_index, log as _log
CONTRACT = 'vitl-native33-int8-maxabs-v1'; TOK = OUT / 'tokens'; MANIFEST = OUT / 'run_manifest.json'; G = 33; NP = G * G; D = 1024
PREPROCESSING = 'PIL RGB decode; shortest edge to 518 bicubic + centre crop (identity for stored 518 crops); /255; ImageNet mean/std; bicubic resize to a multiple of patch 16 (528); patch 16; DINOv3 ViT-L/16 + DINO.txt head'
def log(m): print(f'[native33 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
def code_sha(): return hashlib.sha1(b''.join(Path(p).read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()


def store_geometry_map():
    """global_index -> (store npz path, array_row, pixel_sha256) from the city store sidecars."""
    out = {}
    for sc in sorted((ROOT / 'store').glob('*.sidecar.parquet')):
        s = pd.read_parquet(sc, columns=['global_index', 'array_row', 'pixel_sha256', 'status']); npz = sc.with_name(sc.name.replace('.sidecar.parquet', '.npz'))
        for r in s.itertuples(): out[int(r.global_index)] = (str(npz), int(r.array_row) if pd.notna(r.array_row) else -1, str(r.pixel_sha256), str(r.status))
    return out


def support_arrays(E_bits_hex_list):
    from scene_graph_contract import cells_of
    from scene_graph_pass import overlap_matrix, SUPPORT_MIN
    W, _ = overlap_matrix(); sup = np.zeros((len(E_bits_hex_list), NP), np.uint8); bnd = np.zeros((len(E_bits_hex_list), NP), bool)
    for i, h in enumerate(E_bits_hex_list):
        cells = cells_of(h); s = W[:, cells].sum(1); sup[i] = np.clip(np.round(s * 255), 0, 255).astype(np.uint8); m = (s >= SUPPORT_MIN).reshape(G, G)
        pad = np.pad(m, 1, constant_values=False); nb = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]; bnd[i] = (m & ~nb).ravel()
    return sup, bnd


def native_forward(tower, x_u8, precision):
    torch = tower.torch; tf32 = precision == 'tf32'; torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32; torch.set_float32_matmul_precision('high' if tf32 else 'highest')
    x = tower._pre(x_u8)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(precision == 'bf16')):
        cls_raw, pt_raw, reg = tower.vm.get_backbone_features(x); image_tokens = tower.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1)); proj_cls = image_tokens[:, 0]; pt_al = image_tokens[:, tower.nreg + 1:]
    assert pt_al.shape[1] == NP, pt_al.shape
    return dict(al=pt_al.float(), raw=pt_raw.float(), glob=torch.cat([proj_cls.float(), pt_al.float().mean(1)], dim=-1), cls=cls_raw.float())


def shard_done(k, shas, precision):
    rj = TOK / f'{k}.rows.json'
    if not rj.exists() or not (TOK / f'{k}.npz').exists(): return False
    try: r = json.loads(rj.read_text())
    except Exception: return False
    return r.get('contract') == CONTRACT and r.get('model_shas') == shas and r.get('precision') == precision and r.get('n_done') == r.get('rows')


def process_shard(k, idx, rows_meta, geo, tower, shas, precision, batch, workers, certify=False):
    import torch, extract_vitl_patch_stream as X
    tar = CROPS / f'{k}.tar'; sub = idx[idx.cache_shard == tar.name].reset_index(drop=True); N = len(sub); wanted = {m: i for i, m in enumerate(sub.member)}
    meta = rows_meta.set_index('global_index').loc[sub.global_index.to_numpy()]
    al_q = np.zeros((N, NP, D), np.int8); al_s = np.zeros((N, NP), np.float16); raw_q = np.zeros((N, NP, D), np.int8); raw_s = np.zeros((N, NP), np.float16)
    glob = np.zeros((N, 2048), np.float16); cls = np.zeros((N, D), np.float16); psha = np.array([''] * N, dtype='U64'); done = np.zeros(N, bool); cert = {} if certify else None; ref = {}
    t0 = time.time(); n_fail = 0
    for rows, x in X.decoded_batches(str(tar), wanted, batch, workers):
        if rows == 'failed': n_fail = len(x); continue
        ii = np.asarray(rows); out = native_forward(tower, x, precision)
        for j, i in enumerate(rows): psha[i] = hashlib.sha256(np.ascontiguousarray(x[j].numpy()).tobytes()).hexdigest()
        al = out['al'].cpu().numpy(); raw = out['raw'].cpu().numpy(); q, s = X.quantize_int8_np(al); al_q[ii], al_s[ii] = q, s; q, s = X.quantize_int8_np(raw); raw_q[ii], raw_s[ii] = q, s
        glob[ii] = out['glob'].cpu().numpy().astype(np.float16); cls[ii] = out['cls'].cpu().numpy().astype(np.float16); done[ii] = True
        if certify and len(ref) < 4:                          # precision rule on the first batches: fp32 reference vs tf32 vs bf16
            r32 = native_forward(tower, x, 'fp32')['al'].cpu().numpy()
            for p in ('tf32', 'bf16'):
                a = native_forward(tower, x, p)['al'].cpu().numpy(); c = (a * r32).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(r32, axis=-1) + 1e-9); cert.setdefault(p, []).append(c.ravel())
            deq = al_q[ii].astype(np.float32) * al_s[ii].astype(np.float32)[..., None]; c = (deq * al).sum(-1) / (np.linalg.norm(deq, axis=-1) * np.linalg.norm(al, axis=-1) + 1e-9); cert.setdefault('int8_aligned', []).append(c.ravel()); ref[len(ref)] = True
    dt = time.time() - t0
    sup, bnd = support_arrays(meta.E_bits_hex.tolist())
    depth = np.full((N, G, G), np.nan, np.float32); valid = np.zeros((N, G, G), np.float32); reused = np.zeros(N, bool); store_sha_match = np.zeros(N, bool); cache = {}
    for i, gi in enumerate(sub.global_index.to_numpy()):
        g = geo.get(int(gi))
        if g is None or g[1] < 0: continue
        store_sha_match[i] = (g[2] == psha[i])
        if store_sha_match[i]:
            z = cache.get(g[0]) or np.load(g[0]); cache[g[0]] = z; depth[i] = z['cell_depth'][g[1]]; valid[i] = z['cell_valid'][g[1]]; reused[i] = True
    rec = dict(shard=k, rows=N, n_done=int(done.sum()), n_decode_fail=n_fail, contract=CONTRACT, model_shas=shas, precision=precision, preprocessing=PREPROCESSING, preprocessing_sha1=hashlib.sha1(PREPROCESSING.encode()).hexdigest(), code_sha1=code_sha(), stream_code_sha1=X.code_sha(), mask_version='v1 (8x8 cells; patch support = fractional overlap, rule SUPPORT_MIN of scene_graph_pass)', geometry_reused=int(reused.sum()), geometry_store_rows_present=int(sum(1 for gi in sub.global_index if int(gi) in geo)), pixel_sha_matches_store=int(store_sha_match.sum()), seconds=round(dt, 1), img_per_s=round(int(done.sum()) / max(dt, 1e-6), 2), peak_card_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if certify:
        rule = {}
        for p, cs in cert.items(): c = np.concatenate(cs); rule[p] = dict(cos_median=float(np.median(c)), cos_p001=float(np.percentile(c, 0.1)), cos_min=float(c.min()), n_tokens=int(len(c)))
        rec['certification'] = dict(rule='per-token cosine to the fp32 aligned tokens: 0.1st percentile >= 0.999', results=rule, pass_={p: bool(rule[p]['cos_p001'] >= 0.999) for p in ('tf32', 'bf16') if p in rule})
    TOK.mkdir(parents=True, exist_ok=True); tmp = TOK / f'{k}.npz.tmp.npz'; final = TOK / f'{k}.npz'
    np.savez(tmp, al_q=al_q, al_s=al_s, raw_q=raw_q, raw_s=raw_s, glob=glob, cls_raw=cls, pixel_sha256=psha, jpeg_sha256=sub.jpeg_sha256.to_numpy().astype('U64'), global_index=sub.global_index.to_numpy().astype(np.int64), image_uid=sub.image_uid.to_numpy().astype('U'), source=sub.source.to_numpy().astype('U'), support33=sup, boundary33=bnd, cell_depth=depth, cell_valid=valid, geometry_reused=reused, done=done)
    os.replace(tmp, final); rj = TOK / f'{k}.rows.json'; rj.with_suffix('.json.tmp').write_text(json.dumps(rec, indent=1)); os.replace(rj.with_suffix('.json.tmp'), rj); return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--city', default='biel'); ap.add_argument('--precision', default=None); ap.add_argument('--certify', action='store_true', help='run the precision rule on the first shard and write the decision'); ap.add_argument('--shards', default='', help='lo:hi'); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    import torch, extract_vitl_patch_stream as X
    idx = cached_index(); rows_meta = matched_rows(a.city); ks = sorted(s[:-4] for s in idx.cache_shard.unique())   # cache stems (biel_crops-000000, biel_crops-w1-000003, ...)
    if a.shards: lo, hi = a.shards.split(':'); ks = ks[int(lo or 0):int(hi) if hi else None]
    mf = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    tower = X.Tower('fp32'); shas = X.model_shas(tower); geo = store_geometry_map(); log(f'{len(idx)} cached rows in {len(ks)} shards; geometry map {len(geo)} store rows')
    if a.certify or not (a.precision or mf.get('precision_decision')):
        rec = process_shard(ks[0], idx, rows_meta, geo, tower, shas, 'fp32', a.batch, a.workers, certify=True); c = rec['certification']
        decision = 'bf16' if c['pass_'].get('bf16') else ('tf32' if c['pass_'].get('tf32') else 'fp32'); mf.update(precision_decision=decision, certification=c, certified_shard=ks[0], contract=CONTRACT, model_shas=shas, code_sha1=code_sha(), decided=time.strftime('%Y-%m-%dT%H:%M:%S')); MANIFEST.write_text(json.dumps(mf, indent=1))
        log(f'certification on shard {ks[0]}: {json.dumps(c["results"])} -> precision decision {decision}; pixel identity vs store {rec["pixel_sha_matches_store"]}/{rec["geometry_store_rows_present"]}; {rec["img_per_s"]} img/s at fp32')
    precision = a.precision or mf['precision_decision']; t0 = time.time(); n = 0
    for k in ks:
        if shard_done(k, shas, precision): continue
        rec = process_shard(k, idx, rows_meta, geo, tower, shas, precision, a.batch, a.workers); n += rec['n_done']
        log(f'shard {k}: {rec["n_done"]}/{rec["rows"]} rows, {rec["img_per_s"]} img/s, geometry reused {rec["geometry_reused"]}/{rec["rows"]}, peak {rec["peak_card_gb"]} GB; cumulative {n} rows, {(time.time() - t0) / 60:.1f} min')
    mf.update(run_finished=time.strftime('%Y-%m-%dT%H:%M:%S'), precision=precision); MANIFEST.write_text(json.dumps(mf, indent=1)); log('DONE'); return 0


if __name__ == '__main__': sys.exit(main())
