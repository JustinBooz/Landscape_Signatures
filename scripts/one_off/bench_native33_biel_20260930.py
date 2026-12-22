#!/usr/bin/env python
"""Bounded benchmark for the full-resolution Biel pilot (user directive 2026-09-30 16:30 §4): native 33x33 ViT-L patch
features on a representative Biel sample. Measures, per image: bytes for raw and text-aligned 1,089x1,024 tokens at fp16 and
int8 (per-token max-abs), int8 fidelity, throughput and card memory by precision and batch, identity hashes of the decoded
crop against the store's pixel_sha256 (geometry reuse only where they match), the 8x8 pooling identity against the certified
stream, exterior-mask support at 33x33 (fractional support and boundary patches), and a dense-attention memory projection.
Runs in the `dinotxt` env on one card; writes bench.json + a sample sidecar; no production output, nothing trained.
Usage: bench_native33_biel_20260930.py --n 256 --batch 16 --out <dir>
"""
import argparse, hashlib, io, json, os, sys, time, tarfile
from pathlib import Path
import numpy as np

REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion')); sys.path.insert(0, str(REPO / 'graph_pipeline')); sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
ROOT = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'


def log(m): print(f'[bench33 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def sample_rows(n, seed):
    import pandas as pd
    cand = pd.read_parquet(ROOT / 'candidates.parquet'); b = cand[cand.city == 'biel']
    # bounded I/O: at most 10 shards (each tar is streamed once), chosen with source weights, then rows within them
    rng = np.random.default_rng(seed); stems = b.groupby('embedding_file').size(); stems = stems[stems >= 8]; weights = b.groupby('embedding_file').source.first().reindex(stems.index).map(b.source.value_counts(normalize=True)).to_numpy(); weights = weights / weights.sum()
    chosen = rng.choice(stems.index.to_numpy(), size=min(10, len(stems)), replace=False, p=weights); bb = b[b.embedding_file.isin(chosen)]
    per = bb.sample(min(n, len(bb)), random_state=seed)
    return per.sort_values(['embedding_file', 'row_index_in_file'])


def decode_rows(rows, X):
    """Decode the stored 518 crops of the sampled rows from their tars (the extractor's own tar resolution and member naming)."""
    from PIL import Image
    out = {}
    for stem, grp in rows.groupby(rows.embedding_file.str.replace('.pt', '', regex=False)):
        tar = X.resolve_tar(stem)
        if tar is None: log(f'{stem}: no tar'); continue
        wanted = {X.member_name(r.sample_key, r.image_type): int(r.global_index) for r in grp.itertuples()}
        with tarfile.open(tar) as tf:
            for m in tf:
                if m.name in wanted:
                    raw = tf.extractfile(m).read(); _row, chw = X._decode((0, raw))   # the extractor's own crop geometry (shortest edge to 518, centre crop)
                    if chw is None: continue
                    out[wanted[m.name]] = dict(pixels=np.ascontiguousarray(chw.transpose(1, 2, 0)), jpeg_sha=hashlib.sha256(raw).hexdigest(), pixel_sha=hashlib.sha256(chw.tobytes()).hexdigest())   # the store hashes the CHW uint8 array
    return out


def int8_tokens(x):
    s = np.abs(x).max(-1) / 127.0; s = np.where(s > 0, s, 1.0); q = np.clip(np.round(x / s[..., None]), -127, 127).astype(np.int8); return q, s.astype(np.float16)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=256); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--seed', type=int, default=20260930); ap.add_argument('--out', default=str(REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/native33_bench_20260930'))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import torch, pandas as pd, extract_vitl_patch_stream as X
    rows = sample_rows(a.n, a.seed); log(f'sample {len(rows)} Biel rows: {rows.source.value_counts().to_dict()}')
    dec = decode_rows(rows, X); rows = rows[rows.global_index.isin(dec)]; log(f'decoded {len(dec)}')
    # identity against the store sidecars (pixel_sha256 of the extractor's decoded crop) -> geometry reuse eligibility
    import pyarrow.dataset as ds
    side = ds.dataset([str(p) for p in (ROOT / 'store').glob('*.sidecar.parquet')], format='parquet').to_table(columns=['global_index', 'pixel_sha256', 'status']).to_pandas().set_index('global_index')
    ident = {int(g): dict(match=bool(side.pixel_sha256.get(g) == d['pixel_sha']), store_status=str(side.status.get(g))) for g, d in dec.items()}
    n_match = sum(v['match'] for v in ident.values()); log(f'pixel identity with the store: {n_match}/{len(ident)} match (geometry reuse allowed only there)')
    tower = X.Tower('fp32'); gi = sorted(dec); Xb = torch.from_numpy(np.stack([dec[g]['pixels'] for g in gi]).transpose(0, 3, 1, 2)).contiguous()
    def native_forward(x_u8, prec):
        """The extractor's forward decomposition (verified there against encode_image_with_patch_tokens), returning the native
        1,089 aligned and raw patch tokens instead of the pooled regions."""
        tf32 = prec == 'tf32'; torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32; torch.set_float32_matmul_precision('high' if tf32 else 'highest')
        x = tower._pre(x_u8)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(prec == 'bf16')):
            cls_raw, pt_raw, reg = tower.vm.get_backbone_features(x); image_tokens = tower.vm.head(torch.cat([cls_raw.unsqueeze(1), reg, pt_raw], dim=1)); pt_al = image_tokens[:, tower.nreg + 1:]
        return dict(pt_al=pt_al.float(), pt_raw=pt_raw.float())
    res = dict(n=len(gi), batch=a.batch, sample_sources=rows.source.value_counts().to_dict(), identity=dict(match=n_match, total=len(ident)), throughput={}, storage={}, fidelity={}, pooling_identity={}, mask={}, attention_projection={})
    # throughput and memory per precision
    for prec in ('fp32', 'tf32', 'bf16'):
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time(); al = []; raw = []
        for i in range(0, len(gi), a.batch):
            o = native_forward(Xb[i:i + a.batch], prec); al.append(o['pt_al'].cpu().numpy()); raw.append(o['pt_raw'].cpu().numpy())
        torch.cuda.synchronize(); dt = time.time() - t0
        res['throughput'][prec] = dict(img_per_s=len(gi) / dt, seconds=dt, peak_card_gb=torch.cuda.max_memory_allocated() / 1e9)
        if prec == 'fp32': AL = np.concatenate(al) if al[0] is not None else None; RAW = np.concatenate(raw) if raw[0] is not None else None
        log(f'{prec}: {len(gi) / dt:.1f} img/s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
    for name, arr in (('aligned', AL), ('raw', RAW)):
        if arr is None: continue
        q, s = int8_tokens(arr); deq = q.astype(np.float32) * s.astype(np.float32)[..., None]
        cos = (deq * arr).sum(-1) / (np.linalg.norm(deq, axis=-1) * np.linalg.norm(arr, axis=-1) + 1e-9)
        res['storage'][name] = dict(fp16_bytes_per_image=int(arr.shape[1] * arr.shape[2] * 2), int8_bytes_per_image=int(arr.shape[1] * arr.shape[2] + arr.shape[1] * 2), tokens=int(arr.shape[1]), dim=int(arr.shape[2]))
        res['fidelity'][name] = dict(int8_cos_median=float(np.median(cos)), int8_cos_min=float(cos.min()), int8_cos_p01=float(np.percentile(cos, 1)))
    # pooling identity: 33->8 fractional-area pooling of the native aligned tokens must equal the certified stream's regions
    P = X.pool_operator(); pooled = np.einsum('rp,bpd->brd', P, AL); q8, s8 = int8_tokens(pooled)
    # compare with the store's al_q (city generation, 8x8 aligned int8) for the same rows
    stems = rows.embedding_file.str.replace('.pt', '', regex=False).unique(); coss = []
    # the store keeps part vectors, not cells; the cell-level comparator is the certified patch stream (8x8 int8) when present
    stream = REPO / 'graph_pipeline/outputs_v2_vitl/patch_stream_index.json'
    res['pooling_identity'] = dict(note='33->8 fractional-area pooling applied to the native aligned tokens; compared with the certified 8x8 stream where its shard is on disk', compared=0)
    if stream.exists():
        idx = json.loads(stream.read_text()); n_cmp = 0
        for stem in stems:
            root = idx.get(stem) if isinstance(idx, dict) else None
            if not root: continue
            p = Path(root) / f'{stem}.vitl.patch8x8_1024.pt'
            if not p.exists(): continue
            t = torch.load(p, map_location='cpu'); rj = json.loads((Path(root) / f'{stem}.vitl.rows.json').read_text()); keys = rj.get('rows', rj.get('sample_keys'))
            for r in rows[rows.embedding_file == stem + '.pt'].itertuples():
                try: j = keys.index(X.uid_for(r.sample_key, r.image_type)) if isinstance(keys, list) else None
                except ValueError: j = None
                if j is None or int(r.global_index) not in dec: continue
                ref = t['q'][j].float().numpy() * t['scale'][j].float().numpy()[:, None]; k = gi.index(int(r.global_index)); c = (ref * pooled[k]).sum(-1) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(pooled[k], axis=-1) + 1e-9); coss.append(float(np.median(c))); n_cmp += 1
        res['pooling_identity'].update(compared=n_cmp, cos_median=float(np.median(coss)) if coss else None, cos_min=float(np.min(coss)) if coss else None)
    # exterior mask at 33x33: fractional support and boundary patches
    from scene_graph_contract import cells_of
    from scene_graph_pass import overlap_matrix, SUPPORT_MIN
    W, _area = overlap_matrix()                                  # (1089 patches, 64 cells) fractional overlap: the stored mask is 8x8 cells, patch support is derived
    supports = []; boundary = []
    for r in rows.itertuples():
        cells = cells_of(r.E_bits_hex); m = (W[:, cells].sum(1) >= SUPPORT_MIN).reshape(33, 33); supports.append(m.mean())
        pad = np.pad(m, 1); nb = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]; boundary.append(float((m & ~nb).sum() / max(m.sum(), 1)))
    res['mask'] = dict(E_share_mean=float(np.mean(supports)), E_share_p10=float(np.percentile(supports, 10)), boundary_patch_share_of_E_mean=float(np.mean(boundary)), note='the stored exterior mask is 8x8 cells; patch support is fractional overlap >= SUPPORT_MIN (the extractor rule); E patches with a non-E 4-neighbour are boundary patches whose support is uncertain at the 15.7 px patch scale', mask_native_resolution='8x8 cells (mask v1); a 33x33 mask would need a patch-level classifier')
    # dense attention projection: 1,089 tokens per image at d=64, 4 heads
    for Ltok, label in ((1089, 'native'), (121, 'cells_3x3'), (64, 'cells_8x8')):
        res['attention_projection'][label] = dict(tokens=Ltok, attention_matrix_floats_per_layer=Ltok * Ltok * 4, bytes_fp32_per_image_layer=Ltok * Ltok * 4 * 4)
    np.savez_compressed(out / 'sample_native33.npz', global_index=np.array(gi), aligned_q=int8_tokens(AL)[0], aligned_s=int8_tokens(AL)[1], raw_q=int8_tokens(RAW)[0] if RAW is not None else np.zeros(0, np.int8), raw_s=int8_tokens(RAW)[1] if RAW is not None else np.zeros(0, np.float16), pixel_sha=np.array([dec[g]['pixel_sha'] for g in gi]))
    res['model_shas'] = X.model_shas(tower) if hasattr(X, 'model_shas') else None; res['written'] = time.strftime('%Y-%m-%dT%H:%M:%S'); res['env'] = sys.executable
    (out / 'bench.json').write_text(json.dumps(res, indent=1, default=float)); log(json.dumps({k: res[k] for k in ('throughput', 'storage', 'fidelity', 'pooling_identity', 'mask', 'identity')}, default=float)[:1500])


if __name__ == '__main__': main()
