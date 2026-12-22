"""Audit of the 33 x 33 patches the 8 x 8 exterior mask excludes (registration Addendum 10; user 2026-10-12 12:57). Descriptive, CPU;
the eligibility rule is not changed. All 30,000 development rows: patches retained (support >= 0.5), partially covered but dropped
(0 < support < 0.5), outside every exterior cell; exterior-cell fragmentation; by source and by the mask's C / U counts. Contact
sheets (deterministic hash order) of three strata: the most fragmented exterior masks, mixed scenes (C >= 8), and a reference draw;
retained patches clear, dropped patches tinted, 8 x 8 exterior cells outlined."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path('/home/jubooz/landscape_signatures'); NATIVE = Path('/media/jubooz/DISK_3/biel_native33')
ROOT = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
sys.path[:0] = [str(REPO / 'graph_pipeline/attention_lane'), str(REPO / 'graph_pipeline/attention_lane/native33'), str(REPO / 'scripts/archive_ingestion')]
def log(m): print(f'[mask-audit {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def components(m):
    from scipy import ndimage
    return int(ndimage.label(m, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])[1])


def main(out, per_sheet):
    from scene_graph_contract import cells_of
    from scene_graph_pass import overlap_matrix, SUPPORT_MIN
    c = pd.read_parquet(ROOT / 'candidates.parquet', columns=['global_index', 'source', 'E', 'U', 'C', 'invalid', 'E_bits_hex'])
    rows = np.loadtxt(NATIVE / 'matched_rows_30000.txt', dtype=np.int64); v = c[c.global_index.isin(rows)].sort_values('global_index').reset_index(drop=True)
    W, _ = overlap_matrix(); E8 = np.stack([cells_of(h) for h in v.E_bits_hex]); S = E8.astype(np.float64) @ W.T   # (rows, 1089) support
    v['retained'] = (S >= SUPPORT_MIN).sum(1); v['partial_dropped'] = ((S > 0) & (S < SUPPORT_MIN)).sum(1); v['outside'] = (S == 0).sum(1)
    v['partial_kept'] = ((S >= SUPPORT_MIN) & (S < 1)).sum(1); v['E_components'] = [components(e.reshape(8, 8)) for e in E8]
    v['E_cells'] = E8.sum(1); assert (v.E_cells == v.E).all(), 'E count disagrees with the bitmap'
    tot = lambda k: int(v[k].sum()); N = len(v) * 1089
    summary = dict(rows=len(v), patches=N, retained=tot('retained'), partial_dropped=tot('partial_dropped'), outside_exterior=tot('outside'),
                   partial_kept=tot('partial_kept'), share_retained=tot('retained') / N, share_partial_dropped=tot('partial_dropped') / N,
                   per_image_partial_dropped=dict(v.partial_dropped.describe().round(2)), E_components=v.E_components.value_counts().sort_index().to_dict(),
                   by_source=v.groupby('source')[['retained', 'partial_dropped', 'outside', 'E_components']].mean().round(1).to_dict('index'),
                   by_C=v.assign(Cb=pd.cut(v.C, [-1, 0, 7, 64], labels=['C=0', 'C 1-7', 'C>=8'])).groupby('Cb', observed=True)[['retained', 'partial_dropped', 'outside']].mean().round(1).to_dict('index'),
                   support_min=SUPPORT_MIN)
    h = lambda g: int(hashlib.sha1(str(g).encode()).hexdigest()[:12], 16)
    strata = {'fragmented': v[v.E_components >= 3], 'mixed_C8': v[v.C >= 8], 'reference': v}
    picks = {k: d.assign(hh=[h(g) for g in d.global_index]).sort_values('hh').head(per_sheet) for k, d in strata.items()}
    summary['strata_sizes'] = {k: int(len(d)) for k, d in strata.items()}
    sheets(out, picks, S, v); summary['sheets'] = {k: f'mask_audit_{k}.png' for k in picks}; summary['code_sha256'] = sha(__file__)
    (out / 'mask_audit.json').write_text(json.dumps(summary, indent=1, default=float)); log(json.dumps({k: summary[k] for k in ('share_retained', 'share_partial_dropped', 'strata_sizes')}))


def sheets(out, picks, S, v):
    import extract_vitl_patch_stream as X
    from crop_cache import cached_index
    from PIL import Image, ImageDraw
    need = set(int(g) for d in picks.values() for g in d.global_index); idx = cached_index(); idx = idx[idx.global_index.isin(need)]; img = {}
    for shard, sub in idx.groupby('cache_shard'):
        sub = sub.reset_index(drop=True); wanted = {m: i for i, m in enumerate(sub.member)}
        for rows, x in X.decoded_batches(str(NATIVE / 'crops' / shard), wanted, 32, 4):
            if rows == 'failed': continue
            for j, i in enumerate(rows): img[int(sub.global_index[i])] = x[j].numpy().transpose(1, 2, 0)
    pos = {int(g): i for i, g in enumerate(v.global_index)}; p = 518 / 33; q = 518 / 8
    for k, d in picks.items():
        tiles = []
        for g, src, C, comp in zip(d.global_index, d.source, d.C, d.E_components):
            g = int(g); a = img[g].astype(np.float32).copy(); s = S[pos[g]].reshape(33, 33)
            for r in range(33):
                for cc in range(33):
                    if s[r, cc] < 0.5:
                        y0, y1, x0, x1 = int(r * p), int((r + 1) * p), int(cc * p), int((cc + 1) * p); a[y0:y1, x0:x1] = 0.45 * a[y0:y1, x0:x1] + 0.55 * np.array([200, 30, 160])
            im = Image.fromarray(a.clip(0, 255).astype(np.uint8)); dr = ImageDraw.Draw(im); from scene_graph_contract import cells_of
            e = cells_of(v.E_bits_hex[pos[g]]).reshape(8, 8)
            for r in range(8):
                for cc in range(8):
                    if e[r, cc]: dr.rectangle([cc * q, r * q, (cc + 1) * q - 1, (r + 1) * q - 1], outline=(255, 230, 0), width=1)
            dr.rectangle([0, 0, 518, 22], fill=(0, 0, 0)); dr.text((4, 4), f'{g} {src} C={C} E-parts={comp}', fill=(255, 255, 255)); tiles.append(im)
        cols = 4; rws = (len(tiles) + cols - 1) // cols; sheet = Image.new('RGB', (cols * 522, rws * 522), (20, 20, 20))
        for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * 522, (i // cols) * 522))
        sheet.save(out / f'mask_audit_{k}.png'); log(f'sheet {k}: {len(tiles)} images')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(REPO / 'v2_data/biel_local_preparation_20261012/mask_audit')); ap.add_argument('--per-sheet', type=int, default=16)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); main(out, a.per_sheet)
