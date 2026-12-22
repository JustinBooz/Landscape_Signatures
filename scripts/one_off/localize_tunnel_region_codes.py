#!/usr/bin/env python3
"""Post-hoc, exact-row 8x8 tunnel-code localization on existing photo panels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
STRUCT = BASE / 'tunnel_structural_challenge/photographs'
RESID = BASE / 'residual_tunnel_atom_audit/photographs'
OUT = BASE / 'tunnel_region_localization'
CODES = Path('/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv')
POOLED = GP / 'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
SPEC = ROOT / 'v2/tunnel_region_localization_20260924.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def get_rows():
    s = pd.read_parquet(STRUCT / 'selection.parquet')
    s['panel'] = 'structural'
    s['bucket'] = 'interior_challenge'
    r = pd.read_parquet(RESID / 'selection.parquet')
    r['panel'] = 'residual'
    meta = pd.read_parquet(ROOT / 'v2_data/caption_campaign/images_manifest.parquet',
                           filters=[('image_uid', 'in', r.image_uid.tolist())])
    assert len(meta) == len(r) and meta.image_uid.is_unique
    r = r.merge(meta[['image_uid', 'embedding_file']], on='image_uid', validate='one_to_one')
    rows = pd.concat([s, r], ignore_index=True)
    assert len(rows) == 28 and rows.image_uid.nunique() == rows.global_index.nunique() == 26
    assert not rows.groupby('image_uid').global_index.nunique().gt(1).any()
    return rows


def visualize(row, share, retained, examples):
    inp = (STRUCT if row.panel == 'structural' else RESID) / 'images' / f'{row.image_uid}.jpg'
    im = Image.open(inp).convert('RGB').resize((320, 320))
    canvas = Image.new('RGB', (680, 380), 'white')
    canvas.paste(im, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for k, value in enumerate(share):
        yy, xx = divmod(k, 8)
        v = float(np.clip(value, 0, 1))
        color = (int(255 * v), int(220 * (1 - v)), int(210 * (1 - v)))
        draw.rectangle((340 + xx * 40, yy * 40, 379 + xx * 40, yy * 40 + 39), fill=color)
    draw.text((4, 328), f'{row.panel} / {row.source} / {row.bucket}', fill='black')
    draw.text((4, 349), str(row.image_uid)[:28], fill='black')
    draw.text((342, 328), f'excluded share {np.nanmean(share):.3f}', fill='black')
    draw.text((342, 349), '8x8 positive-code mass', fill='black')
    out = OUT / 'cards' / f'{row.panel}_{row.image_uid}.jpg'
    canvas.save(out, quality=90)
    return out


def main():
    assert json.loads((BASE / 'complete.json').read_text())['complete']
    assert json.loads((STRUCT / 'complete.json').read_text())['complete']
    assert json.loads((RESID / 'complete.json').read_text())['complete']
    rows = get_rows()
    roles = pd.read_parquet(BASE / 'atom_roles.parquet').sort_values('atom')
    assert np.array_equal(roles.atom.to_numpy(), np.arange(32768))
    excluded = roles.tunnel_evidence.to_numpy(bool)
    assert excluded.sum() == 293 and not roles.keep_primary.to_numpy(bool)[excluded].any()
    OUT.mkdir(exist_ok=True)
    (OUT / 'cards').mkdir(exist_ok=True)
    results = []
    sources = []
    for file, frame in rows.groupby('embedding_file', sort=True):
        stem = file.removesuffix('.pt')
        code_file = CODES / f'{stem}.codes.npz'
        gi_file = CODES / f'{stem}.global_index.npy'
        norm_file = CODES / f'{stem}.norms.npy'
        pool_file = POOLED / f'{stem}.means.npz'
        with np.load(code_file, allow_pickle=False) as z:
            ip, ix, val = z['indptr'], z['indices'], z['data']
        gi = np.load(gi_file)
        norms = np.load(norm_file)
        assert len(ip) == len(gi) * 64 + 1 and len(norms) == len(gi) * 64
        with np.load(pool_file, allow_pickle=False) as z:
            pg, pip, pix, pv = z['global_index'], z['indptr'], z['indices'], z['data']
        assert np.array_equal(pg, gi), stem
        pos = {int(g): k for k, g in enumerate(gi)}
        for row in frame.itertuples():
            k = pos[int(row.global_index)]
            share = np.full(64, np.nan, np.float32)
            retained = np.full(64, np.nan, np.float32)
            examples = {a: np.full(64, np.nan, np.float32) for a in (2086, 135, 3826)}
            pooled = np.zeros(32768, np.float64)
            valid = 0
            for j in range(64):
                ri = k * 64 + j
                if not np.isfinite(norms[ri]) or norms[ri] <= 0:
                    continue
                ai = ix[ip[ri]:ip[ri + 1]]
                av = np.maximum(np.asarray(val[ip[ri]:ip[ri + 1]], np.float64), 0)
                total = av.sum()
                if total <= 0:
                    continue
                share[j] = av[excluded[ai]].sum() / total
                retained[j] = av[roles.keep_primary.to_numpy(bool)[ai]].sum() / total
                for a in examples:
                    examples[a][j] = av[ai == a].sum() / total
                np.add.at(pooled, ai, av)
                valid += 1
            assert valid > 0, row.image_uid
            pooled /= valid
            pi = slice(pip[k], pip[k + 1])
            saved = np.zeros(32768, np.float64)
            saved[pix[pi]] = pv[pi]
            maxerr = float(np.max(np.abs(saved - pooled)))
            assert maxerr < 2e-3, (row.image_uid, maxerr)
            card = visualize(row, share, retained, examples)
            results.append(dict(image_uid=row.image_uid, panel=row.panel, bucket=row.bucket,
                                source=row.source, global_index=int(row.global_index),
                                embedding_file=file, valid_regions=valid,
                                excluded_mass_share=float(pooled[excluded].sum() / pooled.sum()),
                                excluded_region_share_mean=float(np.nanmean(share)),
                                retained_mass_share=float(pooled[roles.keep_primary.to_numpy(bool)].sum() / pooled.sum()),
                                atom_2086_share=float(pooled[2086] / pooled.sum()),
                                atom_135_share=float(pooled[135] / pooled.sum()),
                                atom_3826_share=float(pooled[3826] / pooled.sum()),
                                max_pooled_error=maxerr, card=str(card)))
        sources.append(dict(stem=stem, rows=len(frame), code_sha256=sha(code_file),
                            global_index_sha256=sha(gi_file), norms_sha256=sha(norm_file),
                            pooled_sha256=sha(pool_file)))
        print('localized', stem, len(frame), flush=True)
    result = pd.DataFrame(results).sort_values(['panel', 'bucket', 'source', 'image_uid'])
    result.to_parquet(OUT / 'per_image.parquet', index=False)
    summary = result.groupby(['panel', 'bucket', 'source'], dropna=False).agg(
        n=('image_uid', 'size'), excluded_share_median=('excluded_mass_share', 'median'),
        excluded_share_range_low=('excluded_mass_share', 'min'),
        excluded_share_range_high=('excluded_mass_share', 'max'),
        valid_regions_min=('valid_regions', 'min')).reset_index()
    summary.to_csv(OUT / 'summary.csv', index=False)
    report = dict(complete=True, n=len(result), max_pooled_error=float(result.max_pooled_error.max()),
                  sources=sources, products={p:sha(OUT / p) for p in ['per_image.parquet', 'summary.csv']},
                  inputs={str(p):sha(p) for p in [BASE/'complete.json', BASE/'atom_roles.parquet',
                         STRUCT/'complete.json', RESID/'complete.json', SPEC, Path(__file__)]},
                  scope='Selected photograph localization only; no corpus prevalence or new mask.')
    (OUT / 'complete.json').write_text(json.dumps(report, indent=2) + '\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
