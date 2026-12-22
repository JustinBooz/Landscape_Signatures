#!/usr/bin/env python3
"""Pinned class-map and unchanged apparatus/road feasibility on national holdout."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import probe_bottom_connected_apparatus as C
import probe_mixed_atom_segmenter as S

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/national_part_control_holdout'
SEG = BASE / 'segmenter'
OUT = BASE / 'candidate'
SPEC = ROOT / 'v2/national_part_control_holdout_20260925.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def road_cells(seg):
    assert seg.shape == (224, 224)
    fraction = (seg == 13).reshape(8, 28, 8, 28).mean((1, 3)).reshape(64)
    dominant = fraction >= .8
    mixed = (fraction >= .2) & ~dominant
    assert not np.any(dominant & mixed)
    return fraction, dominant, mixed


def battery():
    seg = np.zeros((224, 224), np.uint8)
    seg[-28:] = 13
    frac, dominant, mixed = road_cells(seg)
    assert dominant.sum() == 8 and mixed.sum() == 0
    seg[-28:, :14] = 55
    frac, dominant, mixed = road_cells(seg)
    assert dominant.sum() == 7 and mixed.sum() == 1
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), Path(C.__file__))}))
    print('national part-control scorer battery PASS 3')


def segment():
    rendered = json.loads((BASE / 'render_complete.json').read_text())
    assert rendered['complete'] and rendered['photos'] == 96
    selected = pd.read_parquet(BASE / 'selected.parquet')
    assert len(selected) == 96 and selected.image_uid.is_unique
    original = {x['image_uid']: x for x in rendered['original_photo_provenance']}
    import torch
    import transformers
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    device = 'cuda:0'
    proc = AutoImageProcessor.from_pretrained(str(S.SNAPSHOT), local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        str(S.SNAPSHOT), local_files_only=True).eval().to(device)
    model_id = dict(snapshot=str(S.SNAPSHOT),
        config_sha256=sha(S.SNAPSHOT / 'config.json'),
        processor_sha256=sha(S.SNAPSHOT / 'preprocessor_config.json'),
        weights_sha256=sha(S.SNAPSHOT / 'model.safetensors'),
        torch=torch.__version__, transformers=transformers.__version__)
    assert model_id == json.loads((S.OUT / 'complete.json').read_text())['model']
    maps = SEG / 'maps'; receipts = SEG / 'receipts'
    maps.mkdir(parents=True, exist_ok=True); receipts.mkdir(exist_ok=True)
    for row in selected.itertuples():
        img = BASE / 'images' / f'{row.image_uid}.jpg'
        assert sha(img) == original[row.image_uid]['review_sha256']
        target = maps / f'{row.image_uid}.npy'
        receipt = receipts / f'{row.image_uid}.json'
        if receipt.exists():
            old = json.loads(receipt.read_text())
            assert old['image_sha256'] == sha(img)
            assert old['map_sha256'] == sha(target) and old['model'] == model_id
            continue
        with Image.open(img) as im:
            photo = im.convert('RGB')
        with torch.inference_mode():
            inp = proc(images=[photo], return_tensors='pt').to(device)
            pred = model(**inp)
            segmap = proc.post_process_semantic_segmentation(
                pred, target_sizes=[(224, 224)])[0].cpu().numpy().astype(np.uint8)
        assert segmap.shape == (224, 224) and segmap.max() < 65
        np.save(target, segmap)
        write_json(receipt, dict(image_uid=row.image_uid,
            global_index=int(row.global_index), image_sha256=sha(img),
            map_sha256=sha(target), model=model_id))
        print('national segmented', row.image_uid, flush=True)
    write_json(SEG / 'complete.json', dict(complete=True, photos=96, model=model_id,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__),
            BASE / 'render_complete.json', BASE / 'selected.parquet')},
        scope='Pinned imported class maps on all-shard holdout'))


def render_card(photo, apparatus, app_supp, app_uncertain, road_dominant,
                road_mixed, row):
    card = C.render(photo, apparatus, app_supp, app_uncertain, row)
    road = photo.convert('RGBA')
    overlay = Image.new('RGBA', road.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for j in range(64):
        y, x = divmod(j, 8)
        if road_dominant[j]:
            fill = (255, 210, 0, 92)
            edge = (255, 190, 0, 255)
        elif road_mixed[j]:
            fill = (0, 0, 0, 0)
            edge = (0, 240, 240, 240)
        else:
            continue
        draw.rectangle((x * 28, y * 28, x * 28 + 27, y * 28 + 27),
                       fill=fill, outline=edge, width=2)
    other = Image.new('RGB', (224, 246), 'white')
    other.paste(Image.alpha_composite(road, overlay).convert('RGB'), (0, 0))
    ImageDraw.Draw(other).text((2, 228), f'g{row.global_index} {row.source}', fill='black')
    wide = Image.new('RGB', (448, 246), 'white')
    wide.paste(card, (0, 0)); wide.paste(other, (224, 0))
    return wide


def evaluate():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__), Path(C.__file__))}
    assert json.loads((SEG / 'complete.json').read_text())['complete']
    selected = pd.read_parquet(BASE / 'selected.parquet')
    rows = []; products = {}
    for src, group in selected.groupby('source'):
        canvas = Image.new('RGB', (2 * 448, 6 * 246), 'white')
        for j, row in enumerate(group.sort_values('hash_key').itertuples()):
            seg = np.load(SEG / 'maps' / f'{row.image_uid}.npy')
            app, coverage, app_supp, app_uncertain, components = C.candidate(seg)
            road_fraction, road_dominant, road_mixed = road_cells(seg)
            rows.append(dict(global_index=int(row.global_index), image_uid=row.image_uid,
                source=src, embedding_stem=row.embedding_stem,
                candidate_components=len(components),
                apparatus_cells=int(app_supp.sum()),
                apparatus_uncertain=int(app_uncertain.sum()),
                road_dominant_cells=int(road_dominant.sum()),
                road_mixed_cells=int(road_mixed.sum()),
                road_pixel_fraction=float((seg == 13).mean()),
                apparatus_coverage=coverage.astype(np.float16).tolist(),
                road_coverage=road_fraction.astype(np.float16).tolist()))
            with Image.open(BASE / 'images' / f'{row.image_uid}.jpg') as im:
                card = render_card(im, app, app_supp, app_uncertain,
                                   road_dominant, road_mixed, row)
            canvas.paste(card, ((j % 2) * 448, (j // 2) * 246))
        target = OUT / f'{src}.jpg'
        canvas.save(target, quality=95)
        products[target.name] = sha(target)
    d = pd.DataFrame(rows).sort_values(['source', 'global_index'])
    assert len(d) == 96 and d.global_index.is_unique
    d.to_parquet(OUT / 'per_image.parquet', index=False)
    summary = d.groupby('source').agg(n=('global_index', 'size'),
        apparatus_candidate_photos=('candidate_components', lambda x: int((x > 0).sum())),
        apparatus_cells=('apparatus_cells', 'sum'),
        road_dominant_cells=('road_dominant_cells', 'sum'),
        road_mixed_cells=('road_mixed_cells', 'sum')).reset_index()
    assert summary.n.eq(12).all()
    summary.to_csv(OUT / 'source_summary.csv', index=False)
    products.update({p: sha(OUT / p) for p in ('per_image.parquet', 'source_summary.csv')})
    write_json(OUT / 'complete.json', dict(complete=True, photos=96, sources=8,
        candidate_photos=int(d.candidate_components.gt(0).sum()),
        apparatus_cells=int(d.apparatus_cells.sum()),
        road_dominant_cells=int(d.road_dominant_cells.sum()),
        road_mixed_cells=int(d.road_mixed_cells.sum()),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), Path(C.__file__),
            BASE / 'selected.parquet', SEG / 'complete.json')},
        products=products,
        scope='Unreviewed apparatus and road feasibility; no adopted masks'))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'segment', 'evaluate')
    {'battery': battery, 'segment': segment, 'evaluate': evaluate}[sys.argv[1]]()
