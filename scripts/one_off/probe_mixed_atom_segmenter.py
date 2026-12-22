#!/usr/bin/env python3
"""Imported Mapillary segmenter cross-check on exact mixed-atom part cards."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/mixed_atom_independent_challenge'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
OUT = BASE / 'segmenter_probe'
SPEC = ROOT / 'v2/mixed_atom_external_segmenter_probe_20260925.md'
SNAPSHOT = Path.home() / '.cache/huggingface/hub/models--facebook--mask2former-swin-large-mapillary-vistas-semantic/snapshots/4772b6bf101d91f2534c106dc524d906aeb3c68a'
CLASSES = 65


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(tmp, path)


def atom_cells(stem, global_index, atom):
    rows = np.load(CODES / f'{stem}.global_index.npy')
    k = np.flatnonzero(rows == global_index)
    assert len(k) == 1
    k = int(k[0])
    with np.load(CODES / f'{stem}.codes.npz', allow_pickle=False) as z:
        ip, ix, data = z['indptr'], z['indices'], z['data']
        response = np.zeros(64, np.float32)
        for cell in range(64):
            sl = slice(ip[k * 64 + cell], ip[k * 64 + cell + 1])
            response[cell] = np.asarray(data[sl], np.float32)[ix[sl] == atom].sum()
    assert response.sum() > 0
    return response


def fractions(segmap, response):
    assert segmap.shape == (224, 224) and len(response) == 64
    assert (segmap >= 0).all() and (segmap < CLASSES).all()
    assert (response >= 0).all() and response.sum() > 0
    cell = np.zeros((64, CLASSES), np.float64)
    for j in range(64):
        y, x = divmod(j, 8)
        tile = segmap[y * 28:(y + 1) * 28, x * 28:(x + 1) * 28]
        cell[j] = np.bincount(tile.ravel(), minlength=CLASSES) / 784
    weighted = (response.astype(np.float64) @ cell) / response.sum()
    baseline = np.bincount(segmap.ravel(), minlength=CLASSES) / segmap.size
    assert abs(weighted.sum() - 1) < 1e-6
    assert abs(baseline.sum() - 1) < 1e-6
    return weighted, baseline


def battery():
    seg = np.zeros((224, 224), np.int16)
    seg[196:, :] = 64
    response = np.zeros(64, np.float32)
    response[56:] = 1
    w, b = fractions(seg, response)
    assert abs(w[64] - 1) < 1e-6 and abs(b[64] - .125) < 1e-6
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('segmenter probe battery PASS 3')


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    rendered = json.loads((BASE / 'render_complete.json').read_text())
    assert rendered['complete'] and rendered['photos'] == 47
    assert all((SNAPSHOT / p).exists() for p in
               ('config.json', 'preprocessor_config.json', 'model.safetensors'))
    import torch
    import transformers
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    device = 'cuda:0'
    proc = AutoImageProcessor.from_pretrained(str(SNAPSHOT), local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        str(SNAPSHOT), local_files_only=True).eval().to(device)
    assert model.config.id2label[13] == 'Road'
    assert model.config.id2label[63] == 'Car Mount'
    assert model.config.id2label[64] == 'Ego Vehicle'
    selected = pd.read_parquet(BASE / 'selected.parquet')
    unique = selected.drop_duplicates('image_uid')
    assert len(selected) == 48 and len(unique) == 47
    OUT.mkdir(exist_ok=True)
    maps = OUT / 'maps';maps.mkdir(exist_ok=True)
    receipts = OUT / 'receipts';receipts.mkdir(exist_ok=True)
    original = {x['image_uid']: x for x in rendered['original_photo_provenance']}
    model_id = dict(snapshot=str(SNAPSHOT),
        config_sha256=sha(SNAPSHOT / 'config.json'),
        processor_sha256=sha(SNAPSHOT / 'preprocessor_config.json'),
        weights_sha256=sha(SNAPSHOT / 'model.safetensors'),
        torch=torch.__version__, transformers=transformers.__version__)
    for row in unique.itertuples():
        img_path = BASE / 'images' / f'{row.image_uid}.jpg'
        assert sha(img_path) == original[row.image_uid]['review_sha256']
        target = maps / f'{row.image_uid}.npy'
        receipt = receipts / f'{row.image_uid}.json'
        if receipt.exists():
            r = json.loads(receipt.read_text())
            assert r['image_sha256'] == sha(img_path)
            assert r['model'] == model_id
            assert r['map_sha256'] == sha(target)
            continue
        with Image.open(img_path) as im:
            picture = im.convert('RGB')
        with torch.inference_mode():
            inputs = proc(images=[picture], return_tensors='pt').to(device)
            outputs = model(**inputs)
            segmap = proc.post_process_semantic_segmentation(
                outputs, target_sizes=[(224, 224)])[0].cpu().numpy().astype(np.uint8)
        assert segmap.shape == (224, 224) and segmap.max() < CLASSES
        np.save(target, segmap)
        write_json(receipt, dict(image_uid=row.image_uid,
            global_index=int(row.global_index), image_sha256=sha(img_path),
            map_sha256=sha(target), model=model_id))
        print('segmented', row.image_uid, flush=True)
    records = []
    for row in selected.itertuples():
        segmap = np.load(maps / f'{row.image_uid}.npy')
        response = atom_cells(row.embedding_file.removesuffix('.pt'),
                              int(row.global_index), int(row.atom))
        weighted, baseline = fractions(segmap, response)
        for label in range(CLASSES):
            records.append(dict(global_index=int(row.global_index),
                image_uid=row.image_uid, source=row.source, atom=int(row.atom),
                selection_band=row.selection_band, label_id=label,
                label_name=model.config.id2label[label],
                response_weighted_fraction=float(weighted[label]),
                photo_pixel_fraction=float(baseline[label])))
    d = pd.DataFrame(records)
    assert len(d) == 48 * CLASSES
    d.to_parquet(OUT / 'per_case_class.parquet', index=False)
    key = d[d.label_id.isin([13, 63, 64])]
    pivot = key.pivot(index=['global_index', 'source', 'atom', 'selection_band'],
        columns='label_name', values='response_weighted_fraction').reset_index()
    pivot.to_csv(OUT / 'road_ego_comparison.csv', index=False)
    report = dict(complete=True, photos=47, cases=48, classes=CLASSES,
        model=model_id, inputs={str(p): sha(p) for p in
            (SPEC, Path(__file__), BASE / 'selected.parquet', BASE / 'render_complete.json')},
        products={p: sha(OUT / p) for p in ('per_case_class.parquet',
            'road_ego_comparison.csv')},
        scope='Imported-model corroboration only; not a semantic ground truth or mask')
    write_json(OUT / 'complete.json', report)
    print('segmenter probe complete', len(unique), 'photos', flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': run}[sys.argv[1]]()
