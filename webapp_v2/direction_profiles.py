"""Publish current-model words and exact-capture panoramic direction evidence.

This is a display package, not a new axis fit or naming test. Panoramas invert
the registered 90-degree crop camera; they never combine different captures.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
SOURCE = Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009')
WORK = SOURCE / 'example_work'
CACHE = Path('/media/jubooz/DISK_4/direction_profiles_20261010')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')))


def panorama(crops, width=1024, height=192):
    """Invert Equi2Pers exactly; retain only the fully supported equatorial band.

    The archive's yaw is a provider-image coordinate, not geographic north.
    Input thumbnails retain the original full crop, without additional cropping.
    """
    import cv2
    from equilib.equi2pers.numpy import create_cam2global_matrix
    from equilib.numpy_utils import create_rotation_matrix

    longitude = (np.arange(width) + .5) / width * 2 * np.pi - np.pi
    latitude = (np.arange(height) + .5) / height * np.deg2rad(66) - np.deg2rad(33)
    co = np.cos(latitude[:, None])
    rays = np.stack(np.broadcast_arrays(co * np.cos(longitude), co * np.sin(longitude),
                                        np.sin(latitude[:, None])), axis=-1)
    result = np.zeros((height, width, 3), np.uint8)
    coverage = np.zeros((height, width), bool)
    for yaw, im in crops.items():
        h, w = im.shape[:2]
        camera = create_cam2global_matrix(h, w, 90., dtype=np.dtype(np.float64))
        rotation = create_rotation_matrix(0., 0., np.deg2rad(yaw), z_down=False,
                                          dtype=np.dtype(np.float64))
        projected = rays @ np.linalg.inv(rotation @ camera).T
        depth = projected[..., 2]
        u, v = projected[..., 0] / depth, projected[..., 1] / depth
        valid = (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        image = cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        result[valid] = image[valid]
        coverage |= valid
    assert coverage.all(), f'Incomplete panorama: {coverage.mean()}'
    return Image.fromarray(result)


def assemble():
    CACHE.mkdir(parents=True, exist_ok=True)
    word_path = RELEASE / 'release/words_descriptive_20261009/words_by_axis.json'
    words = json.loads(word_path.read_text())
    examples = json.loads((SOURCE/'public/examples.json').read_text())
    assert words['meta']['model'] == examples['model'] == MODEL
    frames = pd.read_parquet(WORK/'frames.parquet')
    frames = frames[frames.source.isin(['google', 'mapillary_pano', 'mapillary_pano_ch'])]
    groups = []
    for capture, group in frames.groupby('capture_id'):
        poses = {(r.suffix, r.image_type) for r in group.itertuples()}
        if poses == {('0_180', 'img1'), ('0_180', 'img2'), ('90_270', 'img1'), ('90_270', 'img2')}:
            assert len(group) == 4 and set(group.crop_version) == {2}
            groups.append((int(capture), group))
    sample = np.load(WORK/'sample.npz')
    sample_ids, sample_scores = sample['capture_id'], sample['scores']
    lookup = {int(c): i for i, c in enumerate(sample_ids)}
    ids = np.array([c for c, _ in groups])
    assert len(ids) >= 6 and all(int(c) in lookup for c in ids)
    pano_scores = sample_scores[[lookup[int(c)] for c in ids]].astype(np.float32)
    selected = set()
    profiles = {}
    for axis in range(pano_scores.shape[1]):
        order = np.argsort(pano_scores[:, axis], kind='stable')
        sorted_all = np.sort(sample_scores[:, axis])
        info = words['axes'][str(axis)]
        profile = {'axis': axis+1, 'variance_share': info['variance_share'],
                   'words': {pole: info[pole] for pole in ['low', 'high']},
                   'caption_counts': {pole: info['captions_'+pole] for pole in ['low', 'high']},
                   'panoramas': {}, 'original_examples': examples['axes'][str(axis+1)]}
        for pole, take in [('low', order[:3]), ('high', order[-3:][::-1])]:
            records = []
            for index in take:
                capture, score = int(ids[index]), float(pano_scores[index, axis])
                selected.add(capture)
                lo = np.searchsorted(sorted_all, score, side='left')
                hi = np.searchsorted(sorted_all, score, side='right')
                records.append({'capture_id': capture, 'score': score,
                                'sample_percentile': float(100*(lo+hi)/2/len(sorted_all))})
            profile['panoramas'][pole] = records
        profiles[str(axis+1)] = profile
    positions = pd.read_parquet(RELEASE/'captures.parquet',
                               columns=['capture_id', 'capture_key', 'capture_e', 'capture_n'],
                               filters=[('capture_id', 'in', sorted(selected))]).set_index('capture_id')
    retrieval = {}
    for line in (WORK/'retrieval.jsonl').read_text().splitlines():
        record = json.loads(line)
        if 'global_index' in record and 'pixel_sha256' in record:
            retrieval[int(record['global_index'])] = record
    panoramas = {}
    for capture, group in groups:
        if capture not in selected:
            continue
        crops, sources = {}, []
        for row in group.itertuples():
            yaw = int(row.suffix.split('_')[0 if row.image_type == 'img1' else 1])
            path = WORK/f'{row.global_index}.jpg'
            assert row.global_index in retrieval and path.exists()
            crops[yaw] = np.asarray(Image.open(path).convert('RGB'))
            sources.append({'global_index': int(row.global_index), 'image_uid': row.image_uid,
                            'yaw': yaw, 'thumbnail_sha256': sha(path),
                            'original_pixel_sha256': retrieval[row.global_index]['pixel_sha256']})
        name = f'{capture}.webp'
        target = CACHE/name
        binding = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        receipt = CACHE/f'{capture}.json'
        old = json.loads(receipt.read_text()) if receipt.exists() else {}
        if not target.exists() or old.get('input_binding') != binding or old.get('recipe') != sha(__file__):
            panorama(crops).save(target, 'WEBP', quality=91, method=5)
            dump(receipt, {'input_binding': binding, 'recipe': sha(__file__), 'image_sha256': sha(target)})
        position = positions.loc[capture]
        panoramas[str(capture)] = {'file': 'panoramas/'+name, 'source': group.source.iloc[0],
                                  'capture_key': position.capture_key,
                                  'east': float(position.capture_e), 'north': float(position.capture_n),
                                  'global_indices': group.global_index.astype(int).tolist(),
                                  'image_sha256': sha(target), 'sources': sources}
    meta = {'model': MODEL, 'axes': 2112, 'word_evidence': words['meta'],
            'panorama_pool': len(groups), 'display_sample': len(sample_ids),
            'selection': 'Three lowest and three highest capture-mean scores in the locally cached complete panorama subset, for each direction; deterministic score ordering, no scenic selection. Subset is availability-limited and is not a representative sample of all image sources.',
            'panorama_method': 'Each 360-degree horizontal strip geometrically stitches four original 90-degree rectilinear views from one exact capture. Inverse Equi2Pers camera projection; 66-degree vertical band; 1024 by 192 pixels. Source thumbnails are 256 pixels wide. No invented pixels or adjacent locations; provider-relative orientation, not north.',
            'sample_percentile': 'Percentile against all 18,649 deterministic display-sample capture means, including non-panoramic sources; a panorama may not reach the national pole. Low/high identifies its ordering within the panorama subset.',
            'scope': 'Photographs and caption words are national illustrations of the frozen direction. Viewport ranking changes which directions are shown, not these photographs or word estimates. Caption terms describe individual views; panorama scores average the admitted views of a capture.',
            'word_source_sha256': sha(word_path), 'sample_source_sha256': sha(WORK/'sample.npz'),
            'recipe_sha256': sha(__file__)}
    data = {'meta': meta, 'axes': profiles, 'panoramas': panoramas}
    dump(CACHE/'profiles.json', data)
    return data


def package_direction_profiles(stage: Path):
    """Build display assets and return a compact deployment receipt."""
    data = assemble()
    target = stage/'atlas/direction-profiles'
    (target/'panoramas').mkdir(parents=True, exist_ok=True)
    shutil.copy2(CACHE/'profiles.json', target/'profiles.json')
    for record in data['panoramas'].values():
        source = CACHE/Path(record['file']).name
        shutil.copy2(source, target/record['file'])
    for name in ['direction-profiles.js', 'direction-profiles.css']:
        shutil.copy2(HERE/name, target/name)
    revision=hashlib.sha256((HERE/'direction-profiles.js').read_bytes()+(HERE/'direction-profiles.css').read_bytes()+(target/'profiles.json').read_bytes()).hexdigest()[:12]
    (target/'index.html').write_text(PROFILE_PAGE.replace('direction-profiles.css"','direction-profiles.css?v='+revision+'"').replace('direction-profiles.js"','direction-profiles.js?v='+revision+'"'))
    return {'path': '/atlas/direction-profiles/', 'model': MODEL, 'axes': len(data['axes']),
            'panoramas': len(data['panoramas']), 'words': 'descriptive, current-model caption associations',
            'profiles_sha256': sha(target/'profiles.json')}


PROFILE_PAGE = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Visual direction | Landscape Signatures</title><link rel="stylesheet" href="direction-profiles.css"></head><body class="direction-page"><header><a href="/#/atlas">← Explore Switzerland's landscapes</a><p>Visual evidence</p><h1 id="direction-title">Visual direction</h1><p>See which photographs and caption phrases accompany this visual contrast.</p></header><main id="direction-profile"></main><script src="direction-profiles.js"></script><script>const axis=Math.max(1,Math.min(2112,Number(new URLSearchParams(location.search).get('axis'))||1));document.getElementById('direction-title').textContent='Visual direction '+axis;DirectionProfiles.render(document.getElementById('direction-profile'),axis,{compact:false});</script></body></html>'''


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path)
    args = parser.parse_args()
    if args.stage:
        print(json.dumps(package_direction_profiles(args.stage)))
    else:
        result = assemble()
        print(json.dumps({'axes': len(result['axes']), 'panoramas': len(result['panoramas'])}))
