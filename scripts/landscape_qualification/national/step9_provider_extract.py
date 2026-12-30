#!/usr/bin/env python3
"""Same qualified native 7B measurement, on the admitted Apple view manifest."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from PIL import Image
import step9_native7b_extract as prior

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = BASE / 'step9_second_provider_20261230'
OUT = ROOT / 'extraction'
REFERENCE = BASE / 'step9_native7b_replication_20261230/extraction/interface.json'
save = prior.atomic_json
sha = prior.sha_file


def plan():
    if (OUT / 'interface.json').exists():
        raise RuntimeError('Frozen extraction interface already exists')
    reference = json.loads(REFERENCE.read_bytes())
    gm = ROOT / 'geometry/manifest.json'
    geometry = json.loads(gm.read_bytes())
    eligibility = json.loads((ROOT / 'photo_review/eligibility.json').read_bytes())
    eligible = {r['capture_key'] for r in eligibility['captures']
                if r['photographic_eligibility'] == 'eligible_exterior_street'}
    rows = []
    for r in geometry['view_rows']:
        if r['capture_key'] not in eligible:
            continue
        image = Path(r['path'])
        raw = image.read_bytes()
        im = Image.open(io.BytesIO(raw)).convert('RGB')
        assert im.size == (518, 518)
        key = r['capture_key']
        kh = prior.sha_bytes(key.encode())
        dest = OUT / 'faces' / kh / f"p{r['phase_deg']:03d}" / f"f{r['slot']}"
        rows.append({**r, 'key_sha256': kh, 'bytes_stat': len(raw),
                     'rgb_sha256': prior.sha_bytes(im.tobytes()),
                     'regional_path': str(dest / 'regional.npy'),
                     'receipt_path': str(dest / 'receipt.json')})
    keys = {r['capture_key'] for r in rows}
    assert len(rows) == 8 * len(keys) and keys == eligible
    assert len({(r['capture_key'], r['phase_deg'], r['slot']) for r in rows}) == len(rows)
    expected_slots = {(phase, slot) for phase in (0, 45) for slot in range(4)}
    for key in keys:
        assert {(r['phase_deg'], r['slot']) for r in rows if r['capture_key'] == key} == expected_slots
    assert all(r['full_support'] for r in rows)
    save(OUT / 'manifest.json', {'rows': rows, 'geometry_manifest_sha256': sha(gm)})
    save(OUT / 'interface.json', {
        'schema': 'step9_provider_native7b_extraction_v1',
        'status': 'planned',
        'reference': {'path': str(REFERENCE), 'sha256': sha(REFERENCE)},
        'source_sha256': sha(Path(__file__)),
        'population': {'capture_count': len(keys), 'face_count': len(rows),
                       'rows_sha256': sha(OUT / 'manifest.json')},
        'model': reference['model'], 'native': reference['native'],
        'preprocess': reference['preprocess'], 'regional': reference['regional'],
        'canary': reference['canary'],
        'geometry_receipt_sha256': sha(ROOT / 'geometry/receipt.json'),
        'independent_geometry_sha256': sha(ROOT / 'independent_geometry/review.json'),
        'eligibility_sha256': sha(ROOT / 'photo_review/eligibility.json')})
    print(json.dumps({'status': 'planned', 'captures': len(keys), 'faces': len(rows)}))


def run():
    if (OUT / 'run_receipt.json').exists():
        raise RuntimeError('Completed extraction will not run again')
    inter = json.loads((OUT / 'interface.json').read_bytes())
    ih = sha(OUT / 'interface.json')
    assert sha(Path(__file__)) == inter['source_sha256']
    assert sha(REFERENCE) == inter['reference']['sha256']
    assert sha(OUT / 'manifest.json') == inter['population']['rows_sha256']
    assert sha(ROOT / 'geometry/receipt.json') == inter['geometry_receipt_sha256']
    assert sha(ROOT / 'independent_geometry/review.json') == inter['independent_geometry_sha256']
    assert sha(ROOT / 'photo_review/eligibility.json') == inter['eligibility_sha256']
    assert json.loads((ROOT / 'independent_geometry/review.json').read_text())['pass']
    for path, value in inter['model']['source_sha256'].items():
        assert sha(Path(path)) == value
    st = prior.WEIGHT.stat()
    assert st.st_size == inter['model']['weight_size_bytes']
    assert {'device': st.st_dev, 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns} == inter['model']['weight_stat']
    rows = json.loads((OUT / 'manifest.json').read_bytes())['rows']
    prior.OUT = OUT
    prior.pressure()
    sys.path.insert(0, str(prior.LOADER_DIR))
    import gpu_admission
    lock, admission = gpu_admission.admit('step9T2 Apple fixed native7B extraction', card='5090')
    import torch
    from torchvision.transforms import v2 as T
    import native7b_query
    gpu_admission.verify_torch_device('5090')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    model, load_info = native7b_query.load(threads=4, device='cuda')
    P = torch.from_numpy(prior.pool_operator()).to('cuda')
    pre = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                     T.Resize((528, 528), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                     T.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    # One unchanged canary fixes the loader/preprocess contract, without rerunning the old experiment.
    can = json.loads((prior.CANARY / 'receipt.json').read_bytes())
    can_image = Path(can['source']['face_path'])
    assert sha(can_image) == can['source']['face_sha256']
    with torch.inference_mode():
        x = pre(Image.open(can_image).convert('RGB'))
        got = model.forward_features(x.unsqueeze(0).to('cuda', dtype=torch.bfloat16))['x_norm_patchtokens'].cpu()
    assert sha(prior.CANARY / 'patch_tokens.pt') == inter['canary']['patch_sha256']
    exact = torch.equal(got, torch.load(prior.CANARY / 'patch_tokens.pt', map_location='cpu', weights_only=True))
    assert exact, 'unchanged model/preprocess canary differs'
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    nnew = nskip = ibytes = obytes = 0
    for i, row in enumerate(rows):
        dest = Path(row['receipt_path']).parent
        if prior.check_done(dest, row, ih):
            completed = json.loads(Path(row['receipt_path']).read_bytes())
            assert all(completed[k] == row[k] for k in ('capture_key', 'phase_deg', 'slot'))
            nskip += 1
            continue
        if i % 32 == 0:
            prior.pressure()
        raw = Path(row['path']).read_bytes()
        im = Image.open(io.BytesIO(raw)).convert('RGB')
        assert im.size == (518, 518) and prior.sha_bytes(im.tobytes()) == row['rgb_sha256']
        assert len(raw) == row['bytes_stat']
        ibytes += len(raw)
        t = time.monotonic()
        with torch.inference_mode():
            x = pre(im).unsqueeze(0).to('cuda', dtype=torch.bfloat16)
            ff = model.forward_features(x)
            patches = ff['x_norm_patchtokens']
            assert patches.shape == (1, 1089, 4096) and ff['x_prenorm'].shape == (1, 1094, 4096)
            assert model.n_storage_tokens == 4 and torch.isfinite(patches).all()
            regional = (P @ patches.float()).squeeze(0).cpu().numpy()
            native = patches.cpu().contiguous()
            cls = ff['x_norm_clstoken'].cpu().contiguous()
            torch.cuda.synchronize()
        assert regional.dtype == np.float32 and regional.shape == (64, 4096) and np.isfinite(regional).all()
        assert torch.cuda.max_memory_allocated() < prior.MAX_VRAM
        dest.mkdir(parents=True, exist_ok=True)
        for name, value in [('patch_tokens.pt', native), ('cls_token.pt', cls)]:
            temp = dest / (name + '.tmp')
            torch.save(value, temp)
            os.replace(temp, dest / name)
        temp = dest / 'regional.tmp.npy'
        np.save(temp, regional, allow_pickle=False)
        os.replace(temp, dest / 'regional.npy')
        rec = {'schema': 'step9_provider_native7b_face_v1', 'status': 'complete',
               'interface_sha256': ih, 'capture_key': row['capture_key'],
               'phase_deg': row['phase_deg'], 'slot': row['slot'],
               'source': {'path': row['path'], 'sha256': prior.sha_bytes(raw), 'rgb_sha256': row['rgb_sha256']},
               'patch_sha256': sha(dest / 'patch_tokens.pt'),
               'regional_sha256': sha(dest / 'regional.npy'), 'cls_sha256': sha(dest / 'cls_token.pt'),
               'seconds': time.monotonic()-t}
        save(dest / 'receipt.json', rec)
        nnew += 1
        obytes += sum((dest / n).stat().st_size for n in ['patch_tokens.pt', 'regional.npy', 'cls_token.pt', 'receipt.json'])
    save(OUT / 'run_receipt.json', {'status': 'complete', 'interface_sha256': ih,
         'face_count': len(rows),
         'faces_new': nnew, 'faces_skipped': nskip, 'elapsed_seconds': time.monotonic()-start,
         'input_image_bytes': ibytes, 'output_bytes': obytes, 'load': load_info,
         'admission': admission, 'unchanged_canary_exact': bool(exact),
         'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
         'peak_vram_bytes': torch.cuda.max_memory_allocated()})
    print(json.dumps({'status': 'complete', 'new': nnew, 'skipped': nskip, 'seconds': time.monotonic()-start}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['plan', 'run'])
    arg = ap.parse_args()
    (plan if arg.command == 'plan' else run)()
