"""Frozen Biel vision/dictionary loader for the panorama-only measurement.

The registered teacher's MoGe and scene-graph branches are intentionally absent.
The vision constructor, tower, numerical coding primitive, and asset bindings are
the same source objects used by teacher_local.load_assets.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/home/jubooz/landscape_signatures')
ASSETS = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/teacher_assets_mirror')
RECEIPT = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/teacher_assets_mirror_verified.json')


def load_visual(cache_root: Path, device: str = 'cuda:0'):
    """Load only the frozen visual tower and two sparse dictionaries, offline."""
    if not RECEIPT.is_file():
        raise RuntimeError('verified teacher mirror receipt missing')
    runtime_deps = cache_root.parent.parent/'runtime_deps'
    if not (runtime_deps/'ftfy').is_dir() or not (runtime_deps/'wcwidth').is_dir():
        raise RuntimeError('previously verified local tokenizer dependencies missing')
    sys.path[:0] = [str(runtime_deps), str(ROOT/'scripts/cloud/biel'),
                    str(ROOT/'scripts/biel_visual_graph')]
    import torch
    from common import asset_snapshot
    import teacher_engine as TE
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise ValueError('the admitted visual measurement requires CUDA')
    root = ASSETS.resolve()
    rec = asset_snapshot(root, RECEIPT)
    cache = TE.bind_caches(root, cache_root)
    backbone_path = cache/'torch/hub/checkpoints'/Path(rec['source_paths']['weights/vitl.pth']).name
    if backbone_path.exists() or backbone_path.is_symlink():
        if backbone_path.resolve() != (root/'weights/vitl.pth').resolve():
            raise ValueError('foreign frozen backbone cache entry')
    else:
        backbone_path.symlink_to((root/'weights/vitl.pth').resolve())
    sys.path[:0] = [str(root/'vendor/dinov3'),
                    str(root/'reference/graph_pipeline/attention_lane'),
                    str(root/'reference/graph_pipeline'),
                    str(root/'reference/scripts/archive_ingestion')]
    os.environ['DR_VARIANT'] = 't1369_r1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
    model, _ = dinov3_vitl16_dinotxt_tet1280d20h24l(
        pretrained=True, weights=str(root/'weights/dinotxt.pth'),
        backbone_weights=str(backbone_path), bpe_path_or_url=str(root/'weights/bpe.gz'))
    model.text_model = None
    model = model.eval().to(device)
    import corpus_pass as CP
    import extract_vitl_patch_stream as X
    params = {name: torch.load(root/f'weights/{file}.pt', map_location=device, weights_only=False)
              for name, file in (('national', 'national_mask_atoms'),
                                 ('biel', 'biel_native_atoms'))}
    return SimpleNamespace(tower=TE.portable_tower(torch, CP, X, model, device),
                           CP=CP, params=params, device=device,
                           binding={'asset_manifest': str(root/'assets.json'),
                                    'verified_receipt': str(RECEIPT),
                                    'vision_source': 'teacher_engine.portable_tower + corpus_pass.Tower.forward',
                                    'dictionary_source': 'teacher_core.encode_sparse',
                                    'omitted': ['MoGe', 'depth_reliability', 'scene_graph_contract']})
