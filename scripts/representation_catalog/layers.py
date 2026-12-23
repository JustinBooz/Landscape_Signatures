"""Bounded on-demand intermediate layers for an existing identity-bound row."""
from __future__ import annotations
import json
import os
from pathlib import Path
import time
import sys
import platform
import numpy as np
from PIL import Image
from .attention import read_attention
from .catalog import Catalog, sha256, storage_check
from .reader import separate_arrays
from graph_pipeline.attention_lane.layer_features import measure
from graph_pipeline.attention_lane.packed_rows import PackedRows


def current_model_binding(expected):
    import torch
    import PIL
    repo = Path(__file__).resolve().parents[2]
    sources = list((repo/'tools/dinov3/dinov3').rglob('*.py'))
    sources += [repo/'graph_pipeline/dinotxt_bridge.py']
    weights = {}
    for key in ('head','backbone'):
        candidates = list(Path('/media/jubooz/DISK_2/hf_cache/hub').glob('models--PIA-SPACE-LAB--*/snapshots/*/'+expected[key]))
        if len(candidates) != 1 or sha256(candidates[0]) != expected[key+'_sha256']:
            raise ValueError(f'Frozen weight binding failed: {key}')
        st = candidates[0].stat()
        weights[key] = {'path':str(candidates[0].resolve()),'sha256':expected[key+'_sha256'],
                        'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
    return {'weights':weights,'runtime':{'python':platform.python_version(),'torch':torch.__version__,
             'numpy':np.__version__,'pillow':PIL.__version__},
            'sources':{str(p.relative_to(repo)):sha256(p) for p in sorted(sources)}}


def load_cpu_tower(threads=4, verified=None):
    """Reuse the production tower, frozen weights and normalization on CPU."""
    import torch
    dependency = Path(__file__).resolve().parents[2]/'tools/pydeps_ftfy_20261010'
    if dependency.is_dir():
        sys.path.insert(0,str(dependency))
    from graph_pipeline.attention_lane import corpus_pass as cp
    torch.set_num_threads(threads)
    model, _, meta = cp.load_dinotxt(torch, 'cpu', keep_text=False)
    cache = Path('/media/jubooz/DISK_2/hf_cache/hub')
    for key in ('head','backbone'):
        candidates = list(cache.glob('models--PIA-SPACE-LAB--*/snapshots/*/'+meta[key]))
        if len(candidates) != 1:
            raise ValueError(f'Ambiguous frozen weight path: {key}')
        meta[key+'_sha256'] = verified['weights'][key]['sha256'] if verified else sha256(candidates[0])
    tower = cp.Tower(torch,model,'cpu',[6,12,18,24])
    tower.provenance = {'dinotxt':meta}
    return tower


def measure_rows(catalog, indices, crop_dir, output, threads=4):
    """At most 16 exact crops; no model loading when all receipts validate."""
    indices = list(indices)
    if not 1 <= len(indices) <= 16 or len(set(indices)) != len(indices):
        raise ValueError('Choose 1..16 distinct images per bounded layer run')
    if not 1 <= threads <= 8:
        raise ValueError('Use 1..8 CPU threads')
    c = Catalog(catalog)
    output, crop_dir = Path(output), Path(crop_dir)
    storage_check(output); output.mkdir(parents=True,exist_ok=True)
    module = Path(__file__).resolve()
    helper = module.parents[2]/'graph_pipeline/attention_lane/layer_features.py'
    code = {str(p.relative_to(module.parents[2])):sha256(p) for p in
            [module,helper,module.parents[2]/'graph_pipeline/attention_lane/corpus_pass.py',
             module.parents[2]/'graph_pipeline/attention_lane/packed_rows.py',module.with_name('attention.py')]}
    tower, records, current_binding = None, [], None
    start = time.monotonic()
    for index in indices:
        row = c.resolve(global_index=index)
        crop = crop_dir/f'{index}.png'
        with Image.open(crop) as image:
            chw = np.array(image.convert('RGB')).transpose(2,0,1).copy()
        import hashlib
        if chw.shape != (3,518,518) or hashlib.sha256(chw.tobytes()).hexdigest() != row['pixel_sha256']:
            raise ValueError(f'Exact historical crop mismatch for {index}')
        att = read_attention(c.source/'store',row['embedding_file'],row['array_row'])
        provenance = att['metadata']['provenance']
        if provenance['image_uid'] != row['image_uid']:
            raise ValueError('Layer crop and attention UID differ')
        binding = {'identity':row, 'attention_sha256':provenance['sha256'], 'code':code,
                   'crop_file_sha256':sha256(crop), 'device':'cpu', 'threads':threads,
                   'dinotxt':provenance['dependencies']['models']['dinotxt']}
        if current_binding is None:
            current_binding = current_model_binding(binding['dinotxt'])
        if any(current_binding['weights'][k]['sha256'] != binding['dinotxt'][k+'_sha256'] for k in ('head','backbone')):
            raise ValueError('Rows belong to different frozen model generations')
        binding['current_model'] = current_binding
        receipt_path, array_path = output/f'{index}.receipt.json', output/f'{index}.npz'
        if receipt_path.exists():
            rec = json.loads(receipt_path.read_text())
            if rec['binding'] != binding or sha256(array_path) != rec['sha256']:
                raise ValueError('Layer checkpoint changed; choose a new output generation')
            records.append(rec); continue
        if tower is None:
            tower = load_cpu_tower(threads,current_binding)
        arrays = measure(tower,chw,pixel_sha256=row['pixel_sha256'],dinotxt=binding['dinotxt'],
                         labels=att['arrays']['labels'],cnt=att['arrays']['cnt'],attention_queries=(-1,0,544))
        with PackedRows(provenance['path'],sha256=provenance['sha256']) as packed:
            old = packed.read_row(row['array_row'],global_index=index,fields=['raw_q','raw_s','cls_part'])
        reference = old['raw_q'][3].astype(np.float32)*old['raw_s'][3].astype(np.float32)[:,None]
        valid = arrays['valid'][3]
        current = arrays['part_means'][3]
        if not np.isfinite(reference[valid]).all() or not np.isfinite(old['cls_part']).all():
            raise ValueError('Historical reference contains nonfinite values')
        errors = np.max(np.abs(current[valid]-reference[valid]),axis=1)
        scale = old['raw_s'][3][valid].astype(np.float32)
        numerical_allowance = .005*np.max(np.abs(current[valid]),axis=1)
        parity = bool(np.all(errors <= .501*scale + numerical_allowance))
        if not parity:
            raise ValueError('Layer24 differs beyond stored int8 quantization plus numerical allowance')
        cls = arrays['attention'][:,:,0,5:]
        cls = cls/cls.sum(-1,keepdims=True)
        pooled = np.stack([np.stack([cls[li,:,att['arrays']['labels'][li]==part].sum(0)
                                    for part in range(8)],axis=1) for li in range(4)])
        # NumPy advanced indexing above yields (patch,head); sum over patches.
        cls_error = float(np.max(np.abs(pooled-old['cls_part'].astype(np.float32))))
        if not np.isfinite(cls_error) or cls_error > .005:
            raise ValueError('Selected CLS attention does not reproduce saved part attention')
        earlier_distinct = []
        for li in range(3):
            keep = arrays['valid'][li]
            final_same_parts = old['raw_q'][li].astype(np.float32)*old['raw_s'][li].astype(np.float32)[:,None]
            if not np.isfinite(final_same_parts[keep]).all():
                raise ValueError('Historical same-part reference contains nonfinite values')
            difference = np.abs(arrays['part_means'][li][keep]-final_same_parts[keep])
            tolerance = .501*old['raw_s'][li][keep,None] + .005*np.abs(final_same_parts[keep])
            earlier_distinct.append(bool(np.any(difference > tolerance)))
        if not all(earlier_distinct):
            raise ValueError('An earlier layer unexpectedly equals final layer pools')
        checks = {'layer24_quantization_parity':parity,'layer24_max_abs_error':float(errors.max()),
                  'cls_to_part_max_abs_error':cls_error, 'earlier_layers_distinct':earlier_distinct,
                  'attention_row_sum_max_abs_error':float(np.max(np.abs(arrays['attention'].sum(-1)-1))),
                  'hook_rel_err':arrays['hook_rel_err'].tolist()}
        temporary = output/f'.{index}.{os.getpid()}.tmp'
        with temporary.open('wb') as f:np.savez_compressed(f,**arrays)
        os.replace(temporary,array_path)
        rec = {'complete':True,'binding':binding,'sha256':sha256(array_path),'checks':checks,
               'arrays':separate_arrays(arrays)[0], 'bytes':array_path.stat().st_size,
               'interpretation':'True normalized layer tokens pooled on that layer\'s existing parts; selected raw transformer attention rows.',
               'scope':'Two-dimensional photograph geometry; no new depth, segmentation, model training or scientific validation.'}
        temporary.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n');os.replace(temporary,receipt_path)
        records.append(rec)
    result = {'complete':True,'count':len(records),'seconds':time.monotonic()-start,
              'bytes':sum(r['bytes'] for r in records),'records':records}
    (output/'layer_verification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
