#!/usr/bin/env python3
"""Frozen 12-photo local-dependence experiment; prepare is CPU-only, run is opt-in GPU.

This is a selected illustrative panel, not national validation or semantic labels.
Reproduction failure prevents interpretation for that photo. Masks/blur measure dependence, not
object segmentation; a contextual ViT token need not describe its nominal cell.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[2]
GP = REPO / 'graph_pipeline'
sys.path[:0] = [str(GP), str(REPO / 'scripts/archive_ingestion')]
PANEL = GP / 'outputs_v2_7b/stl_visual_features_20260923/localization_review/examples.json'
VITL = GP / 'outputs_v2_vitl'
SAE = VITL / 'region_sae/lattice8_vitl_m32768_k64_s0_conv'
DEFAULT_OUT = GP / 'outputs_v2_7b/landscape_content_separation_20260923/local_perturbation'
SEED = 20260923


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def identity(path, hashed=True):
    p = Path(path); st = p.stat()
    d = dict(path=str(p.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    if hashed:
        d['sha256'] = sha(p)
    return d


def write_json(path, obj):
    p = Path(path); t = p.with_suffix('.tmp.json')
    t.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n'); t.replace(p)


def box(cell):
    r, c = divmod(int(cell), 8)
    return tuple(round(v * 518 / 8) for v in (c, r, c + 1, r + 1))


def control_plan(uid, peak):
    """Three equal-area, same-edge-class, separated controls; no activation read."""
    pr, pc = divmod(peak, 8); a = box(peak); w, h = a[2] - a[0], a[3] - a[1]
    edge = lambda r, c: int(r in (0, 7)) + int(c in (0, 7))
    choices = []
    for j in range(64):
        r, c = divmod(j, 8)
        if edge(r, c) != edge(pr, pc) or max(abs(r-pr), abs(c-pc)) < 2:
            continue
        # Match the exact pixel count despite rounded 8x8 cell widths 64/65.
        cx, cy = (c+.5)*518/8, (r+.5)*518/8
        x = min(max(round(cx-w/2), 0), 518-w)
        y = min(max(round(cy-h/2), 0), 518-h)
        digest = hashlib.sha256(f'local-perturbation|{SEED}|{uid}|{j}'.encode()).hexdigest()
        choices.append((digest, j, [x, y, x+w, y+h]))
    assert len(choices) >= 3
    return [{'cell': j, 'box': b} for _, j, b in sorted(choices)[:3]]


def perturb(base, bounds, mode):
    out = base.copy()
    if mode == 'blur':
        replacement = base.filter(ImageFilter.GaussianBlur(radius=16)).crop(bounds)
    elif mode == 'mean':
        a = np.asarray(base.crop(bounds))
        rgb = tuple(np.rint(a.mean(axis=(0, 1))).astype(np.uint8))
        replacement = Image.new('RGB', (bounds[2]-bounds[0], bounds[3]-bounds[1]), rgb)
    else:
        raise ValueError(mode)
    out.paste(replacement, bounds[:2])
    return out


def directly_touched_regions(bounds):
    """Conservative direct pixel/patch/pool support, before transformer attention.

    Expand three source pixels for bicubic resize support. A native 16-pixel
    patch becomes directly touched if it overlaps that box; fractional regional
    pooling then touches every region receiving one of those native patches.
    Changes beyond this enlarged support demonstrate contextual propagation,
    while changes inside it may also be contextual and are not assumed local.
    """
    from extract_vitl_patch_stream import pool_operator
    x0, y0, x1, y1 = bounds
    low = np.array([x0-3, y0-3])*528/518
    high = np.array([x1+3, y1+3])*528/518
    edges = np.arange(34)*16
    xx = (edges[:-1] < high[0]) & (edges[1:] > low[0])
    yy = (edges[:-1] < high[1]) & (edges[1:] > low[1])
    patches = (yy[:, None] & xx[None, :]).reshape(-1)
    return (pool_operator()[:, patches] > 0).any(axis=1)


def tests():
    assert box(0) == (0, 0, 65, 65) and box(63) == (453, 453, 518, 518)
    checks = 2
    for peak in range(64):
        plan = control_plan('known-answer', peak)
        assert plan == control_plan('known-answer', peak)
        assert len({x['cell'] for x in plan}) == 3
        b = box(peak); area = (b[2]-b[0])*(b[3]-b[1])
        for x in plan:
            t = x['box']; assert (t[2]-t[0])*(t[3]-t[1]) == area
        checks += 3
    ar = np.zeros((518, 518, 3), np.uint8); ar[::2] = 255
    im = Image.fromarray(ar)
    for mode in ('mean', 'blur'):
        out = np.asarray(perturb(im, box(27), mode))
        outside = np.ones((518, 518), bool); x0, y0, x1, y1 = box(27)
        outside[y0:y1, x0:x1] = False
        assert np.array_equal(out[outside], ar[outside])
        assert not np.array_equal(out[~outside], ar[~outside]); checks += 2
    touched = directly_touched_regions(box(27))
    assert touched[27] and touched.sum() <= 16 and not touched[63]; checks += 1
    return checks


def prepare(out):
    import pandas as pd
    import corpus_tars
    from s37c_region_crop_select import square518
    out.mkdir(parents=True, exist_ok=True)
    xs = json.loads(PANEL.read_text())['examples']
    idx = json.loads((VITL/'patch_stream_index.json').read_text())
    cache = REPO/'v2_data/caption_campaign/images_manifest.parquet'
    m = pd.read_parquet(cache, filters=[('image_uid', 'in', [x['image_uid'] for x in xs])]).set_index('image_uid')
    sources = [Path(__file__), PANEL, cache, VITL/'patch_stream_index.json',
               GP/'s36_region_sae.py', GP/'interrogation/sae.py', GP/'dinotxt_bridge.py',
               REPO/'scripts/archive_ingestion/extract_vitl_patch_stream.py',
               GP/'s37c_region_crop_select.py', SAE/'params.pt', SAE/'score_meta.json']
    snap = glob.glob('/media/jubooz/DISK_2/hf_cache/hub/models--PIA-SPACE-LAB--*/snapshots/*')[0]
    sources += [Path(glob.glob(snap+'/'+pattern)[0]) for pattern in
                ['*dinotxt_vision_head_and_text_encoder*.pth', '*pretrain_lvd1689m*.pth', 'bpe_simple_vocab*.gz']]
    sources += [REPO/'tools/dinov3/dinov3/hub/dinotxt.py', REPO/'tools/dinov3/dinov3/eval/text/dinotxt_model.py']
    records = []
    for x in xs:
        u = x['image_uid']; row = m.loc[u]; stem = x['stem']
        assert row.embedding_file == stem+'.pt' and int(row['row']) == x['native_row']
        assert corpus_tars.member_name(row) == x['member']
        raw = Path(row.image_path); assert raw.exists()
        rp = Path(idx[stem])/(stem+'.vitl.rows.json')
        receipt = json.loads(rp.read_text())
        canonical, status = corpus_tars.resolve(stem+'.pt')
        assert Path(receipt['tar_path']).resolve() == Path(canonical).resolve()
        gi = np.load(SAE/'codes'/(stem+'.global_index.npy'), mmap_mode='r')
        assert int(gi[x['local_row']]) == x['native_row']
        assert receipt['precision'] in ('fp32', 'tf32') and not receipt.get('compiled', False)
        with Image.open(raw) as im:
            base = square518(im.convert('RGB'))
        dest = out/(u+'.png'); base.save(dest)
        records.append(dict(x, precision=receipt['precision'], canonical_tar=canonical,
            canonical_status=status, canonical_tar_bytes_rechecked=False,
            cache_raw=identity(raw), canonical_crop=identity(dest),
            patch_path=str(Path(idx[stem])/(stem+'.vitl.patch8x8_1024.pt')),
            patch_receipt=identity(rp), peak_box=box(x['argmax']),
            controls=control_plan(u, x['argmax'])))
    protocol = dict(version=1, seed=SEED, known_answer_checks=tests(),
        sae_precision='float32, TF32 disabled, highest matmul precision; image per-shard precision applies only to the image tower',
        scope='All 12 pre-existing deliberately selected examples; four atoms; no national inference.',
        estimand='Change of target coefficient at original peak, whole 64-cell target vector, and outside manipulated support; peak manipulation minus mean of three equal-area controls.',
        interventions=['single stored peak cell; full-image Gaussian blur radius16 pasted only within box',
                       'single stored peak cell; replace by that box mean RGB'],
        controls='Three deterministic hash-selected cells with same boundary class and Chebyshev distance>=2; exact same pixel area; same operations. Chosen without response search.',
        baseline_guard=dict(stored_token_min_cosine=0.99999, stored_token_max_relative_l2=0.01,
            target_coefficient_max_error_fraction_of_peak=0.01, target_coefficient_fp16_ulps=2,
            sae_reference_max_error_fraction_of_peak=0.002,
            failed_guard_action='Publish all 12 baseline results. Do not interpret or run perturbations for failed originals; retain failures explicitly in completion.'),
        limitations=['No semantic training labels or segmentation claim.',
            'Current caption raw cache has exact UID/member and producer tar-route agreement; JPEG bytes have not been re-read from tar. Original embedding reproduction is a mandatory additional check.',
            'Equal area does not equate information content. Blur and mean masks are artificial interventions; agreement improves mechanism evidence but never proves landscape semantics.',
            'Context propagation uses change outside all pooled regions touched by native patches intersecting the intervention expanded three source pixels for bicubic resizing; nominal-cell spill alone is not called context leakage.',
            'No activation change cannot distinguish redundant visible content from contextual representation; report without exclusion.',
            'Control boxes can contain other landscape content. This is a within-photo local-dependence test, not a causal landscape classifier.'],
        sources=[identity(p) for p in sources], examples=records)
    p = out/'protocol.json'
    if p.exists():
        old = json.loads(p.read_text())
        # PNG writers can refresh mtimes; values, pixel/file SHA and source identities must agree.
        for r in old['examples']:
            r['canonical_crop']['mtime_ns'] = next(x for x in records if x['image_uid']==r['image_uid'])['canonical_crop']['mtime_ns']
        assert old == protocol, 'Frozen protocol changed; use a new output directory.'
    write_json(p, protocol)
    print(json.dumps(dict(prepared=len(records), checks=protocol['known_answer_checks'], output=str(out))))


def run(out, allow_gpu, batch, memory_gib, baseline_only):
    if not allow_gpu:
        raise SystemExit('GPU run requires parent-coordinated --allow-gpu and _gated_run.sh.')
    import torch
    import dinotxt_bridge
    from s36_region_sae import load_params, encode_rows
    from extract_vitl_patch_stream import Tower, quantize_int8_np, dequantize_np
    start = time.monotonic(); protocol = json.loads((out/'protocol.json').read_text())
    for source in protocol['sources']:
        assert identity(source['path']) == source, f"Input changed: {source['path']}"
    torch.set_num_threads(2); torch.manual_seed(SEED); np.random.seed(SEED)
    if memory_gib:
        torch.cuda.set_per_process_memory_fraction(memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    # Reuse the historical loader and forward unchanged, but never transfer text weights to GPU.
    original_loader = dinotxt_bridge._model
    def visual_only_loader():
        old_cuda = torch.nn.Module.cuda
        try:
            torch.nn.Module.cuda = lambda module, *args, **kwargs: module
            model, tokenizer, meta = original_loader()
        finally:
            torch.nn.Module.cuda = old_cuda
        del model.text_model
        return model.cuda(), tokenizer, meta
    try:
        dinotxt_bridge._model = visual_only_loader
        tower = Tower(precision='tf32', compile=False)
    finally:
        dinotxt_bridge._model = original_loader
    p = load_params(SAE/'params.pt', 'cuda')
    def coefficients(tokens, atom):
        # The standalone production SAE scorer did not enable TF32; image forward does.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        return encode_rows(p, tokens.reshape(-1, 1024), batch=256)[:, atom].toarray().ravel().reshape(-1, 64)
    def forward(ims, precision, atom):
        tokens, grids = [], []
        for s in range(0, len(ims), batch):
            arr = np.stack([np.asarray(im).transpose(2, 0, 1) for im in ims[s:s+batch]])
            out0 = tower.forward(torch.from_numpy(arr), precision=precision)['regions_al'].cpu().numpy()
            q, sc = quantize_int8_np(out0); deq = dequantize_np(q, sc)
            tokens.append(deq); grids.append(coefficients(deq, atom))
        return np.concatenate(tokens), np.concatenate(grids)
    baselines = []; basetokens = {}; basegrids = {}; referencegrids = {}
    for x in protocol['examples']:
        u = x['image_uid']; atom = x['atom']; lr = x['local_row']
        assert sha(x['canonical_crop']['path']) == x['canonical_crop']['sha256']
        sh = torch.load(x['patch_path'], map_location='cpu', weights_only=False, mmap=True)
        stored = dequantize_np(sh['q'][lr].numpy(), sh['scale'][lr].numpy())[None]
        del sh
        sr = coefficients(stored, atom)[0]; expected = np.asarray(x['grid'], np.float32)
        with Image.open(x['canonical_crop']['path']) as im:
            tok, grid = forward([im.convert('RGB')], x['precision'], atom)
        a, b = tok[0], stored[0]
        cosine = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)).clip(1e-12)
        rel = np.linalg.norm(a-b, axis=1)/np.linalg.norm(b, axis=1).clip(1e-12)
        ulps = 2*float(np.spacing(np.float16(expected.max())))
        sae_error = float(np.max(abs(sr-expected))); err = float(np.max(abs(grid[0]-expected)))
        passed = bool(cosine.min()>=.99999 and rel.max()<=.01 and
                      sae_error<=.002*x['max']+ulps and err<=.01*x['max']+ulps)
        rec = dict(image_uid=u, atom=atom, precision=x['precision'],
            token_min_cosine=float(cosine.min()), token_max_relative_l2=float(rel.max()),
            token_bitwise_identical=bool(np.array_equal(a,b)),
            sae_stored_reference_max_error=sae_error, original_target_max_error=err,
            stored_grid=expected.tolist(), sae_reference_grid=sr.tolist(),
            reproduced_grid=grid[0].tolist(), numerical_guard_pass=passed)
        baselines.append(rec); basetokens[u] = tok[0]; basegrids[u] = grid[0]; referencegrids[u] = sr
        write_json(out/'baselines.json', dict(protocol_sha256=sha(out/'protocol.json'), examples=baselines))
    failed = [x['image_uid'] for x in baselines if not x['numerical_guard_pass']]
    baseline_summary = dict(failed=failed, passed=len(baselines)-len(failed), total=len(baselines),
        elapsed_seconds=time.monotonic()-start,
        gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    write_json(out/'baseline_complete.json', baseline_summary)
    if baseline_only:
        print(json.dumps(baseline_summary)); return
    effects = []
    for x in protocol['examples']:
        u = x['image_uid']; atom = x['atom']; peak = x['argmax']
        if u in failed:
            continue
        dest = out/(u+'.effects.json')
        if dest.exists():
            prev = json.loads(dest.read_text()); assert prev['protocol_sha256']==sha(out/'protocol.json')
            effects.extend(prev['effects']); continue
        with Image.open(x['canonical_crop']['path']) as im:
            base = im.convert('RGB')
        variants = []; descriptions = []
        for mode in ('blur', 'mean'):
            for label, cell, bounds in [('peak', peak, x['peak_box'])]+[
                    (f'control{i}', c['cell'], c['box']) for i,c in enumerate(x['controls'])]:
                variants.append(perturb(base, tuple(bounds), mode))
                descriptions.append(dict(mode=mode, location=label, cell=cell, box=bounds))
        tok, grids = forward(variants, x['precision'], atom)
        rows = []; b = basegrids[u]
        for i, (description, g) in enumerate(zip(descriptions, grids)):
            outside = np.ones(64, bool); outside[description['cell']] = False
            directly_touched = directly_touched_regions(description['box'])
            delta = b-g
            # Controls can shift by <=1 pixel relative to cell bounds; report this nominal-grid metric as such.
            row = dict(image_uid=u, atom=atom, **description, original_peak=peak,
                coefficient_grid=g.tolist(), change_grid=delta.tolist(),
                peak_coefficient_drop=float(delta[peak]), frame_max_drop=float(b.max()-g.max()),
                total_absolute_change=float(abs(delta).sum()),
                nominal_outside_cell_absolute_change=float(abs(delta[outside]).sum()),
                outside_share=float(abs(delta[outside]).sum()/max(abs(delta).sum(), 1e-12)),
                directly_touched_regions=np.flatnonzero(directly_touched).tolist(),
                outside_direct_support_absolute_change=float(abs(delta[~directly_touched]).sum()),
                outside_direct_support_share=float(abs(delta[~directly_touched]).sum()/max(abs(delta).sum(), 1e-12)),
                region_token_change_l2=np.linalg.norm(tok[i]-basetokens[u], axis=1).tolist())
            rows.append(row)
            variants[i].save(out/(u+'.'+description['mode']+'.'+description['location']+'.png'))
        contrasts=[]
        for mode in ('blur', 'mean'):
            rs=[r for r in rows if r['mode']==mode]
            contrasts.append(dict(mode=mode, peak_minus_mean_control_drop=rs[0]['peak_coefficient_drop']-
                float(np.mean([r['peak_coefficient_drop'] for r in rs[1:]])),
                all_three_control_drops=[r['peak_coefficient_drop'] for r in rs[1:]]))
        write_json(dest, dict(protocol_sha256=sha(out/'protocol.json'), effects=rows, contrasts=contrasts))
        effects.extend(rows)
    write_json(out/'complete.json', dict(protocol_sha256=sha(out/'protocol.json'), examples=12,
        interventions=len(effects), all_originals_reproduced=not failed, unreproduced_examples=failed,
        elapsed_seconds=time.monotonic()-start,
        gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        interpretation='Selected-panel local dependence only; no semantic classification or national generalization.'))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('command', choices=['test', 'prepare', 'run'])
    a.add_argument('--out', type=Path, default=DEFAULT_OUT)
    a.add_argument('--allow-gpu', action='store_true')
    a.add_argument('--batch', type=int, default=1)
    a.add_argument('--cuda-memory-gib', type=float, default=2.65)
    a.add_argument('--baseline-only', action='store_true')
    args = a.parse_args()
    if args.command == 'test':
        print(json.dumps(dict(passed=tests())))
    elif args.command == 'prepare':
        prepare(args.out)
    else:
        assert 1 <= args.batch <= 4
        run(args.out, args.allow_gpu, args.batch, args.cuda_memory_gib, args.baseline_only)


if __name__ == '__main__':
    main()
