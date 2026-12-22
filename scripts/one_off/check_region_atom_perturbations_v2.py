#!/usr/bin/env python3
"""Frozen 12-photo local-dependence experiment, amended baseline (v2/local_perturbation_amendment_20260923.md).

Copy of check_region_atom_perturbations.py (unchanged, sha256 pinned below) with the amended
guard: the CURRENT encoder's re-encoding of the frozen crops is the baseline; the guard is
encoder self-consistency (two forward passes) plus stored-token SAE agreement; the historical
token discrepancy is reported per photograph and sets the noise floor for effect sizes.
Runs in the `dinotxt` conda env (/home/jubooz/anaconda3/envs/dinotxt/bin/python).
`test` and `prepare` are CPU-only; `run` is opt-in GPU and refuses any card but the RTX 4090.

This is a selected illustrative panel, not national validation or semantic labels.
Masks/blur measure dependence, not object segmentation; a contextual ViT token need not
describe its nominal cell. Effects at or below the noise floor are "within noise floor",
not evidence of irrelevance.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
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
ROOT = GP / 'outputs_v2_7b/landscape_content_separation_20260923'
V1_OUT = ROOT / 'local_perturbation'
DEFAULT_OUT = ROOT / 'local_perturbation_v2'
AMENDMENT = REPO / 'v2/local_perturbation_amendment_20260923.md'
V1_SCRIPT = REPO / 'scripts/one_off/check_region_atom_perturbations.py'
V1_PROTOCOL_SHA256 = '368fe323555fdb4151552aa02b642e3e2c7a18ed6209a1c68dc152232aea2a41'
V1_SCRIPT_SHA256 = '35b05bdb980cae7dc4b4ad2505326f8564b491ead50e5b35c960b037cb2a545e'
SEED = 20260923
GPU_UUID = 'bfdab0cf-4304-7dd7-249f-c0be6e58f310'      # RTX 4090, PCI 04:00.0
GPU_NAME_CONTAINS = 'RTX 4090'
CUDA_MEMORY_CAP_GIB = 2.65
SELF_MIN_COSINE = 0.9999          # amended guard (a): pass A vs pass B, current encoder
SELF_MAX_RELATIVE_L2 = 1e-4
SAE_REFERENCE_FRACTION = 0.002    # guard (b): unchanged v1 tolerance
FP16_ULPS = 2
FLOOR_MULTIPLIER = 3              # noise floor: 3 x historical target-coefficient discrepancy
V1_TOKEN_MIN_COSINE, V1_TOKEN_MAX_RELATIVE_L2, V1_TARGET_FRACTION = 0.99999, 0.01, 0.01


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


# ---------------------------------------------------------------- amended guard + reading rule

def token_agreement(a, b):
    """Per-region cosine / relative L2 between two (64, 1024) token arrays; b is the reference."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    cosine = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)).clip(1e-12)
    rel = np.linalg.norm(a-b, axis=1)/np.linalg.norm(b, axis=1).clip(1e-12)
    return dict(min_cosine=float(cosine.min()), max_relative_l2=float(rel.max()),
                bitwise_identical=bool(np.array_equal(a, b)))


def ulps(peak):
    return FP16_ULPS*float(np.spacing(np.float16(peak)))


def amended_guard(self_agreement, sae_error, peak):
    """(a) current-encoder self-consistency, (b) stored-token SAE agreement. Historical tokens are not consulted."""
    reasons = []
    if self_agreement['min_cosine'] < SELF_MIN_COSINE:
        reasons.append(f"self-consistency min cosine {self_agreement['min_cosine']:.7f} < {SELF_MIN_COSINE}")
    if self_agreement['max_relative_l2'] > SELF_MAX_RELATIVE_L2:
        reasons.append(f"self-consistency max relative L2 {self_agreement['max_relative_l2']:.3g} > {SELF_MAX_RELATIVE_L2}")
    if sae_error > SAE_REFERENCE_FRACTION*peak + ulps(peak):
        reasons.append(f"stored-token SAE error {sae_error:.3g} > {SAE_REFERENCE_FRACTION*peak + ulps(peak):.3g}")
    return len(reasons) == 0, reasons


def v1_guard_would_pass(historical, historical_target_error, sae_error, peak):
    return bool(historical['min_cosine'] >= V1_TOKEN_MIN_COSINE and historical['max_relative_l2'] <= V1_TOKEN_MAX_RELATIVE_L2
                and sae_error <= SAE_REFERENCE_FRACTION*peak + ulps(peak)
                and historical_target_error <= V1_TARGET_FRACTION*peak + ulps(peak))


def judge_baseline(tokens_a, tokens_b, grid_a, grid_b, stored_tokens, stored_grid, sae_grid, peak_cell, peak):
    """Everything the amendment asks per photograph: guard (a)+(b) verdict, historical caveat."""
    stored_grid = np.asarray(stored_grid, np.float64); grid_a = np.asarray(grid_a, np.float64)
    grid_b = np.asarray(grid_b, np.float64); sae_grid = np.asarray(sae_grid, np.float64)
    self_agreement = token_agreement(tokens_a, tokens_b)
    sae_error = float(np.max(np.abs(sae_grid-stored_grid)))
    historical = token_agreement(tokens_a, stored_tokens)
    hist_err = float(np.max(np.abs(grid_a-stored_grid)))
    passed, reasons = amended_guard(self_agreement, sae_error, peak)
    return dict(
        self_consistency=dict(**self_agreement, target_grid_max_abs_difference=float(np.max(np.abs(grid_a-grid_b)))),
        sae_stored_reference_max_error=sae_error,
        historical=dict(token_min_cosine=historical['min_cosine'], token_max_relative_l2=historical['max_relative_l2'],
                        token_bitwise_identical=historical['bitwise_identical'],
                        target_coefficient_max_error=hist_err,
                        target_coefficient_error_at_peak=float(abs(grid_a[peak_cell]-stored_grid[peak_cell])),
                        v1_guard_would_pass=v1_guard_would_pass(historical, hist_err, sae_error, peak)),
        numerical_guard_pass=bool(passed), guard_failures=reasons)


def noise_floor(historical_target_error, control_deltas):
    three = FLOOR_MULTIPLIER*float(historical_target_error)
    largest = float(max(abs(float(c)) for c in control_deltas))
    return dict(noise_floor=max(three, largest), three_times_historical_discrepancy=three,
                largest_absolute_control_delta=largest,
                floor_set_by='historical discrepancy' if three >= largest else 'largest control')


def verdict(peak_delta, floor):
    peak_delta = float(peak_delta); exceeds = abs(peak_delta) > float(floor)
    return dict(peak_delta=peak_delta, exceeds_noise_floor=bool(exceeds),
                verdict='local dependence' if exceeds else 'within noise floor',
                direction='coefficient decreased' if peak_delta > 0 else ('coefficient increased' if peak_delta < 0 else 'no change'))


def photograph_summary(contrasts):
    n = sum(int(c['exceeds_noise_floor']) for c in contrasts)
    return dict(interventions_exceeding_floor=n, of=len(contrasts),
                summary=(f'local dependence: {n} of {len(contrasts)} interventions exceed the noise floor' if n
                         else f'within noise floor: 0 of {len(contrasts)} interventions exceed it'))


def device_ok(name, uuid):
    return GPU_UUID in str(uuid) and GPU_NAME_CONTAINS in str(name)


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
    assert checks == 199, checks                      # the v1 battery, unchanged
    # ---- amended guard (a): self-consistency thresholds on synthetic tokens
    rng = np.random.default_rng(SEED); t = rng.standard_normal((64, 1024)).astype(np.float32)
    same = token_agreement(t, t)
    assert abs(1-same['min_cosine']) < 1e-12 and same['max_relative_l2'] == 0.0 and same['bitwise_identical']; checks += 1
    near = token_agreement(t*(1+5e-5), t)               # rel-L2 5e-5, within 1e-4
    assert amended_guard(near, 0.0, 0.3)[0] and not near['bitwise_identical']; checks += 1
    far = token_agreement(t*(1+2e-4), t)                # rel-L2 2e-4, beyond 1e-4, cosine still 1
    ok, why = amended_guard(far, 0.0, 0.3); assert not ok and len(why) == 1 and 'relative L2' in why[0]; checks += 1
    rot = t.copy(); rot[5] = rng.standard_normal(1024)  # one region replaced: cosine ~0, rel-L2 large
    ok, why = amended_guard(token_agreement(rot, t), 0.0, 0.3); assert not ok and len(why) == 2; checks += 1
    # ---- guard (b): unchanged stored-token SAE tolerance (0.002 x peak + 2 fp16 ulps)
    peak = 0.3; limit = SAE_REFERENCE_FRACTION*peak + ulps(peak)
    assert amended_guard(same, limit, peak)[0] and not amended_guard(same, limit*1.01, peak)[0]; checks += 2
    # ---- historical tokens are reported, never gated: v1-failing history with a consistent encoder passes
    stored = t*(1+0.05); g = np.linspace(0, .3, 64); sr = g.copy()
    j = judge_baseline(t, t, g, g, stored, g+0.02, sr+0.02, 63, .3)
    assert j['numerical_guard_pass'] and j['guard_failures'] == []; checks += 1
    assert not j['historical']['v1_guard_would_pass'] and j['historical']['token_max_relative_l2'] > V1_TOKEN_MAX_RELATIVE_L2; checks += 1
    assert math.isclose(j['historical']['target_coefficient_max_error'], .02) and math.isclose(j['historical']['target_coefficient_error_at_peak'], .02); checks += 1
    j2 = judge_baseline(t, t*(1+2e-4), g, g, t, g, g, 63, .3)
    assert not j2['numerical_guard_pass'] and j2['historical']['v1_guard_would_pass']; checks += 1
    # ---- noise floor: max(3 x historical discrepancy, largest |control delta|)
    f = noise_floor(0.02, [0.01, -0.005, 0.0])
    assert math.isclose(f['noise_floor'], 0.06) and f['floor_set_by'] == 'historical discrepancy'; checks += 1
    f = noise_floor(0.002, [0.01, -0.03, 0.0])
    assert math.isclose(f['noise_floor'], 0.03) and f['floor_set_by'] == 'largest control'; checks += 1
    # ---- verdict: strict exceedance, sign reported
    assert not verdict(0.06, 0.06)['exceeds_noise_floor'] and verdict(0.06, 0.06)['verdict'] == 'within noise floor'; checks += 1
    v = verdict(0.061, 0.06); assert v['exceeds_noise_floor'] and v['verdict'] == 'local dependence' and v['direction'] == 'coefficient decreased'; checks += 1
    v = verdict(-0.061, 0.06); assert v['exceeds_noise_floor'] and v['direction'] == 'coefficient increased'; checks += 1
    assert verdict(0.0, 0.06)['direction'] == 'no change'; checks += 1
    s = photograph_summary([verdict(0.1, 0.06), verdict(0.01, 0.06)])
    assert s['interventions_exceeding_floor'] == 1 and s['summary'].startswith('local dependence: 1 of 2'); checks += 1
    assert photograph_summary([verdict(0.0, 0.06), verdict(0.0, 0.06)])['summary'].startswith('within noise floor'); checks += 1
    # ---- device pin: the RTX 4090 by UUID and name, nothing else
    assert device_ok('NVIDIA GeForce RTX 4090', 'GPU-'+GPU_UUID) and device_ok('NVIDIA GeForce RTX 4090', GPU_UUID); checks += 1
    assert not device_ok('NVIDIA GeForce RTX 5090', 'GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef') and not device_ok('NVIDIA GeForce RTX 5090', 'GPU-'+GPU_UUID); checks += 1
    # ---- pinned inputs: the amendment exists; the v1 protocol and v1 producer are the registered bytes
    assert AMENDMENT.exists() and AMENDMENT.stat().st_size > 1000; checks += 1
    assert sha(V1_OUT/'protocol.json') == V1_PROTOCOL_SHA256; checks += 1
    assert sha(V1_SCRIPT) == V1_SCRIPT_SHA256; checks += 1
    return checks


def prepare(out):
    """CPU-only: copy the frozen crops from the v1 root (sha-verified) and freeze the amended protocol."""
    out.mkdir(parents=True, exist_ok=True)
    v1p = V1_OUT/'protocol.json'
    assert sha(v1p) == V1_PROTOCOL_SHA256, 'v1 protocol changed; the amendment pins the registered bytes'
    v1 = json.loads(v1p.read_text())
    assert v1['version'] == 1 and v1['known_answer_checks'] == 199 and len(v1['examples']) == 12
    for source in v1['sources']:                       # every v1 input, including the v1 producer, unchanged
        assert identity(source['path']) == source, f"v1 input changed: {source['path']}"
    records = []
    for x in v1['examples']:
        u = x['image_uid']
        src = Path(x['canonical_crop']['path']); assert src.resolve() == (V1_OUT/(u+'.png')).resolve()
        assert sha(src) == x['canonical_crop']['sha256'], f'frozen crop changed: {src}'
        assert sha(x['cache_raw']['path']) == x['cache_raw']['sha256'], f'raw cache changed: {u}'
        assert Path(x['patch_path']).exists() and identity(x['patch_receipt']['path']) == x['patch_receipt']
        assert x['peak_box'] == list(box(x['argmax'])) and x['controls'] == control_plan(u, x['argmax'])
        dest = out/(u+'.png')
        if not dest.exists():
            shutil.copyfile(src, dest)                 # byte copy; never re-cropped
        assert sha(dest) == x['canonical_crop']['sha256']
        records.append(dict(x, canonical_crop=identity(dest), v1_canonical_crop=x['canonical_crop']))
    sources = list(v1['sources']) + [identity(p) for p in (Path(__file__), AMENDMENT, v1p)]
    protocol = dict(version=2, seed=SEED, known_answer_checks=tests(),
        amendment=identity(AMENDMENT), amendment_sha256=sha(AMENDMENT),
        v1_protocol=identity(v1p), v1_protocol_sha256=V1_PROTOCOL_SHA256, v1_producer_sha256=V1_SCRIPT_SHA256,
        sae_precision=v1['sae_precision'], scope=v1['scope'], estimand=v1['estimand'],
        interventions=v1['interventions'], controls=v1['controls'],
        baseline_definition='The CURRENT encoder\'s re-encoding of the frozen 518-px crop (identical PNG bytes as v1), '
            'forwarded under the stored per-shard image precision, int8 per-token round trip, converged ViT-L region SAE in '
            'float32 (TF32 off, highest). Two independent forward passes from fresh PNG decodes; pass A is the baseline, '
            'pass B the consistency witness. The historical stored tokens are a reported caveat, not a gate.',
        baseline_guard=dict(self_consistency_min_cosine=SELF_MIN_COSINE, self_consistency_max_relative_l2=SELF_MAX_RELATIVE_L2,
            sae_reference_max_error_fraction_of_peak=SAE_REFERENCE_FRACTION, target_coefficient_fp16_ulps=FP16_ULPS,
            historical_tokens='reported per photograph (token cosine, relative L2, target-coefficient max error over 64 cells, '
                              'error at the peak cell, v1_guard_would_pass); never gated',
            failed_guard_action='Publish all 12 baseline records. Do not run or interpret interventions for a failed '
                                'photograph; retain the failure explicitly in completion.'),
        noise_floor_rule=dict(multiplier=FLOOR_MULTIPLIER,
            floor='max(3 x historical target-coefficient discrepancy (max abs over the 64 cells, pass A vs stored grid), '
                  'largest |control delta| among the three controls of the same intervention type)',
            delta='baseline (pass A) coefficient at the stored peak cell minus the intervened coefficient at that cell; positive = decreased',
            verdict='local dependence iff |delta| > floor (strict); direction reported; photograph summary = count of its two '
                    'interventions exceeding the floor; no pooling across photographs, no proportion test'),
        device=dict(required_uuid='GPU-'+GPU_UUID, required_name_contains=GPU_NAME_CONTAINS, cuda_memory_cap_gib=CUDA_MEMORY_CAP_GIB,
            launch='CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-'+GPU_UUID+' through scripts/one_off/_gated_run.sh'),
        limitations=list(v1['limitations']) + [
            'The historical image-token discrepancy (0/12 under the v1 guard) is unresolved and is carried as a per-photograph '
            'caveat and as the noise floor; nothing here reproduces the historical extraction bit-for-bit.',
            'Local dependence of one coefficient on one cell for a selected panel; no causal segmentation, no exportable mask, '
            'no dictionary-wide or corpus claim, no statement of what the region depicts.',
            'Within noise floor is not evidence that the region is irrelevant.'],
        sources=sources, examples=records)
    p = out/'protocol.json'
    if p.exists():
        old = json.loads(p.read_text())
        assert old == protocol, 'Frozen protocol changed; use a new output directory.'
    write_json(p, protocol)
    print(json.dumps(dict(prepared=len(records), checks=protocol['known_answer_checks'], output=str(out),
                          protocol_sha256=sha(p), amendment_sha256=protocol['amendment_sha256'],
                          v1_protocol_sha256=V1_PROTOCOL_SHA256)))


def run(out, allow_gpu, batch, memory_gib, baseline_only):
    if not allow_gpu:
        raise SystemExit('GPU run requires parent-coordinated --allow-gpu and _gated_run.sh.')
    import torch
    start = time.monotonic(); protocol = json.loads((out/'protocol.json').read_text())
    assert protocol['version'] == 2 and protocol['amendment_sha256'] == sha(AMENDMENT) == protocol['amendment']['sha256']
    assert sha(V1_OUT/'protocol.json') == protocol['v1_protocol_sha256'] == V1_PROTOCOL_SHA256
    for source in protocol['sources']:
        assert identity(source['path']) == source, f"Input changed: {source['path']}"
    # ---- device pin: exactly one visible CUDA device, and it is the RTX 4090
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit(f'Refusing: need exactly one visible CUDA device (the RTX 4090); saw {torch.cuda.device_count() if torch.cuda.is_available() else 0}. '
                         f'Launch with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-{GPU_UUID}.')
    prop = torch.cuda.get_device_properties(0)
    if not device_ok(prop.name, prop.uuid):
        raise SystemExit(f'Refusing: visible device is {prop.name} {prop.uuid}; required {GPU_NAME_CONTAINS} GPU-{GPU_UUID}.')
    cap = float(protocol['device']['cuda_memory_cap_gib'])
    if not memory_gib or memory_gib > cap:
        raise SystemExit(f'Refusing: --cuda-memory-gib must be given and <= the registered cap {cap} GiB (got {memory_gib}).')
    free, total = torch.cuda.mem_get_info(0)
    if free < memory_gib*2**30:
        raise SystemExit(f'Refusing: {free/2**30:.2f} GiB free on {prop.name}, below the {memory_gib} GiB cap; other jobs own the card.')
    torch.set_num_threads(2); torch.manual_seed(SEED); np.random.seed(SEED)
    torch.cuda.set_per_process_memory_fraction(memory_gib*2**30/prop.total_memory)
    torch.cuda.reset_peak_memory_stats()
    device = dict(name=prop.name, uuid=str(prop.uuid), total_memory_gib=prop.total_memory/2**30, free_at_start_gib=free/2**30,
                  cuda_memory_cap_gib=memory_gib, torch=torch.__version__, cuda=torch.version.cuda)
    import dinotxt_bridge
    from s36_region_sae import load_params, encode_rows
    from extract_vitl_patch_stream import Tower, quantize_int8_np, dequantize_np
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
    def peak_memory():
        return dict(gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    baselines = []; basetokens = {}; basegrids = {}; hist_error = {}
    for x in protocol['examples']:
        u = x['image_uid']; atom = x['atom']; lr = x['local_row']; peak = x['argmax']
        assert sha(x['canonical_crop']['path']) == x['canonical_crop']['sha256']
        sh = torch.load(x['patch_path'], map_location='cpu', weights_only=False, mmap=True)
        stored = dequantize_np(sh['q'][lr].numpy(), sh['scale'][lr].numpy())[None]
        del sh
        sr = coefficients(stored, atom)[0]; expected = np.asarray(x['grid'], np.float32)
        def encode():                                   # fresh decode each pass
            with Image.open(x['canonical_crop']['path']) as im:
                return forward([im.convert('RGB')], x['precision'], atom)
        tok_a, grid_a = encode(); tok_b, grid_b = encode()
        j = judge_baseline(tok_a[0], tok_b[0], grid_a[0], grid_b[0], stored[0], expected, sr, peak, x['max'])
        rec = dict(image_uid=u, atom=atom, precision=x['precision'], source=x['source'], stored_peak_cell=peak,
            stored_peak=x['max'], baseline='current encoder, pass A', **j,
            stored_grid=expected.tolist(), sae_reference_grid=sr.tolist(),
            baseline_grid=grid_a[0].tolist(), second_pass_grid=grid_b[0].tolist())
        baselines.append(rec); basetokens[u] = tok_a[0]; basegrids[u] = grid_a[0]
        hist_error[u] = j['historical']['target_coefficient_max_error']
        write_json(out/'baselines.json', dict(protocol_sha256=sha(out/'protocol.json'), examples=baselines))
    failed = [x['image_uid'] for x in baselines if not x['numerical_guard_pass']]
    baseline_summary = dict(failed=failed, passed=len(baselines)-len(failed), total=len(baselines),
        v1_guard_would_pass=sum(int(b['historical']['v1_guard_would_pass']) for b in baselines),
        elapsed_seconds=time.monotonic()-start, device=device, **peak_memory())
    write_json(out/'baseline_complete.json', baseline_summary)
    effects = []; contrasts_by_uid = {}
    if not baseline_only:
        for x in protocol['examples']:
            u = x['image_uid']; atom = x['atom']; peak = x['argmax']
            if u in failed:
                continue
            dest = out/(u+'.effects.json')
            if dest.exists():
                prev = json.loads(dest.read_text()); assert prev['protocol_sha256'] == sha(out/'protocol.json')
                effects.extend(prev['effects']); contrasts_by_uid[u] = prev['contrasts']; continue
            with Image.open(x['canonical_crop']['path']) as im:
                base = im.convert('RGB')
            variants = []; descriptions = []
            for mode in ('blur', 'mean'):
                for label, cell, bounds in [('peak', peak, x['peak_box'])]+[
                        (f'control{i}', c['cell'], c['box']) for i, c in enumerate(x['controls'])]:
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
                    region_token_change_l2=np.linalg.norm(tok[i]-basetokens[u], axis=1).tolist(),
                    image=u+'.'+description['mode']+'.'+description['location']+'.png')
                rows.append(row)
                variants[i].save(out/row['image'])
            contrasts = []
            for mode in ('blur', 'mean'):
                rs = [r for r in rows if r['mode'] == mode]
                peak_delta = rs[0]['peak_coefficient_drop']; controls = [r['peak_coefficient_drop'] for r in rs[1:]]
                floor = noise_floor(hist_error[u], controls)
                contrasts.append(dict(mode=mode, peak_minus_mean_control_drop=peak_delta-float(np.mean(controls)),
                    all_three_control_drops=controls, historical_target_coefficient_discrepancy=hist_error[u],
                    **floor, **verdict(peak_delta, floor['noise_floor'])))
            write_json(dest, dict(protocol_sha256=sha(out/'protocol.json'), effects=rows, contrasts=contrasts))
            effects.extend(rows); contrasts_by_uid[u] = contrasts
    results = build_results(out, protocol, baselines, baseline_summary, contrasts_by_uid, effects, device, start, peak_memory())
    write_json(out/'results.json', results)
    if not baseline_only:
        write_json(out/'complete.json', dict(protocol_sha256=sha(out/'protocol.json'), amendment_sha256=protocol['amendment_sha256'],
            examples=12, interventions=len(effects), guard_passed=baseline_summary['passed'], guard_failed=failed,
            photographs_with_local_dependence=results['counts'], elapsed_seconds=time.monotonic()-start, device=device, **peak_memory(),
            interpretation='Selected-panel local dependence under the current encoder, read against the historical-discrepancy '
                           'noise floor; no semantic classification, no mask, no national generalization.'))
    mem = peak_memory()
    assert mem['gpu_peak_reserved_gib'] <= memory_gib, f"CUDA memory cap violated: {mem}"
    render(out)
    print(json.dumps(dict(baseline=dict(passed=baseline_summary['passed'], failed=failed), interventions=len(effects),
                          counts=results['counts'], elapsed_seconds=time.monotonic()-start, **mem)))


def build_results(out, protocol, baselines, baseline_summary, contrasts_by_uid, effects, device, start, mem):
    keep = ['mode', 'location', 'cell', 'box', 'peak_coefficient_drop', 'frame_max_drop', 'total_absolute_change',
            'nominal_outside_cell_absolute_change', 'outside_share', 'directly_touched_regions',
            'outside_direct_support_absolute_change', 'outside_direct_support_share', 'image']
    photos = []; counts = {'2 of 2': 0, '1 of 2': 0, '0 of 2': 0, 'not run': 0}
    for i, x in enumerate(protocol['examples']):
        u = x['image_uid']; b = next(r for r in baselines if r['image_uid'] == u)
        rec = dict(index=i+1, image_uid=u, atom=x['atom'], source=x['source'], precision=x['precision'],
            stored_peak_cell=x['argmax'], stored_peak=x['max'], peak_box=x['peak_box'], controls=x['controls'],
            baseline_consistency=b['self_consistency'], sae_stored_reference_max_error=b['sae_stored_reference_max_error'],
            numerical_guard_pass=b['numerical_guard_pass'], guard_failures=b['guard_failures'],
            historical_discrepancy=b['historical'], baseline_peak_coefficient=b['baseline_grid'][x['argmax']],
            interventions=None, contrasts=None, summary=None)
        cs = contrasts_by_uid.get(u)
        if cs is None:
            rec['summary'] = dict(summary='not run: baseline guard failed' if not b['numerical_guard_pass'] else 'not run',
                                  interventions_exceeding_floor=None, of=2)
            counts['not run'] += 1
        else:
            rows = [r for r in effects if r['image_uid'] == u]
            rec['interventions'] = [{k: r[k] for k in keep} for r in rows]
            rec['contrasts'] = cs; rec['summary'] = photograph_summary(cs)
            counts[f"{rec['summary']['interventions_exceeding_floor']} of 2"] += 1
        photos.append(rec)
    return dict(protocol_sha256=sha(out/'protocol.json'), amendment_sha256=protocol['amendment_sha256'],
        v1_protocol_sha256=protocol['v1_protocol_sha256'], device=device, baseline=dict(passed=baseline_summary['passed'],
        failed=baseline_summary['failed'], v1_guard_would_pass=baseline_summary['v1_guard_would_pass']),
        guard=protocol['baseline_guard'], noise_floor_rule=protocol['noise_floor_rule'], counts=counts,
        elapsed_seconds=time.monotonic()-start, **mem, photographs=photos)


# ---------------------------------------------------------------- report (same panels as the v1 renderer)

def esc(value):
    return html.escape(str(value), quote=True)


def num(value):
    return format(float(value), '.9g') if value is not None else 'n/a'


def percent(value):
    return format(float(value)*100, '.5g')+'%'


def plot(rows, domain, floor):
    """Signed, common-within-photo scale; raw values printed alongside every bar; noise floor as dashed lines."""
    lo, hi = domain
    lo = min(lo, -floor); hi = max(hi, floor)
    if hi-lo < 1e-12:
        lo, hi = -.01, .01
    pad = (hi-lo)*.09; lo -= pad; hi += pad
    xleft, xright = 115, 535
    xx = lambda v: xleft+(v-lo)/(hi-lo)*(xright-xleft)
    zero = xx(0)
    out = ['<svg role="img" aria-label="Signed peak coefficient drops for peak and three control interventions with the noise floor" viewBox="0 0 780 188">']
    for v in (lo, hi):
        out.append(f'<line x1="{xx(v):.4f}" x2="{xx(v):.4f}" y1="13" y2="145" stroke="#ddd"/>')
    for v in (-floor, floor):
        out.append(f'<line x1="{xx(v):.4f}" x2="{xx(v):.4f}" y1="13" y2="145" stroke="#a07835" stroke-dasharray="4 3"/>')
    for i, row in enumerate(rows):
        y = 20+i*32; val = float(row['peak_coefficient_drop']); at = xx(val)
        color = '#235866' if row['location'] == 'peak' else '#929a9d'
        label = 'Peak area' if row['location'] == 'peak' else 'Control '+str(int(row['location'][-1])+1)
        out.append(f'<text x="3" y="{y+15}" font-size="15">{label}</text>')
        out.append(f'<rect x="{min(zero,at):.4f}" y="{y}" width="{max(abs(at-zero),.6):.4f}" height="21" fill="{color}"/>')
        out.append(f'<text x="565" y="{y+15}" font-size="15" font-family="monospace">{num(val)}</text>')
    out += [f'<line x1="{zero:.4f}" x2="{zero:.4f}" y1="13" y2="145" stroke="#344"/>',
            f'<text x="{zero:.4f}" y="164" text-anchor="middle" font-size="12">0</text>',
            f'<text x="{xx(floor):.4f}" y="164" text-anchor="middle" font-size="11" fill="#a07835">floor</text>',
            '<text x="115" y="184" font-size="12">&#8592; coefficient increased</text>',
            '<text x="535" y="184" text-anchor="end" font-size="12">coefficient decreased &#8594;</text>', '</svg>']
    return ''.join(out)


def render(root):
    required = [root/'protocol.json', root/'results.json']
    for p in required:
        if not p.exists():
            raise SystemExit(f'Not ready: required input missing: {p}')
    protocol, results = [json.loads(p.read_text()) for p in required]
    protocol_sha = sha(required[0])
    assert results['protocol_sha256'] == protocol_sha, 'Results protocol identity mismatch'
    assert results['amendment_sha256'] == protocol['amendment_sha256'] == sha(AMENDMENT), 'Amendment identity mismatch'
    photos = results['photographs']; assert len(photos) == 12 and len(protocol['examples']) == 12, 'Retain the complete fixed panel'
    assert [p['image_uid'] for p in photos] == [x['image_uid'] for x in protocol['examples']]
    inputs = required[:]; counts = results['counts']; guard = protocol['baseline_guard']; dev = results['device']
    ran = [p for p in photos if p['contrasts'] is not None]
    state = (f"Interventions run for {len(ran)} of 12 photographs: {counts['2 of 2']} exceed the noise floor on both interventions, "
             f"{counts['1 of 2']} on one, {counts['0 of 2']} on none; {counts['not run']} not run.")
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Regional atom intervention check, amended baseline: 12 photographs</title><style>',
        'body{margin:0;background:#f3f1eb;color:#25322f;font:16px/1.55 system-ui,sans-serif}main{max-width:1280px;margin:48px auto;padding:0 24px}h1{font-size:clamp(30px,4vw,48px);line-height:1.1}h2{font-size:25px;margin:0 0 8px}h3{font-size:20px}a{color:#235866}article{background:#fff;border:1px solid #d4d8d1;border-radius:9px;margin:32px 0;padding:24px}.lead{max-width:950px;font-size:18px}.note{background:#e9eee9;border-left:4px solid #698278;padding:14px 18px}.caution{background:#f4e9d5;border-left:4px solid #a07835;padding:14px 18px}.meta,.small{font-size:13px;color:#52605b}.grid{display:grid;grid-template-columns:minmax(240px,420px) minmax(350px,1fr);gap:24px}.photo{max-width:100%;display:block;border-radius:3px}figure{margin:0}figcaption{font-size:13px;margin-top:8px}.operations{display:grid;grid-template-columns:1fr 1fr;gap:22px}.op{min-width:0}svg{width:100%;height:auto;overflow:visible}table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}th,td{border-bottom:1px solid #ddd;text-align:left;padding:7px 5px;vertical-align:top}th{font-weight:600}td.numeric{font-variant-numeric:tabular-nums}.scroll{overflow-x:auto}.mini{display:grid;grid-template-columns:1fr 1fr;gap:10px}.mini figure{margin:10px 0}.mini img{width:100%}.status{font-size:13px;border:1px solid #9bacaa;border-radius:4px;padding:3px 7px;white-space:nowrap}.yes{background:#dfeee4}.no{background:#eee}.anchors{display:flex;flex-wrap:wrap;gap:8px 18px}summary{cursor:pointer;color:#235866}code{overflow-wrap:anywhere;font-size:12px}footer{border-top:1px solid #ccd0c9;padding:24px 0;font-size:13px}@media(max-width:850px){.grid,.operations{grid-template-columns:1fr}article{padding:16px}main{padding:0 12px}}',
        '</style></head><body><main><p class="meta">Local research artifact; fixed 12-photo panel; seed 20260923; amended baseline (registered 2026-09-23 23:25 CEST)</p>',
        '<h1>Does the regional response depend on that part of the photograph?</h1>',
        f'<p class="lead"><b>{results["baseline"]["passed"]} of 12 baselines pass the amended guard</b> (current-encoder self-consistency and stored-token SAE agreement). {esc(state)} These photographs were deliberately selected before this experiment: three examples for each of four atoms. They do not represent the dictionary or the national corpus.</p>',
        '<section class="caution"><h2>Amended baseline and the historical caveat</h2>',
        '<p>The baseline is the current encoder\'s re-encoding of the frozen crops (identical PNG bytes as the first attempt). The first attempt\'s guard required agreement with the historical stored image tokens and failed for 0 of 12 photographs (token cosine 0.9957 to 0.9995, relative L2 0.036 to 0.103); that discrepancy is unresolved and is not hidden here. It is reported per photograph below and it sets the noise floor: an intervention effect is read as local dependence only if the absolute change of the peak coefficient exceeds max(3 x that photograph\'s historical target-coefficient discrepancy, the largest absolute control change) for the same intervention type. Nothing here reproduces the historical extraction bit-for-bit.</p>',
        f'<p class="small">Registered amendment: <code>v2/local_perturbation_amendment_20260923.md</code> (sha256 <code>{esc(results["amendment_sha256"])}</code>). First attempt with all diagnostics: <a href="../local_perturbation/index.html">local_perturbation/index.html</a> (protocol sha256 <code>{esc(results["v1_protocol_sha256"])}</code>). Guard: pass A vs pass B min cosine &#8805; {num(guard["self_consistency_min_cosine"])}, max relative L2 &#8804; {num(guard["self_consistency_max_relative_l2"])}; stored tokens &#8594; SAE max error &#8804; {num(guard["sae_reference_max_error_fraction_of_peak"])} x peak + {guard["target_coefficient_fp16_ulps"]} fp16 ulps.</p></section>',
        '<p class="note">The experiment changes pixels in a fixed region and measures the response. It can establish local dependence or context propagation. It does not identify an object boundary, certify landscape meaning, or create a semantic exclusion mask. "Within noise floor" is not evidence that the region is irrelevant.</p>',
        '<p>Positive drop means the coefficient decreased; negative drop means it increased. For each operation, the peak area is compared with all three fixed equal-area controls. Controls match boundary class and are at least two grid cells away. Both operations use the same control positions.</p>',
        '<p class="small">Blur uses Gaussian radius 16; mean replacement fills the area with its original mean RGB. Equal area does not mean equal information content. Changes beyond direct support exclude nearby regions touched through bicubic resizing, native patch overlap and fractional pooling.</p>',
        '<p><a href="protocol.json">Frozen protocol (v2)</a> &middot; <a href="results.json">All results</a> &middot; <a href="baselines.json">Baseline measurements</a> &middot; <a href="baseline_complete.json">Baseline completion</a>' + (' &middot; <a href="complete.json">Intervention completion</a>' if (root/'complete.json').exists() else '')+'</p>',
        f'<p class="small">Device {esc(dev["name"])} ({esc(dev["uuid"])}), torch {esc(dev["torch"])}, CUDA {esc(dev["cuda"])}, cap {num(dev["cuda_memory_cap_gib"])} GiB. Measured GPU peak: {num(results["gpu_peak_allocated_gib"])} GiB allocated; {num(results["gpu_peak_reserved_gib"])} GiB reserved. Runtime {num(results["elapsed_seconds"])} seconds. These are numerical feasibility measurements.</p>',
        '<nav class="anchors">'+''.join(f'<a href="#{p["image_uid"]}">{p["atom"]} &middot; {p["index"]:02}</a>' for p in photos)+'</nav>',
        '<h2>All twelve photographs</h2><div class="scroll"><table><thead><tr><th>#</th><th>Atom</th><th>Source</th><th>Guard</th><th>Self-consistency cos / rel-L2</th><th>Historical cos / rel-L2 / coef. error</th><th>Blur: peak delta / floor</th><th>Blur verdict</th><th>Mean: peak delta / floor</th><th>Mean verdict</th><th>Summary</th></tr></thead><tbody>']
    for p in photos:
        h = p['historical_discrepancy']; c = p['baseline_consistency']
        cells = [str(p['index']), str(p['atom']), esc(p['source']), 'pass' if p['numerical_guard_pass'] else 'FAIL',
                 f"{num(c['min_cosine'])} / {num(c['max_relative_l2'])}",
                 f"{num(h['token_min_cosine'])} / {num(h['token_max_relative_l2'])} / {num(h['target_coefficient_max_error'])}"]
        for mode in ('blur', 'mean'):
            cs = next((x for x in (p['contrasts'] or []) if x['mode'] == mode), None)
            if cs is None:
                cells += ['n/a', 'not run']
            else:
                cells += [f"{num(cs['peak_delta'])} / {num(cs['noise_floor'])}", esc(cs['verdict'])+(' (increase)' if cs['direction'] == 'coefficient increased' else '')]
        cells.append(esc(p['summary']['summary']))
        parts.append('<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>')
    parts.append('</tbody></table></div><p class="small">Historical coef. error is the maximum absolute difference over the 64 cells between the current baseline grid and the stored grid of this atom. Floor = max(3 x that value, largest absolute control change) for the intervention type.</p>')
    for p in photos:
        u = p['image_uid']; x = next(e for e in protocol['examples'] if e['image_uid'] == u); peak = p['stored_peak_cell']
        original = root/(u+'.png'); assert original.exists(); inputs.append(original)
        c = p['baseline_consistency']; h = p['historical_discrepancy']; p0 = float(p['baseline_peak_coefficient'])
        status = 'Baseline passes the amended guard' if p['numerical_guard_pass'] else 'Baseline fails the amended guard'
        sae_limit = guard['sae_reference_max_error_fraction_of_peak']*p['stored_peak']+ulps(p['stored_peak'])
        parts += [f'<article id="{u}"><p class="meta">Photograph {p["index"]:02} / 12 &middot; {esc(p["source"])} &middot; stored image precision {esc(p["precision"].upper())}</p>',
            f'<h2>Region atom {p["atom"]} <span class="status">{status}</span></h2><p class="small"><code>{u}</code> &middot; native row {x["native_row"]} &middot; stored peak cell {peak} (row {peak//8}, column {peak%8}; zero-based)</p><div class="grid"><figure>',
            f'<a href="{u}.png"><img class="photo" loading="lazy" src="{u}.png" alt="Original canonical crop for photograph {p["index"]}, atom {p["atom"]}"></a><figcaption>Original centered 518 x 518 crop, before intervention. No semantic mask is overlaid. Image shown for content review.</figcaption></figure><div>',
            f'<p>Stored peak: <b>{num(p["stored_peak"])}</b>. Baseline (current encoder, pass A) coefficient at the stored peak cell: <b>{num(p0)}</b>.</p>',
            '<table><thead><tr><th>Baseline guard (amended)</th><th>Measured</th><th>Limit</th></tr></thead><tbody>',
            f'<tr><td>Self-consistency: minimum regional token cosine, pass A vs pass B</td><td>{num(c["min_cosine"])}</td><td>&#8805; {num(guard["self_consistency_min_cosine"])}</td></tr>',
            f'<tr><td>Self-consistency: maximum relative token L2, pass A vs pass B</td><td>{num(c["max_relative_l2"])}</td><td>&#8804; {num(guard["self_consistency_max_relative_l2"])}</td></tr>',
            f'<tr><td>Self-consistency: target grid max absolute difference; tokens bitwise identical</td><td colspan="2">{num(c["target_grid_max_abs_difference"])}; {esc(c["bitwise_identical"])}</td></tr>',
            f'<tr><td>Stored tokens &#8594; SAE: maximum coefficient error</td><td>{num(p["sae_stored_reference_max_error"])}</td><td>&#8804; {num(sae_limit)}</td></tr></tbody></table>',
            '<table><thead><tr><th>Historical discrepancy (reported, not gated)</th><th>Measured</th><th>v1 guard limit</th></tr></thead><tbody>',
            f'<tr><td>Minimum regional token cosine, pass A vs stored tokens</td><td>{num(h["token_min_cosine"])}</td><td>&#8805; {V1_TOKEN_MIN_COSINE}</td></tr>',
            f'<tr><td>Maximum relative token L2, pass A vs stored tokens</td><td>{num(h["token_max_relative_l2"])}</td><td>&#8804; {V1_TOKEN_MAX_RELATIVE_L2}</td></tr>',
            f'<tr><td>Target-coefficient max error over 64 cells (sets the floor)</td><td>{num(h["target_coefficient_max_error"])}</td><td>&#8804; {num(V1_TARGET_FRACTION*p["stored_peak"]+ulps(p["stored_peak"]))}</td></tr>',
            f'<tr><td>Target-coefficient error at the stored peak cell</td><td>{num(h["target_coefficient_error_at_peak"])}</td><td></td></tr>',
            f'<tr><td>v1 guard would pass</td><td colspan="2">{esc(h["v1_guard_would_pass"])}</td></tr></tbody></table>',
            '<p class="small">Token checks cover every one of the 64 regions. Coefficient errors cover this selected atom across all 64 regions. Passing is tolerance-based, not bitwise identity.</p></div></div>']
        if not p['numerical_guard_pass']:
            parts += [f'<p class="caution">This baseline did not meet the amended guard ({esc("; ".join(p["guard_failures"]))}). No intervention was run or interpreted for this photograph. Failure remains part of the panel; it is not evidence that the photograph lacks landscape content.</p></article>']
            continue
        if p['contrasts'] is None:
            parts += ['<p class="note">Baseline is complete. Intervention measurements are not available in this rendered snapshot.</p></article>']
            continue
        data = p['interventions']; vals = [float(r['peak_coefficient_drop']) for r in data]
        domain = (min([0]+vals), max([0]+vals)); contrasts = {r['mode']: r for r in p['contrasts']}
        parts += [f'<p><b>{esc(p["summary"]["summary"])}.</b> <a href="{u}.effects.json">Raw 64-region responses, token changes, controls and contrasts</a></p><div class="operations">']
        for mode, title in [('blur', 'Blur within the area'), ('mean', 'Mean RGB replacement')]:
            rows = sorted([r for r in data if r['mode'] == mode], key=lambda r: ['peak', 'control0', 'control1', 'control2'].index(r['location']))
            con = contrasts[mode]; calc = rows[0]['peak_coefficient_drop']-float(np.mean([r['peak_coefficient_drop'] for r in rows[1:]]))
            assert math.isclose(calc, con['peak_minus_mean_control_drop'], abs_tol=1e-10)
            assert math.isclose(con['noise_floor'], max(FLOOR_MULTIPLIER*h['target_coefficient_max_error'], max(abs(r['peak_coefficient_drop']) for r in rows[1:])), rel_tol=1e-12, abs_tol=1e-15)
            assert con['exceeds_noise_floor'] == (abs(rows[0]['peak_coefficient_drop']) > con['noise_floor'])
            parts += [f'<section class="op"><h3>{title} <span class="status {"yes" if con["exceeds_noise_floor"] else "no"}">{esc(con["verdict"])}</span></h3><p class="small">Change at the stored peak coefficient. The two plots use the same numeric scale; dashed lines mark the noise floor.</p>', plot(rows, domain, con['noise_floor']),
                f'<p>Peak delta <b>{num(con["peak_delta"])}</b> ({esc(con["direction"])}) against a floor of <b>{num(con["noise_floor"])}</b> set by the {esc(con["floor_set_by"])} (3 x historical discrepancy {num(con["three_times_historical_discrepancy"])}; largest absolute control change {num(con["largest_absolute_control_delta"])}). Peak drop minus mean control drop: <b>{num(calc)}</b>' +
                (f' ({percent(calc/p0)} of the baseline coefficient)' if p0 else '')+'.</p>',
                '<div class="scroll"><table><thead><tr><th>Area altered</th><th>Peak drop</th><th>Frame max drop</th><th>Total absolute change</th><th>Outside direct support</th><th>Outside share</th></tr></thead><tbody>']
            for row in rows:
                label = 'Peak' if row['location'] == 'peak' else 'Control '+str(int(row['location'][-1])+1)
                parts.append('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in [label, num(row['peak_coefficient_drop']), num(row['frame_max_drop']), num(row['total_absolute_change']), num(row['outside_direct_support_absolute_change']), percent(row['outside_direct_support_share'])])+'</tr>')
            parts += ['</tbody></table></div><p class="small">Absolute changes sum over this atom\'s 64 coefficients. Outside share is a fraction of total absolute change, not a fraction of landscape content; inspect its absolute value when the denominator is small.</p>',
                '<details><summary>Inspect the four interventions and exact boxes</summary><div class="mini">']
            for row in rows:
                name = row['image']; img = root/name
                assert img.exists(), f'Missing declared intervention image: {img}'; inputs.append(img)
                label = 'Peak area' if row['location'] == 'peak' else 'Control '+str(int(row['location'][-1])+1)
                parts.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="{esc(label)} altered with {mode}"></a><figcaption>{label}; box {esc(row["box"])}. Directly touched pooled regions: {esc(row["directly_touched_regions"])}.</figcaption></figure>')
            parts += ['</div></details></section>']
        parts += ['</div></article>']
    parts += ['<footer><p>Original pixels are the frozen v1 crops (byte-identical, sha256-verified), from the existing caption cache with exact UID/member and production tar-route checks. The historical image-token discrepancy is unresolved and carried as a caveat on every number here.</p>',
        '<p>Geographic structure and review of visible photographic content are separate evidence. Strong local dependence can belong to landscape, equipment, weather, or another visual feature. Weak dependence can reflect redundancy or context; it does not reject landscape signal.</p>',
        f'<p>Frozen protocol SHA256: <code>{protocol_sha}</code>. Amendment SHA256: <code>{esc(results["amendment_sha256"])}</code>. v1 protocol SHA256: <code>{esc(results["v1_protocol_sha256"])}</code>. <a href="render_receipt.json">Deterministic rendering inputs</a>.</p></footer></main></body></html>']
    page = ''.join(parts)
    dest = root/'index.html'; tmp = dest.with_suffix('.tmp.html'); tmp.write_text(page); tmp.replace(dest)
    receipt = dict(renderer_sha256=sha(__file__), protocol_sha256=protocol_sha, amendment_sha256=results['amendment_sha256'],
        n_originals=12, n_guard_pass=results['baseline']['passed'], n_effect_cases=len(ran), counts=counts,
        input_sha256={str(p.relative_to(root)): sha(p) for p in sorted(set(inputs))}, output_sha256=sha(dest))
    write_json(root/'render_receipt.json', receipt)
    print(json.dumps(dict(output=str(dest), originals=12, guard_pass=results['baseline']['passed'], effect_cases=len(ran), counts=counts)))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('command', choices=['test', 'prepare', 'run', 'render'])
    a.add_argument('--out', type=Path, default=DEFAULT_OUT)
    a.add_argument('--allow-gpu', action='store_true')
    a.add_argument('--batch', type=int, default=1)
    a.add_argument('--cuda-memory-gib', type=float, default=CUDA_MEMORY_CAP_GIB)
    a.add_argument('--baseline-only', action='store_true')
    args = a.parse_args()
    if args.command == 'test':
        print(json.dumps(dict(passed=tests())))
    elif args.command == 'prepare':
        prepare(args.out)
    elif args.command == 'render':
        render(args.out)
    else:
        assert 1 <= args.batch <= 4
        run(args.out, args.allow_gpu, args.batch, args.cuda_memory_gib, args.baseline_only)


if __name__ == '__main__':
    main()
