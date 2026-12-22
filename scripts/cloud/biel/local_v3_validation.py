"""One bounded local certification of the deployed v3 recipe, never a cloud launch.

Use through the memory-gated queue. The local cohort is drawn from the frozen
FULL bundle's train/validation rows, retaining all 64 atom coefficients. The old
30k store has 32 coefficients and a different identity namespace, so is not used.
No teacher array from the outer test is indexed. Timing is a computational probe,
not a second empirical fit or an H100 measurement.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import numpy as np
import torch

import train_v3_cloud as C
from common import save_json, sha, digest
from prepare_budget_run import DEFAULT_BUNDLE, PARENT_SHA, SOURCE

SEED = 20260930


def log(message):
    print(time.strftime('[%Y-%m-%d %H:%M:%S]'), message, flush=True)


def select_rows(tr, va, n_train=24000, n_val=6000):
    if len(tr) < n_train or len(va) < n_val or np.intersect1d(tr, va).size:
        raise ValueError('insufficient or overlapping frozen support')
    rng = np.random.default_rng(SEED)
    return (np.sort(rng.choice(tr, n_train, replace=False)),
            np.sort(rng.choice(va, n_val, replace=False)))


def load_full(out):
    out.mkdir(parents=True, exist_ok=True)
    if sha(DEFAULT_BUNDLE / 'manifest.json') != PARENT_SHA:
        raise ValueError('different recovered input generation')
    t3 = C.import_v3(SOURCE)
    T, tr, va, identity, part = t3.D3.load_full(log)
    checked_tr, checked_va = C._partition(part, T['global_index'])
    if not np.array_equal(tr, checked_tr) or not np.array_equal(va, checked_va):
        raise ValueError('different frozen partition')
    if T['atom_ids_raw'].shape != (278751, 1089, 64):
        raise ValueError('requires actual full native33/all64 inputs')
    identity = dict(identity, local_driver_sha256=sha(Path(__file__)),
                    source_code=t3.code_hashes(), adapter_sha256=sha(Path(C.__file__)),
                    input_integrity='recovered verified generation; bound manifests/targets; not a new 531GB checksum pass')
    return t3, T, tr, va, identity, part


def cohort(out, T, tr, va, identity, part):
    train, val = select_rows(tr, va)
    groups = {}
    for name, rows in (('train', train), ('val', val)):
        frame = part.iloc[rows]
        groups[name] = {'rows': len(rows)}
        for col in ('block', 'source_capture_group', 'recorded_sequence_group', 'source', 'provider'):
            if col in frame:
                groups[name][col] = {'known': int(frame[col].notna().sum()),
                                     'unique': int(frame[col].nunique())}
    rec = dict(kind='full_bundle_30k_local_certification', seed=SEED,
               train_rows_sha256=digest(train.tolist()), val_rows_sha256=digest(val.tolist()),
               global_index_sha256=hashlib.sha256(np.ascontiguousarray(T['global_index']).tobytes()).hexdigest(), groups=groups,
               grid=33, atom_coefficients=64, original_outer_test='untouched',
               sampling='uniform rows within each frozen split; computational pilot, no population representativeness claim')
    old = out / 'cohort.json'
    if old.exists() and json.loads(old.read_text()) != rec:
        raise ValueError('changed local cohort')
    save_json(old, rec)
    np.save(out / 'train_rows.npy', train)
    np.save(out / 'val_rows.npy', val)
    return train, val, dict(identity, local_cohort=rec)


def fit(out):
    t3, T, tr, va, identity, part = load_full(out)
    tr, va, identity = cohort(out, T, tr, va, identity, part)
    save_json(out / 'local_scope.json', dict(status='running', stage='fit',
              cuda_device=torch.cuda.get_device_name(), recipe=t3.CFG, identity=identity,
              deadline_utc='2026-10-13T16:34:29Z', paid_launch_authorized=False))
    result = C.fit(T, tr, va, deepcopy(t3.CFG), SOURCE, out / 'fit', identity,
                   device='cuda', workers=6, depth=8, checkpoint_seconds=120, log=log)
    return 75 if result is None else 0


def evaluate(out, untrained=False):
    t3, T, tr, va, identity, part = load_full(out)
    tr, va, identity = cohort(out, T, tr, va, identity, part)
    import evaluate3 as E
    run = out / 'fit'
    ck = torch.load(run / 'full_model.pt', map_location='cpu', weights_only=False)
    if any(ck['identity'].get(k) != value for k, value in identity.items()):
        raise ValueError('evaluation data/code identity differs from fitted source')
    vocab = t3.TR.VocabMap(np.asarray(ck['vocab_atoms'])[None, :], np.ones(1, bool))
    device = torch.device('cuda')
    torch.manual_seed(ck['cfg']['seed'])
    model = t3.build_model(vocab.size - 1, ck['cfg'], device)
    if not untrained:
        model.load_state_dict(ck['state'])
    model.eval()
    rng = np.random.default_rng(0)
    ptr = rng.choice(tr, 1600, replace=False)
    pva = rng.choice(va, 800, replace=False)
    started = time.monotonic()
    Rtr, ytr_raw = E.collect(model, T, ptr, vocab, device, rng)
    Rva, yva_raw = E.collect(model, T, pva, vocab, device, rng)
    freq = np.bincount(ytr_raw[ytr_raw >= 0], minlength=32768)
    keep = np.argsort(-freq)[:256]
    remap = np.full(32769, 256); remap[keep] = np.arange(256)
    ytr = remap[np.where(ytr_raw >= 0, ytr_raw, 32768)]
    yva = remap[np.where(yva_raw >= 0, yva_raw, 32768)]
    probes = {}
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    for stage in Rtr:
        mu, sd = Rtr[stage].mean(0), Rtr[stage].std(0) + 1e-6
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            lg = E.LogisticRegression(C=1.0, max_iter=200, class_weight='balanced').fit((Rtr[stage]-mu)/sd, ytr)
        pred = lg.predict((Rva[stage]-mu)/sd)
        probes[stage] = dict(dim=int(Rtr[stage].shape[1]),
            balanced_accuracy=float(E.balanced_accuracy_score(yva, pred)),
            converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught))
        log(f'{stage}: {probes[stage]}')
    ret = E.retention(model, T, pva, vocab, device)
    rea = E.reassignment(model, T, pva, vocab, device, seed=0)
    # Test whether the decoder uses the matching scene, rather than position alone.
    # Rotate scene codes within each batch; content/geometry and positions stay put.
    paired = []
    with torch.no_grad():
        for start in range(0, len(pva), 16):
            ii = np.sort(pva[start:start+16])
            b = t3.D3.to_device(t3.D3.batch_numpy(T, ii, vocab), device)
            z = model(b)['scene']
            result = {'rows': ii.tolist()}
            for name, scene in (('matched', z), ('reassigned', z.roll(1, 0))):
                h = model.decode_scene(scene, b['cell_index'], b['pos'])
                cs = torch.nn.functional.cosine_similarity(model.sd_aligned(h), b['aligned'], dim=-1)
                pd = model.sd_geometry(h)[..., 0]
                ld = b['logd']; ok = b['e_cell'] & torch.isfinite(ld) & (b['tier'] <= 1)
                err = torch.where(ok, (pd-torch.nan_to_num(ld)).square(), torch.zeros_like(ld))
                e = b['e_cell']
                result[name] = dict(aligned_cosine=((cs*e).sum(1)/e.sum(1).clamp_min(1)).cpu().tolist(),
                    depth_mse=(err.sum(1)/ok.sum(1).clamp_min(1)).cpu().tolist(),
                    valid_depth_cells=ok.sum(1).cpu().tolist())
            paired.append(result)
    rec = dict(recipe=ck['recipe'], binding=ck['binding'], identity=identity,
        split='inner validation only', atom_identity=probes, scene_retention=ret,
        content_reassignment=rea, scene_correspondence=paired, untrained_control=untrained,
        seconds=time.monotonic()-started, human_validation='not_run')
    save_json(out / ('readouts_untrained.json' if untrained else 'readouts.json'), rec)
    log(f'readouts complete: {ret}; reassignment {rea}')


def timing(out, batches=120):
    t3, T, tr, va, identity, part = load_full(out)
    cfg = deepcopy(t3.CFG)
    # Exact adapter fits the vocabulary on ALL production training rows, on CPU.
    vocab = C.fit(T, tr, va, cfg, SOURCE, out / 'vocabulary', identity,
                  device='cpu', workers=6, depth=8, prepare_only=True, log=log)
    device = torch.device('cuda')
    torch.manual_seed(cfg['seed'])
    model = t3.build_model(vocab.size-1, cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(cfg['seed']); vrng = np.random.default_rng(cfg['seed']+7919)
    probs = np.array(cfg['scheme_probs']) / sum(cfg['scheme_probs'])
    pf = C.ThreadPrefetcher(T, vocab, workers=6, depth=8, data3=t3.D3)
    timings = {}
    try:
        for phase, rows in (('train', rng.permutation(tr)), ('val', va.copy())):
            training = phase == 'train'; model.train(training)
            ids = [np.sort(rows[s:s+cfg['batch']]) for s in range(0, (batches+20)*cfg['batch'], cfg['batch'])]
            elapsed = []; count = 0
            torch.cuda.synchronize(); started = time.monotonic()
            for k, bn in enumerate(pf.batches(ids)):
                b = t3.D3.to_device(bn, device); b['use_attention'] = cfg['use_attention']
                mc, mp, mg, _ = t3.TR.sample_masks(b, cfg['mask_rate'], probs, rng if training else vrng)
                with torch.set_grad_enabled(training):
                    L = t3.losses3(model, model(b, mc, mp, mg), b, mc, mp, mg,
                        t3.batch_gen(cfg['seed'], 0, k, not training), cfg['preserve_cells'], cfg['local_content_cells'], cfg['scene_queries'])
                    loss = sum(cfg['loss_weights'].get(name, 1.)*v for name, v in L.items())
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite full-vocabulary timing loss')
                    if training:
                        opt.zero_grad(); loss.backward(); C.clip_isolated(model); opt.step()
                torch.cuda.synchronize(); now = time.monotonic()
                if k >= 20:
                    elapsed.append(now-started); count += len(bn['rows'])
                started = now
            timings[phase] = dict(rows=count, seconds=sum(elapsed), rows_per_second=count/sum(elapsed),
                                 batch_seconds_quantiles=np.quantile(elapsed,[.1,.5,.9]).tolist())
            log(f'timing {phase}: {timings[phase]}')
        timings.update(identity=identity, cfg=cfg, vocab_size=vocab.size-1,
                       device=torch.cuda.get_device_name(), peak_card_gb=torch.cuda.max_memory_allocated()/1e9,
                       local_full_epoch_seconds=len(tr)/timings['train']['rows_per_second']+len(va)/timings['val']['rows_per_second'],
                       checkpoint_overhead='obtain from actual certification fit wall time',
                       purpose='full vocabulary/native33/all64 compute and I/O; not empirical validation or H100 measurement')
        save_json(out / 'timing.json', timings)
    finally:
        pf.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['fit','evaluate','timing'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--untrained', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    try:
        if args.stage == 'fit':
            return fit(args.out)
        if args.stage == 'evaluate':
            evaluate(args.out, args.untrained)
        else:
            timing(args.out)
        return 0
    except Exception as exc:
        save_json(args.out/'failure.json', dict(stage=args.stage, error=repr(exc), time_unix=time.time()))
        raise


if __name__ == '__main__':
    sys.exit(main())
