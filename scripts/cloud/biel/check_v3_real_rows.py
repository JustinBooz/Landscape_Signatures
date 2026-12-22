"""Two original TRAIN rows, native33/full vocabulary: finite forward/backward.

Engineering only, no optimizer step, validation/test outcomes or fitted model.
Invoke through the memory gate. Keeps all 64 coefficients, existing masks and
existing unaligned part targets. Does not claim full source checksum rereading.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from common import save_json, sha
from tensor_store import load_tensors
from prepare_budget_run import DEFAULT_BUNDLE, TARGETS, SOURCE, PARENT_SHA, recipe
from train_v3_cloud import import_v3, clip_isolated


def check(out):
    started = time.monotonic()
    if sha(DEFAULT_BUNDLE / 'manifest.json') != PARENT_SHA:
        raise ValueError('changed recovered input generation')
    trainer = import_v3(SOURCE)
    cfg = recipe(None)
    if cfg != trainer.CFG:
        raise ValueError('prepared recipe differs from adopted v3')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    T = load_tensors(DEFAULT_BUNDLE)
    part = pd.read_parquet(DEFAULT_BUNDLE / 'metadata/partition.parquet', columns=['global_index', 'split'])
    if not np.array_equal(part.global_index.to_numpy(), T['global_index']):
        raise ValueError('partition identities differ')
    if not np.array_equal(np.load(TARGETS / 'global_index.npy'), T['global_index']):
        raise ValueError('part targets misaligned')
    rec = json.loads((TARGETS / 'targets.json').read_text())
    if rec['source']['teacher_index_sha256'] != sha(DEFAULT_BUNDLE / 'teacher_index.json'):
        raise ValueError('different part-target source')
    for name in ('part_raw_q', 'part_raw_s', 'part_raw_ok'):
        T[name] = np.load(TARGETS / (name + '.npy'), mmap_mode='r')
    ii = np.flatnonzero(part.split.to_numpy() == 'train')[:2]
    trainer.M.set_grid(33)
    # All possible dictionary identities for an UNTRAINED shape check, not a
    # learned vocabulary fitted on held-out observations.
    vocab = trainer.TR.VocabMap(np.arange(32768)[None, :], np.ones(1, bool))
    b = trainer.D3.to_device(trainer.D3.batch_numpy(T, ii, vocab), torch.device('cpu'))
    b['use_attention'] = True
    assert b['atom_ids'].shape == (2, 1089, 64)
    model = trainer.build_model(vocab.size - 1, cfg, torch.device('cpu'))
    mc, mp, mg, _ = trainer.TR.sample_masks(b, cfg['mask_rate'], np.array(cfg['scheme_probs']), np.random.default_rng(cfg['seed']))
    pred = model(b, mc, mp, mg)
    losses = trainer.losses3(model, pred, b, mc, mp, mg, trainer.batch_gen(cfg['seed'], 0, 0, False),
                            cfg['preserve_cells'], cfg['local_content_cells'], cfg['scene_queries'])
    total = sum(losses.values())
    if not torch.isfinite(total):
        raise ValueError('nonfinite native33 loss')
    total.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError('nonfinite native33 gradient')
    clip_isolated(model)
    save_json(out, dict(status='passed', kind='two_train_rows_native33_full_vocabulary_cpu',
              global_index=[int(x) for x in np.asarray(T['global_index'])[ii]],
              input_manifest_sha256=PARENT_SHA, targets_receipt_sha256=sha(TARGETS / 'targets.json'),
              source_sha256=trainer.code_hashes(), config=cfg, scene_shape=list(pred['scene'].shape),
              coefficients_per_patch=64, loss_terms=sorted(losses), finite_loss_and_gradients=True,
              seconds=time.monotonic() - started, optimizer_steps=0,
              empirical_validation='not_run', human_validation='not_run'))
    print('native33 two-training-row forward/backward: PASS', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    check(p.parse_args().out)
