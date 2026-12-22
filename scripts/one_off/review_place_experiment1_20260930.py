"""Small CPU-only diagnostics for an independent review; no training or production writes.

Run with the existing baukultur_vpr environment. Outputs JSON to stdout only.
"""
import copy
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'graph_pipeline/attention_lane/place_model'
OUT = ROOT / 'graph_pipeline/outputs_v2_vitl/attention_lane/place_model'
sys.path.insert(0, str(CODE))
from tests_place_model import synthetic_tensors
from patterns import PatternDictionary, relational_summary
from train import ORDERED, VocabMap, batch_tensors, sample_masks
from model import PlaceEncoder
from evaluate import sensitivity, local_retention

torch.set_num_threads(1)
torch.manual_seed(0)
T, _ = synthetic_tensors(32, seed=0)
T['rel_depth'][:] = 0
T['rel_occl'][:] = 0
T['rel_touch'][:] = 0
T['pair_attention'][:] = 0.1
S = relational_summary(T, {})
checks = {}

def delta(name, changed):
    checks[name] = float(np.max(np.abs(S - relational_summary(changed, {}))))

U = copy.deepcopy(T)
U['atom_ids_raw'][:] = 222
U['atom_act'][:] = 91
U['al_q'][:] = -12
delta('replace_all_content_summary_max_delta', U)
U = copy.deepcopy(T)
U['rel_depth'][:] = 1
delta('reverse_depth_order_summary_max_delta', U)
U = copy.deepcopy(T)
U['rel_occl'][:] = 1
delta('reverse_occlusion_summary_max_delta', U)
U = copy.deepcopy(T)
U['rel_touch'][:] = -1
delta('unsupported_vs_false_touch_summary_max_delta', U)
U = copy.deepcopy(T)
U['pair_attention'][:, [a > b for a, b in ORDERED]] = 999
delta('reverse_direction_attention_summary_max_delta', U)

vocab = VocabMap(T['atom_ids_raw'], T['e_cell'])
b = batch_tensors(T, np.arange(32), vocab, torch.device('cpu'))
mc, mp, mg, schemes = sample_masks(b, 0.3, [0.3, 0.3, 0.3, 0.1], np.random.default_rng(0))
checks['sampled_cells_position_and_geometry_jointly_masked'] = int((mp & mg).sum())
random_model = PlaceEncoder(vocab.size - 1, d=32, n_layers=1).eval()
checks['untrained_synthetic_arrangement_ratio'] = sensitivity(
    random_model, T, np.arange(32), vocab, torch.device('cpu'), np.arange(32)
)['median_ratio']

rng = np.random.default_rng(0)
W = rng.gamma(1, 1, (256, 4))
H = rng.gamma(1, 1, (4, 512))
X = W @ H
X /= X.sum(1, keepdims=True)
nmf = {}
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    for scale in (1, 100):
        d = PatternDictionary(4, seed=0, max_iter=500).fit(X[:192] * scale)
        r = d.transform(X[192:] * scale)
        nmf[str(scale)] = {'heldout_r2': float(r['reconstruction_r2']),
                          'nonzero_weights': int(np.count_nonzero(r['weights']))}
checks['known_rank4_normalized_composition_nmf_by_scale'] = nmf

# A score called depth-grid R2 should distinguish image-specific recovery from
# merely reproducing a fixed near-bottom/far-top layout.
grid = np.tile(np.linspace(0.0, 4.0, 64), (128, 1)) + rng.normal(0, 0.05, (128, 64))
constant_T = {'logd': grid, 'e_cell': np.ones((128, 64), bool),
              'band_shares': rng.random((128, 4))}
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    constant_score = local_retention(np.zeros((96, 2)), np.zeros((32, 2)),
                                    constant_T, np.arange(96), np.arange(96, 128))
checks['constant_code_fixed_layout_depth_grid_r2'] = constant_score['logd_grid']

bind = json.loads((OUT / 'exp1_biel_U8E8_20260930/binding.json').read_text())
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE.glob('*.py')}
checks['current_code_different_from_biel_binding'] = [k for k, v in bind['code'].items() if hashes.get(k) != v]

rows = [json.loads(p.read_text()) for p in (OUT / 'exp1_biel_U8E8_20260930/results').glob('*.json')]
checks['completed_biel_receipts'] = len(rows)
by_key = {(r['variant'], r['seed'], r['fold']): r for r in rows if r.get('fold') is not None}
same = []
for (variant, seed, fold), r in by_key.items():
    if variant == 'full':
        vals = [by_key[(v, seed, fold)]['tests']['recurrence']['relational']['held_out_r2']
                for v in ('full', 'composition_only', 'scrambled_train')]
        same.append(max(vals) - min(vals))
checks['recurrence_score_max_delta_full_composition_scrambled'] = max(same)

print(json.dumps({'scope': 'small synthetic diagnostics and receipt reads, CPU only',
                  'code_sha256': hashes, 'checks': checks}, indent=2))
