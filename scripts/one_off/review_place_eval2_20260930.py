#!/usr/bin/env python3
"""Small independent CPU diagnostics of eval2; never trains or changes its outputs."""
import ast
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "graph_pipeline/attention_lane/place_model"
sys.path.insert(0, str(MODEL))
from tests_place_model import synthetic_tensors
from eval2 import depth as DP, relations as RL


def main():
    torch.set_num_threads(1)
    paths = sorted((MODEL / "eval2").glob("*.py"))
    paths += [ROOT / "scripts/corpus_expansion/biel_acquisition/ledger.py",
              ROOT / "v2/biel_fullres_contract_20260930.md",
              ROOT / "v2/biel_retrieval_evaluation_contract_20260930.md"]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths}

    # Reorder only records: each token's measured position travels with it.
    T, _ = synthetic_tensors(8, seed=2)
    idx = np.arange(8)
    F = RL.part_features(T, idx)
    R = RL.directed_table(T, idx)
    U = RL.reorder_tokens(T, idx, np.random.default_rng(1).permutation(64))
    G = RL.part_features(U, idx)
    S = RL.directed_table(U, idx)
    centroid_error = float(np.max(np.abs(F['centroid'] - G['centroid'])))
    pair_geometry_error = float(np.max(np.abs(
        RL.pair_feature_sets(F, R)['geometry'] - RL.pair_feature_sets(G, S)['geometry'])))
    canonical_equal = all(RL.canonical_key(F, R, i) == RL.canonical_key(G, S, i)
                          for i in idx)

    # Same withheld predictions; change only predictions at visible cells.
    y = np.tile(np.linspace(1.0, 4.0, 64), (4, 1))
    D = dict(logd=y, e_cell=np.ones_like(y, dtype=bool), tier=np.zeros_like(y, dtype=int))
    masked = np.zeros_like(y, dtype=bool)
    masked[:, :19] = True
    p = y + masked.astype(float)
    q = p + 4.0 * (~masked)
    a = DP.score_depth_predictions(p, D, np.arange(4), np.zeros(64))
    b = DP.score_depth_predictions(q, D, np.arange(4), np.zeros(64))

    # Positive directed-label example, absent from the inherited synthetic fixture.
    upper = RL.K_ORDERED[(0, 1)]
    lower = RL.K_ORDERED[(1, 0)]
    V = {k: v.copy() for k, v in T.items()}
    V['rel_depth'][0, upper] = 0
    V['rel_occl'][0, upper] = 0
    V['rel_touch'][0, upper] = 1
    V['pair_attention'][0, upper] = 0.2
    V['pair_attention'][0, lower] = 0.7
    Q = RL.directed_table(V, idx)
    directed_ok = bool(Q['depth'][0, lower] == 1 and Q['occlusion'][0, lower] == 1
                       and Q['touch'][0, lower] == 1
                       and np.isclose(Q['attention'][0, upper], 0.2)
                       and np.isclose(Q['attention'][0, lower], 0.7))

    # Execute just the existing consolidation function against two tiny local fixtures.
    # Do not import the harvester or touch its live output directory or network stages.
    ledger_path = ROOT / "scripts/corpus_expansion/biel_acquisition/ledger.py"
    tree = ast.parse(ledger_path.read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'stage_consolidate')
    with tempfile.TemporaryDirectory(prefix='eval2-review-') as tmp:
        tmpdir = Path(tmp)
        common = dict(source_id='123', captured_at='2025-01-01', sequence_id=None,
                      is_pano=False, notes='synthetic review fixture')
        pd.DataFrame([dict(common, source='mapillary', status='held')]).to_parquet(tmpdir / 'held.parquet')
        pd.DataFrame([dict(common, source='flickr', status='candidate')]).to_parquet(tmpdir / 'flickr.parquet')
        env = dict(pd=pd, np=np, OUT=tmpdir, VERSION='isolated-review',
                   TERMS_NOTE={}, NOT_HARVESTABLE={}, json=json, time=__import__('time'),
                   log=lambda message: None, save_json=lambda path, value: None)
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(ledger_path), 'exec'), env)
        ledger = env['stage_consolidate']({'scope': 'synthetic'})
        flickr_status = str(ledger.loc[ledger.source == 'flickr', 'status'].iloc[0])

    run = ROOT / "graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_U8E8_20260930"
    audit_path = run / "main/partition_audit.json"
    audit = json.loads(audit_path.read_text())
    result = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(),
        scope="Independent CPU diagnostics, eight synthetic scenes; no training, downloads or upstream writes.",
        source_sha256=hashes,
        token_record_reordering=dict(
            current_canonical_test_passes=canonical_equal,
            centroid_max_abs_change=centroid_error,
            pair_geometry_max_abs_change=pair_geometry_error,
            correct_invariance_requirement_passes=centroid_error < 1e-6),
        withheld_depth_scoring=dict(
            withheld_cells_per_image=19,
            current_scored_cells_per_image=a['n_valid'].tolist(),
            current_mae_visible_correct=float(a['mae_metric'].mean()),
            current_mae_visible_perturbed=float(b['mae_metric'].mean()),
            actual_withheld_mae_a=float(np.abs(p-y)[masked].mean()),
            actual_withheld_mae_b=float(np.abs(q-y)[masked].mean()),
            visible_predictions_leave_withheld_score_unchanged=bool(np.allclose(a['mae_metric'], b['mae_metric']))),
        directed_relation_known_answer_passes=directed_ok,
        acquisition_identity=dict(held_identity=['mapillary', '123'],
                                  candidate_identity=['flickr', '123'],
                                  observed_candidate_status=flickr_status,
                                  provider_namespace_preserved=flickr_status == 'candidate'),
        inherited_relation_fixture_support={k: int((T[k] >= 0).sum())
                                            for k in ('rel_depth', 'rel_occl', 'rel_touch')},
        real_partition_audit_path=str(audit_path.relative_to(ROOT)),
        real_partition_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        real_partition_audit=audit,
        note="False requirements are reproduced defects, not validation of the real model. Mask scoring can be corrected separately from training; a changed split requires fresh fitting.")
    out = ROOT / "v2/place_eval2_revision_review_diagnostics_20260930.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('source_sha256', 'real_partition_audit')}, indent=2))


if __name__ == '__main__':
    main()
