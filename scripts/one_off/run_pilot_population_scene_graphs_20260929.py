#!/usr/bin/env python3
"""Scoped scene-graph extraction of the 1,000 paired-pilot photographs with the corrected production instrument
(user authorization 2026-09-29 ~01:15, remote control: "GPU re-extraction"; registration Amendment 2 of
v2/attention_downstream_registration_20260928.md). Bounded to the existing pilot rows; no corpus launch, no redraw.

Population: the pilot sample (1,000 rows, 125 per source, U 0-8, E >= 8; ledger U8E8 admits all 1,000; U4E8 admits 648,
recorded per row as the primary analysis subset). Scope kind 'gallery' so the verifier checks exactly these identities.
Stages (resumable): prepare -> extract (GPU) -> reference -> words -> assemble -> verify -> downstream (CPU, separate unit).
"""
import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline/attention_lane'), str(ROOT / 'scripts/one_off')]
import scene_graph_pass as SP
from scene_graph_contract import sha_file, code_hashes, SCHEMA
PILOT = ROOT / 'graph_pipeline/outputs_v2_vitl/attention_lane/pilot_paired_20260927'
OUT = SP.CAMP / 'pilot_population_U8E8_20260929'
RULE = 'U8E8'


def state(out, stage, **kw): SP.save_json(out / 'run_status.json', dict(stage=stage, at=time.strftime('%Y-%m-%dT%H:%M:%S'), **kw))


def prepare(out):
    sample = pd.read_parquet(PILOT / 'sample.parquet'); assert len(sample) == 1000 and sample.global_index.nunique() == 1000
    led = pd.read_parquet(SP.CAMP / f'ledger_{RULE}.parquet', filters=[('global_index', 'in', sample.global_index.tolist())])
    led4 = pd.read_parquet(SP.CAMP / 'ledger_U4E8.parquet', filters=[('global_index', 'in', sample.global_index.tolist())])[['global_index', 'eligible']].rename(columns={'eligible': 'eligible_U4E8'})
    cand = sample[['global_index', 'image_uid', 'half', 'fragmented', 'mixed', 'components']].merge(led, on=['global_index', 'image_uid'], how='left', validate='one_to_one').merge(led4, on='global_index', how='left', validate='one_to_one')
    assert cand.eligible.notna().all() and int(cand.eligible.sum()) == 1000 and int(cand.eligible_U4E8.sum()) == 648
    cand['eligibility_reason'] = np.where(cand.eligible_U4E8, 'eligible under U4E8 (primary subset)', 'U 5-8: sensitivity subset only')
    cand['direction'] = -1; cand['target_percentile'] = -1; cand['label'] = 'pilot'; cand['in_domain'] = cand.in_domain.astype(bool)
    selected = sorted(cand.global_index.astype(int))
    scope = dict(kind='gallery', rule=RULE, global_indices=selected, source=str(PILOT / 'sample.parquet'), source_sha256=sha_file(PILOT / 'sample.parquet'),
                 selection='all 1,000 rows of the paired input pilot sample (stratified by source, U, E, mask topology; drawn 2026-09-27)',
                 candidate_count=1000, excluded_count=0, primary_subset='U4E8-eligible rows (648)',
                 scientific_scope='bounded validation population for the decisive downstream test; not a corpus launch or a discovery sample cap')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'scope.json').exists() and json.loads((out / 'scope.json').read_text()) != scope: raise ValueError('scope changed; use a new root')
    SP.save_json(out / 'scope.json', scope); cand.to_parquet(out / 'candidates.parquet', index=False)
    SP.save_json(out / 'selection_receipt.json', dict(complete=True, source_sha256=scope['source_sha256'], candidates_sha256=sha_file(out / 'candidates.parquet'), selected=1000, excluded=0,
                                                     primary_U4E8=648, reasons=cand.eligibility_reason.value_counts().to_dict(), sources=cand.source.value_counts().to_dict()))
    print(json.dumps(json.loads((out / 'selection_receipt.json').read_text())), flush=True); return cand


def run(out):
    cand = prepare(out); state(out, 'extracting', complete=False)
    import torch
    assert os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and torch.cuda.is_available()
    CP, X, tower, moge, DR = SP.load_models(torch); W, A = SP.overlap_matrix(); archive = SP.AtomArchive()
    stems = sorted({s.removesuffix('.pt') for s in cand.embedding_file})
    for i, stem in enumerate(stems):
        result = SP.extract_shard(stem, RULE, out, tower, CP, X, W, A, archive, torch, moge, DR)
        print(f'extract {i + 1}/{len(stems)} {stem}: {result}', flush=True); state(out, 'extracting', complete=False, shards_done=i + 1, shards_expected=len(stems))
    del tower, moge, archive; gc.collect(); torch.cuda.empty_cache()
    import scene_graph_words as SW
    state(out, 'reference', complete=False); SW.reference(out)
    state(out, 'words', complete=False); SW.words(out, '0:1000000')
    import scene_graph_assemble as SA
    state(out, 'assembling', complete=False); SA.assemble(out, RULE, '0:1000000')
    from scene_graph_verify import verify
    state(out, 'verifying', complete=False)
    if not verify(out, RULE, scope='gallery'): raise RuntimeError('pilot-population schema/coverage verification failed')
    state(out, 'complete', complete=True, images_analyzed=1000, images_excluded=0, layers=4, verification_sha256=sha_file(out / 'verify_complete.json'))
    print('PILOT POPULATION EXTRACTION COMPLETE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['prepare', 'run']); p.add_argument('--root', type=Path, default=OUT); a = p.parse_args()
    try: {'prepare': prepare, 'run': run}[a.mode](a.root)
    except Exception as e:
        if a.root.exists(): state(a.root, 'failed', complete=False, error=f'{type(e).__name__}: {e}')
        raise
