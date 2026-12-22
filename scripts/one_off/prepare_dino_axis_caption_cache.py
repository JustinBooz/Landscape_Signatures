#!/usr/bin/env python
"""Freeze the completed main cache, adding completed current Gemma via the existing extractor.
No reads from live caption JSONL; no changes to the shared caption stores.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'graph_pipeline'))
from explanatory_axes.cli import atomic_json, identity, output_lock, require, sha


def gemma_ready(store):
    raw = store / 'captions/arm-empty_gemma4.jsonl'
    done = store / 'captions/arm-empty_gemma4.DONE.json'
    selection = store / 'conv_selection.marker'
    if not all(p.exists() for p in (raw, done, selection)):
        return False
    if done.stat().st_mtime_ns < max(raw.stat().st_mtime_ns, selection.stat().st_mtime_ns):
        return False
    try:
        marker = json.loads(done.read_text())
        with raw.open('rb') as f:
            f.seek(max(0, raw.stat().st_size - 4096))
            footer = json.loads(f.read().splitlines()[-1])
        return (marker.get('model') == 'gemma4' and marker.get('n_captions', 0) > 0
                and footer.get('type') == 'footer' and footer.get('completed') is True)
    except (ValueError, IndexError):
        return False


def prepare(out):
    import pandas as pd
    out = Path(out)
    with output_lock(out):
        receipt = out / 'prepared.json'
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            require(identity(out / 'caption_terms_cache.parquet') == saved['product'], 'frozen caption cache changed')
            print(json.dumps(saved), flush=True)
            return
        main = REPO / 'v2_data/caption_campaign/caption_terms_cache.parquet'
        store = REPO / 'v2_data/caption_campaign/targeted/fd_atoms'
        before = identity(main)
        df = pd.read_parquet(main)
        require(identity(main) == before, 'main cache changed during read')
        sources = {'main': before}
        used = gemma_ready(store)
        if used:
            private = out / 'completed_gemma'
            (private / 'captions').mkdir(parents=True, exist_ok=True)
            raw = store / 'captions/arm-empty_gemma4.jsonl'
            done = raw.with_suffix('.DONE.json')
            raw_id, done_id = identity(raw), identity(done)
            target = private / 'captions' / raw.name
            shutil.copyfile(raw, target)
            require(identity(raw) == raw_id and identity(done) == done_id and gemma_ready(store), 'Gemma changed during freeze')
            require(sha(target) == raw_id['sha256'], 'Gemma copy mismatch')
            env = dict(os.environ, CAPTION_STORE=str(private), CUDA_VISIBLE_DEVICES='', LANDSCAPE_VARIANT='7b_v2',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            extractor = REPO / 'graph_pipeline/legc_corpus_extract.py'
            extractor_id = identity(extractor)
            subprocess.run([sys.executable, str(extractor)], cwd=extractor.parent, env=env, check=True)
            require(identity(extractor) == extractor_id, 'extractor changed during run')
            fresh = pd.read_parquet(private / 'caption_terms_cache.parquet')
            require(set(fresh.model) == {'gemma4'}, 'unexpected private caption family')
            df = pd.concat([df, fresh], ignore_index=True).drop_duplicates(['image_uid', 'model'], keep='last')
            sources.update(gemma_raw=raw_id, gemma_done=done_id, gemma_selection=identity(store/'conv_selection.marker'),
                           extractor=extractor_id, extraction=identity(private/'caption_terms_cache.provenance.json'))
        cache = out / 'caption_terms_cache.parquet'
        df.to_parquet(str(cache) + '.tmp', index=False)
        os.replace(str(cache) + '.tmp', cache)
        saved = {'product': identity(cache), 'sources': sources, 'completed_current_gemma_added': used,
                 'rows': len(df), 'unique_uids': df.image_uid.nunique(), 'by_model': df.groupby('model').size().to_dict(),
                 'policy': 'frozen at interpretation handoff; later caption arrivals require another generation'}
        atomic_json(receipt, saved)
        print(json.dumps(saved), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    prepare(p.parse_args().out)
