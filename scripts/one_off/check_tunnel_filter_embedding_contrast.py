#!/usr/bin/env python3
"""Held-out source-stratified caption contrasts before/after tunnel exclusion."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer'
CAP = GP / 'outputs_v2_vitl_iso/caption_payload_correction_20260924'
NEW = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
SPEC = ROOT / 'v2/tunnel_filter_embedding_contrast_20260924.md'
OUT = NEW / 'heldout_embedding_contrast'
N, D = 16576564, 1024
MOTIFS = ['tunnel', 'forest', 'tree', 'rock', 'building', 'field', 'water', 'fog', 'night', 'cloud', 'snow']
PAT = {k: re.compile(r'(?<![a-z])' + k + r's?(?![a-z])', re.I) for k in MOTIFS}
ARMS = {
    'full': GP / 'outputs_v2_vitl_rec',
    'old_primary': GP / 'outputs_v2_vitl_iso',
    'new_primary': NEW,
    'new_landscape_only': NEW,
}
PATHS = {
    'full': ARMS['full'] / 'embeddings_normed.mmap',
    'old_primary': ARMS['old_primary'] / 'embeddings_normed.mmap',
    'new_primary': NEW / 'iso_embeddings_normed.mmap',
    'new_landscape_only': NEW / 'lo_embeddings_normed.mmap',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def ident(path):
    s = path.stat()
    return dict(path=str(path.resolve()), bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def contrast(x, y, w):
    p = y.astype(bool)
    assert p.any() and (~p).any() and np.all(np.isfinite(w)) and (w > 0).all()
    return np.average(x[p], axis=0, weights=w[p]) - np.average(x[~p], axis=0, weights=w[~p])


def battery():
    x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    y = np.array([1, 1, 0, 0])
    assert np.allclose(contrast(x, y, np.ones(4)), [1., -1.])
    assert np.allclose(contrast(x, y, np.array([2., 1., 3., 1.])), [1., -1.])
    assert PAT['tunnel'].search('alpine tunnels') and not PAT['tunnel'].search('tunneling')
    return dict(weighted_mean_difference='pass', whole_word_motif='pass')


def load_vectors(rows):
    order = np.argsort(rows)
    undo = np.argsort(order)
    result, identities = {}, {}
    for arm, path in PATHS.items():
        before = ident(path)
        assert before['bytes'] == N * D * 2, (arm, before['bytes'])
        mm = np.memmap(path, mode='r', dtype=np.float16, shape=(N, D))
        result[arm] = np.asarray(mm[rows[order]], np.float32)[undo]
        assert ident(path) == before
        identities[arm] = before
    return result, identities


def main():
    checks = battery()
    prior = {k: p / 'reconstruction/complete.json' for k, p in ARMS.items() if k in ['full', 'old_primary']}
    for p in prior.values():
        assert json.loads(p.read_text())['complete']
    new_receipt = NEW / 'complete.json'
    nr = json.loads(new_receipt.read_text())
    assert nr['complete'] and nr['rows'] == N and nr['parts'] == 2028 and nr['sampled_exact'] == 257
    er = json.loads((BASE / 'complete.json').read_text())
    assert er['complete'] and sha(BASE / 'panel_scores.parquet') == er['products']['panel_scores.parquet']
    cr = json.loads((CAP / 'complete.json').read_text())
    cap_path = CAP / 'caption_terms_cache.parquet'
    assert sha(cap_path) == cr['product_sha256']
    panel = pd.read_parquet(BASE / 'panel_scores.parquet')
    assert len(panel) == 20146 and panel.image_uid.is_unique and panel.global_index.is_unique
    assert panel.global_index.between(0, N-1).all()
    captions = pd.read_parquet(cap_path)
    assert not captions.duplicated(['image_uid', 'model']).any()
    rows = panel.global_index.to_numpy(np.int64)
    vectors, identities = load_vectors(rows)
    valid = np.logical_and.reduce([
        np.isfinite(v).all(axis=1) & (np.linalg.norm(v, axis=1) > 0) for v in vectors.values()
    ])
    assert valid.sum() > 0
    panel = panel.loc[valid].reset_index(drop=True)
    vectors = {k: v[valid] for k, v in vectors.items()}
    assert np.allclose(np.linalg.norm(vectors['new_primary'], axis=1), 1, atol=0.002)
    records = []
    for model, cm in captions.groupby('model'):
        cm = cm[cm.image_uid.isin(panel.image_uid)].set_index('image_uid')
        available = panel.image_uid.isin(cm.index)
        sub = panel.loc[available]
        ix = np.flatnonzero(available)
        term_lists = cm.loc[sub.image_uid, 'terms'].tolist()
        nonempty = np.array([len(t) > 0 for t in term_lists])
        sub = sub.iloc[np.flatnonzero(nonempty)]
        ix = ix[nonempty]
        term_lists = [t for t, ok in zip(term_lists, nonempty) if ok]
        ys = {m: np.array([any(PAT[m].search(str(t)) for t in terms) for terms in term_lists]) for m in MOTIFS}
        for source, local in sub.groupby('source').indices.items():
            w = sub.iloc[local].scene_weight.to_numpy(float)
            for motif in MOTIFS:
                y = ys[motif][local]
                pos = int(y.sum()); neg = len(y) - pos
                if min(pos, neg) < 30:
                    continue
                delta = {a: contrast(x[ix[local]], y, w) for a, x in vectors.items()}
                norm = {a: float(np.linalg.norm(d)) for a, d in delta.items()}
                old, new = delta['old_primary'], delta['new_primary']
                cosine = float(np.dot(old, new) / (norm['old_primary'] * norm['new_primary'])) if norm['old_primary'] and norm['new_primary'] else np.nan
                records.append(dict(model=model, source=source, motif=motif, n=len(y), positive=pos, negative=neg,
                    norm_full=norm['full'], norm_old_primary=norm['old_primary'],
                    norm_new_primary=norm['new_primary'], norm_new_landscape_only=norm['new_landscape_only'],
                    ratio_new_old=norm['new_primary']/norm['old_primary'] if norm['old_primary'] else np.nan,
                    cosine_old_new=cosine))
    result = pd.DataFrame(records).sort_values(['model', 'source', 'motif']).reset_index(drop=True)
    assert len(result) > 0 and ((result.positive >= 30) & (result.negative >= 30)).all()
    required = {(m, s, 'tunnel') for m in ['gemma4', 'molmo2', 'qwen35']
                for s in ['apple', 'google', 'mapillary_sequence']}
    actual = set(zip(result.model, result.source, result.motif))
    assert required <= actual, 'External tunnel challenge lacks required model/source cells'
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUT / 'contrasts.parquet', index=False)
    receipt = dict(complete=True, checks=checks, panel_rows=20146, jointly_observed=int(valid.sum()), cells=len(result),
        products={'contrasts.parquet': sha(OUT / 'contrasts.parquet')}, vector_identities=identities,
        inputs={str(p): sha(p) for p in [*prior.values(), new_receipt, BASE / 'complete.json', BASE / 'panel_scores.parquet',
            CAP / 'complete.json', cap_path, SPEC, Path(__file__)]},
        scope='Held-out source-specific caption contrast on normalized ViT-L vectors; descriptive, not a landscape classifier.')
    tmp = OUT / 'complete.tmp.json'
    tmp.write_text(json.dumps(receipt, indent=2) + '\n')
    tmp.replace(OUT / 'complete.json')
    print(result[result.motif.isin(['tunnel', 'forest', 'rock', 'field'])][['model', 'source', 'motif', 'positive', 'ratio_new_old']].to_string(index=False))


if __name__ == '__main__':
    main()
