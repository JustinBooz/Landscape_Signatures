#!/usr/bin/env python3
"""Rank unflagged tunnel-associated atoms on Google; corroborate elsewhere."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
O7 = GP / 'outputs_v2_7b'
BASE = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples'
EXT = BASE / 'external_motif_transfer'
CAP = GP / 'outputs_v2_vitl_iso/caption_payload_correction_20260924'
INDEX = O7 / 'landscape_signal_index_20260923'
POOL = O7 / 'landscape_content_separation_20260923/pooled_region_responses/parts'
SPEC = ROOT / 'v2/tunnel_residual_atom_audit_20260924.md'
OUT = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/residual_tunnel_atom_audit'
M = 32768
PAT = re.compile(r'(?<![a-z])tunnels?(?![a-z])', re.I)
GROUPS = [
    ('google_qwen35', 'google', 'qwen35'),
    ('apple_gemma4', 'apple', 'gemma4'),
    ('apple_molmo2', 'apple', 'molmo2'),
    ('mapseq_gemma4', 'mapillary_sequence', 'gemma4'),
    ('mapseq_molmo2', 'mapillary_sequence', 'molmo2'),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def battery():
    x = sp.csr_matrix([[2., 0., 0.], [0., 2., 0.], [0., 0., 1.], [1., 0., 1.]])
    x = sp.diags(1 / np.asarray(x.sum(1)).ravel()) @ x
    y = np.asarray(x.T @ np.array([.5, .5, 0., 0.])).ravel() - np.asarray(x.T @ np.array([0., 0., .5, .5])).ravel()
    assert np.allclose(y, [.25, .5, -.75])
    assert PAT.search('modern tunnels') and not PAT.search('tunneling')
    return dict(sparse_weighted_mass_contrast='pass', whole_word_tunnel='pass')


def main():
    checks = battery()
    er = json.loads((EXT / 'complete.json').read_text())
    assert er['complete'] and er['panel_rows'] == er['defined'] == 20146
    pp = EXT / 'panel_scores.parquet'
    assert sha(pp) == er['products']['panel_scores.parquet']
    panel = pd.read_parquet(pp, columns=['image_uid', 'global_index', 'source', 'scene_weight', 'response_defined'])
    assert len(panel) == 20146 and panel.image_uid.is_unique and panel.global_index.is_unique and panel.response_defined.all()
    cap_path = CAP / 'caption_terms_cache.parquet'
    cr = json.loads((CAP / 'complete.json').read_text())
    assert sha(cap_path) == cr['product_sha256']
    cap = pd.read_parquet(cap_path, columns=['image_uid', 'model', 'terms'])
    assert not cap.duplicated(['image_uid', 'model']).any()
    weights = {}
    support = {}
    for name, source, model in GROUPS:
        cm = cap[(cap.model == model) & cap.image_uid.isin(panel.image_uid)].set_index('image_uid')
        sel = (panel.source == source) & panel.image_uid.isin(cm.index)
        ix = np.flatnonzero(sel)
        ts = cm.loc[panel.image_uid.iloc[ix], 'terms'].tolist()
        nonempty = np.array([len(t) > 0 for t in ts])
        ix = ix[nonempty]
        ts = [t for t, ok in zip(ts, nonempty) if ok]
        y = np.array([any(PAT.search(str(t)) for t in terms) for terms in ts])
        pos, neg = int(y.sum()), int((~y).sum())
        assert pos >= 30 and neg >= 30, (name, pos, neg)
        w = panel.scene_weight.iloc[ix].to_numpy(float)
        assert np.isfinite(w).all() and (w > 0).all()
        wp = np.zeros(len(panel), np.float64)
        wn = np.zeros(len(panel), np.float64)
        wp[ix[y]] = w[y] / w[y].sum()
        wn[ix[~y]] = w[~y] / w[~y].sum()
        weights[name] = (wp, wn)
        support[name] = dict(source=source, model=model, positive=pos, negative=neg)
    inv = json.loads((INDEX / 'inventory.json').read_text())
    shard_stem = {int(row['shard']): row['stem'] for row in inv}
    g = panel.global_index.to_numpy(np.int64)
    shard = np.load(INDEX / 'native_shard.npy', mmap_mode='r')[g]
    local = np.load(INDEX / 'native_local.npy', mmap_mode='r')[g]
    external_parts = {int(row['shard']): row for row in er['source_parts']}
    assert set(np.unique(shard)) == set(external_parts)
    accum = {name: [np.zeros(M, np.float64), np.zeros(M, np.float64)] for name in weights}
    seen = np.zeros(len(panel), bool)
    used = []
    for sid in np.unique(shard):
        sel = np.flatnonzero(shard == sid)
        stem = shard_stem[int(sid)]
        assert external_parts[int(sid)]['stem'] == stem
        p = POOL / f'{stem}.means.npz'
        rp = POOL / f'{stem}.done.json'
        h = sha(p)
        assert h == external_parts[int(sid)]['source_sha256'] == json.loads(rp.read_text())['output']['sha256']
        with np.load(p, allow_pickle=False) as z:
            gi = z['global_index']
            assert np.array_equal(gi[local[sel]], g[sel])
            assert z['response_observed'][local[sel]].all()
            x = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=(len(gi), M))[local[sel]]
        total = np.asarray(x.sum(1)).ravel()
        assert np.isfinite(total).all() and (total > 0).all()
        x = sp.diags(1 / total) @ x
        for name, (wp, wn) in weights.items():
            if np.any(wp[sel]):
                accum[name][0] += np.asarray(x.T @ wp[sel]).ravel()
            if np.any(wn[sel]):
                accum[name][1] += np.asarray(x.T @ wn[sel]).ravel()
        assert not seen[sel].any()
        seen[sel] = True
        used.append(dict(shard=int(sid), stem=stem, rows=len(sel), source_sha256=h))
    assert seen.all() and len(used) == 682
    flags = pd.read_parquet(BASE / 'atoms.parquet').sort_values('atom')
    other = pd.read_parquet(BASE / 'nuisance_motif_candidates/atoms.parquet').sort_values('atom')
    assert np.array_equal(flags.atom, np.arange(M)) and np.array_equal(other.atom, np.arange(M))
    terms = pd.read_parquet(BASE / 'terms.parquet', columns=['atom', 'family', 'supported'])
    ts = terms[terms.family == 'tunnel'].groupby('atom').supported.agg(['sum', 'max'])
    out = pd.DataFrame(dict(atom=np.arange(M), historical_tier=flags.tier.to_numpy(),
                            registered_tunnel_excluded=flags.tunnel_both_same_route.to_numpy(bool),
                            any_prior_tunnel_motif=other.tunnel_control.to_numpy(bool)))
    out['prior_tunnel_supported_terms'] = ts['sum'].reindex(out.atom, fill_value=0).to_numpy(int)
    for name in weights:
        out[name + '_delta'] = accum[name][0] - accum[name][1]
    out['discovery_rank_unflagged'] = np.nan
    rank = out.loc[~out.registered_tunnel_excluded].sort_values('google_qwen35_delta', ascending=False).index
    out.loc[rank, 'discovery_rank_unflagged'] = np.arange(1, len(rank) + 1)
    top = out.loc[rank[:50]].copy()
    assert not top.registered_tunnel_excluded.any()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / 'all_atoms.parquet', index=False)
    top.to_parquet(OUT / 'top50.parquet', index=False)
    receipt = dict(complete=True, checks=checks, panel_rows=len(panel), source_parts=len(used), groups=support,
                   products={n: sha(OUT / n) for n in ['all_atoms.parquet', 'top50.parquet']}, source_hashes=used,
                   inputs={str(p): sha(p) for p in [EXT / 'complete.json', pp, CAP / 'complete.json', cap_path,
                           BASE / 'atoms.parquet', BASE / 'nuisance_motif_candidates/atoms.parquet',
                           BASE / 'terms.parquet', INDEX / 'inventory.json', SPEC, Path(__file__)]},
                   scope='Candidate nomination only; no new atom role or vector mask.')
    tmp = OUT / 'complete.tmp.json'
    tmp.write_text(json.dumps(receipt, indent=2) + '\n')
    tmp.replace(OUT / 'complete.json')
    print(top[['atom', 'historical_tier', 'any_prior_tunnel_motif', 'google_qwen35_delta',
               'apple_gemma4_delta', 'apple_molmo2_delta', 'mapseq_gemma4_delta', 'mapseq_molmo2_delta']].to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    print(battery()) if args.check else main()
