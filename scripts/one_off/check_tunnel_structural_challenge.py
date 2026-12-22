#!/usr/bin/env python3
"""Post-hoc multi-caption tunnel-interior proxy versus clean controls."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
from check_tunnel_filter_embedding_contrast import load_vectors, contrast, PATHS, N, D

EXT = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/external_motif_transfer'
CAP = GP / 'outputs_v2_vitl_iso/caption_payload_correction_20260924'
RECON = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
SPEC = ROOT / 'v2/tunnel_structural_challenge_20260924.md'
OUT = RECON / 'tunnel_structural_challenge'
STRUCT = re.compile(r'(?<![a-z])(?:tunnel (?:interior|wall|ceiling|lighting|lights)|inside (?:a|the) tunnel|(?:concrete|underground|lit|dark) tunnel)(?![a-z])', re.I)
NATURAL = re.compile(r'(?<![a-z])(?:natural|green|tree-lined|forest) tunnel(?![a-z])', re.I)
BROAD = re.compile(r'(?<![a-z])tunnels?(?![a-z])', re.I)
SOURCES = ['apple', 'google', 'mapillary_sequence']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def has(terms, pattern):
    return any(pattern.search(str(t)) for t in terms)


def main():
    assert STRUCT.search('tunnel ceiling') and not STRUCT.search('green tunnel effect')
    assert NATURAL.search('green tunnel') and not NATURAL.search('concrete tunnel')
    rec = json.loads((RECON / 'complete.json').read_text())
    er = json.loads((EXT / 'complete.json').read_text())
    cr = json.loads((CAP / 'complete.json').read_text())
    panel_path = EXT / 'panel_scores.parquet'
    cap_path = CAP / 'caption_terms_cache.parquet'
    assert rec['complete'] and rec['rows'] == N and rec['sampled_exact'] == 257
    assert er['complete'] and sha(panel_path) == er['products']['panel_scores.parquet']
    assert sha(cap_path) == cr['product_sha256']
    panel = pd.read_parquet(panel_path, columns=['image_uid','global_index','source','scene_weight'])
    cap = pd.read_parquet(cap_path, columns=['image_uid','model','terms'])
    assert len(panel) == 20146 and panel.image_uid.is_unique and not cap.duplicated(['image_uid','model']).any()
    joined = cap[cap.image_uid.isin(panel.image_uid)].copy()
    joined['structural'] = joined.terms.map(lambda t: has(t, STRUCT))
    joined['natural_qwen'] = [m == 'qwen35' and has(t, NATURAL) for m,t in zip(joined.model,joined.terms)]
    joined['broad'] = joined.terms.map(lambda t: has(t, BROAD))
    joined['nonempty'] = joined.terms.map(lambda t: len(t) > 0)
    agg = joined.groupby('image_uid').agg(models=('model','nunique'), structural_models=('structural','sum'),
                                          natural_qwen=('natural_qwen','any'), broad_models=('broad','sum'),
                                          nonempty_models=('nonempty','sum'))
    groups = panel.join(agg, on='image_uid', validate='one_to_one')
    assert groups.models.eq(4).all()
    groups['eligible_caption'] = groups.nonempty_models.eq(4)
    groups['structural_positive'] = groups.eligible_caption & groups.structural_models.ge(2)
    groups['natural_positive'] = groups.eligible_caption & groups.natural_qwen & groups.structural_models.eq(0)
    groups['comparison'] = groups.eligible_caption & groups.broad_models.eq(0)
    assert not (groups.structural_positive & groups.comparison).any()
    assert not (groups.natural_positive & groups.comparison).any()
    vectors, identities = load_vectors(groups.global_index.to_numpy(np.int64))
    valid = np.logical_and.reduce([np.isfinite(v).all(1) & (np.linalg.norm(v,axis=1)>0) for v in vectors.values()])
    groups['all_views_nonzero'] = valid
    groups = groups.loc[valid].copy().reset_index(drop=True)
    vectors = {k:v[valid] for k,v in vectors.items()}
    records = []
    for source in SOURCES:
        loc = groups.source.eq(source).to_numpy()
        neg = groups.comparison.to_numpy() & loc
        for name in ['structural_positive','natural_positive']:
            pos = groups[name].to_numpy() & loc
            npos,nneg = int(pos.sum()),int(neg.sum())
            supported = (npos >= (20 if name == 'structural_positive' else 30)) and nneg >= 30
            if not supported:
                records.append(dict(source=source,group=name,positive=npos,comparison=nneg,supported=False))
                continue
            ix = np.flatnonzero(pos | neg)
            y = pos[ix]
            w = groups.scene_weight.iloc[ix].to_numpy(float)
            delta = {a:contrast(v[ix],y,w) for a,v in vectors.items()}
            norms = {a:float(np.linalg.norm(d)) for a,d in delta.items()}
            old,new = delta['old_primary'],delta['new_primary']
            cosine = float(np.dot(old,new)/(norms['old_primary']*norms['new_primary'])) if norms['old_primary'] and norms['new_primary'] else np.nan
            records.append(dict(source=source,group=name,positive=npos,comparison=nneg,supported=True,
                norm_full=norms['full'],norm_old_primary=norms['old_primary'],
                norm_new_primary=norms['new_primary'],norm_new_landscape_only=norms['new_landscape_only'],
                ratio_new_old=norms['new_primary']/norms['old_primary'] if norms['old_primary'] else np.nan,
                cosine_old_new=cosine))
    result = pd.DataFrame(records)
    assert result[result.group == 'structural_positive'].supported.all()
    OUT.mkdir(parents=True,exist_ok=True)
    groups.to_parquet(OUT / 'groups.parquet',index=False)
    result.to_parquet(OUT / 'contrasts.parquet',index=False)
    receipt = dict(complete=True, panel_rows=20146, jointly_observed=int(valid.sum()),
        source_support=records, vector_identities=identities,
        products={n:sha(OUT/n) for n in ['groups.parquet','contrasts.parquet']},
        inputs={str(p):sha(p) for p in [RECON/'complete.json',EXT/'complete.json',panel_path,
               CAP/'complete.json',cap_path,SPEC,Path(__file__),
               ROOT/'scripts/one_off/check_tunnel_filter_embedding_contrast.py']},
        scope='Post-hoc caption-derived structural challenge; requires direct photo review; not ground truth or a final adequacy test.')
    (OUT / 'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(result[['source','group','positive','comparison','supported','ratio_new_old','cosine_old_new']].to_string(index=False))


if __name__ == '__main__':
    main()
