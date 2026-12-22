#!/usr/bin/env python
"""iso_axes_compare — like-with-like comparison of the explanatory-axis generations on the ViT-L-family views
(v2/isolated_signal_recomputation_prereg.md §Downstream 3): held-out coverage curves and K targets for each view, principal angles
between the capture-removed and the full-reconstruction bases (same reconstruction space), and, where both exist, the pole-term
overlap of the K = 16 sheets. Descriptive; writes outputs_v2_vitl_iso/explanatory_axes_20260924/comparison.json."""
import json
from pathlib import Path
import numpy as np

GP = Path('/home/jubooz/landscape_signatures/graph_pipeline')
VIEWS = {'capture-removed': GP / 'outputs_v2_vitl_iso/explanatory_axes_20260924',
         'full reconstruction': GP / 'outputs_v2_vitl_rec/explanatory_axes_20260924',
         'native CLS': GP / 'outputs_v2_vitl/explanatory_axes_20260924'}


def principal_angles(A, B):
    qa, _ = np.linalg.qr(A); qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False); s = np.clip(s, -1, 1)
    return np.degrees(np.arccos(s))


def main():
    out = {'views': {}, 'principal_angles_deg': {}, 'pole_overlap_k16': {}}
    for name, d in VIEWS.items():
        g = d / 'geometry.json'
        if not g.exists(): continue
        j = json.loads(g.read_text()); cov = j['coverage']['test']
        out['views'][name] = {'effective_n': j['effective_n'], 'participation_ratio': j['participation_ratio'], 'entropy_rank': j['entropy_rank'],
                              'K_centred_test': cov.get('K_centred'), 'K_reconstruction_test': cov.get('K_reconstruction'),
                              'coverage_centred_test_first16': [float(x) for x in cov['centred'][:16]],
                              'half_stability': j['half_stability'].get('0')}
    for k in (16, 32, 64):
        a = VIEWS['capture-removed'] / f'axes_k{k}.npz'; b = VIEWS['full reconstruction'] / f'axes_k{k}.npz'
        if a.exists() and b.exists():
            A = np.load(a, allow_pickle=False); B = np.load(b, allow_pickle=False)
            ang = principal_angles(A['basis'], B['basis']); pang = principal_angles(A['pca_basis'], B['pca_basis'])
            out['principal_angles_deg'][f'k{k}'] = {'semantic_basis': {'median': float(np.median(ang)), 'max': float(ang.max()), 'n_below_15': int((ang < 15).sum())},
                                                    'pca_basis': {'median': float(np.median(pang)), 'max': float(pang.max()), 'n_below_15': int((pang < 15).sum())}}
    def poles(d):
        j = json.loads((d / 'axes_k16.json').read_text()); terms = set()
        for ax in j['frames']['semantic']['poles']['test']:
            for side in ('positive', 'negative'):
                terms.update(t['term'] for t in ax['poles'][side]['terms'][:5])
        return terms
    ref = VIEWS['capture-removed']
    for name, d in VIEWS.items():
        if name == 'capture-removed' or not (d / 'axes_k16.json').exists(): continue
        try:
            a, b = poles(ref), poles(d); out['pole_overlap_k16'][name] = {'jaccard': float(len(a & b) / max(len(a | b), 1)), 'n_ref': len(a), 'n_view': len(b)}
        except Exception as e:
            out['pole_overlap_k16'][name] = {'error': str(e)}
    (VIEWS['capture-removed'] / 'comparison.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('principal_angles_deg', 'pole_overlap_k16')}), {n: (v['entropy_rank'], v['K_centred_test']) for n, v in out['views'].items()})


if __name__ == '__main__':
    main()
