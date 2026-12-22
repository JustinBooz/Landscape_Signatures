"""Within-sequence smoothness (registration §3 Q7): same-sequence frames within 15 m (bounded sampling) against same-block
frames of other captures, the block being each frame's own. Independent-capture correspondence is not measurable here and
is reported as unsupported."""
import numpy as np
from scipy.spatial import cKDTree


def within_sequence_smoothness(Z, caps, kind, blocks, easting, northing, radius=15.0, max_pairs_per_seq=200, max_partners=20, seed=0, min_sequences=20):
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9); rng = np.random.default_rng(seed); caps = np.asarray(caps); kind = np.asarray(kind); blocks = np.asarray(blocks)
    seqs = [c for c in np.unique(caps[kind == 'sequence']) if (caps == c).sum() >= 2]
    if len(seqs) < min_sequences: return dict(supported=False, sequences=len(seqs), reason=f'fewer than {min_sequences} sequences with two frames')
    within_vals = []; within_seq = []; between_vals = []; between_seq = []
    by_block = {}
    for i, b in enumerate(blocks): by_block.setdefault(b, []).append(i)
    for c in seqs:
        ii = np.flatnonzero(caps == c); tree = cKDTree(np.c_[easting[ii], northing[ii]]); pairs = tree.query_pairs(radius, output_type='ndarray')
        if len(pairs) == 0: continue
        if len(pairs) > max_pairs_per_seq: pairs = pairs[rng.choice(len(pairs), max_pairs_per_seq, replace=False)]
        for p, q in pairs: within_vals.append(float(Z[ii[p]] @ Z[ii[q]])); within_seq.append(c)
        for i in ii[:max_partners]:
            others = [j for j in by_block.get(blocks[i], []) if caps[j] != c]
            if not others: continue
            js = rng.choice(others, min(len(others), max_partners), replace=False)
            for j in js: between_vals.append(float(Z[i] @ Z[j])); between_seq.append(c)
    w = np.array(within_vals); b = np.array(between_vals); ws = np.array(within_seq); bs = np.array(between_seq)
    if len(w) == 0 or len(b) == 0: return dict(supported=False, reason='no pairs')
    us = np.unique(np.concatenate([ws, bs])); boots = []
    for _ in range(500):
        pick = rng.choice(us, len(us), replace=True); wm = np.concatenate([w[ws == c] for c in pick]); bm = np.concatenate([b[bs == c] for c in pick])
        boots.append(wm.mean() / bm.mean() if len(wm) and len(bm) else np.nan)
    boots = np.asarray(boots); ok = np.isfinite(boots)
    return dict(supported=True, sequences=int(len(seqs)), within_pairs=int(len(w)), between_pairs=int(len(b)), within_similarity=float(w.mean()), between_similarity=float(b.mean()), ratio=float(w.mean() / b.mean()),
                ratio_ci95=[float(np.percentile(boots[ok], 2.5)), float(np.percentile(boots[ok], 97.5))], independent_capture_correspondence='unsupported: no independently verified corresponding views in this generation')
