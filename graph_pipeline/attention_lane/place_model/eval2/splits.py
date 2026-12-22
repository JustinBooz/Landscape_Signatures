"""Partitions (registration §1): outer test / inner train / inner validation on 500 m blocks, the 15 m same-sequence buffer
applied to the outer test, and an overlap audit (identity, exact pixel duplicates, sequences, panoramas, providers).
Everything is saved so that a reader can check which rows were touched by which choice."""
import json, re
import numpy as np, pandas as pd
from pathlib import Path


def block_ids(easting, northing, size_m, e0_km=2483, n0_km=1072):
    return (np.floor((np.asarray(northing, float) - n0_km * 1000) / size_m) * 100000 + np.floor((np.asarray(easting, float) - e0_km * 1000) / size_m)).astype(np.int64)


def _balanced_assign(groups, shares, rng):
    """Assign groups to bins with target row shares, largest groups first onto the emptiest bin (relative to target)."""
    ug, counts = np.unique(groups, return_counts=True); order = rng.permutation(len(ug)); ug, counts = ug[order], counts[order]
    order = np.argsort(-counts, kind='stable'); ug, counts = ug[order], counts[order]
    total = counts.sum(); load = np.zeros(len(shares)); assign = {}
    for g, c in zip(ug, counts):
        k = int(np.argmin(load / (np.asarray(shares) * total))); load[k] += c; assign[g] = k
    return np.array([assign[g] for g in groups])


def sequence_ids(cache):
    import sys; sys.path.insert(0, str(Path(__file__).parents[1]))
    import train as TR
    return TR.sequence_ids(cache)


def pano_ids(sample_keys):
    """Panorama identity where the sample key carries an 'id1_id2' pair (reprojected panoramas): the pair string; else None."""
    out = []
    for k in sample_keys:
        m = re.match(r'^(?:mlypanoch_|unified_)?(\d{8,})_(\d{8,})', str(k)); out.append(f'{m.group(1)}_{m.group(2)}' if m else None)
    return np.array(out, dtype=object)


def make_partition(cache, seed, block_m=500, test_share=0.2, inner_val_share=0.2, provider_holdout=None, buffer_m=15.0, pixel_sha=None):
    """Returns a DataFrame with one row per image: split in {'test','train','val'}, block, capture, kind, provider, and
    the buffer flag. provider_holdout: that provider's rows are the outer test; the others form inner train / val."""
    rng = np.random.default_rng(seed); n = len(cache['global_index'])
    blocks = block_ids(cache['easting'], cache['northing'], block_m); caps, kind = sequence_ids(cache)
    src = np.asarray(cache['source'], dtype=object)
    split = np.empty(n, dtype=object)
    if provider_holdout:
        test = src == provider_holdout
        if test.sum() == 0: raise ValueError(f'no rows of provider {provider_holdout}')
        split[test] = 'test'; rest = np.flatnonzero(~test)
        a = _balanced_assign(blocks[rest], [1 - inner_val_share, inner_val_share], rng); split[rest[a == 0]] = 'train'; split[rest[a == 1]] = 'val'
    else:
        a = _balanced_assign(blocks, [1 - test_share, test_share], rng); test = a == 1; split[test] = 'test'; rest = np.flatnonzero(~test)
        b = _balanced_assign(blocks[rest], [1 - inner_val_share, inner_val_share], rng); split[rest[b == 0]] = 'train'; split[rest[b == 1]] = 'val'
    df = pd.DataFrame(dict(global_index=cache['global_index'], split=split, block=blocks, capture=caps, capture_kind=kind, provider=src,
                           easting=cache['easting'], northing=cache['northing'], sample_key=np.asarray(cache['sample_key'], dtype=object), image_uid=np.asarray(cache['image_uid'], dtype=object)))
    df['pano'] = pano_ids(df.sample_key)
    # the 15 m same-sequence buffer on the outer test (against inner train + val)
    from scipy.spatial import cKDTree
    te = np.flatnonzero(df.split == 'test'); fit = np.flatnonzero(df.split != 'test'); buffered = np.zeros(n, bool)
    fit_seq = fit[kind[fit] == 'sequence']; te_seq = te[kind[te] == 'sequence']
    if len(fit_seq) and len(te_seq):
        tree = cKDTree(np.c_[df.easting.to_numpy()[fit_seq], df.northing.to_numpy()[fit_seq]])
        for i, nb in zip(te_seq, tree.query_ball_point(np.c_[df.easting.to_numpy()[te_seq], df.northing.to_numpy()[te_seq]], r=buffer_m)):
            if any(caps[fit_seq[j]] == caps[i] for j in nb): buffered[i] = True
    df['test_buffered'] = buffered; df['seed'] = seed; df['block_m'] = block_m; df['provider_holdout'] = provider_holdout or ''
    # enforced deduplication: an exact pixel duplicate may live in one split only; the copy on the less protected side is excluded
    df['pixel_sha256'] = pixel_sha if pixel_sha is not None else None; df['dup_excluded'] = False
    if pixel_sha is not None:
        rank = {'test': 0, 'train': 1, 'val': 2}; order = df.assign(r=df.split.map(rank)).sort_values(['pixel_sha256', 'r'], kind='stable')   # keep the test copy, then the train copy (the training set is what a saved model was fitted on), exclude the validation copy
        first = order.drop_duplicates('pixel_sha256', keep='first'); keep = set(first.index[first.pixel_sha256.notna()]); dup = df.pixel_sha256.notna() & ~df.index.isin(keep)
        df.loc[dup, 'dup_excluded'] = True; df.loc[dup, 'split'] = 'excluded'
    return df


def audit_partition(df, pixel_sha=None):
    """Overlap audit between the outer test and the fitting side (train + val), and between train and val."""
    out = {}
    def pair(a_name, a_mask, b_name, b_mask):
        A, B = df[a_mask], df[b_mask]; rec = dict(rows=[int(a_mask.sum()), int(b_mask.sum())])
        rec['shared_global_index'] = int(len(set(A.global_index) & set(B.global_index)))
        if pixel_sha is not None:
            sa = set(pixel_sha[a_mask.to_numpy()]) - {None}; sb = set(pixel_sha[b_mask.to_numpy()]) - {None}; rec['shared_pixel_sha256'] = int(len(sa & sb))
        seqA = set(A.capture[A.capture_kind == 'sequence']); seqB = set(B.capture[B.capture_kind == 'sequence']); both = seqA & seqB
        rec['sequences_on_both_sides'] = int(len(both))
        if both:
            from scipy.spatial import cKDTree
            close = 0
            for c in both:
                a = A[A.capture == c]; b = B[B.capture == c]; tree = cKDTree(np.c_[b.easting, b.northing]); d, _ = tree.query(np.c_[a.easting, a.northing]); close += int((d <= 15.0).sum())
            rec['frames_within_15m_of_other_side'] = close
        pa = set(A.pano.dropna()); pb = set(B.pano.dropna()); rec['panoramas_split_across_sides'] = int(len(pa & pb))
        rec['providers'] = {a_name: A.provider.value_counts().to_dict(), b_name: B.provider.value_counts().to_dict()}
        return rec
    te = df.split == 'test'; fit = df.split.isin(['train', 'val']); tr = df.split == 'train'; va = df.split == 'val'
    out['test_vs_fit'] = pair('test', te, 'fit', fit); out['train_vs_val'] = pair('train', tr, 'val', va); out['dup_excluded_rows'] = int(df['dup_excluded'].sum()) if 'dup_excluded' in df.columns else 0
    for k in ('test_vs_fit', 'train_vs_val'):
        if out[k].get('shared_global_index', 0) or out[k].get('shared_pixel_sha256', 0): raise ValueError(f'partition leak: {k} shares identities or pixel hashes after deduplication')
    out['test_buffered_rows'] = int(df.test_buffered.sum()); out['test_rows_scored'] = int((te & ~df.test_buffered).sum())
    out['blocks'] = {k: int(df[df.split == k].block.nunique()) for k in ('train', 'val', 'test')}
    return out


def load_pixel_sha(root, global_index):
    """pixel_sha256 per image from the store sidecars (exact-duplicate audit)."""
    import pyarrow.dataset as ds
    files = sorted(str(p) for p in Path(root, 'store').glob('*.sidecar.parquet'))
    t = ds.dataset(files, format='parquet').to_table(columns=['global_index', 'pixel_sha256']).to_pandas().drop_duplicates('global_index').set_index('global_index')
    return t.pixel_sha256.reindex(global_index).to_numpy(dtype=object)
