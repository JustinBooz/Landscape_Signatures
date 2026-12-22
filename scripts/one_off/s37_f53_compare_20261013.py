#!/usr/bin/env python3
"""AUD F53 before/after comparison of s37 channel A (Claude, 2026-10-13; user: "yes record and recompute").

The 09-19 channel-A run averaged the int8 region-axis codes over the 64 cells without their per-(frame, cell) fp16
scale; the corrected run applies it (s37 frame_mean_scores). Read-only on both runs' outputs; writes
graph_pipeline/outputs_v2_vitl/region_terms/f53_comparison.json and prints it.

  atoms   the atom tables must be unchanged (the atom statistic never read the score store): identical rows count
  poles   poles with >= 1 significant term, old vs new; per pole: same significant-term set, top-10 overlap
  frames  per pole, Jaccard of the top-decile caption frames chosen by the bare-code mean vs the decoded mean
"""
import json, os, sys
import numpy as np, pandas as pd

R = '/home/jubooz/landscape_signatures'
sys.path.insert(0, f'{R}/graph_pipeline')
import s37_region_terms as S37                                   # noqa: E402

OUT = S37.OUT
OLD = os.path.join(OUT, '_superseded_F53_20261013')


def pole_frames(fm):
    sets = {}
    for k in range(fm.shape[1]):
        for sign, name in ((1, '+'), (-1, '-')):
            v = sign * fm[:, k]
            sets[(k, name)] = np.flatnonzero(v >= np.quantile(v, 0.9))
    return sets


def frame_means(variant, gi):
    sp = os.path.join(S37.AXES_OUT, 'scores', f'scores8_{variant}.npy')
    S = np.load(sp, mmap_mode='r'); SC = np.load(sp[:-4] + '.scale.npy', mmap_mode='r')
    order = np.argsort(gi); g = gi[order]
    bare = np.empty((len(gi), S.shape[2]), np.float32); dec = np.empty_like(bare)
    for a in range(0, len(g), 16384):
        q = np.asarray(S[g[a:a + 16384]], np.float32); s = np.asarray(SC[g[a:a + 16384]], np.float32)
        bare[order[a:a + 16384]] = q.mean(1); dec[order[a:a + 16384]] = (q * s[:, :, None]).mean(1)
    return bare, dec


def main():
    out = {}
    a0 = pd.read_parquet(os.path.join(OLD, 'atom_terms_channel_a.parquet')).set_index('atom')
    a1 = pd.read_parquet(os.path.join(OUT, 'atom_terms_channel_a.parquet')).set_index('atom')
    common = a0.index.intersection(a1.index)
    same = sum(int(a0.loc[i].n_sig == a1.loc[i].n_sig and list(a0.loc[i].ranked_terms) == list(a1.loc[i].ranked_terms)
                   and list(a0.loc[i].sig_terms) == list(a1.loc[i].sig_terms)) for i in common)
    out['atoms'] = dict(old=len(a0), new=len(a1), common=len(common), identical=same,
                        sig_old=int((a0.n_sig > 0).sum()), sig_new=int((a1.n_sig > 0).sum()))
    p0 = pd.read_parquet(os.path.join(OLD, 'axis_pole_terms_channel_a.parquet')).set_index(['variant', 'axis', 'pole'])
    p1 = pd.read_parquet(os.path.join(OUT, 'axis_pole_terms_channel_a.parquet')).set_index(['variant', 'axis', 'pole'])
    rows = []
    for key in p1.index:
        o, n = p0.loc[key], p1.loc[key]
        so, sn = set(o.sig_terms), set(n.sig_terms)
        rows.append(dict(variant=key[0], axis=int(key[1]), pole=key[2], n_sig_old=int(o.n_sig), n_sig_new=int(n.n_sig),
                         same_sig_set=so == sn, top10_overlap=len(set(o.ranked_terms[:10]) & set(n.ranked_terms[:10]))))
    d = pd.DataFrame(rows)
    out['poles'] = dict(n=len(d), with_sig_old=int((d.n_sig_old > 0).sum()), with_sig_new=int((d.n_sig_new > 0).sum()),
                        with_sig_both=int(((d.n_sig_old > 0) & (d.n_sig_new > 0)).sum()),
                        same_sig_set=int(d.same_sig_set.sum()),
                        top10_overlap_median=float(d.top10_overlap.median()),
                        by_variant={v: dict(with_sig_old=int((g.n_sig_old > 0).sum()), with_sig_new=int((g.n_sig_new > 0).sum()))
                                    for v, g in d.groupby('variant')},
                        distinct_sig_terms_old=len({t for s in p0.sig_terms for t in s}),
                        distinct_sig_terms_new=len({t for s in p1.sig_terms for t in s}))
    fr = S37._caption_frame_rows()
    gi = fr.global_index.values.astype(np.int64)
    jac = {}
    for variant in ('raw', 'centered'):
        bare, dec = frame_means(variant, gi)
        sb, sd = pole_frames(bare), pole_frames(dec)
        j = np.array([len(np.intersect1d(sb[k], sd[k])) / len(np.union1d(sb[k], sd[k])) for k in sd])
        r = np.array([np.corrcoef(bare[:, k], dec[:, k])[0, 1] for k in range(dec.shape[1])])
        jac[variant] = dict(n_frames=len(gi), pole_decile_jaccard_quantiles=np.quantile(j, [0, .1, .5, .9, 1]).round(3).tolist(),
                            axis_corr_bare_vs_decoded_quantiles=np.quantile(r, [0, .1, .5, .9, 1]).round(3).tolist())
    out['frames'] = jac
    d.to_parquet(os.path.join(OUT, 'f53_pole_comparison.parquet'), index=False)
    json.dump(out, open(os.path.join(OUT, 'f53_comparison.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
