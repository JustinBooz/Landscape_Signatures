#!/usr/bin/env python3
"""Replication check of the words v2 output (user 2026-10-09 23:2x: "I'd like both").

The distinctive-term computation of words v2 (same population, vocabulary, strata, prior, poles) is repeated within three disjoint
caption replicates: fit-track half 0 and half 1 (the registered split by 10-km block hash, so the halves are spatially separate)
and the selection + calibration tracks. Poles use the GLOBAL decile thresholds of each axis's view score, so a replicate compares
the same score ranges. A pole term is 'replicated' when its z is >= Z_REP in the pole's direction in both halves; a theme is
'replicated' when at least half of its members are. Per axis: Spearman correlation of term z between the halves (terms with
>= MIN_SUPPORT captions in either pole of each half), the share of the top-25 terms replicated, the share of themes replicated,
and the same for the third replicate. The top terms and themes are chosen on all captions (both halves included), so those two figures are partly circular; the
clean figure is cross_half_top_terms_replicated: the top 25 terms chosen in one half alone, tested in the other (mean of both directions).
Writes words_v2_replication.json and an all-axes page with replication marks.
"""
import json, os, sys, time, html, hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlaxes_local2048_words_v2_20261009 as W

Z_REP = 2.0; G = {}


def zvector(rows_hi, rows_lo):
    P = G['P']; w = G['w']; strata = G['strata']; S = len(G['skeys']); rate = G['rate']
    rows = np.concatenate([rows_hi, rows_lo]); grp = np.concatenate([strata[rows_hi], S + strata[rows_lo]])
    A = sparse.csr_matrix((w[rows], (grp, rows)), shape=(2 * S, len(w))); Y = (A @ P).toarray(); n = np.asarray(A.sum(1)).ravel()
    alpha = W.PRIOR_A * rate; num = np.zeros(P.shape[1]); den = np.zeros(P.shape[1])
    for s in range(S):
        if n[s] < W.MIN_STRATUM or n[S + s] < W.MIN_STRATUM: continue
        d, v = W.logodds(Y[s], n[s], Y[S + s], n[S + s], alpha); num += d / v; den += 1 / v
    z = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-300)), 0.0)
    cH = np.asarray(P[rows_hi].sum(0)).ravel(); cL = np.asarray(P[rows_lo].sum(0)).ravel()
    return z, cH, cL


def axis_job(a):
    Z = G['Z']; w = G['w']; z = Z[:, a]; o = np.argsort(z, kind='stable'); cw = np.cumsum(w[o]) / w.sum()
    lo_t = z[o[cw <= W.DECILE]].max(); hi_t = z[o[cw >= 1 - W.DECILE]].min()
    out = {}
    for name, sel in G['reps'].items():
        hi = sel[z[sel] >= hi_t]; lo = sel[z[sel] <= lo_t]
        out[name] = zvector(hi, lo)
    return a, out


def main():
    t0 = time.time()
    from explanatory_axes.multilevel import naming as N
    seen = {}; original = N.terms_for
    def capture(frame):                                     # the population prepare() builds, kept for its half / track columns
        out = original(frame); seen['dev'] = out.reset_index(drop=True); return out
    N.terms_for = capture
    G.update(W.prepare()); W.G.update(G); N.terms_for = original
    full = json.loads((W.DEST / 'words_v2_by_axis.json').read_text())
    dev = seen['dev']; assert len(dev) == G['dev_n']
    half = dev.half.to_numpy(); track = dev.capture_track.to_numpy()
    G['reps'] = {'half0': np.flatnonzero((track == 0) & (half == 0)), 'half1': np.flatnonzero((track == 0) & (half == 1)),
                 'selection_calibration': np.flatnonzero(np.isin(track, [1, 2]))}
    log = W.log; log('replicates: ' + ', '.join(f'{k} {len(v)} captions' for k, v in G['reps'].items()))
    vindex = {t: j for j, t in enumerate(G['vocab'])}
    from multiprocessing import get_context
    k = min(G['Z'].shape[1], int(os.environ.get('WORDS_AXES', '100000'))); res = {}
    sfx = '' if k == G['Z'].shape[1] else '_test'          # a limited test run never overwrites the delivered files
    with get_context('fork').Pool(W.WORKERS) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(axis_job, range(k), chunksize=4)):
            fa = full['axes'][str(a)]; zA, cA_H, cA_L = r['half0']; zB, cB_H, cB_L = r['half1']; zC, _, _ = r['selection_calibration']
            ok = ((cA_H >= W.MIN_SUPPORT) | (cA_L >= W.MIN_SUPPORT)) & ((cB_H >= W.MIN_SUPPORT) | (cB_L >= W.MIN_SUPPORT))
            rho = float(spearmanr(zA[ok], zB[ok]).correlation) if ok.sum() > 10 else None
            rec = dict(halves_spearman=None if rho is None else round(rho, 3), terms_compared=int(ok.sum()))
            for pole, sign in (('high', 1), ('low', -1)):
                top = [vindex[t['term']] for t in fa[pole]['terms']]
                rep = [bool(sign * zA[j] >= Z_REP and sign * zB[j] >= Z_REP) for j in top]
                repC = [bool(sign * zC[j] >= Z_REP) for j in top]
                th = []
                for t in fa[pole]['themes']:
                    js = [vindex[x] for x in t['terms']]; share = float(np.mean([sign * zA[j] >= Z_REP and sign * zB[j] >= Z_REP for j in js]))
                    th.append(dict(replicated_member_share=round(share, 3), replicated=share >= 0.5))
                cA = cA_H if sign > 0 else cA_L; cB = cB_H if sign > 0 else cB_L
                def cross(zs, cs, zt):                      # top 25 chosen in one half only, tested in the other (no selection on the test half)
                    idx = np.flatnonzero((cs >= W.MIN_SUPPORT) & (sign * zs > 0)); idx = idx[np.argsort(-sign * zs[idx])][:W.TOP]
                    return float(np.mean(sign * zt[idx] >= Z_REP)) if len(idx) else None
                ab = cross(zA, cA, zB); ba = cross(zB, cB, zA)
                cross_rep = None if ab is None or ba is None else round((ab + ba) / 2, 3)
                rec[pole] = dict(cross_half_top_terms_replicated=cross_rep, top_terms_replicated=round(float(np.mean(rep)), 3) if rep else None, top_terms_replicated_third=round(float(np.mean(repC)), 3) if repC else None,
                                 term_replicated=rep, themes=th, themes_replicated=round(float(np.mean([t['replicated'] for t in th])), 3) if th else None)
            res[a] = rec
            if i % 300 == 0: log(f'replication {i + 1}/{k} axes ({time.time() - t0:.0f} s)')
    out = dict(meta=dict(method='three disjoint caption replicates (fit half 0, fit half 1 by 10-km block hash, selection+calibration tracks); global decile thresholds; '
                         f'same stratified log-odds; term replicated if z >= {Z_REP} in its pole direction in both halves; theme replicated if >= 50 % of members are',
                         replicates={k: int(len(v)) for k, v in G['reps'].items()}, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S')),
               axes={str(a): res[a] for a in range(k)})
    (W.DEST / f'words_v2_replication{sfx}.json').write_text(json.dumps(out))
    # page with replication marks
    css = ("body{font:14px/1.45 system-ui,sans-serif;margin:16px;color:#222;background:#fff;max-width:1500px}table{border-collapse:collapse;width:100%}"
           "td,th{border:1px solid #ccc;padding:4px 6px;text-align:left;vertical-align:top}th{background:#f3f3f3;position:sticky;top:0}.n{color:#666;font-size:11.5px}"
           ".t{font-size:13px}.pos{color:#8a3b12}.neg{color:#1d4f91}.rep{color:#1a7f37;font-weight:600}.nrep{color:#999}tr:nth-child(even){background:#fafafa}")
    def themes_html(themes, marks):
        parts = []
        for t, mk in list(zip(themes, marks))[:5]:
            terms = html.escape(', '.join(t['terms'][:6])) + (f" (+{len(t['terms']) - 6})" if len(t['terms']) > 6 else '')
            tag = '<span class=rep>✓</span> ' if mk['replicated'] else '<span class=nrep>·</span> '
            parts.append(f"{tag}{terms} <span class=n>[{t['share_in_pole']:.0%} vs {t['share_in_other_pole']:.0%}]</span>")
        return ' &nbsp;<b>|</b>&nbsp; '.join(parts)
    rows = []
    for a in range(k):
        f = full['axes'][str(a)]; r = res[a]; lc = f['landcover']
        lch = ('<span class=pos>+ ' + ', '.join(f"{html.escape(e['label'])} {e['rho']:+.2f}" for e in lc['positive']) + '</span><br><span class=neg>− ' +
               ', '.join(f"{html.escape(e['label'])} {e['rho']:+.2f}" for e in lc['negative']) + '</span>')
        rep = f"ρ<sub>halves</sub> {r['halves_spearman']}<br>cross-half ✓ {r['high']['cross_half_top_terms_replicated'] or 0:.0%} / {r['low']['cross_half_top_terms_replicated'] or 0:.0%}"
        rows.append(f"<tr><td>{a}</td><td>{f['variance_share']:.4f}</td><td class=t>{themes_html(f['high']['themes'], r['high']['themes'])}</td>"
                    f"<td class=t>{themes_html(f['low']['themes'], r['low']['themes'])}</td><td class=n>{lch}</td><td class=n>{rep}</td></tr>")
    page = (f"<!doctype html><meta charset=utf-8><title>Words per axis v2</title><style>{css}</style><h1>Words per axis (v2): themes, land-cover check, replication</h1>"
            f"<p>{html.escape(full['meta']['method'])}</p><p class=n>✓ = theme replicated in both spatially separate halves of the fit track (≥ half of its terms with z ≥ {Z_REP} "
            "in the pole's direction in each half); · = not replicated. Shares in brackets: captions of the pole containing any theme term vs the opposite pole. Land cover: Spearman ρ across "
            "500 m cells with Arealstatistik shares. Last column: rank correlation of all term scores between the halves, and the share of the top 25 terms chosen in one half "
            "alone that reach z ≥ 2 in the other (high / low; mean of both directions).</p><table><tr><th>axis</th><th>var. share</th><th>HIGH pole themes</th><th>LOW pole themes</th><th>land cover (ρ)</th><th>replication</th></tr>"
            + ''.join(rows) + "</table>")
    (W.DEST / f'words_v2_all_axes{sfx}.html').write_text(page); log(f'replication written ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
