#!/usr/bin/env python3
"""Words for the frozen axes, v2 (user 2026-10-09 17:3x: replace the single-term confirmatory characterization with distinctive
term lists, co-occurrence themes, and an external land-cover check).

Population, vocabulary source, capture-mass weights and view scores are the characterize stage's own (naming.inventory, terms_for,
weights, scores_for) over the association-eligible, non-test captions; the language test block is not read. Terms are verbatim
measured caption phrases; identical strings tagged with different languages are one term (languages recorded).

1. Distinctive terms per pole. For each axis, the top and bottom 10 % of captions by the frozen view score (capture-mass weighted
   deciles). Per term: log-odds of presence, top vs bottom, with an informative Beta prior at the term's corpus rate (strength A,
   Monroe, Colaresi & Quinn 2008, presence form), computed WITHIN each stratum of image source x caption model and combined by
   inverse variance, so terms that only track source or caption-model composition (watermarks, model idioms) are down-weighted.
   Ranked by the combined z; a term needs >= MIN_SUPPORT captions in its pole. Each term reports its weighted share of the pole's
   captions, of the other pole's, and overall.
2. Themes. The top THEME_TERMS distinctive terms of a pole (z >= THEME_Z) are grouped by image-level co-occurrence over the whole
   population (normalised PMI; average linkage; cut where mean NPMI falls below NPMI_LINK). A theme is its measured member terms
   (no name); it reports the share of pole captions containing any member, and the same share in the other pole.
3. External check (not a yardstick): Spearman correlation, over 500 m cells with >= MIN_CELL_CAPTURES captures, between each axis's
   observed cell mean (the 500 m maps) and the share of each Arealstatistik AS_17 land-use/land-cover class among the cell's 100 m
   sample points (BFS Arealstatistik, standard nomenclature NOAS04, 17-class aggregation; labels transcribed verbatim from BFS
   'Standardkategorien NOAS04' (2018), table 2.1, and verified against the data's own AS_72 -> AS_17 grouping at run time).
"""
import hashlib, html, json, os, sys, time, zipfile, io
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
MAPS = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
AREAL = ROOT / 'geodata/external/arealstatistik/arealstatistik_2056.csv.zip'
DEST = OUT / 'release' / 'words_v2_20261009'
DECILE = 0.10; MIN_SUPPORT = 30; VOCAB_MIN = 30; PRIOR_A = 100.0; MIN_STRATUM = 20.0; TOP = 25
THEME_TERMS = 40; THEME_Z = 4.0; NPMI_LINK = 0.2; MIN_CELL_CAPTURES = 5; WORKERS = int(os.environ.get('WORDS_WORKERS', '12'))
AS17 = {1: 'Industrie- und Gewerbeareal', 2: 'Gebäudeareal', 3: 'Verkehrsflächen', 4: 'Besondere Siedlungsflächen',
        5: 'Erholungs- und Grünanlagen', 6: 'Obst-, Reb-, Gartenbauflächen', 7: 'Ackerland', 8: 'Naturwiesen, Heimweiden',
        9: 'Alpwirtschaftsflächen', 10: 'Wald (ohne Gebüschwald)', 11: 'Gebüschwald', 12: 'Gehölze', 13: 'Stehende Gewässer',
        14: 'Fliessgewässer', 15: 'Unproduktive Vegetation', 16: 'Vegetationslose Flächen', 17: 'Gletscher, Firn'}
AS17_FROM_72 = {1: range(1, 3), 2: range(3, 15), 3: range(15, 24), 4: range(24, 31), 5: range(31, 37), 6: range(37, 41), 7: range(41, 42),
                8: range(42, 45), 9: range(45, 50), 10: range(50, 57), 11: range(57, 58), 12: range(58, 61), 13: range(61, 62),
                14: range(62, 64), 15: range(64, 69), 16: range(69, 72), 17: range(72, 73)}     # BFS 2018, table 2.1
G = {}


def log(m): print(f'[{time.strftime("%H:%M:%S")}] words_v2: {m}', flush=True)


def prepare():
    from explanatory_axes.multilevel import config as C, fit as F, naming as N
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    store = Store(replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=600 << 30))
    scores = json.loads((OUT / 'release' / 'scores.json').read_text())
    t0 = time.time(); index, _ = N.inventory(store, F.trials_root(store) / '_language_inputs')
    dev = N.terms_for(index[index.association_eligible & (index.capture_track != 3)]).reset_index(drop=True)
    log(f'{len(dev)} captions (eligible, non-test) in {time.time() - t0:.0f} s; columns {list(dev.columns)[:16]}')
    t1 = time.time(); Z = np.asarray(N.scores_for(dev, scores), np.float32); log(f'view scores {Z.shape} in {time.time() - t1:.0f} s')
    w = np.asarray(N.weights(dev), float); w = w / w.sum() * len(dev)                       # effective counts: sum = number of captions
    terms = {}; langs = {}; ii = []; jj = []
    for i, (l, ts) in enumerate(zip(dev.lang.astype(str), dev.terms)):
        for t in set(map(str, ts)):
            j = terms.setdefault(t, len(terms)); ii.append(i); jj.append(j); langs.setdefault(j, set()).add(l)
    P = sparse.csr_matrix((np.ones(len(ii), np.float32), (ii, jj)), shape=(len(dev), len(terms)))
    df = np.asarray(P.sum(0)).ravel(); keep = np.flatnonzero(df >= VOCAB_MIN)
    P = P[:, keep].tocsr(); vocab = [None] * len(terms)
    for t, j in terms.items(): vocab[j] = t
    vocab = [vocab[j] for j in keep]; vlang = [sorted(langs[j]) for j in keep]
    strata_key = dev.source_code.astype(str) + '|' + dev.model.astype(str)
    skeys, strata = np.unique(strata_key.to_numpy(), return_inverse=True)
    rate = np.asarray(P.T @ w).ravel() / len(dev)
    img_ids, img_of = np.unique(dev.global_index.to_numpy(), return_inverse=True)
    Q = (sparse.csr_matrix((np.ones(len(dev), np.float32), (img_of, np.arange(len(dev)))), shape=(len(img_ids), len(dev))) @ P)
    Q.data[:] = 1; Q = Q.tocsc()
    log(f'vocabulary {len(vocab)} terms (>= {VOCAB_MIN} captions); strata {len(skeys)} (source x caption model); images {len(img_ids)}; P nnz {P.nnz}')
    return dict(dev_n=len(dev), Z=Z, w=w, P=P, vocab=vocab, vlang=vlang, strata=strata, skeys=list(skeys), rate=rate, Q=Q, n_img=len(img_ids),
                captions_meta=dict(captions=len(dev), images=len(img_ids)))


def logodds(yH, nH, yL, nL, alpha):
    pH = (yH + alpha) / (nH + PRIOR_A); pL = (yL + alpha) / (nL + PRIOR_A)
    d = np.log(pH / (1 - pH)) - np.log(pL / (1 - pL))
    v = 1 / (yH + alpha) + 1 / (nH - yH + PRIOR_A - alpha) + 1 / (yL + alpha) + 1 / (nL - yL + PRIOR_A - alpha)
    return d, v


def themes(T, zT, maskH_rows, maskO_rows):
    Q = G['Q']; n = G['n_img']; sub = Q[:, T]
    C = (sub.T @ sub).toarray().astype(np.float64); diag = np.diag(C).copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        pij = C / n; pi = diag / n
        npmi = np.where(C > 0, np.log(pij / np.outer(pi, pi)) / -np.log(pij), -1.0)
    np.fill_diagonal(npmi, 1.0)
    if len(T) == 1: labels = np.array([1])
    else:
        dist = np.clip(1 - npmi, 0, 2); np.fill_diagonal(dist, 0); dist = (dist + dist.T) / 2
        labels = fcluster(linkage(squareform(dist, checks=False), 'average'), t=1 - NPMI_LINK, criterion='distance')
    P = G['P']; w = G['w']; out = []
    for lab in np.unique(labels):
        mem = np.flatnonzero(labels == lab); order = mem[np.argsort(-zT[mem])]; cols = T[order]
        hasH = np.asarray(P[maskH_rows][:, cols].sum(1)).ravel() > 0; hasO = np.asarray(P[maskO_rows][:, cols].sum(1)).ravel() > 0
        cH = float(w[maskH_rows][hasH].sum() / w[maskH_rows].sum()); cO = float(w[maskO_rows][hasO].sum() / w[maskO_rows].sum())
        out.append(dict(terms=[G['vocab'][c] for c in cols], z=[round(float(zT[k]), 1) for k in order], share_in_pole=round(cH, 4), share_in_other_pole=round(cO, 4)))
    out.sort(key=lambda t: -t['share_in_pole'])
    return out


def axis_job(a):
    Z = G['Z']; w = G['w']; P = G['P']; strata = G['strata']; S = len(G['skeys']); rate = G['rate']
    z = Z[:, a]; o = np.argsort(z, kind='stable'); cw = np.cumsum(w[o]) / w.sum()
    lo = o[cw <= DECILE]; hi = o[cw >= 1 - DECILE]
    rows = np.concatenate([hi, lo]); grp = np.concatenate([strata[hi], S + strata[lo]])
    A = sparse.csr_matrix((w[rows], (grp, rows)), shape=(2 * S, len(w)))
    Y = (A @ P).toarray(); n = np.asarray(A.sum(1)).ravel()
    alpha = PRIOR_A * rate
    num = np.zeros(P.shape[1]); den = np.zeros(P.shape[1]); used = []
    for s in range(S):
        if n[s] < MIN_STRATUM or n[S + s] < MIN_STRATUM: continue
        d, v = logodds(Y[s], n[s], Y[S + s], n[S + s], alpha); num += d / v; den += 1 / v; used.append(G['skeys'][s])
    zc = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-300)), 0.0)
    cntH = np.asarray(P[hi].sum(0)).ravel(); cntL = np.asarray(P[lo].sum(0)).ravel()
    rH = Y[:S].sum(0) / max(n[:S].sum(), 1e-12); rL = Y[S:].sum(0) / max(n[S:].sum(), 1e-12)
    res = dict(captions_high=int(len(hi)), captions_low=int(len(lo)), strata_used=len(used))
    for pole, sign, cnt, mine, other, prow, orow in (('high', 1, cntH, rH, rL, hi, lo), ('low', -1, cntL, rL, rH, lo, hi)):
        score = sign * zc; ok = (cnt >= MIN_SUPPORT) & (score > 0)
        idx = np.flatnonzero(ok); idx = idx[np.argsort(-score[idx])]
        res[pole] = dict(terms=[dict(term=G['vocab'][j], lang=G['vlang'][j], z=round(float(score[j]), 1), share_in_pole=round(float(mine[j]), 4),
                                     share_in_other_pole=round(float(other[j]), 4), share_overall=round(float(rate[j]), 4), captions_in_pole=int(cnt[j])) for j in idx[:TOP]])
        T = idx[:THEME_TERMS]; T = T[score[T] >= THEME_Z]
        res[pole]['themes'] = themes(T, score[T], prow, orow) if len(T) else []
    return a, res


def landcover(k):
    cells = pd.read_parquet(MAPS / 'cells.parquet'); x = np.load(MAPS / 'observed.npy', mmap_mode='r')
    grid = int(json.loads((MAPS / 'identity.json').read_text())['grid_m'])
    with zipfile.ZipFile(AREAL) as zf:
        name = zf.namelist()[0]; pts = pd.read_csv(io.BytesIO(zf.read(name)), sep=';', usecols=['E_COORD', 'N_COORD', 'AS_72', 'AS_17'])
    got = pts.groupby('AS_17').AS_72.agg(lambda s: set(s.unique().tolist())).to_dict()
    for c, r in AS17_FROM_72.items():
        assert got.get(c, set()) <= set(r), f'AS_17 class {c} groups AS_72 {sorted(got.get(c, []))}, not {list(r)}: codebook mismatch'
    ke = (pts.E_COORD.to_numpy() // grid).astype(np.int64); kn = (pts.N_COORD.to_numpy() // grid).astype(np.int64)
    ce = ((cells.e.to_numpy() - grid / 2) / grid).round().astype(np.int64); cn = ((cells.n.to_numpy() - grid / 2) / grid).round().astype(np.int64)
    lookup = pd.Series(np.arange(len(cells)), index=ce * 100000 + cn); ci = lookup.reindex(ke * 100000 + kn).to_numpy()
    ok = ~np.isnan(ci); ci = ci[ok].astype(np.int64); cls = pts.AS_17.to_numpy()[ok]
    counts = np.zeros((len(cells), 17)); np.add.at(counts, (ci, cls - 1), 1); total = counts.sum(1)
    use = (total >= 20) & (cells.captures.to_numpy() >= MIN_CELL_CAPTURES)
    frac = counts[use] / total[use, None]
    from scipy.stats import rankdata
    def ranks(m): return np.apply_along_axis(rankdata, 0, m)
    Rf = ranks(frac); Rf = (Rf - Rf.mean(0)) / Rf.std(0)
    out = {}; X = np.asarray(x[use], np.float64)
    for b in range(0, k, 64):
        Rx = ranks(X[:, b:b + 64]); Rx = (Rx - Rx.mean(0)) / Rx.std(0)
        rho = (Rx.T @ Rf) / len(Rx)
        for i in range(rho.shape[0]):
            r = rho[i]; order = np.argsort(r)
            out[b + i] = dict(positive=[dict(code=int(c + 1), label=AS17[c + 1], rho=round(float(r[c]), 3)) for c in order[::-1][:3]],
                              negative=[dict(code=int(c + 1), label=AS17[c + 1], rho=round(float(r[c]), 3)) for c in order[:3]])
    meta = dict(cells_used=int(use.sum()), cells_total=len(cells), points=int(ok.sum()), min_points=20, min_cell_captures=MIN_CELL_CAPTURES,
                codebook='BFS Standardkategorien NOAS04 (2018), table 2.1; AS_72 -> AS_17 grouping verified against the data',
                class_share_mean={AS17[c + 1]: round(float(frac[:, c].mean()), 4) for c in range(17)})
    return out, meta


def render(res, lc, meta, share):
    def theme_html(th):
        return ' &nbsp;<b>|</b>&nbsp; '.join(f"{html.escape(', '.join(t['terms'][:6]))}{' (+%d)' % (len(t['terms']) - 6) if len(t['terms']) > 6 else ''} "
                                              f"<span class=n>[{t['share_in_pole']:.0%} vs {t['share_in_other_pole']:.0%}]</span>" for t in th[:5])
    def lc_html(d):
        return ('<span class=pos>+ ' + ', '.join(f"{html.escape(e['label'])} {e['rho']:+.2f}" for e in d['positive']) + '</span><br>'
                '<span class=neg>− ' + ', '.join(f"{html.escape(e['label'])} {e['rho']:+.2f}" for e in d['negative']) + '</span>')
    css = ("body{font:14px/1.45 system-ui,sans-serif;margin:16px;color:#222;background:#fff;max-width:1500px}table{border-collapse:collapse;width:100%}"
           "td,th{border:1px solid #ccc;padding:4px 6px;text-align:left;vertical-align:top}th{background:#f3f3f3;position:sticky;top:0}.n{color:#666;font-size:11.5px}"
           ".t{font-size:13px}.pos{color:#8a3b12}.neg{color:#1d4f91}tr:nth-child(even){background:#fafafa}")
    rows = []
    for a in range(len(res)):
        r = res[a]
        rows.append(f"<tr><td>{a}</td><td>{share[a]:.4f}</td><td class=t>{theme_html(r['high']['themes'])}</td><td class=t>{theme_html(r['low']['themes'])}</td><td class=n>{lc_html(lc[a])}</td></tr>")
    page = (f"<!doctype html><meta charset=utf-8><title>Words per axis v2</title><style>{css}</style><h1>Words per axis (v2): distinctive terms, themes, land-cover check</h1>"
            f"<p>{html.escape(meta['method'])}</p><p class=n>Each pole shows up to five themes (measured caption terms grouped by co-occurrence; no names), each with the share of the pole's captions "
            "containing any member vs the same share in the opposite pole. The last column is the external check: Spearman correlation across 500 m cells between the axis and "
            "Arealstatistik land-use/land-cover shares (top three each way). Full term lists, z-scores and per-term shares: words_v2_by_axis.json.</p>"
            "<table><tr><th>axis</th><th>var. share</th><th>HIGH pole themes</th><th>LOW pole themes</th><th>land cover (ρ)</th></tr>" + ''.join(rows) + "</table>")
    (DEST / 'words_v2_all_axes.html').write_text(page)


def main():
    t0 = time.time(); DEST.mkdir(parents=True, exist_ok=True)
    G.update(prepare()); k = G['Z'].shape[1]
    limit = int(os.environ.get('WORDS_AXES', str(k))); axes = list(range(min(k, limit)))
    from multiprocessing import get_context
    res = {}
    with get_context('fork').Pool(WORKERS) as pool:
        for i, (a, r) in enumerate(pool.imap_unordered(axis_job, axes, chunksize=4)):
            res[a] = r
            if i % 200 == 0: log(f'{i + 1}/{len(axes)} axes ({time.time() - t0:.0f} s)')
    log(f'terms and themes done for {len(res)} axes ({time.time() - t0:.0f} s); land-cover check')
    lc, lmeta = landcover(len(axes))
    fin = json.loads((OUT / 'production' / 'final.json').read_text())
    with np.load(fin['models'][fin['primary']]['axes']['axes']) as a: var = np.asarray(a['scene_variance'], float)
    share = var / var.sum()
    meta = dict(model=fin['primary'], method=(f'distinctive terms: top vs bottom {int(DECILE * 100)} % of captions by the frozen view score (capture-mass weighted); log-odds of presence '
                f'with an informative Beta prior (strength {PRIOR_A:g} captions at the corpus rate), within source x caption-model strata, inverse-variance combined; '
                f'>= {MIN_SUPPORT} captions in the pole; themes: top {THEME_TERMS} terms with z >= {THEME_Z:g}, image-level NPMI, average linkage cut at NPMI {NPMI_LINK}; '
                'eligible non-test captions only (language test block unread); verbatim measured phrases'),
                captions=G['captions_meta'], vocabulary=len(G['vocab']), strata=G['skeys'], landcover=lmeta,
                parameters=dict(decile=DECILE, min_support=MIN_SUPPORT, vocab_min=VOCAB_MIN, prior_a=PRIOR_A, min_stratum=MIN_STRATUM, top=TOP,
                                theme_terms=THEME_TERMS, theme_z=THEME_Z, npmi_link=NPMI_LINK, min_cell_captures=MIN_CELL_CAPTURES),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    axes_out = {str(a): dict(variance_share=round(float(share[a]), 6), **res[a], landcover=lc[a]) for a in axes}
    (DEST / 'words_v2_by_axis.json').write_text(json.dumps(dict(meta=meta, axes=axes_out)))
    render([res[a] for a in axes], [lc[a] for a in axes], meta, share)
    log(f'written to {DEST} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
