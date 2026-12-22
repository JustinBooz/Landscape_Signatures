# Term sheets for the environment-axes frames (user 2026-09-08: "include them, top terms — we need to
# mask capture nuisance terms and triangulate meaning/concepts"). Per axis pole: channel A captions
# top-20 (z, FWER *), channel B region tokens top-20 (contrast), channel C direction top-20 (corr, *);
# capture-class terms marked; words shared by all present channels ("tri"). Read-only over the
# existing outputs; writes env_axes/term_sheets/<frame>_terms.{md,parquet}. Run from graph_pipeline/.
import json, os, pandas as pd
R = 'outputs_v2_7b/env_axes'
cap = set(l.strip().lower() for l in open(f'{R}/capture_terms.txt') if l.strip())
def is_cap(t): return any(w in cap for w in str(t).lower().replace('-', ' ').split())
STOP = {"a", "an", "the", "of", "in", "on", "at", "and", "with", "to", "day", "setting", "scene", "view"}
def words(ts): return set(w for t in ts for w in str(t).lower().replace('-', ' ').split()) - STOP
os.makedirs(f'{R}/term_sheets', exist_ok=True)
summary = []
for fr in ('F3', 'FD', 'FDt', 'FDp'):
    if not os.path.exists(f'{fr}' if False else f'{R}/{fr}/env_axes_table.parquet') and not os.path.exists(f'{R}/{fr}/direction_terms.json'):
        continue
    A = json.load(open(f'{R}/{fr}/pole_terms.json'))['poles'] if os.path.exists(f'{R}/{fr}/pole_terms.json') else {}
    B = json.load(open(f'{R}/{fr}/channel_b/pole_terms_b.json'))['poles'] if os.path.exists(f'{R}/{fr}/channel_b/pole_terms_b.json') else {}
    C = json.load(open(f'{R}/{fr}/direction_terms.json'))['names'] if os.path.exists(f'{R}/{fr}/direction_terms.json') else {}
    tab = pd.read_parquet(f'{R}/{fr}/env_axes_table.parquet').set_index('axis') if os.path.exists(f'{R}/{fr}/env_axes_table.parquet') else None
    keys = sorted(set(A) | set(C), key=int)
    rows = []; lines = [f'# {fr} — term sheet (A captions top-20 · B region tokens top-20 · C direction top-20)',
                        '\nA = (z, FWER-significant *); B = contrast; C = (corr, significant *); ⚑ = capture-class term; tri = words shared by every channel present.\n']
    for k in keys:
        bar = float(tab.bar[int(k)]) if tab is not None else float('nan')
        badges = (f'apparatus {"⚑" if tab.capture_suspect[int(k)] else "–"}, seasonal {"❄" if tab.seasonal[int(k)] else "–"}') if tab is not None else ''
        lines.append(f'\n## axis {fr}-{k} (bar {bar:.2f}; {badges})')
        for pole in ('pos', 'neg'):
            a = [(x['term'], x['z'], x['sig']) for x in A.get(k, {}).get(pole, {}).get('top', [])]
            b = [(x['term'], x['contrast']) for x in B.get(k, {}).get(pole, {}).get('top', [])]
            c = [(x['term'], x.get('corr', x.get('cos')), x['sig']) for x in C.get(k, {}).get(pole, {}).get('top', [])]
            chans = [words([t for t, *_ in ch]) for ch in (a, b, c) if ch]
            tri = sorted(set.intersection(*chans)) if len(chans) > 1 else []
            capw = sorted(set(t for t, *_ in a + b + c if is_cap(t)))
            lines.append(f'\n**{"+" if pole == "pos" else "−"} pole** · tri: {" · ".join(tri) or "—"} · capture terms: {" · ".join(capw) or "—"}')
            if a: lines.append('- A: ' + ' · '.join(f'{t}({z:+.1f}{"*" if s else ""}){"⚑" if is_cap(t) else ""}' for t, z, s in a))
            if b: lines.append('- B: ' + ' · '.join(f'{t}({v:+.3f}){"⚑" if is_cap(t) else ""}' for t, v in b))
            if c: lines.append('- C: ' + ' · '.join(f'{t}({v:+.2f}{"*" if s else ""}){"⚑" if is_cap(t) else ""}' for t, v, s in c))
            rows.append({'frame': fr, 'axis': int(k), 'pole': pole, 'bar': bar, 'A_top20': [t for t, *_ in a], 'A_z': [z for _, z, _ in a], 'A_sig': [s for *_, s in a],
                         'B_top20': [t for t, _ in b], 'B_contrast': [v for _, v in b], 'C_top20': [t for t, *_ in c], 'C_corr': [v for _, v, _ in c], 'C_sig': [s for *_, s in c],
                         'tri_words': tri, 'capture_terms': capw, 'n_A_sig': int(sum(s for *_, s in a)), 'n_C_sig': int(sum(s for *_, s in c))})
    d = pd.DataFrame(rows)
    # whole-vocabulary agreement (Spearman over all 11,571 terms per pole) when the full vectors exist
    import numpy as np
    from scipy.stats import spearmanr
    fa = np.load(f'{R}/{fr}/channel_a_full.npz') if os.path.exists(f'{R}/{fr}/channel_a_full.npz') else None
    fb = np.load(f'{R}/{fr}/channel_b/channel_b_full.npz') if os.path.exists(f'{R}/{fr}/channel_b/channel_b_full.npz') else None
    fc = pd.read_parquet(f'{R}/{fr}/term_coordinates.parquet') if os.path.exists(f'{R}/{fr}/term_coordinates.parquet') else None
    # each frame's full vectors carry their OWN term list (the vocabulary was re-scored 11,571 → 13,460 terms
    # between the F3/FDt runs and the FD run); never assume the current vocabulary.parquet
    voc = (fa['terms'] if fa is not None else fb['terms'] if fb is not None else
           pd.read_parquet('outputs_v2_vitl/region_terms/vocabulary.parquet').term.to_numpy()).astype(str)
    if fa is not None and fb is not None and not np.array_equal(fa['terms'], fb['terms']):
        raise RuntimeError(f'{fr}: channel A and B term lists differ — rebuild one of them')
    capmask = np.array([is_cap(t) for t in voc])
    import hashlib
    vsha = hashlib.sha1("\n".join(voc).encode()).hexdigest()
    rho_ab, rho_ac, rho_bc, full_rows = [], [], [], []
    for r in rows:
        k, j, sign = r['axis'], 0 if r['pole'] == 'pos' else 1, 1.0 if r['pole'] == 'pos' else -1.0
        va = fa['z'][k, j] if fa is not None and k < fa['z'].shape[0] and not np.isnan(fa['z'][k, j, 0]) else None
        vb = fb['contrast'][k, j] if fb is not None and k < fb['contrast'].shape[0] else None
        vc = sign * fc[f'c{k:02d}'].to_numpy() if fc is not None and f'c{k:02d}' in fc and len(fc) == len(voc) else None
        rho_ab.append(float(spearmanr(va, vb).statistic) if va is not None and vb is not None else np.nan)
        rho_ac.append(float(spearmanr(va, vc).statistic) if va is not None and vc is not None else np.nan)
        rho_bc.append(float(spearmanr(vb, vc).statistic) if vb is not None and vc is not None else np.nan)
        if va is not None or vb is not None or vc is not None:
            full_rows.append(pd.DataFrame({'frame': fr, 'axis': k, 'pole': r['pole'], 'term': voc, 'is_capture': capmask,
                                           'A_z': va if va is not None else np.nan, 'A_p': fa['p'][k, j] if va is not None else np.nan,
                                           'B_contrast': vb if vb is not None else np.nan, 'C_corr': vc if vc is not None else np.nan}))
    d['rho_AB_full'], d['rho_AC_full'], d['rho_BC_full'] = rho_ab, rho_ac, rho_bc
    d['vocab_sha1'] = vsha; d['n_terms'] = len(voc)
    if full_rows:
        pd.concat(full_rows).to_parquet(f'{R}/term_sheets/{fr}_full.parquet', index=False)
    d.to_parquet(f'{R}/term_sheets/{fr}_terms.parquet', index=False)
    lines.insert(2, f'Whole-vocabulary agreement (Spearman over all terms, per pole; NaN where a full vector is absent): '
                    f'median ρ(A,B) {np.nanmedian(rho_ab) if np.isfinite(rho_ab).any() else float("nan"):.3f}, '
                    f'ρ(A,C) {np.nanmedian(rho_ac) if np.isfinite(rho_ac).any() else float("nan"):.3f}, '
                    f'ρ(B,C) {np.nanmedian(rho_bc) if np.isfinite(rho_bc).any() else float("nan"):.3f}. Full vectors: {fr}_full.parquet')
    open(f'{R}/term_sheets/{fr}_terms.md', 'w').write('\n'.join(lines) + '\n')
    summary.append({'frame': fr, 'poles': len(d), 'poles_with_tri': int((d.tri_words.str.len() > 0).sum()), 'poles_with_capture_terms': int((d.capture_terms.str.len() > 0).sum()),
                    'A_sig_terms': int(d.n_A_sig.sum()), 'C_sig_terms': int(d.n_C_sig.sum()),
                    'vocab_sha1': vsha[:8], 'n_terms': int(len(voc)),
                    'rho_AB_median': float(np.nanmedian(rho_ab)) if np.isfinite(rho_ab).any() else None, 'rho_AC_median': float(np.nanmedian(rho_ac)) if np.isfinite(rho_ac).any() else None, 'rho_BC_median': float(np.nanmedian(rho_bc)) if np.isfinite(rho_bc).any() else None})
json.dump(summary, open(f'{R}/term_sheets/summary.json', 'w'), indent=1); print(summary)
