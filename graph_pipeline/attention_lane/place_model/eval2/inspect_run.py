"""Internal inspection interface (directive 2026-09-30 23:37, priority 6): for a finished experiment-2 run, retrieval by the full
model's scene code against the content-prior model's code, with the evidence behind each match: the photographs (from the
Biel crop cache), the shared recurring patterns (when `patterns_sae.pt` exists), the shared cell atoms, the directed relations
that agree, and the block / provider / capture of every scene. Queries are outer-test scenes; the gallery is inner train + val
(never the same 500 m block as the query), so a match is never a repeated frame. Failures and counterexamples are part of the
page: the queries with the largest disagreement between the two models are listed first.
Writes <run>/inspect/<name>.html (self-contained, thumbnails inline) and <run>/inspect/<name>.json (the same evidence as data).
Usage: python -m eval2.inspect_run --run <run dir> --root <generation> --tokens <tokens dir> --n-queries 24 [--device cuda]
"""
import argparse, base64, io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[0].parent)); sys.path.insert(0, str(HERE.parents[2] / 'native33'))
import dataset as D, train as TR, model as M
from eval2 import relations as RL, probes as PR, patterns2 as PT
from eval2.model2 import PlaceEncoder2
from eval2.train2 import encode_all
CACHE = Path('/media/jubooz/DISK_3/biel_native33/crops')


def load_model(rdir, name, T, sets, cfg, device):
    ck = torch.load(rdir / f'{name}_model.pt', map_location=device, weights_only=False); vocab = TR.VocabMap(T['atom_ids_raw'][sets['train']], T['e_cell'][sets['train']]); assert np.array_equal(vocab.atoms, np.asarray(ck['vocab_atoms']))
    m = PlaceEncoder2(vocab.size - 1, mode=ck['mode'], d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(device); m.load_state_dict(ck['state']); m.eval(); return m, vocab


def thumbs(global_indexes, size=176):
    """JPEG thumbnails (base64) from the crop cache; missing rows get a grey box."""
    import tarfile
    from PIL import Image
    idx = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob('*.index.parquet'))], ignore_index=True).set_index('global_index'); out = {}; want = {}
    for g in global_indexes:
        if g in idx.index: r = idx.loc[g]; want.setdefault(r.cache_shard, {})[r.member] = g
    for shard, members in want.items():
        with tarfile.open(CACHE / shard) as tf:
            for m in tf:
                g = members.get(m.name)
                if g is None: continue
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'); im.thumbnail((size, size)); b = io.BytesIO(); im.save(b, format='JPEG', quality=80); out[g] = base64.b64encode(b.getvalue()).decode()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--root', required=True); ap.add_argument('--tokens', required=True); ap.add_argument('--city', default='biel'); ap.add_argument('--n-queries', type=int, default=24); ap.add_argument('--k', type=int, default=5); ap.add_argument('--device', default='cpu'); ap.add_argument('--name', default='retrieval_test_queries'); ap.add_argument('--seed', type=int, default=20260930); a = ap.parse_args()
    run = Path(a.run); rdir = run / 'main'; device = torch.device(a.device); binding = json.loads((run / 'binding.json').read_text()); cfg = binding['cfg']
    scope = json.loads((Path(a.root) / 'scope.json').read_text()); city_filter = None
    c = D.load_cache(a.tokens, None); keep = np.isin(c['global_index'], pd.read_parquet(rdir / 'partition.parquet').global_index.to_numpy()); c = {k: v[keep] for k, v in c.items()}
    if 'grid' in c: M.set_grid(int(np.asarray(c['grid']).ravel()[0]))
    rel = TR.relation_tables(a.root); T = TR.build_tensors(c, rel); n = len(c['global_index'])
    part = pd.read_parquet(rdir / 'partition.parquet').set_index('global_index').loc[c['global_index']]; split = part.split.to_numpy(); blocks = part.block.to_numpy(); buffered = part.test_buffered.to_numpy()
    sets = dict(train=np.flatnonzero(split == 'train'), val=np.flatnonzero(split == 'val'), test=np.flatnonzero((split == 'test') & ~buffered))
    full, vocab = load_model(rdir, 'full', T, sets, cfg, device); prior, _ = load_model(rdir, 'content_nuisance', T, sets, cfg, device)
    enc = {nm: {k: encode_all(mdl, T, sets[k], vocab, device) for k in sets} for nm, mdl in (('full', full), ('prior', prior))}
    gal = np.concatenate([sets['train'], sets['val']]); codes = {nm: dict(gal=np.concatenate([enc[nm]['train']['image'], enc[nm]['val']['image']]), test=enc[nm]['test']['image']) for nm in enc}
    def nn(nm, qi, k):
        q = codes[nm]['test'][qi]; g = codes[nm]['gal']; d = np.linalg.norm(g - q, axis=1); d[blocks[gal] == blocks[sets['test'][qi]]] = np.inf; order = np.argsort(d)[:k]; return gal[order], d[order]
    rng = np.random.default_rng(a.seed); qs = rng.choice(len(sets['test']), min(a.n_queries * 4, len(sets['test'])), replace=False)
    # disagreement between the two models' neighbour sets picks the queries shown first (counterexamples included by construction)
    dis = []
    for qi in qs: nf, _ = nn('full', qi, a.k); npr, _ = nn('prior', qi, a.k); dis.append(1 - len(set(nf) & set(npr)) / a.k)
    order = np.argsort(-np.array(dis)); qs = qs[order][:a.n_queries]; dis = np.array(dis)[order][:a.n_queries]
    # patterns (if the stage ran): profile per image
    pat = None
    if (rdir / 'patterns_sae.pt').exists() and (rdir / 'patterns.json').exists():
        pp = torch.load(rdir / 'patterns_sae.pt', map_location=device, weights_only=False); pp = {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in pp.items()}; pj = json.loads((rdir / 'patterns.json').read_text()); mu = np.array(pj['params']['mu'], np.float32); sd = np.array(pj['params']['sd'], np.float32)
        P = np.zeros((n, 8, enc['full']['test']['parts'].shape[-1]), np.float32)
        for k in sets: P[sets[k]] = enc['full'][k]['parts']
        feats = RL.part_features(T, np.arange(n), atom_cols=None); table = RL.directed_table(T, np.arange(n)); X, both = PT.pair_latents(P, feats, table); Xf = X.reshape(-1, X.shape[-1]); bf = both.reshape(-1); Z = np.zeros((len(Xf), pp['W_dec'].shape[0]), np.float32); Z[bf] = PT._encode(pp, (Xf[bf] - mu) / sd, device); pat = PT.image_profile(Z, bf, n, X.shape[1])
    # evidence per query
    atoms = [set(T['atom_ids_raw'][i][T['e_cell'][i]].ravel().tolist()) - {-1} for i in range(n)]
    rels = T['rel_depth']; items = []; need = set()
    for qi, dq in zip(qs, dis):
        q = int(sets['test'][qi]); rec = dict(query=int(c['global_index'][q]), source=str(c['source'][q]), block=int(blocks[q]), capture_date=str(c['capture_date'][q]), disagreement=float(dq), neighbours={}); need.add(int(c['global_index'][q]))
        for nm in ('full', 'prior'):
            ids, d = nn(nm, qi, a.k); L = []
            for j, dd in zip(ids, d):
                j = int(j); shared_atoms = len(atoms[q] & atoms[j]) / max(len(atoms[q] | atoms[j]), 1); ok = (rels[q] >= 0) & (rels[j] >= 0); rel_agree = float((rels[q][ok] == rels[j][ok]).mean()) if ok.any() else None
                shared_patterns = [int(x) for x in np.flatnonzero((pat[q] > 0) & (pat[j] > 0))][:12] if pat is not None else None
                L.append(dict(global_index=int(c['global_index'][j]), distance=float(dd), source=str(c['source'][j]), block=int(blocks[j]), capture_date=str(c['capture_date'][j]), shared_atom_jaccard=float(shared_atoms), depth_relation_agreement=rel_agree, shared_patterns=shared_patterns)); need.add(int(c['global_index'][j]))
            rec['neighbours'][nm] = L
        items.append(rec)
    th = thumbs(sorted(need)); out = run / 'inspect'; out.mkdir(exist_ok=True); (out / f'{a.name}.json').write_text(json.dumps(dict(run=str(run), n_queries=len(items), k=a.k, gallery_rows=int(len(gal)), items=items, written=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=1))
    def fmt(x): return '-' if x is None else f'{x:.2f}'
    def img(g): return f'<img src="data:image/jpeg;base64,{th[g]}" width="176">' if g in th else '<div style="width:176px;height:132px;background:#888"></div>'
    H = ['<html><head><meta charset="utf-8"><title>Biel retrieval inspection</title><style>body{font-family:sans-serif;background:#111;color:#ddd} .row{display:flex;gap:6px;margin:4px 0;align-items:flex-start} .card{font-size:11px;width:176px} .q{border:2px solid #fc0} h3{margin:16px 0 4px}</style></head><body>',
         f'<h2>Retrieval inspection: {len(items)} outer-test queries, gallery = inner train + val ({len(gal)} rows), never the query\'s own 500 m block; queries ordered by disagreement between the full model and the content prior</h2><p>Each neighbour card: distance in code space, provider, block, capture date, shared cell-atom Jaccard, agreement of directed depth relations, shared recurring patterns (ids) when the pattern stage ran. This page shows evidence, not a judgment: whether a neighbour is a useful arrangement precedent is a human question (human_validation: not_run).</p>']
    for it in items:
        H.append(f'<h3>query {it["query"]} · {it["source"]} · block {it["block"]} · {it["capture_date"]} · neighbour-set disagreement {it["disagreement"]:.2f}</h3>')
        for nm, label in (('full', 'full model (content + arrangement + geometry)'), ('prior', 'content + nuisance prior')):
            H.append(f'<div class="row"><div class="card q">{img(it["query"])}<br>query</div>' + ''.join(f'<div class="card">{img(nb["global_index"])}<br>{label if i == 0 else ""}<br>d {nb["distance"]:.2f} · {nb["source"]} · block {nb["block"]}<br>{nb["capture_date"]}<br>atoms J {nb["shared_atom_jaccard"]:.2f} · depth-rel agree {fmt(nb["depth_relation_agreement"])}<br>patterns {nb["shared_patterns"] if nb["shared_patterns"] is not None else "n/a"}</div>' for i, nb in enumerate(it['neighbours'][nm])) + '</div>')
    H.append('</body></html>'); (out / f'{a.name}.html').write_text('\n'.join(H)); print(f'wrote {out / a.name}.html and .json ({len(items)} queries, {len(th)} thumbnails)')


if __name__ == '__main__': main()
