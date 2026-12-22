#!/usr/bin/env python3
"""Review page for the proposed study panel (Claude, 2026-10-10). Reads proposal.json, diagnostics.json, pair_design_X.npy, frames.parquet
and images/ from the selection directory; writes review/index.html plus review/img/* for publication as a private artifact.
Municipality and canton from the BFS generalized municipal boundaries 2025 (LV95), the source the study menus used.
No names are invented: sites are identified by municipality, coordinates and measured values.
"""
import html, io, json, math, os, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

SEL = Path(os.environ.get('PANEL_OUT', '/media/jubooz/DISK_4/study_panel_20261010/selection')); REV = SEL / 'review'; IMGO = REV / 'img'
NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national')
PD = Path('/media/jubooz/DISK_4/human_study_panel_design_20261009'); OPT = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
BOUND = Path('/media/jubooz/DISK_2/proxy_data/bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip')
ENV = ['Building cover', 'Pre-1946 share of dated building area', 'Mean building footprint (m²)', 'Land-use entropy', 'NDVI', 'Forest cover',
       'Water cover', 'Road length (m/ha)', 'Elevation (m)', 'Residents per ha']
SOURCES = ['Google', 'Mapillary (360)', 'Mapillary (360, CH)', 'Apple', 'Commons', 'Flickr', 'Mapillary sequence', 'Mapillary']


def esc(x): return html.escape(str(x))


def lv95(v): return f"{int(round(v)):,}".replace(',', '’')


def municipalities(xy):
    import shapely
    with zipfile.ZipFile(BOUND) as z:
        m = next(n for n in z.namelist() if 'G1 20250101/Communes_G1_20250101_2056.geojson' in n); feats = json.loads(z.read(m))['features']
    geoms = shapely.from_geojson([json.dumps(f['geometry']) for f in feats]); tree = shapely.STRtree(geoms)
    out = []
    for e, n in xy:
        hit = tree.query(shapely.Point(e, n), predicate='within')
        if not len(hit):
            near = tree.query_nearest(shapely.Point(e, n), return_distance=True)   # generalized polygons can miss shore points
            # never name a Swiss commune for a point outside Switzerland (the first page did: two sites in France and Germany)
            hit = near[0] if len(near[0]) and float(near[1][0]) <= 200.0 else []
            if not len(hit):
                out.append(('outside Switzerland', '--')); continue
        p = feats[int(hit[0])]['properties'] if len(hit) else {}
        name, kt = p.get('GDENAME', '?'), p.get('KTKZ', '?')
        if name.endswith(f'({kt})'): name = name[:-len(kt) - 2].strip()
        out.append((name, kt))
    return out


def thumb(src, dest, width):
    im = Image.open(src).convert('RGB'); h = int(im.height * width / im.width); im.resize((width, h), Image.LANCZOS).save(dest, quality=82)


def loo(X, groups):
    """Drop in log det when one location's images (and all their pair rows) are removed."""
    k = 18; iu = np.triu_indices(k, 1); full = np.linalg.slogdet(X.T @ X)[1]; out = []
    for g in groups:
        keep = ~(np.isin(iu[0], g) | np.isin(iu[1], g)); out.append(float(full - np.linalg.slogdet(X[keep].T @ X[keep])[1]))
    return out


def main():
    REV.mkdir(exist_ok=True); IMGO.mkdir(exist_ok=True)
    P = json.loads((SEL / 'proposal.json').read_text()); D = json.loads((SEL / 'diagnostics.json').read_text()) if (SEL / 'diagnostics.json').exists() else None
    X = np.load(SEL / 'pair_design_X.npy'); frames = pd.read_parquet(SEL / 'frames.parquet')
    ids = np.load(NAT / 'capture_id.npy', mmap_mode='r'); order = np.argsort(ids)
    env = np.load(NAT / 'env10.npy', mmap_mode='r'); src = np.load(NAT / 'source.npy', mmap_mode='r'); season = np.load(NAT / 'season.npy', allow_pickle=True)
    def row(c): return int(order[np.searchsorted(np.asarray(ids)[order], c)])
    man = {r['scene_id']: r for r in json.loads((PD / 'sphere_faces/temporal_manifest.json').read_text())['records']}
    alt_caps = {a['capture_id'] for k, v in P['alternatives'].items() if k.startswith('single') for a in v}
    caps = [s['capture_id'] for s in P['singles']]
    allxy = [(s['e'], s['n']) for s in P['singles']] + [(p['e'], p['n']) for p in P['pairs']]
    altrows = {c: row(c) for c in alt_caps}
    alt_xy = {c: (float(np.load(NAT / 'e.npy', mmap_mode='r')[r]), float(np.load(NAT / 'n.npy', mmap_mode='r')[r])) for c, r in altrows.items()}
    names = municipalities(allxy + list(alt_xy.values())); nm_single = names[:len(allxy)]; nm_alt = dict(zip(alt_xy.keys(), names[len(allxy):]))
    groups = [[i] for i in range(12)] + [[12, 13], [14, 15], [16, 17]]; contrib = loo(X, groups)
    def views(c):
        f = frames[frames.capture_id == c].sort_values('view_in_capture'); out = []
        for r in f.itertuples():
            s = SEL / 'images' / f'{r.global_index}.jpg'
            if s.exists():
                d = IMGO / f'{r.global_index}.jpg'
                if not d.exists(): thumb(s, d, 360)
                out.append((f'img/{d.name}', r))
        return out
    def pano(scene_id, width=1100):
        r = man[scene_id]; s = Path(r['image']); d = IMGO / f'pano_{r["asset_key"]}.jpg'
        if not d.exists(): thumb(s, d, width)
        return f'img/{d.name}'
    def envline(rw):
        v = np.asarray(env[rw], float); bits = []
        for name, x, fmt in ((ENV[0], v[0], '{:.0%}'), (ENV[5], v[5], '{:.0%}'), (ENV[8], v[8], '{:,.0f} m'), (ENV[9], v[9], '{:,.1f}'), (ENV[4], v[4], '{:.2f}')):
            if np.isfinite(x): bits.append(f'<span class="kv"><span>{esc(name)}</span><b>{fmt.format(x)}</b></span>')
        return ''.join(bits)
    iu = np.triu_indices(18, 1)
    label = [f'S{i + 1}' for i in range(12)] + [f'P{j + 1} {k}' for j in range(3) for k in ('before', 'after')]
    # examples of measured agreement and disagreement (cross-location pairs only)
    cross = X[:, 5] == 0; rk = lambda v: (np.argsort(np.argsort(v)) + 0.5) / len(v)
    vis = rk(np.hypot(X[:, 1], X[:, 2])); envr = rk(X[:, 4]); geor = rk(X[:, 3])
    ex = []
    for title, score in (('Look alike to the model, different surroundings', (1 - vis) + envr), ('Look different to the model, similar surroundings', vis + (1 - envr)),
                         ('Look alike to the model, far apart in geographic profile', (1 - vis) + geor), ('Similar geographic profile, look different', vis + (1 - geor))):
        s = np.where(cross, score, -np.inf); i = int(np.argmax(s)); ex.append((title, i))
    # ---------------------------------------------------------------------------------------------------- html
    css = """
:root{--bg:#f4f6f4;--panel:#ffffff;--fg:#17201c;--muted:#5b6862;--line:#d9e0dc;--accent:#24614f;--accent-soft:#e3efe9;--warn:#9a5b12;
--display:'Archivo',system-ui,sans-serif;--body:'Source Sans 3',system-ui,sans-serif;--mono:'IBM Plex Mono',ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#101513;--panel:#161d1a;--fg:#e3e9e5;--muted:#9aa8a1;--line:#2a3430;--accent:#79bfa6;--accent-soft:#1d2c26;--warn:#e0a35a;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#101513;--panel:#161d1a;--fg:#e3e9e5;--muted:#9aa8a1;--line:#2a3430;--accent:#79bfa6;--accent-soft:#1d2c26;--warn:#e0a35a;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:16px/1.55 var(--body)}
.wrap{max-width:1180px;margin:0 auto;padding-inline:16px;padding-block:28px 64px;display:grid;gap:40px}
h1,h2,h3{font-family:var(--display);text-wrap:balance;margin:0}h1{font-size:2rem;font-weight:700;letter-spacing:-.01em}h2{font-size:1.35rem;font-weight:650}h3{font-size:1.02rem;font-weight:650}
p{margin:0;max-width:72ch}.lede{color:var(--muted);font-size:1.05rem}.muted{color:var(--muted)}.mono,.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
section{display:grid;gap:16px}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;display:grid;gap:2px}.stat b{font-family:var(--mono);font-size:1.25rem}
.stat span{color:var(--muted);font-size:.85rem}.eyebrow{text-transform:uppercase;letter-spacing:.08em;font-size:.75rem;color:var(--accent);font-weight:600}
.sites{display:grid;gap:14px}.site{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px;display:grid;gap:10px;min-width:0}
.site header{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:baseline}.tag{font-family:var(--mono);font-weight:600;color:var(--accent);background:var(--accent-soft);border-radius:4px;padding:1px 7px}
.strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px}.strip img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:3px;display:block}
.pano{display:grid;gap:4px}.pano img{width:100%;border-radius:3px;display:block}.pano figcaption{font-size:.85rem;color:var(--muted)}
.kvs{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:.88rem}.kv span{color:var(--muted);margin-right:5px}.kv b{font-family:var(--mono);font-weight:500}
a{color:var(--accent)}a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--panel)}table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{font-weight:600;color:var(--muted);font-size:.8rem;text-transform:uppercase;letter-spacing:.05em}
td.num,th.num{text-align:right}.alts{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}.alt{display:grid;gap:3px;font-size:.82rem}
.alt img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:3px}.examples{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
.ex{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;display:grid;gap:8px;min-width:0}.ex .two{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.ex img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:3px}details{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
summary{cursor:pointer;font-weight:600}ul{margin:0;padding-left:20px;display:grid;gap:4px;max-width:80ch}.warn{color:var(--warn)}
"""
    fonts = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;650;700&family=IBM+Plex+Mono:wght@400;500;600&family=Source+Sans+3:wght@400;600&display=swap">'
    rp = P.get('random_panels_screening', {}); par = P['parameters']
    stats = [(f"{P['log_det_exact']:.2f}", 'pair-design criterion, log det (exact)'),
             (f"{P['log_det_screening']:.2f} vs {rp.get('median', float('nan')):.2f}", 'screening optimum vs median of 300 random panels'),
             (f"{rp.get('max', float('nan')):.2f}", 'best of 300 random panels (screening)'),
             (f"{P['eligible_singles']:,}".replace(',', '’'), 'eligible national single-scene candidates'),
             (str(P['temporal_pairs']), 'inventoried before/after pairs scored')]
    if D:
        pc = D['proposal_percentile']
        stats += [(f"{(1 - pc['coverage']) * 100:.1f} %", 'of random panels cover the national range of scenes worse than this panel'),
                  (f"{pc['info_environment'] * 100:.0f} %", 'of random panels have less spread in surroundings across locations'),
                  (f"{pc['info_geography'] * 100:.0f} %", 'of random panels have less spread in geographic profile'),
                  (f"{pc['info_model'] * 100:.0f} %", 'of random panels have less spread on the leading model axes')]
    parts = [f'<title>QUALISCAPES Stimulus Panel</title><style>{css}</style>{fonts}<div class="wrap">',
             '<header style="display:grid;gap:10px"><span class="eyebrow">Human study · proposal for review</span><h1>QUALISCAPES stimulus panel</h1>'
             '<p class="lede">Eighteen images at fifteen locations: twelve single scenes and three before/after pairs, chosen together from the frozen landscape model '
             'and national environmental measurements so that the similarity judgments can separate what each explanation predicts. You make the final qualitative choices; '
             'every slot lists ranked alternatives.</p></header>',
             '<section><div class="stats">' + ''.join(f'<div class="stat"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in stats) + '</div></section>']
    if D:
        pc = D['proposal_percentile']
        parts.append('<section><h2>Read this first: information versus coverage</h2>'
                     f'<p>This exploratory panel seeks to distinguish four explanations of similarity (content, configuration, geographic profile, surroundings) '
                     f'in a single similarity-judgment model: its criterion is far above every random panel. The price is range. It is drawn from a middle band of everyday, '
                     f'road-centred scenes: {100 * (1 - pc["coverage"]):.1f} % of random panels cover the national range of scenes worse than it does, and only '
                     f'{100 * pc["info_environment"]:.0f} % have less spread in surroundings across locations. No high alpine, lakeshore or historic centre scene is in it.</p>'
                     '<p>If the study should also represent the range of Swiss landscapes, the next step is a variant that keeps as much of this information as possible '
                     'while requiring coverage and surroundings spread at least as good as a typical random panel. That changes the objective you chose, so it is your decision.</p></section>')
    # proposed singles
    parts.append('<section><h2>Proposed single scenes</h2><p class="muted">Four corpus views per capture (the model profile is their mean). '
                 '“Adds” is the drop in the criterion if this location were removed; larger means the location carries more of the set\'s information.</p><div class="sites">')
    for i, s in enumerate(P['singles']):
        c = s['capture_id']; rw = row(c); mn, kt = nm_single[i]; v = views(c)
        date = str(v[0][1].capture_date)[:10] if v else ''
        parts.append(f'<article class="site"><header><span class="tag">S{i + 1}</span><h3>{esc(mn)} ({esc(kt)})</h3>'
                     f'<span class="mono muted">E {lv95(s["e"])} · N {lv95(s["n"])}</span>'
                     f'<a href="https://map.geo.admin.ch/#/map?center={s["e"]:.0f},{s["n"]:.0f}&z=11" target="_blank" rel="noopener">map</a>'
                     f'<span class="muted">{esc(SOURCES[int(src[rw])])} · {esc(date)} · {esc(season[rw])}</span><span class="mono">adds {contrib[i]:.3f}</span></header>'
                     f'<div class="strip">' + ''.join(f'<img src="{p}" alt="View {k + 1} of capture {c}" loading="lazy">' for k, (p, _) in enumerate(v)) + '</div>'
                     f'<div class="kvs">{envline(rw)}</div></article>')
    parts.append('</div></section>')
    # proposed pairs
    parts.append('<section><h2>Proposed before/after pairs</h2><p class="muted">Apple Look Around panoramas at one location (within the accepted 10 m tolerance), '
                 'scored through the frozen model. Within a pair the geographic profile and surroundings are identical, so its similarity judgment compares observed images while those predictors remain fixed. Capture, season and lighting differences remain possible explanations.</p><div class="sites">')
    for j, p in enumerate(P['pairs']):
        mn, kt = nm_single[12 + j]; a = 12 + 2 * j; r = np.flatnonzero((iu[0] == a) & (iu[1] == a + 1))[0]
        parts.append(f'<article class="site"><header><span class="tag">P{j + 1}</span><h3>{esc(mn)} ({esc(kt)})</h3>'
                     f'<span class="mono muted">E {lv95(p["e"])} · N {lv95(p["n"])}</span>'
                     f'<a href="https://map.geo.admin.ch/#/map?center={p["e"]:.0f},{p["n"]:.0f}&z=11" target="_blank" rel="noopener">map</a>'
                     f'<span class="mono">adds {contrib[12 + j]:.3f}</span><span class="mono muted">content change {X[r, 1]:.3f} · configuration change {X[r, 2]:.3f}</span></header>'
                     f'<figure class="pano" style="margin:0"><img src="{pano(p["before"])}" alt="Before panorama" loading="lazy"><figcaption>Before · {esc(p["before_date"][:10])}</figcaption></figure>'
                     f'<figure class="pano" style="margin:0"><img src="{pano(p["after"])}" alt="After panorama" loading="lazy"><figcaption>After · {esc(p["after_date"][:10])}</figcaption></figure></article>')
    parts.append('</div></section>')
    # examples
    def img_of(idx):
        if idx < 12:
            v = views(P['singles'][idx]['capture_id']); return v[0][0] if v else ''
        j = (idx - 12) // 2; key = 'before' if (idx - 12) % 2 == 0 else 'after'; return pano(P['pairs'][j][key])
    parts.append('<section><h2>What the set lets you compare</h2><p class="muted">The four distances vary across the 153 image pairs and are only weakly related, '
                 'so agreement and disagreement between the model and the measurements both occur. The most extreme cross-location cases:</p><div class="examples">')
    for title, i in ex:
        a, b = int(iu[0][i]), int(iu[1][i])
        parts.append(f'<div class="ex"><h3>{esc(title)}</h3><div class="two"><img src="{img_of(a)}" alt="{esc(label[a])}"><img src="{img_of(b)}" alt="{esc(label[b])}"></div>'
                     f'<span class="mono" style="font-size:.85rem">{esc(label[a])} · {esc(label[b])}: content {X[i, 1]:.3f}, configuration {X[i, 2]:.3f}, geography {X[i, 3]:.3f}, surroundings {X[i, 4]:.3f}</span></div>')
    parts.append('</div>')
    corr = P['predictor_correlations']
    parts.append('<div class="tablewrap"><table><thead><tr><th>Distance pair</th><th class="num">Correlation across 153 image pairs</th></tr></thead><tbody>' +
                 ''.join(f'<tr><td>{esc(k.replace("d_", "").replace("~", " and "))}</td><td class="num">{v:+.2f}</td></tr>' for k, v in corr.items()) + '</tbody></table></div></section>')
    # alternatives
    parts.append('<section><h2>Alternatives for each slot</h2><p class="muted">Ranked by the criterion with the other fourteen locations fixed; '
                 'the number is the change in log det against the proposal (closer to zero is nearly as informative). Alternatives are at least '
                 f'{par["min_sep_m"]:.0f} m from each other.</p>')
    for i in range(12):
        al = P['alternatives'][f'single_{i}']
        parts.append(f'<details><summary>S{i + 1} · {esc(nm_single[i][0])}: {len(al)} alternatives</summary><div class="alts" style="margin-top:10px">')
        for a in al:
            v = views(a['capture_id']); mn, kt = nm_alt.get(a['capture_id'], ('?', '?')); e, n = alt_xy[a['capture_id']]
            im = f'<img src="{v[0][0]}" alt="Capture {a["capture_id"]}" loading="lazy">' if v else ''
            parts.append(f'<div class="alt">{im}'
                         f'<b>{esc(mn)} ({esc(kt)})</b><span class="mono">{a["delta_logdet"]:+.3f}</span>'
                         f'<a class="mono" href="https://map.geo.admin.ch/#/map?center={e:.0f},{n:.0f}&z=11" target="_blank" rel="noopener">E {lv95(e)} · N {lv95(n)}</a></div>')
        parts.append('</div></details>')
    for j in range(3):
        al = P['alternatives'][f'pair_{j}']
        parts.append(f'<details><summary>P{j + 1} · {esc(nm_single[12 + j][0])}: {len(al)} alternative pairs</summary><div class="tablewrap" style="margin-top:10px"><table><tbody>' +
                     ''.join(f'<tr><td class="mono">{esc(a["pair_id"][:28])}…</td><td class="num mono">{a["delta_logdet"]:+.3f}</td></tr>' for a in al) + '</tbody></table></div></details>')
    parts.append('</section>')
    # method
    parts.append('<section><h2>How the set was chosen</h2><ul>'
                 '<li><b>Objective (your ruling 10 Oct, “Both”).</b> Maximise log det(X′X) over all 153 image pairs, X = [1, content distance, configuration distance, '
                 'geographic-profile distance, surroundings distance, before/after indicator, single-versus-pair indicator]: an exploratory design under a linear similarity-judgment model. National screening and restricted exact reranking do not establish a global optimum. '
                 'The last term keeps the distance effects from being read off the difference between single scenes and before/after images. '
                 'Site-level coverage and spread are reported beside it, not optimised.</li>'
                 '<li><b>Distances.</b> Content and configuration: the two blocks of the model\'s native coordinates (2,048 and 64). Geographic profile: the model\'s geographic prediction at the '
                 'location (exact, 8 dimensions). Surroundings: ten measurements within 1,024 m (building cover, pre-1946 share, footprint, land-use mix, NDVI, forest, water, roads, elevation, residents), '
                 'each as a national percentile.</li>'
                 f'<li><b>Candidates.</b> Every Google Street View or Apple Look Around panorama in Switzerland taken in summer, like every before/after image '
                 f'(user-contributed 360° captures were left out after a first draw picked church interiors and blurred helmet-camera footage), '
                 f'excluding enclosed views (fewer than {par["usable_min"]:.0f} of 64 cells kept as exterior, the lowest value among the views reviewed as exterior), '
                 f'captures within 20 m of a motorway or expressway (they are recaptured on foot), captures whose 1,024 m surroundings reach beyond the national border (the surroundings come from Swiss registers, which are empty abroad) and the most extreme 0.5 % of profiles. Locations at least {par["min_sep_m"]:.0f} m apart.</li>'
                 f'<li><b>Search.</b> Exchange from {par["multistart"]} random starts over all candidates, then exact re-scoring on the full 2,112 axes. A local optimum, not a proven global one.</li>'
                 '<li><b>Not claimed.</b> Pairs of images share participants and images, so they are not independent; the criterion treats them as if they were. No participant precision or power is claimed. '
                 'The model\'s profiles are not validated predictions of human attention; that is what the study tests.</li></ul></section>')
    parts.append('<section><h2>Still open</h2><ul><li>Your qualitative choice among the proposal and its alternatives (scene content, framing, anything the numbers cannot see).</li>'
                 '<li>Field check of access and recapture conditions at each single-scene location; the model profile comes from the existing capture\'s date and season.</li>'
                 '<li>Full 360° panoramas for the chosen single scenes from the providers\' exact panorama IDs (the page shows the four corpus views).</li>'
                 f'<li>Whether {par["min_sep_m"]:.0f} m minimum separation is right; the selection can be rerun at 10 m or 5 km.</li></ul></section></div>')
    (REV / 'index.html').write_text('\n'.join(parts))
    size = sum(f.stat().st_size for f in IMGO.iterdir()) + (REV / 'index.html').stat().st_size
    print(json.dumps(dict(page=str(REV / 'index.html'), images=len(list(IMGO.iterdir())), bytes=size)))


if __name__ == '__main__':
    main()
