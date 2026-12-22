"""Example image analyses of the Biel visual-graph backend (g1) as one self-contained HTML page (presentation helper; not part of g1).

Renders, from the live engine and stored upload analyses: the scored crop with its retained cells, level-3 parts and component boundaries; the
part table with inherited words and teacher depth summaries; measured relations; the top-3 combined matches with numbered correspondences
(arrangement plan) on both crops; the observed map (200 m) and the model map (200 m) as separate SVG panels; a refused upload with its 8 x 8
exterior mask.  Usage: build_examples.py OUT.html"""
import base64, html, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path[:0] = ['/home/jubooz/landscape_signatures/scripts/biel_visual_graph', '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane']
import engine as EN
from biel_visual_graph import graph as G, maps as MP

JOBS = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/service_eng/jobs')
UPLOAD_JOB, REFUSED_JOB = 'o05__YexQ5ycmjSCH3nUsURYr04iUe9Q', 'lw8H9RR4UV-edCxsAwpdAADnxK2uDPHb'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']   # categorical slots 1-8 (validated order)
E = EDGES = G.EDGES
try: FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15); FONT_S = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 13)
except OSError: FONT = FONT_S = ImageFont.load_default()


def rgb(h, a=255): h = h.lstrip('#'); return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)
def b64(im, q=84): b = io.BytesIO(); im.convert('RGB').save(b, 'JPEG', quality=q); return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()
def esc(s): return html.escape(str(s))


def boundary_segments(lab):
    """Cell-edge segments where 4-neighbours carry different labels (both >= 0)."""
    L = np.asarray(lab).reshape(33, 33); segs = []
    for r in range(33):
        for c in range(33):
            if c < 32 and L[r, c] != L[r, c + 1] and L[r, c] >= 0 and L[r, c + 1] >= 0: segs.append(((E[c + 1], E[r]), (E[c + 1], E[r + 1])))
            if r < 32 and L[r, c] != L[r + 1, c] and L[r, c] >= 0 and L[r + 1, c] >= 0: segs.append(((E[c], E[r + 1]), (E[c + 1], E[r + 1])))
    return segs


def outline(draw, cells, color, width=3, ox=0):
    m = np.zeros(1089, bool); m[cells] = True; M = m.reshape(33, 33)
    for r in range(33):
        for c in range(33):
            if not M[r, c]: continue
            if c == 0 or not M[r, c - 1]: draw.line([(ox + E[c], E[r]), (ox + E[c], E[r + 1])], fill=color, width=width)
            if c == 32 or not M[r, c + 1]: draw.line([(ox + E[c + 1], E[r]), (ox + E[c + 1], E[r + 1])], fill=color, width=width)
            if r == 0 or not M[r - 1, c]: draw.line([(ox + E[c], E[r]), (ox + E[c + 1], E[r])], fill=color, width=width)
            if r == 32 or not M[r + 1, c]: draw.line([(ox + E[c], E[r + 1]), (ox + E[c + 1], E[r + 1])], fill=color, width=width)


def label(draw, xy, text, fill=(255, 255, 255, 255), font=None):
    font = font or FONT; x, y = xy
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1): draw.text((x + dx, y + dy), text, font=font, fill=(10, 14, 20, 255), anchor='mm')
    draw.text((x, y), text, font=font, fill=fill, anchor='mm')


def overlay(crop, g):
    """Crop with level-3 part colours on retained cells, darkened / hatched excluded cells, component boundaries, ids of large components."""
    base = crop.convert('RGBA'); ov = Image.new('RGBA', base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    comp = np.array(g['grid']['component_of_cell']); excl = np.array(g['grid']['exclusion_of_cell']); slot_of = {i: n['slot'] for i, n in enumerate(g['nodes'])}
    for cell in range(1089):
        r, c = divmod(cell, 33); box = [E[c], E[r], E[c + 1] - 1, E[r + 1] - 1]
        if comp[cell] >= 0: d.rectangle(box, fill=rgb(CAT[slot_of[int(comp[cell])]], 92))
        else:
            d.rectangle(box, fill=(15, 18, 24, 150))
            d.line([(box[0], box[3]), (box[2], box[1])], fill=(255, 255, 255, 110), width=1)
    for a, b in boundary_segments(comp): d.line([a, b], fill=(255, 255, 255, 235), width=2)
    for n in g['nodes']:
        if n['n_cells'] >= 30: label(d, n['centre_crop_px'], n['id'], font=FONT_S)
    return Image.alpha_composite(base, ov)


def composite(qcrop, rcrop, ev, qnodes, rnodes, k=6):
    """Query | reference with the k largest arrangement correspondences outlined, numbered and joined."""
    gap = 14; W = 518 * 2 + gap; im = Image.new('RGBA', (W, 518), (0, 0, 0, 0)); im.paste(qcrop.convert('RGBA'), (0, 0)); im.paste(rcrop.convert('RGBA'), (518 + gap, 0))
    dim = Image.new('RGBA', im.size, (0, 0, 0, 70)); im = Image.alpha_composite(im, dim); d = ImageDraw.Draw(im)
    corr = sorted(ev['arrangement_plan'], key=lambda e: -e['contribution_position'])[:k]; rows = []
    for j, e in enumerate(corr):
        col = rgb(CAT[j]); qn, rn = qnodes.get(e['query_node']), rnodes.get(e['reference_node'])
        if qn is None or rn is None: continue
        outline(d, qn['cells'], col, 3, 0); outline(d, rn['cells'], col, 3, 518 + gap)
        q = tuple(np.mean([[ (E[c % 33] + E[c % 33 + 1]) / 2, (E[c // 33] + E[c // 33 + 1]) / 2] for c in qn['cells']], 0)); r = tuple(np.mean([[ (E[c % 33] + E[c % 33 + 1]) / 2 + 518 + gap, (E[c // 33] + E[c // 33 + 1]) / 2] for c in rn['cells']], 0))
        d.line([q, r], fill=col[:3] + (200,), width=max(2, int(2 + 10 * e['mass']))); label(d, q, str(j + 1)); label(d, r, str(j + 1))
        rows.append(dict(n=j + 1, color=CAT[j], q=e['query_node'], r=e['reference_node'], mass=e['mass'], c=e['content_similarity'], p=e['position_agreement'], contrib=e['contribution_position'],
                         rwords=', '.join(w['term'] for w in (rn.get('words') or [])[:3])))
    return im, rows


def bins(vals, k=5):
    v = np.asarray([x for x in vals if x > 0]);
    if not len(v): return [1e-9] * (k - 1)
    return list(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1]))


def binof(x, edges): return int(np.searchsorted(edges, x, side='right'))


def map_svg(kind, fp, items, cov, query_xy=None):
    """Square 15 km frame; LV95 north up. items: list of (e, n, size_m, value, cls, title)."""
    S = 300.0; sx = lambda e: (e - fp['e_min']) / fp['width_m'] * S; sy = lambda n: (fp['n_max'] - n) / fp['width_m'] * S; out = []
    out.append(f'<svg viewBox="-6 -6 {S + 12:.0f} {S + 12:.0f}" class="map" role="img" aria-label="{esc(kind)} map of the 15 km Biel frame">')
    out.append(f'<rect x="0" y="0" width="{S}" height="{S}" class="frame"/>')
    for e0, n0, s in cov: out.append(f'<rect x="{sx(e0):.2f}" y="{sy(n0 + s):.2f}" width="{s / fp["width_m"] * S:.2f}" height="{s / fp["width_m"] * S:.2f}" class="cov"/>')
    for e0, n0, s, cls, title in items: out.append(f'<rect x="{sx(e0):.2f}" y="{sy(n0 + s):.2f}" width="{s / fp["width_m"] * S:.2f}" height="{s / fp["width_m"] * S:.2f}" class="{cls}"><title>{esc(title)}</title></rect>')
    if query_xy is not None: x, y = sx(query_xy[0]), sy(query_xy[1]); out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="qdot"><title>query photograph camera position</title></circle>')
    out.append(f'<g class="scalebar"><line x1="8" y1="{S - 10}" x2="{8 + 5000 / fp["width_m"] * S:.1f}" y2="{S - 10}"/><text x="8" y="{S - 15}">5 km</text></g><text x="{S - 6}" y="14" class="north" text-anchor="end">N ↑</text></svg>')
    return ''.join(out)


def maps_for(eng, sid, query, query_xy):
    fp = eng.fp; s = 200.0
    covd = eng.cov.den[s]; cov = [(fp['e_min'] + (k // 100000) * s, fp['n_min'] + (k % 100000) * s, s) for k in covd]
    om = eng.observed_map(sid, s); shares = [c['share'] for c in om['cells']]; ob = bins(shares)
    oitems = [(c['polygon']['lv95'][0][0], c['polygon']['lv95'][0][1], s, f'o{binof(c["share"], ob)}', f'{c["matched_captures"]} matched of {c["reference_captures"]} reference captures (share {c["share"]:.3f}); best rank {c["best_rank"]}') for c in om['cells']]
    mm = eng.model_map(query, s); masses = [n['shared']['mass'] for n in mm['nodes'] if n['rankable'] and n['shared']]; mb = bins(masses); mitems = []
    for n in mm['nodes']:
        e0, n0 = n['lv95'][0] - s / 2, n['lv95'][1] - s / 2
        if n['withheld']: mitems.append((e0, n0, s, 'mw', f'withheld ({n["flag"]}): no shared value; observed snapping mass {n["observed_snapping"]["mass"]:.4f}'))
        elif not n['rankable']: mitems.append((e0, n0, s, 'mx', f'other overlap component: not comparable with the main component; mass {n["shared"]["mass"]:.4f}'))
        else: mitems.append((e0, n0, s, f'm{1 + binof(n["shared"]["mass"], mb)}' if n['shared']['mass'] > 0 else 'm0', f'model mass {n["shared"]["mass"]:.4f} (summary lower bound {n["shared"]["summary_mass"]:.4f}); {n["captures"]} captures; {n["flag"]}{"; prior-sensitive" if n["prior_sensitive"] else ""}'))
    return dict(observed=map_svg('observed', fp, oitems, cov, query_xy), model=map_svg('model', fp, mitems, [], query_xy), obins=ob, mbins=mb, om=om, mm=mm)


def legend(prefix, edges, fmt):
    lo = [0.0] + list(edges); hi = list(edges) + [None]; cells = []
    for i, (a, b) in enumerate(zip(lo, hi)): cells.append(f'<span class="lg"><i class="{prefix}{i}"></i>{fmt(a)}{"+" if b is None else "–" + fmt(b)}</span>')
    return ''.join(cells)


def mlegend(edges):
    lo = [0.0] + list(edges); hi = list(edges) + [None]
    return ''.join(f'<span class="lg"><i class="m{i + 1}"></i>{"&gt;" + format(a, ".4f") if b is None else format(a, ".4f") + "–" + format(b, ".4f")}</span>' for i, (a, b) in enumerate(zip(lo, hi)))


def example(eng, kind, title, subtitle, query, crop, g, qxy, note):
    sr = eng.search(query); pg = eng.page(sr['search_id'], 1, 3); qnodes = {n['id']: n for n in g['nodes']}; matches = []
    for r in pg['results']:
        ev = eng.match_evidence(sr['search_id'], r['rank']); rnodes = ev['reference']['nodes']; rcrop = Image.open(io.BytesIO(eng.crop_bytes(r['image']['reference_id'])))
        im, rows = composite(crop, rcrop, ev['evidence'], qnodes, rnodes); matches.append(dict(img=b64(im, 80), r=r, rows=rows, cov=ev['evidence']['coverage']))
    mp = maps_for(eng, sr['search_id'], query, qxy)
    parts3 = sorted([p for p in g['parts'] if p['level'] == 3], key=lambda p: -p['n_cells'])
    big = sorted(g['nodes'], key=lambda n: -n['n_cells'])[:6]; bigids = {n['id'] for n in big}
    edges = sorted([e for e in g['edges']['items'] if e['a'] in bigids and e['b'] in bigids and e['adjacent']], key=lambda e: -e['contact_edges'])[:6]
    rels = [x for x in g['part_relations']['items'] if x['both_present'] and (x['relative_depth'] or x['occlusion'])][:6]
    return dict(kind=kind, title=title, subtitle=subtitle, note=note, overlay=b64(overlay(crop, g)), crop=b64(crop), g=g, parts3=parts3, edges=edges, rels=rels, matches=matches, maps=mp, search=sr)


def section_html(i, x):
    g = x['g']; c = g['counts']; out = [f'<section class="ex" id="ex{i}"><header class="exh"><p class="eyebrow">{esc(x["kind"])}</p><h2>{esc(x["title"])}</h2><p class="sub">{esc(x["subtitle"])}</p></header>']
    out.append('<div class="two"><figure class="fig"><div class="pair"><img src="%s" alt="scored crop"><img src="%s" alt="crop with retained cells coloured by level-3 part and component boundaries"></div>'
               '<figcaption>Left: the 518 × 518 crop the teacher scores. Right: retained cells coloured by level-3 part, white lines between connected components, hatched cells excluded by the exterior mask; labels on components of 30 cells or more.</figcaption></figure>' % (x['crop'], x['overlay']))
    out.append(f'<div class="facts"><dl class="kv"><div><dt>Retained cells</dt><dd>{c["retained_cells"]} / 1089</dd></div><div><dt>Components</dt><dd>{c["components"]}</dd></div><div><dt>Single-cell components</dt><dd>{c["single_cell_components"]}</dd></div><div><dt>Part nodes (levels 1–3)</dt><dd>{c["parts"]}</dd></div></dl>')
    out.append('<table class="t"><thead><tr><th>Part</th><th class="n">Share</th><th class="n">Pieces</th><th>Strongest inherited words</th><th>Teacher depth</th></tr></thead><tbody>')
    for p in x['parts3']:
        dep = p.get('teacher_part_measurement') or {}; dtxt = f"{dep.get('tier') or 'none'}{', ' + format(dep['distance_m'], '.0f') + ' m' if dep.get('distance_m') is not None else ''}"
        out.append(f'<tr><td><span class="sw" style="background:{CAT[p["group"]]}"></span><code>{esc(p["id"])}</code></td><td class="n">{p["share"] * 100:.0f}%</td><td class="n">{p["n_components"]}</td><td>{esc(", ".join(w["term"] for w in (p["words"] or [])[:3]))}</td><td>{esc(dtxt)}</td></tr>')
    out.append('</tbody></table></div></div>')
    out.append('<div class="two rel"><div><h3>Measured relations between the largest components</h3><table class="t"><thead><tr><th>A → B</th><th>Vertical</th><th>Horizontal</th><th class="n">Contact edges</th><th class="n">Visual sim.</th></tr></thead><tbody>')
    for e in x['edges']: out.append(f'<tr><td><code>{esc(e["a"])} → {esc(e["b"])}</code></td><td>{esc(e["vertical"])}</td><td>{esc(e["horizontal"])}</td><td class="n">{e["contact_edges"]}</td><td class="n">{e["visual_similarity"]:.2f}</td></tr>')
    out.append('</tbody></table><p class="cap">Image-plane geometry of the teacher\'s regions; "above" means B lies more than a tenth of the frame lower.</p></div>')
    out.append('<div><h3>Teacher part relations (MoGe-3 depth)</h3><table class="t"><thead><tr><th>Parts</th><th>Relative depth</th><th>Occlusion</th><th>Touch</th></tr></thead><tbody>')
    for r in x['rels']: out.append(f'<tr><td><code>{esc(r["a"])} · {esc(r["b"])}</code></td><td>{esc(r["relative_depth"] or "unsupported")}</td><td>{esc(r["occlusion"] or "unsupported")}</td><td>{"yes" if r["touch"] else ("no" if r["touch"] is False else "unsupported")}</td></tr>')
    if not x['rels']: out.append('<tr><td colspan="4">No supported depth or occlusion relation for this image (missing, never zero).</td></tr>')
    out.append('</tbody></table><p class="cap">Monocular estimates shown as evidence; they never enter a match score.</p></div></div>')
    out.append(f'<h3>Top three matches in the Biel reference (combined score, {x["search"]["total"]} candidates re-ranked of {x["search"]["stage1"]["pool"]:,} eligible)</h3><div class="matches">')
    for m in x['matches']:
        r = m['r']; im = r['image']; s = r['scores']
        out.append(f'<article class="match"><img src="{m["img"]}" alt="query and reference with numbered correspondences"><div class="mh"><span class="rank">#{r["rank"]}</span>'
                   f'<span class="chip">combined <b>{s["combined"]:.3f}</b></span><span class="chip">content <b>{s["content"]:.3f}</b></span><span class="chip">arrangement <b>{s["arrangement"]:.3f}</b></span>'
                   f'<span class="meta">{esc(im["provider"])} · {esc(im["captured_at"][:10])} · capture {im["capture"]}</span></div><ol class="corr">')
        for row in m['rows']: out.append(f'<li><span class="sw" style="background:{row["color"]}"></span><code>{esc(row["q"])}</code> ↔ <code>{esc(row["r"])}</code> <span class="dim">mass {row["mass"]:.2f} · content {row["c"]:.2f} · position {row["p"]:.2f}</span> <span class="words">{esc(row["rwords"])}</span></li>')
        out.append(f'</ol><p class="cap">Left: query; right: reference. Lines join matched regions (width ∝ transported mass). Weakly similar mass {m["cov"]["weakly_similar_transported_mass"]:.2f}; kappa {m["cov"]["kappa"]:.3f}.</p></article>')
    out.append('</div>')
    mp = x['maps']; fmt3 = lambda v: f'{v:.3f}'
    out.append('<div class="maps"><figure><figcaption><b>Observed comparable photographs.</b> Top 200 results, one per capture, per 200 m cell over the reference captures there. Grey: cells with reference photographs but no match; blank: no photographs (sampling gap).</figcaption>'
               f'{mp["observed"]}<div class="legend">{legend("o", mp["obins"], fmt3)}<span class="lg"><i class="cov"></i>no match</span></div></figure>')
    out.append('<figure><figcaption><b>Modelled comparable conditions.</b> The finished field\'s mass on the 16 prototype photographs nearest this image\'s latent, per 200 m node. Not a probability of origin. Dashed: withheld nodes.</figcaption>'
               f'{mp["model"]}<div class="legend"><span class="lg"><i class="m0"></i>0</span>{mlegend(mp["mbins"])}<span class="lg"><i class="mw"></i>withheld</span></div></figure></div>')
    if x['note']: out.append(f'<p class="note">{esc(x["note"])}</p>')
    out.append('</section>'); return ''.join(out)


def refused_html(eng):
    w = JOBS / REFUSED_JOB / 'work'; z = np.load(w / 'teacher.npz'); crop = Image.open(w / 'crop.png').convert('RGBA'); ov = Image.new('RGBA', crop.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov); step = 518 / 8; n = dict(E=0, C=0, U=0, X=0)
    for k in range(64):
        r, c = divmod(k, 8); box = [c * step, r * step, (c + 1) * step - 1, (r + 1) * step - 1]
        if z['E'][k]: d.rectangle(box, outline=rgb('#1baf7a'), width=3); n['E'] += 1
        elif z['C'][k]: d.rectangle(box, fill=(227, 73, 72, 110)); n['C'] += 1
        elif z['U'][k]: d.rectangle(box, fill=(237, 161, 0, 110)); n['U'] += 1
        else: d.rectangle(box, fill=(15, 18, 24, 150)); n['X'] += 1
    im = Image.alpha_composite(crop, ov)
    return (f'<section class="ex" id="refused"><header class="exh"><p class="eyebrow">Upload refused</p><h2>A real photograph the exterior-support rule declines</h2>'
            f'<p class="sub">National photograph 102, outside the Biel frame. The teacher\'s 8 × 8 mask classes each block as landscape-consistent, capture-related (confound), uncertain or invalid. Analysis needs at least 8 landscape-consistent blocks and at most 8 uncertain ones.</p></header>'
            f'<div class="two"><figure class="fig narrow"><img src="{b64(im)}" alt="refused upload with 8 by 8 mask"><figcaption>Green outline: landscape-consistent; red: confound; amber: uncertain; dark: invalid.</figcaption></figure>'
            f'<div class="facts"><dl class="kv"><div><dt>Landscape-consistent blocks</dt><dd>{n["E"]} / 64</dd></div><div><dt>Confound</dt><dd>{n["C"]}</dd></div><div><dt>Uncertain</dt><dd>{n["U"]}</dd></div><div><dt>Invalid</dt><dd>{n["X"]}</dd></div></dl>'
            f'<p>The job ends as <code>unsupported</code> with code <code>mask_excluded</code> and recovery guidance. Nothing is matched or mapped: the reference itself only contains photographs this rule admitted (278,751 of 445,563 acquired renditions).</p></div></div></section>')


CSS = """
:root{--bg:#f5f6f4;--panel:#ffffff;--ink:#1b2128;--ink2:#4a5561;--muted:#7a8591;--rule:#d9dee3;--accent:#2a78d6;--cov:#e3e7ea;--frame:#8b96a1;
--o0:#cde2fb;--o1:#9ec5f4;--o2:#5598e7;--o3:#256abf;--o4:#104281;--m0:#eef0f1;--m1:#fbd9c7;--m2:#f5a77f;--m3:#eb6834;--m4:#b8461c;--m5:#7a2a0c;
--disp:"Chivo",ui-sans-serif,system-ui,sans-serif;--body:"Source Sans 3",ui-sans-serif,system-ui,sans-serif;--mono:"JetBrains Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121518;--panel:#1a1e22;--ink:#e6eaee;--ink2:#b3bcc5;--muted:#86909a;--rule:#2e353c;--accent:#5598e7;--cov:#2a3036;--frame:#6b7681;
--o0:#184f95;--o1:#256abf;--o2:#3987e5;--o3:#6da7ec;--o4:#b7d3f6;--m0:#24292e;--m1:#5c2410;--m2:#9a3c16;--m3:#d95926;--m4:#f08a5d;--m5:#f8c4a8;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121518;--panel:#1a1e22;--ink:#e6eaee;--ink2:#b3bcc5;--muted:#86909a;--rule:#2e353c;--accent:#5598e7;--cov:#2a3036;--frame:#6b7681;
--o0:#184f95;--o1:#256abf;--o2:#3987e5;--o3:#6da7ec;--o4:#b7d3f6;--m0:#24292e;--m1:#5c2410;--m2:#9a3c16;--m3:#d95926;--m4:#f08a5d;--m5:#f8c4a8;color-scheme:dark}
body{background:var(--bg);color:var(--ink);font-family:var(--body);font-size:16px;line-height:1.5;padding-block:28px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1180px;margin:0 auto;display:grid;gap:48px}
h1,h2,h3{font-family:var(--disp);text-wrap:balance;margin:0;line-height:1.15}
h1{font-size:clamp(28px,4vw,40px);font-weight:800;letter-spacing:-.01em}h2{font-size:clamp(22px,2.6vw,28px);font-weight:700}h3{font-size:17px;font-weight:700;margin-bottom:8px}
.lede{max-width:68ch;color:var(--ink2);margin:10px 0 0}.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin:0 0 6px}
.sub{color:var(--ink2);max-width:75ch;margin:6px 0 0}
.ex{display:grid;gap:22px;padding-top:28px;border-top:1px solid var(--rule)}
.two{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:24px;align-items:start}
@media (max-width:860px){.two{grid-template-columns:minmax(0,1fr)}}
.fig{margin:0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:6px}.pair img,.fig img{width:100%;height:auto;border-radius:4px;display:block}.narrow{max-width:420px}
figcaption,.cap{font-size:13.5px;color:var(--muted);margin-top:8px;max-width:75ch}
.facts{display:grid;gap:14px;min-width:0}
.kv{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:0}.kv div{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:8px 10px}
@media (max-width:560px){.kv{grid-template-columns:repeat(2,minmax(0,1fr))}}
.kv dt{font-size:12px;color:var(--muted)}.kv dd{margin:2px 0 0;font-family:var(--mono);font-size:18px;font-variant-numeric:tabular-nums}
.t{width:100%;border-collapse:collapse;font-size:14px}.t th{text-align:left;font-weight:600;color:var(--muted);font-size:12px;letter-spacing:.04em;text-transform:uppercase;border-bottom:1px solid var(--rule);padding:6px 6px}
.t td{border-bottom:1px solid var(--rule);padding:6px;vertical-align:top}.t .n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.facts,.rel>div{overflow-x:auto}code{font-family:var(--mono);font-size:12.5px}
.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.matches{display:grid;gap:22px}.match{display:grid;gap:8px}.match img{width:100%;height:auto;border-radius:4px;display:block}
.mh{display:flex;flex-wrap:wrap;gap:8px;align-items:center}.rank{font-family:var(--disp);font-weight:800;font-size:20px}
.chip{font-size:13px;border:1px solid var(--rule);background:var(--panel);border-radius:999px;padding:2px 10px;color:var(--ink2)}.chip b{color:var(--ink);font-variant-numeric:tabular-nums}
.meta{font-size:13px;color:var(--muted)}
.corr{margin:0;padding-left:20px;font-size:13.5px;display:grid;gap:2px}.dim{color:var(--muted);font-variant-numeric:tabular-nums}.words{color:var(--ink2);font-style:italic}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:24px}@media (max-width:760px){.maps{grid-template-columns:1fr}}
.maps figure{margin:0;display:grid;gap:8px;align-content:start}.maps figcaption{margin:0}
.map{width:100%;max-width:440px;height:auto;background:var(--panel);border:1px solid var(--rule);border-radius:6px}
.map .frame{fill:none;stroke:var(--frame);stroke-width:.8}.map .cov{fill:var(--cov)}.map .qdot{fill:none;stroke:var(--ink);stroke-width:2}
.map .scalebar line{stroke:var(--ink2);stroke-width:2}.map text{fill:var(--ink2);font-size:9px;font-family:var(--body)}
.o0{fill:var(--o0)}.o1{fill:var(--o1)}.o2{fill:var(--o2)}.o3{fill:var(--o3)}.o4{fill:var(--o4)}
.m0{fill:var(--m0)}.m1{fill:var(--m1)}.m2{fill:var(--m2)}.m3{fill:var(--m3)}.m4{fill:var(--m4)}.m5{fill:var(--m5)}.mw{fill:none;stroke:var(--frame);stroke-width:.5;stroke-dasharray:1.2 1}.mx{fill:var(--cov)}
.map rect:hover{stroke:var(--ink);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12.5px;color:var(--ink2)}.lg{display:inline-flex;align-items:center;gap:5px;font-variant-numeric:tabular-nums}
.lg i{display:inline-block;width:12px;height:12px;border-radius:2px;background:var(--panel);border:1px solid var(--rule)}
.lg i.o0{background:var(--o0)}.lg i.o1{background:var(--o1)}.lg i.o2{background:var(--o2)}.lg i.o3{background:var(--o3)}.lg i.o4{background:var(--o4)}.lg i.cov{background:var(--cov)}
.lg i.m0{background:var(--m0)}.lg i.m1{background:var(--m1)}.lg i.m2{background:var(--m2)}.lg i.m3{background:var(--m3)}.lg i.m4{background:var(--m4)}.lg i.m5{background:var(--m5)}.lg i.mw{border-style:dashed}
.note{font-size:14px;color:var(--ink2);border-left:3px solid var(--accent);padding:4px 0 4px 12px;max-width:80ch;margin:0}
.toc{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}.toc a{font-size:14px;color:var(--ink);text-decoration:none;border:1px solid var(--rule);background:var(--panel);border-radius:999px;padding:4px 12px}.toc a:hover,.toc a:focus-visible{border-color:var(--accent);outline:none}
.foot{font-size:13.5px;color:var(--muted);max-width:85ch;display:grid;gap:6px}
"""


def main():
    out = Path(sys.argv[1]); eng = EN.Engine(); panel = json.load(open('/home/jubooz/landscape_signatures/v2_data/biel_visual_graph_tool_20261022/panel.json'))
    ex = []
    w = JOBS / UPLOAD_JOB / 'work'; g = json.load(open(w / 'graph.json')); crop = Image.open(w / 'crop.png').convert('RGB')
    ex.append(example(eng, 'Real upload · outside Biel', 'A national photograph, analysed as an upload', 'Google street view 46 from the national corpus, about 40 km from Biel: never part of the Biel reference. Upright crop, fresh teacher pass on the 4090, then matching against all 220,105 eligible Biel photographs.',
                      dict(work=str(w)), crop, g, None, 'Because this photograph lies outside the frame, the maps show where comparable arrangements occur in Biel, not where the photograph was taken.'))
    for stratum, kind, title in (('term:building', 'Archived reference · Apple', 'A Biel street with buildings'), ('term:water', 'Archived reference · Mapillary', 'A Biel view with water')):
        r = [x for x in panel['rows'] if x['stratum'] == stratum][0]; i = eng.ref_pos(r['reference_id']); g = eng.archived_graph(r['reference_id']); crop = Image.open(io.BytesIO(eng.crop_bytes(r['reference_id'])))
        card = eng.ref_card(i)
        ex.append(example(eng, kind, title, f'Panel row chosen by the registered rule (highest image-level association with "{stratum.split(":")[1]}" in a seeded sample). {card["provider"]}, {card["captured_at"][:10]}, capture {card["capture"]}. The photograph itself, its pixel duplicates and its own capture are excluded from its matches.',
                          dict(image=r['reference_id']), crop, g, (float(eng.e[i]), float(eng.n[i])), 'The open circle on both maps marks this photograph\'s camera position.'))
    body = ['<title>Biel Graph Examples</title><meta name="claude:viewport-fit-sides" content="cover">',
            '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Chivo:wght@700;800&family=JetBrains+Mono:wght@400;500&family=Source+Sans+3:ital,wght@0,400;0,600;1,400&display=swap">',
            f'<style>{CSS}</style><div class="wrap"><header><p class="eyebrow">Biel visual-relationship backend · generation g1</p><h1>What the tool sees in a photograph</h1>',
            '<p class="lede">Three analyses from the engineered backend, plus one refusal. Each image is cut into the teacher\'s measured regions on a 33 × 33 grid; those regions and their image-plane relations are matched against the Biel reference; the matches are mapped, and the finished field model gives its own, separate comparison map. Words are inherited DINO.txt associations, not names.</p>',
            '<nav class="toc">' + ''.join(f'<a href="#ex{i}">{esc(x["title"])}</a>' for i, x in enumerate(ex)) + '<a href="#refused">A refused upload</a></nav></header>']
    body += [section_html(i, x) for i, x in enumerate(ex)]
    body.append(refused_html(eng))
    body.append('<footer class="foot"><p>Scores are explicit graph similarities (content of matched regions, their positions and their relative displacements) from exact optimal transport; the listed correspondences reconstruct each score. They do not explain the field model.</p>'
                '<p>Arrangement and combined modes re-rank a content shortlist of 300; measured recall against exhaustive ranking is incomplete for arrangement (see the generation\'s limitations). Model-map prototype sets are sensitive to small latent changes. Engineering compliance only: no human has judged whether these matches look comparable.</p>'
                '<p>Images: Apple, Google and Mapillary street-level imagery; licences as recorded per photograph. Private engineering page.</p></footer></div>')
    out.write_text(''.join(body)); print(out, round(out.stat().st_size / 1e6, 2), 'MB')


if __name__ == '__main__': main()
