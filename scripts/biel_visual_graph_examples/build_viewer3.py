"""Interactive example viewer, attention edition (presentation helper; not part of g1).  Usage: build_viewer3.py OUT.html

Fields (33 x 33, Gaussian-smoothed with sigma = 1 cell for display, rescaled between the 40th and 99.7th percentile):
  received   attention each patch receives from all patches at layer 6 / 12 / 18 / 24 (frozen ViT-L tower, head mean, patch keys)
  sent       for a hovered node: the mean attention its patches send to every patch (same layer)
  word       cosine of each patch's DINO.txt-aligned vector with a measured term vector (inherited association)
Graph: parts (teacher layer-12 nested cuts, levels 1-3) and connected regions as nodes at their centroids; links = attention between nodes at
the chosen layer, aggregated exactly from the patch attention (mean over the source node's patches of the mass on the target's patches),
ranked by density (mass / target area) so small attended details are not swamped by large areas; raw mass shown in the card.
Matches: per-cell contribution of every arrangement correspondence (contribution spread evenly over the node's cells) on both photographs."""
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path[:0] = ['/home/jubooz/landscape_signatures/scripts/biel_visual_graph', '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane', str(Path(__file__).parent)]
import engine as EN
from biel_visual_graph import graph as G
from build_examples import JOBS, UPLOAD_JOB, REFUSED_JOB, b64, maps_for
from build_viewer import teacher_image, attrs, u8, specific

ATT = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022/examples_attention'); LAYERS = (6, 12, 18, 24)


def field(v, sig=1.0, lo=40, hi=99.7):
    v = ndimage.gaussian_filter(np.asarray(v, np.float64).reshape(33, 33), sig).reshape(-1); a, b = np.percentile(v, lo), np.percentile(v, hi)
    return u8(np.clip((v - a) / max(b - a, 1e-12), 0, 1))


def analyse(eng, kind, key, label, sub):
    t, pp12, counts, normal, horizon, tier, crop, card = teacher_image(eng, kind, key)
    z = np.load(ATT / f'{key}.npz'); P = z['pp'].astype(np.float32)   # (4, 1089, 1089) conditional patch attention
    g = G.build(t, eng.Tm, eng.terms); u = G.unit(t['al_q']); ret = np.asarray(t['support33']) >= .5; nret = int(ret.sum()); slot = np.asarray(t['slot'])
    received = [field(P[i].mean(0)) for i in range(4)]
    groups = {}
    for L in (1, 2, 3):
        nodes = []
        for gid in sorted({int(s >> (3 - L)) for s in slot[ret & (slot >= 0)]}):
            cells = np.flatnonzero(ret & (slot >= 0) & ((slot >> (3 - L)) == gid)); p = [q for q in g['parts'] if q['id'] == f'p{L}.{gid}'][0]
            nodes.append(dict(id=f'p{L}.{gid}', level=L, parent=None if L == 1 else f'p{L - 1}.{gid >> 1}', pieces=p['n_components'], words=[dict(t=w['term'], s=w['score']) for w in (p['words'] or [])[:6]], _cells=cells,
                              **({'teacher': p['teacher_part_measurement']} if L == 3 and p.get('teacher_part_measurement') else {}), **attrs(cells, t, normal, horizon, tier, nret)))
        groups[L] = nodes
    groups[4] = [dict(id=n['id'], level=4, parent=f'p3.{n["slot"]}', words=[dict(t=w['term'], s=w['score']) for w in (n['words'] or [])[:6]], _cells=np.asarray(n['cells']), **attrs(n['cells'], t, normal, horizon, tier, nret)) for n in g['nodes'] if n['n_cells'] >= 2]
    levels = {}; terms = {}
    for L, nodes in groups.items():
        F = np.stack([(lambda f: f / np.linalg.norm(f))(u[n['_cells']].mean(0)) for n in nodes]); specific(eng, nodes, F)
        for n in nodes:
            for w in n['specific'][:2] + n['words'][:1]: terms[w['t']] = terms.get(w['t'], 0) + 1
        att = []
        for i in range(4):
            M = np.stack([P[i][n['_cells']].mean(0) for n in nodes])                     # node -> cell
            for n, m in zip(nodes, M): n.setdefault('sent', []).append(field(m))
            W = np.stack([M[:, n['_cells']].sum(1) for n in nodes], 1)                    # node -> node mass
            area = np.array([n['cells'] for n in nodes], np.float64) / 1089; att.append(dict(mass=np.round(W, 4).tolist(), density=np.round(W / area[None, :], 3).tolist()))
        for n in nodes: n.pop('_cells')
        levels[L] = dict(nodes=nodes, att=att)
    rel = [dict(a=x['a'], b=x['b'], depth=x['relative_depth'], occl=x['occlusion'], touch=x['touch']) for x in g['part_relations']['items'] if x['both_present']]
    al = u; words = []
    for term, _ in sorted(terms.items(), key=lambda kv: -kv[1])[:28]:
        v = eng.Tm[eng.terms.index(term)]; words.append(dict(t=term, heat=field(al @ v, 0.8, 40, 99.7)))
    return dict(key=key, kind=kind, label=label, sub=sub, crop=b64(crop, 86), received=received, levels=levels, rel=rel, words=words,
                counts=dict(retained=nret, components=g['counts']['components'], single=g['counts']['single_cell_components']), card=card)


def contribution(nodes_cells, items):
    m = np.zeros(1089)
    for cells, v in items: m[np.asarray(cells)] += v / max(len(cells), 1)
    return field(m, 1.0, 40, 99.7)


def blob(cells):
    m = np.zeros(1089); m[np.asarray(cells)] = 1; v = ndimage.gaussian_filter(m.reshape(33, 33), 1.0).reshape(-1); return u8(np.clip(v / max(v.max(), 1e-12), 0, 1))


def example(eng, kind, key, label, sub, qxy, note):
    query = dict(work=str(JOBS / key / 'work')) if kind == 'upload' else dict(image=key); sr = eng.search(query); pg = eng.page(sr['search_id'], 1, 3)
    Q = analyse(eng, kind, key, label, sub); qcells = {n['id']: n for n in eng.archived_graph(key)['nodes']} if kind == 'image' else {n['id']: n for n in json.load(open(JOBS / key / 'work/graph.json'))['nodes']}
    matches = []
    for r in pg['results']:
        ev = eng.match_evidence(sr['search_id'], r['rank']); rid = r['image']['reference_id']; rg = {n['id']: n for n in eng.archived_graph(rid)['nodes']}
        plan = sorted(ev['evidence']['arrangement_plan'], key=lambda e: -e['contribution_position'])
        qmap = contribution(None, [(qcells[e['query_node']]['cells'], e['contribution_position']) for e in plan if e['query_node'] in qcells])
        rmap = contribution(None, [(rg[e['reference_node']]['cells'], e['contribution_position']) for e in plan if e['reference_node'] in rg])
        top = []
        for e in plan[:8]:
            a, b = qcells.get(e['query_node']), rg.get(e['reference_node'])
            if a is None or b is None: continue
            top.append(dict(q=e['query_node'], r=e['reference_node'], qx=a['centre_crop_px'][0], qy=a['centre_crop_px'][1], rx=b['centre_crop_px'][0], ry=b['centre_crop_px'][1], qs=a['share'], rs=b['share'],
                            qblob=blob(a['cells']), rblob=blob(b['cells']), qw=[w['term'] for w in (a['words'] or [])[:2]], rw=[w['term'] for w in (b['words'] or [])[:2]], mass=round(e['mass'], 4), c=round(e['content_similarity'], 3), p=round(e['position_agreement'], 3), contrib=round(e['contribution_position'], 4)))
        matches.append(dict(rank=r['rank'], scores=r['scores'], image=r['image'], crop=b64(Image.open(io.BytesIO(eng.crop_bytes(rid))).convert('RGB'), 84), qmap=qmap, rmap=rmap, top=top,
                            cov=dict(weak=round(ev['evidence']['coverage']['weakly_similar_transported_mass'], 3), kappa=round(ev['evidence']['coverage']['kappa'], 3)), total=round(sum(e['contribution_position'] for e in plan), 4)))
    mp = maps_for(eng, sr['search_id'], query, qxy)
    return dict(q=Q, matches=matches, maps=dict(observed=mp['observed'], model=mp['model'], obins=mp['obins'], mbins=mp['mbins']), note=note, pool=sr['stage1']['pool'], k=sr['total'])


def refused(eng):
    w = JOBS / REFUSED_JOB / 'work'; z = np.load(w / 'teacher.npz'); sc = np.asarray(z['recomputed_mask_scores'], np.float32)
    cls = ['E' if z['E'][k] else ('C' if z['C'][k] else ('U' if z['U'][k] else 'X')) for k in range(64)]
    return dict(crop=b64(Image.open(w / 'crop.png'), 86), cls=cls, land=[None if not np.isfinite(v) else round(float(v), 3) for v in sc[:, 1]], nuis=[None if not np.isfinite(v) else round(float(v), 3) for v in sc[:, 0]])


def main():
    out = Path(sys.argv[1]); eng = EN.Engine(); panel = json.load(open('/home/jubooz/landscape_signatures/v2_data/biel_visual_graph_tool_20261022/panel.json')); ex = []
    ex.append(example(eng, 'upload', UPLOAD_JOB, 'A forest road, uploaded from outside Biel', 'National Google photograph 46, about 40 km from Biel and never part of the Biel reference: upright crop, a fresh teacher pass on the 4090, then matching against all 220,105 eligible Biel photographs.', None,
                      'This photograph lies outside the frame: the maps show where comparable arrangements occur in Biel, not where it was taken.'))
    for stratum, label in (('term:building', 'A Biel street with buildings'), ('term:water', 'A Biel view with water')):
        r = [x for x in panel['rows'] if x['stratum'] == stratum][0]; i = eng.ref_pos(r['reference_id']); c = eng.ref_card(i)
        ex.append(example(eng, 'image', r['reference_id'], label, f'Panel row chosen by the registered rule (strongest image-level association with "{stratum.split(":")[1]}" in a seeded sample). {c["provider"].capitalize()}, {c["captured_at"][:10]}. The photograph itself and its own capture are excluded from its matches.',
                          (float(eng.e[i]), float(eng.n[i])), 'The open circle on both maps marks this photograph\'s camera position.'))
    data = dict(examples=ex, refused=refused(eng), layers=list(LAYERS))
    page = Path(__file__).with_name('viewer3_template.html').read_text().replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')))
    out.write_text(page); print(out, round(out.stat().st_size / 1e6, 2), 'MB')


if __name__ == '__main__': main()
