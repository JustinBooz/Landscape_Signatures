"""Interactive example viewer of the Biel visual-graph backend (g1): soft per-part heat maps, hierarchical part nodes with measured attention
links drawn inside the photograph, node cards with spatial and linguistic attributes, matches shown as corresponding nodes inside both photos,
and the separate observed / model maps. Presentation helper only (not part of g1).  Usage: build_viewer.py OUT.html

Heat maps: for each part at the chosen level, the soft affinity of every retained cell to the part's mean teacher vector (softmax of cosines,
temperature 0.05) on the 33 x 33 grid, smoothed for display; the hard teacher cut stays available as the cell-grid view. Attention: the
teacher's ViT-L layer-12 mean conditional patch attention between parts (pp), aggregated exactly to coarser levels (query-count weighted mean,
key mass summed). Attributes come from the teacher's per-cell MoGe depth, surface-normal class and horizon class, the part's cells, and the
inherited DINO.txt words of its mean vector."""
import base64, html, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path[:0] = ['/home/jubooz/landscape_signatures/scripts/biel_visual_graph', '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane']
import engine as EN
from biel_visual_graph import graph as G, archive as AR, modelinput as MI
from build_examples import map_svg, bins, binof, JOBS, UPLOAD_JOB, REFUSED_JOB, b64, esc

TAU = 0.05
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
BUNDLE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
RC = np.stack([np.arange(1089) // 33, np.arange(1089) % 33], 1); EDG = G.EDGES
CX = (EDG[RC[:, 1]] + EDG[RC[:, 1] + 1]) / 2; CY = (EDG[RC[:, 0]] + EDG[RC[:, 0] + 1]) / 2


def u8(a): return base64.b64encode(np.clip(np.round(np.asarray(a, np.float64) * 255), 0, 255).astype(np.uint8).tobytes()).decode()


def teacher_image(eng, kind, key):
    """(teacher row t for graph.build, pp (8, 8) and counts (8,) of layer 12, per-cell normal / horizon / tier, crop image, card)."""
    if kind == 'upload':
        w = JOBS / key / 'work'; z = dict(np.load(w / 'teacher.npz')); meta = json.loads((w / 'teacher.json').read_text()); res = dict(z, camera=meta.get('camera'), status=meta.get('status'))
        der = MI.derive(res); t = AR.worker_row(res, der)
        return t, z['pp'][1], z['counts'][1], der['normal'], der['horizon'], der['tier'], Image.open(w / 'crop.png').convert('RGB'), None
    i = eng.ref_pos(key); r = int(eng.refs.row.values[i]); t = eng.bundle.teacher_row(r, key); z = eng.bundle.npz_row(r, ['pp', 'counts'])
    d = {k: np.load(BUNDLE / f'derived/{k}.npy', mmap_mode='r') for k in ('normal', 'horizon', 'tier')}
    return t, z['pp'][1], z['counts'][1], np.asarray(d['normal'][r]), np.asarray(d['horizon'][r]), np.asarray(d['tier'][r]), Image.open(io.BytesIO(eng.crop_bytes(key))).convert('RGB'), eng.ref_card(i)


def attrs(cells, t, normal, horizon, tier, nret):
    cells = np.asarray(cells); x, y = CX[cells], CY[cells]; r, c = RC[cells, 0], RC[cells, 1]
    dep = np.asarray(t['cell_depth'], np.float64).reshape(-1)[cells]; val = np.asarray(t['cell_valid'], np.float64).reshape(-1)[cells]; ok = np.isfinite(dep) & (dep > 0) & (val >= .5)
    hz = np.asarray(horizon)[cells]; hk = hz < 3; nm = np.asarray(normal)[cells]; nk = nm < 4; tr = np.asarray(tier)[cells]
    return dict(x=round(float(x.mean()), 1), y=round(float(y.mean()), 1), bbox=[int(EDG[c.min()]), int(EDG[r.min()]), int(EDG[c.max() + 1]), int(EDG[r.max() + 1])], cells=int(len(cells)), share=round(len(cells) / max(nret, 1), 4),
                depth_m=round(float(np.median(dep[ok])), 1) if ok.any() else None, depth_cells=int(ok.sum()),
                tiers={k: int((tr == i).sum()) for i, k in enumerate(('metric', 'rough', 'order only', 'none'))},
                horizon=None if not hk.any() else {k: round(float((hz[hk] == i).mean()), 3) for i, k in enumerate(('above', 'below', 'across'))},
                facing=None if not nk.any() else {k: round(float((nm[nk] == i).mean()), 3) for i, k in enumerate(('sideways', 'up', 'down', 'towards camera'))})


def specific(eng, nodes, F, k=4):
    """Per node: the inherited terms most specific to it among the photo's nodes of the same kind (raw cosine minus the mean cosine of the
    other nodes); verbatim terms with their raw scores. A display ordering of the same association scores, not a new measurement."""
    S = F @ eng.Tm.T
    for i, n in enumerate(nodes):
        others = np.delete(S, i, 0).mean(0) if len(S) > 1 else np.zeros(S.shape[1]); d = S[i] - others; o = np.argsort(-d)[:k]
        n['specific'] = [dict(t=eng.terms[j], s=round(float(S[i, j]), 4), d=round(float(d[j]), 4)) for j in o]


def analyse(eng, kind, key, label, sub, comp_ids=(), full=True):
    t, pp, counts, normal, horizon, tier, crop, card = teacher_image(eng, kind, key)
    g = G.build(t, eng.Tm, eng.terms); u = G.unit(t['al_q']); ret = np.asarray(t['support33']) >= .5; nret = int(ret.sum()); slot = np.asarray(t['slot'])
    levels = {}
    for L in (1, 2, 3):
        groups = sorted({int(s >> (3 - L)) for s in slot[ret & (slot >= 0)]}); feats = []; nodes = []
        for gid in groups:
            cells = np.flatnonzero(ret & (slot >= 0) & ((slot >> (3 - L)) == gid)); f = u[cells].mean(0); f /= np.linalg.norm(f); feats.append(f)
            p = [q for q in g['parts'] if q['id'] == f'p{L}.{gid}'][0]
            node = dict(id=f'p{L}.{gid}', level=L, group=gid, color=CAT[gid << (3 - L)], parent=None if L == 1 else f'p{L - 1}.{gid >> 1}', pieces=p['n_components'],
                        words=[dict(t=w['term'], s=w['score']) for w in (p['words'] or [])[:6]], **attrs(cells, t, normal, horizon, tier, nret))
            if L == 3 and p.get('teacher_part_measurement'): node['teacher'] = p['teacher_part_measurement']
            nodes.append(node)
        S = np.stack(feats) @ u.T; M = np.exp((S - S.max(0)) / TAU); M /= M.sum(0); M *= ret[None]
        for n, m in zip(nodes, M): n['heat'] = u8(m)
        specific(eng, nodes, np.stack(feats))
        # attention at this level: exact aggregation of the slot-level mean conditional attention (query-count weighted, key mass summed)
        W = np.zeros((len(groups), len(groups)))
        for a, ga in enumerate(groups):
            sa = [s for s in range(8) if (s >> (3 - L)) == ga and counts[s] > 0]
            for b, gb in enumerate(groups):
                sb = [s for s in range(8) if (s >> (3 - L)) == gb]
                W[a, b] = sum(counts[s] * pp[s, sb].sum() for s in sa) / max(sum(counts[s] for s in sa), 1e-9)
        levels[L] = dict(nodes=nodes, att=np.round(W, 4).tolist())
    rel = [dict(a=x['a'], b=x['b'], depth=x['relative_depth'], occl=x['occlusion'], touch=x['touch']) for x in g['part_relations']['items'] if x['both_present']]
    comps = []
    for n in g['nodes']:
        if (full and n['n_cells'] < 2 and n['id'] not in comp_ids) or (not full and n['id'] not in comp_ids): continue
        m = np.zeros(1089); m[n['cells']] = 1; blob = ndimage.gaussian_filter(m.reshape(33, 33), 0.9).reshape(-1); blob /= max(blob.max(), 1e-9)
        f = u[n['cells']].mean(0); f /= np.linalg.norm(f); aff = np.clip((u @ f - 0.2) / 0.6, 0, 1)
        comps.append(dict(id=n['id'], slot=n['slot'], words=[dict(t=w['term'], s=w['score']) for w in (n['words'] or [])[:4]], heat=u8(blob * (0.45 + 0.55 * aff) * ret), **attrs(n['cells'], t, normal, horizon, tier, nret)))
    if comps:
        F = np.stack([(lambda f: f / np.linalg.norm(f))(u[np.asarray(next(x for x in g['nodes'] if x['id'] == c['id'])['cells'])].mean(0)) for c in comps]); specific(eng, comps, F)
    contacts = [dict(a=e['a'], b=e['b'], k=e['contact_edges']) for e in G.build(t, edges='all')['edges']['items'] if e['adjacent']] if full else []
    return dict(key=key, kind=kind, label=label, sub=sub, crop=b64(crop, 86), retained=u8(ret), slot=slot.tolist(), levels=levels, rel=rel, comps=comps, contacts=contacts,
                counts=dict(retained=nret, components=g['counts']['components'], single=g['counts']['single_cell_components']), card=card)


def example(eng, kind, key, label, sub, qxy, note):
    query = dict(work=str(JOBS / key / 'work')) if kind == 'upload' else dict(image=key); sr = eng.search(query); pg = eng.page(sr['search_id'], 1, 3); matches = []; qcomp = set()
    evs = [eng.match_evidence(sr['search_id'], r['rank']) for r in pg['results']]
    for ev in evs: qcomp |= {e['query_node'] for e in ev['evidence']['arrangement_plan']}
    Q = analyse(eng, kind, key, label, sub, qcomp)
    for r, ev in zip(pg['results'], evs):
        corr = sorted(ev['evidence']['arrangement_plan'], key=lambda e: -e['contribution_position'])[:6]
        R = analyse(eng, 'image', r['image']['reference_id'], '', '', {e['reference_node'] for e in corr}, full=False)
        R.pop('levels'); R.pop('contacts'); R.pop('rel')
        matches.append(dict(rank=r['rank'], scores=r['scores'], image=r['image'], ref=R, corr=[dict(q=e['query_node'], r=e['reference_node'], mass=round(e['mass'], 4), c=round(e['content_similarity'], 3), p=round(e['position_agreement'], 3), contrib=round(e['contribution_position'], 4)) for e in corr],
                            cov=dict(weak=round(ev['evidence']['coverage']['weakly_similar_transported_mass'], 3), kappa=round(ev['evidence']['coverage']['kappa'], 3))))
    from build_examples import maps_for
    mp = maps_for(eng, sr['search_id'], query, qxy)
    return dict(q=Q, matches=matches, maps=dict(observed=mp['observed'], model=mp['model'], obins=mp['obins'], mbins=mp['mbins']), note=note, pool=sr['stage1']['pool'], k=sr['total'])


def refused(eng):
    w = JOBS / REFUSED_JOB / 'work'; z = np.load(w / 'teacher.npz'); sc = np.asarray(z['recomputed_mask_scores'], np.float32)
    cls = ['E' if z['E'][k] else ('C' if z['C'][k] else ('U' if z['U'][k] else 'X')) for k in range(64)]
    return dict(crop=b64(Image.open(w / 'crop.png'), 86), cls=cls, land=[None if not np.isfinite(v) else round(float(v), 3) for v in sc[:, 1]], nuis=[None if not np.isfinite(v) else round(float(v), 3) for v in sc[:, 0]])


HTML = Path(__file__).with_name('viewer_template.html').read_text()


def main():
    out = Path(sys.argv[1]); eng = EN.Engine(); panel = json.load(open('/home/jubooz/landscape_signatures/v2_data/biel_visual_graph_tool_20261022/panel.json')); ex = []
    ex.append(example(eng, 'upload', UPLOAD_JOB, 'A forest road, uploaded from outside Biel', 'National Google photograph 46, about 40 km from Biel and never part of the Biel reference: upright crop, a fresh teacher pass on the 4090, then matching against all 220,105 eligible Biel photographs.', None,
                      'This photograph lies outside the frame: the maps show where comparable arrangements occur in Biel, not where it was taken.'))
    for stratum, label in (('term:building', 'A Biel street with buildings'), ('term:water', 'A Biel view with water')):
        r = [x for x in panel['rows'] if x['stratum'] == stratum][0]; i = eng.ref_pos(r['reference_id']); c = eng.ref_card(i)
        ex.append(example(eng, 'image', r['reference_id'], label, f'Panel row chosen by the registered rule (strongest image-level association with "{stratum.split(":")[1]}" in a seeded sample). {c["provider"].capitalize()}, {c["captured_at"][:10]}. The photograph itself and its own capture are excluded from its matches.',
                          (float(eng.e[i]), float(eng.n[i])), 'The open circle on both maps marks this photograph\'s camera position.'))
    data = dict(examples=ex, refused=refused(eng), cat=CAT)
    page = HTML.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')))
    out.write_text(page); print(out, round(out.stat().st_size / 1e6, 2), 'MB')


if __name__ == '__main__': main()
