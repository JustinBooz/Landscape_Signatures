"""g2 visual enrichment of the Biel visual-graph backend (contract bvg-visual-v1; approved visual design 2026-10-22,
v2_data/biel_visual_graph_tool_20261022/design_addenda/approved_visual_reference_20261022.json).

capture_attention(eng, chw) (teacher runtime, one admitted card or the Modal GPU; pure: no files) runs the frozen ViT-L/16 DINO.txt tower of a
TeacherEngine once on the frozen 518 crop and returns, for the hooked layers 6 / 12 / 18 / 24, the patch attention in the teacher's own
definition (teacher_core.reduce_attention): per head, softmax over all 1,094 tokens, conditioned on the 1,089 patch keys, then the mean over
heads. pp (4, 1089, 1089) float16: row q = query patch q's conditional attention over patch keys; cls (4, 1089) float32: the class token's.
pixel_sha256 binds the arrays to the crop.

build_visualization(...) (service process, CPU) turns a teacher row (stored bundle row or a fresh teacher.npz) and, when present, the captured
attention into the payload the approved viewer draws: received / sent attention fields, word association fields, hierarchical nodes (teacher
layer-12 nested-cut parts, levels 1-3, and connected regions) with spatial and linguistic attributes, node-to-node attention links (exact
aggregation of the patch attention: mean over the source node's query patches of the conditional mass on the target node's patches; density =
mass / target area), the coarse-to-fine hierarchy and the teacher's part relations. Without captured attention (stored references, or an
upload whose attention was not captured) attention is reported as stored part-level only (layer 12, from the teacher's own pp) or unavailable;
nothing is substituted. With captured attention, its layer-12 level-3 aggregation is checked against the teacher's stored part attention of
the same image (a genuineness check); a mismatch beyond tolerance refuses the attention.

Fields: 33 x 33 values, Gaussian-smoothed (sigma 1 cell; words 0.8) for display, scaled between their 40th and 99.7th percentile, uint8 base64
row-major (value / 255). Words: cosine of each patch's DINO.txt-aligned unit vector with a measured term vector (inherited association)."""
import base64, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
LANE = Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'
if str(LANE) not in sys.path: sys.path.insert(0, str(LANE))

CONTRACT, LAYERS, NPRE, NP = 'bvg-visual-v1', (6, 12, 18, 24), 5, 1089
LEVEL_NAMES = {1: 'coarse part', 2: 'middle part', 3: 'fine part', 4: 'region'}
CONSISTENCY_TOL = 5e-3      # max |captured layer-12 part attention - stored teacher part attention|: fp16 storage + kernel rounding
N_WORDS, K_SPECIFIC = 28, 4
# Public word-field controls use a small, literal, visual vocabulary. Raw top
# phrases remain in the research graph payload but are not presented as names.
DISPLAY_WORD_PROBES = ('road', 'street', 'building', 'tree', 'sky', 'water',
                       'grass', 'forest', 'mountain', 'river', 'roof', 'bridge')
IDENTITY_TOL = 1e-4         # helper vs teacher_core.reduce_attention on identical q / k: float16 storage of pp only
# per-cell class codes of the frozen conversion (scripts/cloud/biel/teacher_adapter.py; corpus_pass.orientation_classes; place_model TIERS)
TIERS = ('metric', 'rough', 'order_only', 'no_depth'); FACING = ('sideways', 'up', 'down', 'towards'); HORIZON = ('above', 'below', 'straddles')
CAPTURE_STATES = ('used', 'absent', 'refused', 'not_stored')
LINKS_RULE = 'per node, ranked by density: levels 1-3 the 1 strongest (solid) and 2 next (dashed); regions the 2 strongest (solid) and 2 next (dashed)'
DISPLAY = dict(heat='turbo colour map with t = 0.1 + 0.9 v (blue low end), alpha 0.55 over the whole photograph', square_px='7 + 22 sqrt(share) at 518 px', strokes_px=dict(square=0.8, strong=0.85, weak=0.6, hierarchy=0.6),
               links=LINKS_RULE, hierarchy='dotted line from each node to its parent; parent squares dashed, 6 px larger')


# ------------------------------------------------------------------------------------------------------------------------------- capture
class _NoPrecision:
    def __enter__(self): return self
    def __exit__(self, *e): return False


def capture_attention(eng, chw):
    """Frozen tower pass on one uint8 (3, 518, 518) crop -> dict(pp (4, 1089, 1089) float16, cls (4, 1089) float32, layers (4,) int, pixel_sha256)."""
    import torch
    chw = np.ascontiguousarray(chw)
    if chw.dtype != np.uint8 or chw.shape != (3, 518, 518): raise ValueError('capture_attention needs one uint8 (3, 518, 518) crop')
    with torch.no_grad():
        fw = eng.tower.forward(torch.from_numpy(chw[None]), check=False); pp, cls = [], []
        prec = eng.CP.moge_precision(torch, eng.device) if getattr(eng, 'CP', None) is not None else _NoPrecision()   # the precision context of the teacher's own reduce_attention
        with prec:
            for L in LAYERS:
                q, k = fw['qk'][L]; P = torch.zeros(NP, NP, device=q.device); C = torch.zeros(NP, device=q.device); H = q.shape[1]
                for h in range(H):
                    A = torch.softmax((q[0, h].float() @ k[0, h].float().T) * eng.tower.scale[L - 1], -1); pk = A[:, NPRE:]
                    cond = pk / pk.sum(-1, keepdim=True).clamp(min=1e-12); P += cond[NPRE:]; C += cond[0]
                pp.append((P / H).half().cpu().numpy()); cls.append((C / H).float().cpu().numpy())
    return dict(pp=np.stack(pp), cls=np.stack(cls), layers=np.array(LAYERS, np.int64), pixel_sha256=np.array(hashlib.sha256(chw.tobytes()).hexdigest()))


def validate_attention(z, pixel_sha256):
    """Refuse captured attention that is malformed or belongs to another crop. Returns float32 pp."""
    for k in ('pp', 'cls', 'layers', 'pixel_sha256'):
        if k not in z: raise ValueError(f'attention refused: {k} missing')
    if [int(x) for x in np.asarray(z['layers'])] != list(LAYERS): raise ValueError('attention refused: layers differ from 6, 12, 18, 24')
    if tuple(z['pp'].shape) != (4, NP, NP) or tuple(z['cls'].shape) != (4, NP): raise ValueError('attention refused: shapes differ')
    if str(np.asarray(z['pixel_sha256'])) != pixel_sha256: raise ValueError('attention refused: captured on another crop (pixel digest differs)')
    P = np.asarray(z['pp'], np.float32)
    if not np.isfinite(P).all() or (P < 0).any() or not np.isfinite(z['cls']).all(): raise ValueError('attention refused: non-finite or negative values')
    if np.abs(P.sum(-1) - 1).max() > 2e-2 or np.abs(np.asarray(z['cls'], np.float64).sum(-1) - 1).max() > 1e-3: raise ValueError('attention refused: rows are not conditional distributions over patch keys')
    return P


# ------------------------------------------------------------------------------------------------------------------------------- helpers
def u8(a): return base64.b64encode(np.clip(np.round(np.asarray(a, np.float64) * 255), 0, 255).astype(np.uint8).tobytes()).decode()


def field(v, sig=1.0, lo=40, hi=99.7):
    v = ndimage.gaussian_filter(np.asarray(v, np.float64).reshape(33, 33), sig).reshape(-1); a, b = np.percentile(v, lo), np.percentile(v, hi)
    return u8(np.clip((v - a) / max(b - a, 1e-12), 0, 1))


def _attrs(cells, t, normal, horizon, tier, nret, E):
    rc = np.stack([np.asarray(cells) // 33, np.asarray(cells) % 33], 1); cx = (E[rc[:, 1]] + E[rc[:, 1] + 1]) / 2; cy = (E[rc[:, 0]] + E[rc[:, 0] + 1]) / 2
    dep = np.asarray(t['cell_depth'], np.float64).reshape(-1)[cells]; val = np.asarray(t['cell_valid'], np.float64).reshape(-1)[cells]; ok = np.isfinite(dep) & (dep > 0) & (val >= .5)
    hz = np.asarray(horizon)[cells]; hk = hz < 3; nm = np.asarray(normal)[cells]; nk = nm < 4; tr = np.asarray(tier)[cells]
    return dict(x=round(float(cx.mean()), 1), y=round(float(cy.mean()), 1), bbox=[int(E[rc[:, 1].min()]), int(E[rc[:, 0].min()]), int(E[rc[:, 1].max() + 1]), int(E[rc[:, 0].max() + 1])], cells=int(len(cells)), share=round(len(cells) / max(nret, 1), 4),
                depth_m=round(float(np.median(dep[ok])), 1) if ok.any() else None, depth_cells=int(ok.sum()), tiers={k: int((tr == i).sum()) for i, k in enumerate(TIERS)},
                horizon=None if not hk.any() else {k: round(float((hz[hk] == i).mean()), 4) for i, k in enumerate(HORIZON)},
                facing=None if not nk.any() else {k: round(float((nm[nk] == i).mean()), 4) for i, k in enumerate(FACING)}, facing_cells=int(nk.sum()))


def _specific(S, k=K_SPECIFIC, terms=None):
    out = []
    for i in range(len(S)):
        d = S[i] - (np.delete(S, i, 0).mean(0) if len(S) > 1 else 0); o = np.argsort(-d)[:k]; out.append([dict(t=terms[j], s=round(float(S[i, j]), 4), d=round(float(d[j]), 4)) for j in o])
    return out


def aggregate(P, groups):
    """Node -> cell mean attention M (n, 1089) and node -> node mass W (n, n) of one layer: groups = list of cell index arrays (queries / keys)."""
    M = np.stack([P[g].mean(0) for g in groups]); W = np.stack([M[:, g].sum(1) for g in groups], 1); return M, W


def stored_part_attention(pp_stored, counts, slots_by_group, level):
    """Exact coarsening of the teacher's stored layer-12 slot attention (pp (8, 8), counts (8,)) to the groups of `level` (query-count weighted
    mean over member slots, key mass summed)."""
    n = len(slots_by_group); W = np.zeros((n, n))
    for a, sa in enumerate(slots_by_group):
        sa = [s for s in sa if counts[s] > 0]
        for b, sb in enumerate(slots_by_group): W[a, b] = sum(counts[s] * pp_stored[s, sb].sum() for s in sa) / max(sum(counts[s] for s in sa), 1e-12)
    return W


def genuineness(attention, slot, stored_pp, stored_counts):
    """max |captured layer-12 attention aggregated over the teacher's layer-12 part labels - stored teacher part attention| over present parts.
    Same cells and the same estimator as teacher_core.reduce_attention (query mean over label cells, key mass summed), so only arithmetic differs."""
    slot = np.asarray(slot); counts = np.asarray(stored_counts, np.float64); present = [s for s in range(8) if counts[s] > 0]
    if [int((slot == s).sum()) for s in range(8)] != [int(c) for c in counts]: raise ValueError('attention refused: part labels of the teacher row differ from the stored part counts')
    W = aggregate(attention[1], [np.flatnonzero(slot == s) for s in present])[1]
    return float(np.abs(W - np.asarray(stored_pp, np.float64)[np.ix_(present, present)]).max()) if present else 0.0


# ------------------------------------------------------------------------------------------------------------------------------- build
def build_visualization(t, normal, horizon, tier, Tm, terms, image, attention=None, stored_pp=None, stored_counts=None, capture='absent', capture_note=None):
    """The bvg-visual-v1 payload. t: graph.build input (al_q, support33, slot, cell_depth, cell_valid, node_tier, part relations ...);
    normal / horizon / tier: per-cell teacher classes (1089,); attention: validated pp (4, 1089, 1089) float32 or None; stored_pp / stored_counts:
    the teacher's layer-12 slot attention (8, 8) and query counts (8,) of this image (required for the genuineness check and parts-only mode);
    capture: what happened to patch-level attention (CAPTURE_STATES; 'used' iff attention is given), capture_note: why."""
    from biel_visual_graph import graph as G
    if capture not in CAPTURE_STATES or (capture == 'used') != (attention is not None): raise ValueError('capture state does not match the attention argument')
    E = G.EDGES; u = G.unit(t['al_q']); ret = np.asarray(t['support33']) >= .5; nret = int(ret.sum()); slot = np.asarray(t['slot'])
    g = G.build(t, Tm, terms); groups = {}
    for L in (1, 2, 3):
        nodes = []
        for gid in sorted({int(s >> (3 - L)) for s in slot[ret & (slot >= 0)]}):
            cells = np.flatnonzero(ret & (slot >= 0) & ((slot >> (3 - L)) == gid)); p = next(q for q in g['parts'] if q['id'] == f'p{L}.{gid}')
            n = dict(id=f'p{L}.{gid}', level=L, parent=None if L == 1 else f'p{L - 1}.{gid >> 1}', pieces=p['n_components'], slots=[s for s in range(8) if (s >> (3 - L)) == gid],
                     words_strongest=[dict(t=w['term'], s=w['score']) for w in (p['words'] or [])[:6]], _cells=cells, **_attrs(cells, t, normal, horizon, tier, nret, E))
            if L == 3 and p.get('teacher_part_measurement'): n['teacher_part'] = dict(tier=p['teacher_part_measurement']['tier'], distance_m=p['teacher_part_measurement']['distance_m'])
            nodes.append(n)
        groups[L] = nodes
    groups[4] = [dict(id=n['id'], level=4, parent=f'p3.{n["slot"]}', words_strongest=[dict(t=w['term'], s=w['score']) for w in (n['words'] or [])[:6]], _cells=np.asarray(n['cells']), **_attrs(n['cells'], t, normal, horizon, tier, nret, E)) for n in g['nodes'] if n['n_cells'] >= 2]
    for L in (1, 2, 3): [n.update(children=[c['id'] for c in groups[L + 1] if c['parent'] == n['id']]) for n in groups[L]]
    cons = None; status = 'unavailable'
    if attention is not None:
        if stored_pp is None or stored_counts is None: raise ValueError('captured attention needs the teacher\'s stored part attention of the same image for the genuineness check')
        dev = genuineness(attention, slot, stored_pp, stored_counts)
        cons = dict(check='captured layer-12 attention aggregated over the teacher\'s own layer-12 part labels vs the teacher\'s stored part attention of this image', max_abs_difference=round(dev, 6), tolerance=CONSISTENCY_TOL, passed=dev <= CONSISTENCY_TOL)
        if not cons['passed']: raise ValueError(f'attention refused: captured part attention differs from the teacher\'s stored part attention by {dev:.4f} (> {CONSISTENCY_TOL})')
        status = 'measured'
    elif stored_pp is not None and stored_counts is not None: status = 'parts_only'
    received = [field(attention[i].mean(0)) for i in range(4)] if status == 'measured' else None
    levels = {}
    for L, nodes in groups.items():
        F = np.stack([(lambda f: f / np.linalg.norm(f))(u[n['_cells']].mean(0)) for n in nodes]); S = F @ Tm.T
        for n, sp in zip(nodes, _specific(S, terms=terms)):
            n['words_specific'] = sp
        links = [None] * 4
        if status == 'measured':
            for i in range(4):
                M, W = aggregate(attention[i], [n['_cells'] for n in nodes]); area = np.array([n['cells'] for n in nodes], np.float64) / NP
                for n, m in zip(nodes, M): n.setdefault('sent', []).append(field(m))
                links[i] = dict(mass=np.round(W, 5).tolist(), density=np.round(W / area[None, :], 4).tolist())
        elif status == 'parts_only' and L < 4:
            W = stored_part_attention(np.asarray(stored_pp, np.float64), np.asarray(stored_counts, np.float64), [n['slots'] for n in nodes], L); area = np.array([n['cells'] for n in nodes], np.float64) / NP
            links[1] = dict(mass=np.round(W, 5).tolist(), density=np.round(W / area[None, :], 4).tolist())
        for n in nodes:
            n.pop('_cells'); n.setdefault('sent', None)
        levels[str(L)] = dict(name=LEVEL_NAMES[L], nodes=nodes, links_by_layer=links)
    term_pos = {term: j for j, term in enumerate(terms)}
    words = [dict(term=term, field=field(u @ Tm[term_pos[term]], 0.8))
             for term in DISPLAY_WORD_PROBES if term in term_pos]
    rel = [dict(a=x['a'], b=x['b'], relative_depth=x['relative_depth'], occlusion=x['occlusion'], touch=x['touch']) for x in g['part_relations']['items'] if x['both_present']]
    reason = {'measured': None, 'parts_only': 'patch-level attention is not available here; the teacher\'s stored layer-12 part attention is shown, exactly coarsened to levels 1-2 (fine parts are the teacher\'s parts)',
              'unavailable': 'no attention of this image is available'}[status]
    return dict(contract=CONTRACT, image=image, layers=list(LAYERS), grid=dict(n=33, crop_px=518, cells=NP, encoding='uint8 base64, row-major 1089 cells, value / 255 in [0, 1]',
                                                                             scaling='Gaussian smoothing (sigma 1 cell; words 0.8) for display, then scaled between the 40th (0) and 99.7th (1) percentile of the field'),
                attention=dict(status=status, reason=reason, capture=capture, capture_note=capture_note or {'used': None, 'absent': 'patch-level attention was not captured for this image', 'refused': 'captured attention was refused', 'not_stored': 'patch-level attention is not stored for archived photographs'}[capture], layers_available=list(LAYERS) if status == 'measured' else ([12] if status == 'parts_only' else []), consistency=cons,
                               definition='frozen ViT-L/16 DINO.txt tower: per head softmax over all tokens, conditioned on the 1,089 patch keys, mean over heads (teacher_core.reduce_attention)'),
                fields=dict(received=dict(by_layer=received, definition='attention each patch receives: column mean of the patch attention at the layer', status='measured' if received else 'unavailable'),
                            sent_definition='per node and layer (node.sent): mean attention its query patches send to every patch', words=words,
                            words_definition='fixed literal visual-term probes: cosine of each patch\'s DINO.txt-aligned unit vector with the measured term vector (inherited association, not an object identification)'),
                levels=levels, relations=dict(items=rel, provenance='frozen teacher rules on MoGe-3 depth (monocular estimates)'),
                node_definitions=dict(x_y='centroid in crop pixels (518 x 518)', bbox='crop pixels [x0, y0, x1, y1]', share='fraction of the analysed (retained) cells', pieces='connected pieces of a part',
                                      depth_m='median MoGe-3 depth of valid cells (metres, monocular estimate)', tiers='cell counts per teacher depth tier', horizon='shares of patches entirely above / below / straddling the horizon row (only when the crop is level by construction, else null)',
                                      facing='shares of patches with a valid MoGe-3 normal facing sideways / up / down / towards the camera, in the gravity frame when gravity is known (null when none is valid); facing_cells = patches with a valid normal', words_specific='measured terms ordered by their margin over the other nodes of the same level (raw cosine s, margin d)',
                                      words_strongest='measured terms with the highest raw cosine', links_by_layer='node -> node attention: mass = mean over source query patches of the conditional mass on the target\'s patches; density = mass / target area; null where unavailable',
                                      sent='per layer field of the attention the node sends (null where unavailable)', children='child nodes at the next level', parent='parent node at the previous level'),
                counts=dict(retained=nret, components=g['counts']['components'], single_cell_components=g['counts']['single_cell_components'], regions_shown=len(groups[4])),
                display=DISPLAY, provenance='nodes = teacher layer-12 nested normalised cuts (levels 1-3) and their connected regions (>= 2 cells); measured spatial attributes from the frozen teacher row; words from the export\'s measured vocabulary')



def finite_json(obj):
    """json.dumps that refuses NaN / inf (raises ValueError) so a payload never carries a non-finite number."""
    return json.dumps(obj, allow_nan=False, separators=(',', ':'))


def visualization_for_work(work, Tm, terms):
    """bvg-visual-v1 payload of one completed upload work dir (teacher.npz, teacher.json; optional attention.npz written by the capture).
    Captured attention is used only after validate_attention and the genuineness check; a refused capture is reported, never substituted."""
    from biel_visual_graph import archive as AR, modelinput as MI
    work = Path(work); z = dict(np.load(work / 'teacher.npz')); meta = json.loads((work / 'teacher.json').read_text())
    res = dict(z, camera=meta.get('camera'), status=meta.get('status')); der = MI.derive(res); t = AR.worker_row(res, der); px = meta['decode']['pixel_sha256']
    args = (t, der['normal'], der['horizon'], der['tier'], Tm, terms, dict(kind='upload', pixel_sha256=px)); kw = dict(stored_pp=z['pp'][1], stored_counts=z['counts'][1])
    if not (work / 'attention.npz').exists(): return build_visualization(*args, **kw, capture='absent')
    try:
        with np.load(work / 'attention.npz', allow_pickle=False) as a: P = validate_attention(dict(a), px)
        return build_visualization(*args, attention=P, **kw, capture='used')
    except ValueError as e: return build_visualization(*args, **kw, capture='refused', capture_note=str(e))
