"""Finite per-image feature blocks and their within-image reassigned controls.

Definitions follow the registered downstream families
(graph_pipeline/attention_lane/downstream/features.py and controls.py), reduced
to a fixed list and computed one image at a time from the catalogue's spatial
tables. The historical driver, its table materialisation and its rank /
hyper-parameter ladder are not used.

Every block is a function of the multiset of parts and pairs. Heap ids are join
keys only: parts are placed in a label-free canonical order before any
arithmetic, so renumbering the eight parts changes neither the true blocks nor
the reassigned controls. Layer blocks are computed per layer partition; slots
of different layers are never aligned or pooled. ``content`` is the final-layer
regional sparse composition and is therefore the same input for both layers; it
is not an intermediate-layer measurement.

An undefined statistic is NaN and a missing required input makes the whole
block unavailable. Neither is ever replaced by zero here.

Ties are observations, not errors. Parts whose label-free attributes are all
equal are ordered by the smallest serialisation of the complete layer graph
over their permutations, so two admissible orders differ only by an
automorphism and give bit-identical blocks and controls. Image-plane order is
read from the centroids: a pair with equal rows (columns) stays in the
denominator of ``lower_part_nearer_share`` (``left_part_nearer_share``) with
half credit. The stored strict booleans are not used, because the complement of
a strict comparison is wrong at equality.
"""
from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np

G = 33
PRIMARY_LAYERS = (12, 18)
EPS = 1e-12

POSITION = ('support_area_share', 'n_parts', 'pos_row_mean', 'pos_row_sd', 'pos_col_mean', 'pos_col_sd',
            'area_sd', 'area_max_share', 'extent_mean', 'pieces_mean', 'largest_piece_mean', 'boundary_share_mean')
ATTENTION = ('self_share_area', 'offdiag_mass_area', 'nonE_share_area', 'asymmetry', 'head_sd_mean',
             'row_entropy_area', 'attn_on_touching_share', 'attn_touching_excess', 'attn_near_to_far_share',
             'cls_entropy', 'cls_max_share', 'cls_minus_area_l1')
RELATION = ('pairs_existing', 'touching_share', 'boundary_length_total', 'boundary_length_mean_touching',
            'semcos_touch_minus_nontouch', 'depth_order_eligible_pairs', 'depth_order_determined_share',
            'lower_part_nearer_share', 'left_part_nearer_share', 'occlusion_eligible_pairs',
            'occlusion_determined_share', 'depth_between_share')
BLOCKS = {'position': POSITION, 'attention': ATTENTION, 'relation': RELATION}
#: Statistics that are legitimately undefined for some images. The transform
#: gives each a permanent missing-indicator column, so capacity never depends on data.
NULLABLE = {'position': (),
            'attention': ('asymmetry', 'attn_on_touching_share', 'attn_touching_excess', 'attn_near_to_far_share'),
            'relation': ('boundary_length_mean_touching', 'semcos_touch_minus_nontouch',
                         'depth_order_determined_share', 'lower_part_nearer_share', 'left_part_nearer_share',
                         'occlusion_determined_share', 'depth_between_share')}
STRUCTURE = '@structure'
DEFINITIONS = {
    'content': 'historical composition (scene_graph_assemble_fast.part_atom_matrices summed over parts): per atom, '
               'coefficients of its retained firing cells weighted by the cell area covered by retained 33-grid '
               'support, divided by its firing area (final layer)',
    'position': 'area-weighted image-plane geometry of the existing parts of one layer partition',
    'attention': 'directed part-to-part and CLS attention summaries of one layer (head means), with adjacency and '
                 'qualified depth-order coupling',
    'relation': 'adjacency, shared boundary, qualified depth order, occlusion eligibility and depth-between triples; '
                'eligible counts are columns',
    'attention@structure': 'each sender\'s directed weights (with their head SD) permuted among its receivers and CLS '
                           'masses permuted among parts: sender marginals and weight multisets kept, correspondence '
                           'destroyed',
    'relation@structure': 'adjacency, depth-order and occlusion labels permuted among pairs of the same eligibility '
                          'class: eligible counts, label counts and missingness kept, correspondence destroyed',
}


class BlockUnavailable(ValueError):
    """A required measurement is absent; the block is unsupported, not zero."""


def _number(row, key):
    value = row.get(key)
    if value is None or isinstance(value, bool) or not np.isfinite(value):
        raise BlockUnavailable(f'missing_{key}')
    return float(value)


def _flag(row, key):
    value = row.get(key)
    if not isinstance(value, (bool, np.bool_)):
        raise BlockUnavailable(f'missing_{key}')
    return bool(value)


CROP = 518
CELL_AREA = (CROP / 8) ** 2


def _overlap():
    """Pixel intersection of every 33-grid patch (rounded production edges) with every 8x8 regional cell."""
    fine, coarse = np.round(np.arange(G + 1) * CROP / G), np.arange(9) * CROP / 8
    one = np.maximum(0.0, np.minimum(fine[1:, None], coarse[None, 1:]) - np.maximum(fine[:-1, None], coarse[None, :-1]))
    return np.einsum('ri,cj->rcij', one, one).reshape(G * G, 64)


OVERLAP = _overlap()
MAX_TIE_ORDERS = 5040   # whole-graph serialisations tried for parts that stay indistinguishable


def content_vector(content):
    """Sorted atom ids and their historical activation. Empty means measured zero content.

    value[a] = sum over retained firing cells c of covered_area[c] * coefficient[c, a] / (n_firing[a] * cell area),
    where covered_area[c] is the area of cell c inside the retained 33-grid support. Atoms whose firing cells
    have no retained area are exact zeros and are dropped, as in the producer's sparse matrices.
    """
    ptr, cells = content['indptr'], content['cells']
    covered = OVERLAP[content['retained']].sum(0)
    keep, weight = np.zeros(int(ptr[-1]), dtype=bool), np.zeros(int(ptr[-1]))
    for cell in np.flatnonzero(cells):
        keep[ptr[cell]:ptr[cell + 1]] = True
        weight[ptr[cell]:ptr[cell + 1]] = covered[cell]
    atoms, inverse = np.unique(content['indices'][keep], return_inverse=True)
    total, count = np.zeros(len(atoms)), np.zeros(len(atoms))
    np.add.at(total, inverse, weight[keep] * content['values'][keep])
    np.add.at(count, inverse, 1.0)
    value = total / (np.maximum(count, 1.0) * CELL_AREA)
    return atoms[value != 0], value[value != 0]


NODE_FIELDS = ('area_share', 'centroid_row', 'centroid_col', 'patches', 'row_min', 'row_max', 'col_min', 'col_max',
               'pieces', 'largest_piece_share', 'boundary_share', 'nonE_attention_share', 'cls_attention_heads')
DIRECTED_FIELDS = (('attention_a_to_b', 'attention_b_to_a'), ('attention_a_to_b_head_sd', 'attention_b_to_a_head_sd'))
SYMMETRIC_FIELDS = ('touches', 'shared_boundary_4c', 'semantic_cos')
ORIENTED_LABELS = {'relative_depth': ('a_nearer', 'b_nearer'), 'occludes': ('a_occludes_b', 'b_occludes_a')}


def _enc(value):
    """Totally ordered, label-free encoding of one stored value (None and text included)."""
    if value is None:
        return (0, 0.0, '')
    if isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
        return (1, float(value), '') if np.isfinite(value) else (0, 0.0, 'nonfinite')
    if isinstance(value, str):
        return (2, 0.0, value)
    return (3, 0.0, repr([_enc(v) for v in value]))


def _pair_facts(edge, first_is_a):
    """Everything stored about a pair, expressed from the side of its first part."""
    facts = []
    for forward, backward in DIRECTED_FIELDS:
        x, y = _enc(edge.get(forward)), _enc(edge.get(backward))
        facts += [x, y] if first_is_a else [y, x]
    facts += [_enc(edge.get(key)) for key in SYMMETRIC_FIELDS]
    for key, names in ORIENTED_LABELS.items():
        value = edge.get(key)
        if value in names and not first_is_a:
            value = names[1 - names.index(value)]
        facts.append(_enc(value))
    return tuple(facts)


class LayerGraph:
    """One layer partition in canonical, label-free part order."""

    def __init__(self, spatial, layer):
        nodes = [n for n in spatial['nodes'] if n['layer'] == layer and n.get('exists')]
        if len(nodes) < 2:
            raise BlockUnavailable('fewer_than_two_parts')
        stored = {}
        heaps = {n['heap_id'] for n in nodes}
        for edge in spatial['edges']:
            if edge['layer'] == layer and edge['node_a'] in heaps and edge['node_b'] in heaps:
                if (edge['node_a'], edge['node_b']) in stored or edge['node_a'] == edge['node_b']:
                    raise BlockUnavailable('duplicate_pair')
                stored[(edge['node_a'], edge['node_b'])] = stored[(edge['node_b'], edge['node_a'])] = edge
        if len(stored) != len(nodes) * (len(nodes) - 1):
            raise BlockUnavailable('missing_pair_rows')
        triples = [t for t in spatial['relations'] if t['layer'] == layer
                   and all(t[x] in heaps for x in ('node_middle', 'node_a', 'node_b'))]
        nodes = self._canonical(nodes, stored, triples)
        self.k = k = len(nodes)
        self.nodes = nodes
        self.area = np.array([_number(n, 'area_share') for n in nodes])
        if not (self.area > 0).all():
            raise BlockUnavailable('nonpositive_part_area')
        self.row = np.array([_number(n, 'centroid_row') for n in nodes]) / (G - 1)
        self.col = np.array([_number(n, 'centroid_col') for n in nodes]) / (G - 1)
        index = {n['heap_id']: i for i, n in enumerate(nodes)}
        self.pairs = {}
        for i in range(k):
            for j in range(i + 1, k):
                edge = stored[(nodes[i]['heap_id'], nodes[j]['heap_id'])]
                self.pairs[(i, j)] = (edge, edge['node_a'] == nodes[i]['heap_id'])   # True: stored a is the first part
        self.order = sorted(self.pairs)
        self.triples = triples

    @staticmethod
    def _canonical(nodes, stored, triples):
        """Label-free order: by attributes, then, among fully tied parts, the smallest whole-graph serialisation."""
        key = lambda n: (-_number(n, 'area_share'), _number(n, 'centroid_row'), _number(n, 'centroid_col'),
                         _number(n, 'patches'), tuple(_enc(n.get(f)) for f in NODE_FIELDS))
        nodes = sorted(nodes, key=key)
        if len({key(n) for n in nodes}) == len(nodes):
            return nodes
        # Refine tied parts by what they see: the multiset of (pair facts, neighbour class), until stable.
        ranks = {n['heap_id']: r for r, (_, g) in enumerate(itertools.groupby(nodes, key=key)) for n in g}
        while True:
            view = {n['heap_id']: (ranks[n['heap_id']], tuple(sorted(
                (_pair_facts(stored[(n['heap_id'], m['heap_id'])], stored[(n['heap_id'], m['heap_id'])]['node_a'] == n['heap_id']),
                 ranks[m['heap_id']]) for m in nodes if m is not n))) for n in nodes}
            order = sorted(set(view.values()))
            refined = {h: order.index(v) for h, v in view.items()}
            if len(order) == len(set(ranks.values())):
                break
            ranks = refined
        nodes = sorted(nodes, key=lambda n: ranks[n['heap_id']])
        groups = [list(g) for _, g in itertools.groupby(nodes, key=lambda n: ranks[n['heap_id']])]
        if all(len(g) == 1 for g in groups):
            return nodes

        def signature(order):
            place = {n['heap_id']: i for i, n in enumerate(order)}
            pairs = tuple(_pair_facts(e, e['node_a'] == order[i]['heap_id'])
                          for i in range(len(order)) for j in range(i + 1, len(order))
                          for e in [stored[(order[i]['heap_id'], order[j]['heap_id'])]])
            between = tuple(sorted((place[t['node_middle']], *sorted((place[t['node_a']], place[t['node_b']])),
                                    _enc(t.get('depth_between'))) for t in triples))
            return pairs, between

        orders = math.prod(math.factorial(len(g)) for g in groups)
        if orders > MAX_TIE_ORDERS:                       # bounded work; counted as a reason, never a guess
            raise BlockUnavailable('unresolved_part_order_tie')
        best = None
        for choice in itertools.product(*(itertools.permutations(g) for g in groups)):
            order = [n for group in choice for n in group]
            candidate = signature(order)
            if best is None or candidate < best[0]:
                best = (candidate, order)
        return best[1]

    # Stored a/b fields re-expressed for the canonical pair (i < j).
    def directed(self, forward, backward):
        out = np.zeros((self.k, self.k))
        for (i, j), (edge, same) in self.pairs.items():
            a, b = _number(edge, forward), _number(edge, backward)
            out[i, j], out[j, i] = (a, b) if same else (b, a)
        return out

    def symmetric(self, key, kind=_number):
        return np.array([kind(self.pairs[p][0], key) for p in self.order])

    def first_is(self, key, names):
        """+1 the canonical first part carries ``names[0]``, -1 the second, 0 stated but undetermined, None ineligible."""
        out = []
        for p in self.order:
            edge, same = self.pairs[p]
            value = edge.get(key)
            if value is None:
                out.append(None)
            elif value in names:
                out.append((1 if value == names[0] else -1) * (1 if same else -1))
            else:
                out.append(0)
        return out

    def first_credit(self, coordinate, larger):
        """Per pair: 1 if the first part has the strictly larger (``larger``) or smaller coordinate, 0.5 if tied."""
        gap = np.array([coordinate[i] - coordinate[j] for i, j in self.order])
        return np.where(gap == 0, 0.5, (gap > 0) == larger)


def _wmean(x, w):
    return float((x * w).sum() / w.sum())


def _wsd(x, w):
    mean = _wmean(x, w)
    return float(np.sqrt((w * (x - mean) ** 2).sum() / w.sum()))


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _share(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else np.nan


def position(graph):
    w, nodes = graph.area, graph.nodes
    extent = np.array([(_number(n, 'row_max') - _number(n, 'row_min') + 1) * (_number(n, 'col_max') - _number(n, 'col_min') + 1)
                       for n in nodes]) / (G * G)
    column = lambda key: np.array([_number(n, key) for n in nodes])
    return np.array([w.sum(), graph.k, _wmean(graph.row, w), _wsd(graph.row, w), _wmean(graph.col, w),
                     _wsd(graph.col, w), float(np.std(w)), float(w.max() / w.sum()), _wmean(extent, w),
                     _wmean(column('pieces'), w), _wmean(column('largest_piece_share'), w),
                     _wmean(column('boundary_share'), w)])


def attention_inputs(graph):
    cls = np.array([float(np.mean([_number({'h': h}, 'h') for h in (n.get('cls_attention_heads') or [None])]))
                    for n in graph.nodes])
    return {'A': graph.directed('attention_a_to_b', 'attention_b_to_a'),
            'SD': graph.directed('attention_a_to_b_head_sd', 'attention_b_to_a_head_sd'),
            'nonE': np.array([_number(n, 'nonE_attention_share') for n in graph.nodes]), 'cls': cls}


def relation_inputs(graph):
    return {'touch': graph.symmetric('touches', _flag), 'boundary': graph.symmetric('shared_boundary_4c'),
            'depth': graph.first_is('relative_depth', ('a_nearer', 'b_nearer')),
            'occlusion': graph.first_is('occludes', ('a_occludes_b', 'b_occludes_a'))}


def attention(graph, a, r):
    k, w = graph.k, graph.area
    wn = w / w.sum()
    A, off_rows = a['A'].copy(), a['A'].sum(1)
    self_share = np.clip(1.0 - a['nonE'] - off_rows, 0, 1)        # attention conservation, as registered
    up = np.triu_indices(k, 1)
    pair_sum = (A[up] + A.T[up]).sum()
    full = A.copy()
    np.fill_diagonal(full, self_share)
    rows = full / np.maximum(full.sum(1, keepdims=True), EPS)
    touch = np.zeros((k, k), bool)
    near_to_far = far_to_near = 0.0
    for (i, j), touching, depth in zip(graph.order, r['touch'], r['depth']):
        touch[i, j] = touch[j, i] = touching
        if depth in (1, -1):
            n, f = (i, j) if depth == 1 else (j, i)
            near_to_far += A[n, f]
            far_to_near += A[f, n]
    expected = np.outer(wn, wn)
    np.fill_diagonal(expected, 0)
    on_touching = _share(A[touch].sum(), A.sum())
    cn = a['cls'] / max(a['cls'].sum(), EPS)
    offdiag = a['SD'][~np.eye(k, dtype=bool)]
    return np.array([float((wn * self_share).sum()), float((wn * off_rows).sum()), float((wn * a['nonE']).sum()),
                     _share(np.abs(A[up] - A.T[up]).sum(), pair_sum), float(offdiag.mean()),
                     float((wn * np.array([_entropy(x) for x in rows])).sum() / np.log(k)),
                     on_touching, on_touching - _share(expected[touch].sum(), expected.sum()),
                     _share(near_to_far, near_to_far + far_to_near),
                     _entropy(cn) / np.log(k), float(cn.max()), float(np.abs(cn - wn).sum())])


def relation(graph, r):
    touch, boundary = r['touch'], r['boundary']
    semcos = np.array([np.nan if graph.pairs[p][0].get('semantic_cos') is None
                       else float(graph.pairs[p][0]['semantic_cos']) for p in graph.order])
    mean = lambda x: float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else np.nan
    depth = np.array([np.nan if d is None else d for d in r['depth']])
    eligible, determined = np.isfinite(depth), np.abs(depth) == 1
    lower = left = np.nan
    if determined.any():
        first_lower = graph.first_credit(graph.row, larger=True)        # rows grow downwards
        first_left = graph.first_credit(graph.col, larger=False)
        first_nearer = depth == 1
        lower = float(np.where(first_nearer, first_lower, 1 - first_lower)[determined].mean())
        left = float(np.where(first_nearer, first_left, 1 - first_left)[determined].mean())
    occlusion = np.array([np.nan if o is None else o for o in r['occlusion']])
    valid = [t for t in graph.triples if t.get('depth_between') is not None]
    return np.array([len(touch), float(touch.mean()), float(boundary.sum()),
                     float(boundary[touch].mean()) if touch.any() else np.nan,
                     mean(semcos[touch]) - mean(semcos[~touch]), int(eligible.sum()),
                     _share(determined.sum(), eligible.sum()), lower, left, int(np.isfinite(occlusion).sum()),
                     _share((np.abs(occlusion) == 1).sum(), np.isfinite(occlusion).sum()),
                     _share(sum(bool(t['depth_between']) for t in valid), len(valid))])


def _rng(seed, kind, uid, layer):
    text = f'{seed}|{kind}|{uid}|{layer}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text).digest()[:8], 'little'))


def reassign_attention(a, rng):
    k = len(a['cls'])
    A, SD = a['A'].copy(), a['SD'].copy()
    for sender in range(k):
        receivers = np.array([j for j in range(k) if j != sender])
        moved = rng.permutation(receivers)
        A[sender, receivers], SD[sender, receivers] = a['A'][sender, moved], a['SD'][sender, moved]
    return {'A': A, 'SD': SD, 'nonE': a['nonE'], 'cls': a['cls'][rng.permutation(k)]}


def reassign_relations(r, rng):
    n = len(r['touch'])
    order = rng.permutation(n)
    out = {'touch': r['touch'][order], 'boundary': r['boundary'][order]}
    for key in ('depth', 'occlusion'):
        eligible = [i for i, v in enumerate(r[key]) if v is not None]
        values = list(r[key])
        for target, source in zip(eligible, rng.permutation(eligible)):
            values[target] = r[key][source]
        out[key] = values
    return out


def image_blocks(image, *, layers=PRIMARY_LAYERS, seed=0):
    """All roster blocks of one normalised image.

    Returns ``{'content': (atoms, values) | None, 'layers': {layer: {block: vector | None}},
    'status': {name: 'available' | reason}}``. A block that could not be measured is None with its reason.
    """
    uid, status, out = image['identity']['image_uid'], {}, {'layers': {}}
    status['content'] = image['availability']['content']
    out['content'] = content_vector(image['content']) if image['content'] is not None else None
    for layer in layers:
        blocks = dict.fromkeys(('position', 'attention', 'relation', 'attention' + STRUCTURE, 'relation' + STRUCTURE))
        names = {name: image['availability']['spatial'] for name in blocks}
        if image['spatial'] is not None:
            try:
                graph = LayerGraph(image['spatial'], layer)
            except BlockUnavailable as error:
                names = {name: str(error) for name in blocks}
            else:
                def attempt(name, function):
                    try:
                        blocks[name], names[name] = function(), 'available'
                    except BlockUnavailable as error:
                        names[name] = str(error)

                inputs = {}
                for key, reader in (('a', attention_inputs), ('r', relation_inputs)):
                    try:
                        inputs[key] = reader(graph)
                    except BlockUnavailable as error:
                        inputs[key] = error

                def need(*keys):
                    for key in keys:
                        if isinstance(inputs[key], BlockUnavailable):
                            raise inputs[key]
                    return [inputs[key] for key in keys]

                attempt('position', lambda: position(graph))
                attempt('attention', lambda: attention(graph, *need('a', 'r')))
                attempt('relation', lambda: relation(graph, *need('r')))
                attempt('attention' + STRUCTURE, lambda: attention(
                    graph, reassign_attention(need('a')[0], _rng(seed, 'attention', uid, layer)), need('r')[0]))
                attempt('relation' + STRUCTURE, lambda: relation(
                    graph, reassign_relations(need('r')[0], _rng(seed, 'relation', uid, layer))))
        out['layers'][layer] = blocks
        for name, reason in names.items():
            status[f'L{layer}/{name}'] = reason
    out['status'] = status
    return out
