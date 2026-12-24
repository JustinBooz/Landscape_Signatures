"""Synthetic catalogue stand-in and ledger with planted, known answers.

Nothing here is a measurement. ``World.reader`` imitates
the adapter's two-phase source (metadata, then declared families), generated lazily from a part-level
latent model that knows no heap ids; ``World.header`` is a ledger in the
proposed contract schema. Each family's place-specific signal can be planted
per layer either in *correspondence* (destroyed by within-image reassignment)
or in a *marginal* (kept by within-image reassignment, destroyed by exchanging
blocks inside a stratum), or left absent.
"""
from __future__ import annotations

import hashlib
import itertools

import numpy as np

import json

from .contract import (APPROVAL_SCHEMA, NAMESPACE, SCHEMA, SYNTHETIC, SYNTHETIC_AUTHORITY, UNKNOWN, Approval, Contract,
                       thaw)
from .features import OVERLAP

GENERATION = 'synthetic_city_generation'
LAYERS = (6, 12, 18, 24)
WEIGHTS = np.array([0.30, 0.25, 0.15, 0.10, 0.08, 0.07, 0.05]) * 0.6     # one sender's off-diagonal attention
NO_SIGNAL = {'attention_correspondence': 0.0, 'attention_marginal': 0.0, 'relation_correspondence': 0.0}


def _seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little')


def _uid(*parts):
    return hashlib.sha1('|'.join(map(str, parts)).encode()).hexdigest()


def layer_latent(rng, place, parts=8):
    """One layer partition as arrays indexed by an arbitrary internal part order (no labels)."""
    ring = rng.permutation(parts)
    touch = np.zeros((parts, parts), bool)
    for x, y in zip(ring, np.roll(ring, 1)):
        touch[x, y] = touch[y, x] = True
    row, col = rng.uniform(0, 32, parts), rng.uniform(0, 32, parts)
    attention = np.zeros((parts, parts))
    weights = WEIGHTS[:parts - 1] * WEIGHTS.sum() / WEIGHTS[:parts - 1].sum()
    for sender in range(parts):
        near = rng.permutation(np.flatnonzero(touch[sender]))
        far = rng.permutation([j for j in range(parts) if j != sender and not touch[sender, j]])
        if rng.random() < place['touching']:
            attention[sender, np.r_[near, far]] = weights          # the two heaviest weights go to neighbours
        else:
            attention[sender, rng.permutation(np.r_[near, far])] = weights
    pairs = {}
    for a, b in itertools.combinations(range(parts), 2):
        depth = None
        if rng.random() < 0.8:
            depth = 0
            if rng.random() < 0.7:
                if rng.random() < 0.5:                                  # image-plane rule that decides the order
                    first, q = (a if row[a] > row[b] else b), place['lower_nearer']
                else:
                    first, q = (a if col[a] < col[b] else b), place['left_nearer']
                nearer = first if rng.random() < q else a + b - first
                depth = 1 if nearer == a else -1
        pairs[(a, b)] = {'depth': depth, 'boundary': float(rng.uniform(1, 9)) if touch[a, b] else 0.0,
                         'semcos': float(rng.uniform(-0.2, 0.9)), 'sd': rng.uniform(0.001, 0.02, 2).tolist(),
                         'occlusion': None if rng.random() < 0.5 else int(rng.integers(-1, 2))}
    area = rng.dirichlet(np.full(parts, 4.0))
    cls = place['cls_follows_area'] * area + (1 - place['cls_follows_area']) * rng.dirichlet(np.full(parts, 3.0))
    return {'parts': parts, 'area': area * 0.8, 'row': row, 'col': col, 'touch': touch,
            'attention': attention, 'nonE': np.full(parts, place['nonE']) + rng.normal(0, 0.002, parts),
            'cls': cls, 'pairs': pairs,
            'between': {t: (None if rng.random() < 0.2 else bool(rng.random() < 0.4))
                        for t in itertools.permutations(range(parts), 3) if t[1] < t[2]}}


def emit(latent, layer, heap, rng=None):
    """Catalogue-style node / edge / triple rows of a latent under heap labelling ``heap`` (part -> 7..14)."""
    n = latent['parts']
    nodes = [{'layer': layer, 'heap_id': int(heap[p]), 'exists': True, 'area_share': float(latent['area'][p]),
              'patches': int(round(latent['area'][p] * 1089)), 'centroid_row': float(latent['row'][p]),
              'centroid_col': float(latent['col'][p]), 'row_min': int(max(latent['row'][p] - 3, 0)),
              'row_max': int(min(latent['row'][p] + 3, 32)), 'col_min': int(max(latent['col'][p] - 4, 0)),
              'col_max': int(min(latent['col'][p] + 4, 32)), 'pieces': 1 + p % 3, 'largest_piece_share': 0.5 + 0.05 * (p % 5),
              'boundary_share': 0.1 + 0.01 * p, 'nonE_attention_share': float(latent['nonE'][p]),
              'cls_attention_heads': [float(latent['cls'][p] * (1 + 0.01 * h)) for h in range(16)]} for p in range(n)]
    nodes += [{'layer': layer, 'heap_id': h, 'exists': False, 'area_share': None, 'cls_attention_heads': None}
              for h in sorted(set(range(7, 15)) - {int(heap[p]) for p in range(n)})]
    edges, absent = [], [x['heap_id'] for x in nodes if not x['exists']]
    for (p, q), pair in latent['pairs'].items():
        a, b = (p, q) if heap[p] < heap[q] else (q, p)              # stored a is the smaller heap id
        flip = 1 if a == p else -1
        depth = pair['depth'] if pair['depth'] is None else pair['depth'] * flip
        occlusion = pair['occlusion'] if pair['occlusion'] is None else pair['occlusion'] * flip
        edges.append({
            'layer': layer, 'node_a': int(heap[a]), 'node_b': int(heap[b]), 'both_exist': True,
            'touches': bool(latent['touch'][a, b]), 'shared_boundary_4c': pair['boundary'], 'contact_8c_only': False,
            'semantic_cos': pair['semcos'],
            'relative_depth': None if depth is None else {1: 'a_nearer', -1: 'b_nearer', 0: 'indeterminate'}[depth],
            'occludes': None if occlusion is None else {1: 'a_occludes_b', -1: 'b_occludes_a', 0: 'none'}[occlusion],
            'a_above_b_in_image': bool(latent['row'][a] < latent['row'][b]),
            'a_left_of_b': bool(latent['col'][a] < latent['col'][b]),
            'attention_a_to_b': float(latent['attention'][a, b]), 'attention_b_to_a': float(latent['attention'][b, a]),
            'attention_a_to_b_head_sd': pair['sd'][0 if a == p else 1],
            'attention_b_to_a_head_sd': pair['sd'][1 if a == p else 0]})
    for h in absent:                                               # pairs with a missing part exist as empty rows
        for other in range(7, 15):
            if other != h and not (other in absent and other < h):
                edges.append({'layer': layer, 'node_a': min(h, other), 'node_b': max(h, other), 'both_exist': False,
                              'touches': None, 'relative_depth': None, 'attention_a_to_b': None})
    triples = [{'layer': layer, 'node_middle': int(heap[m]), 'node_a': int(min(heap[a], heap[b])),
                'node_b': int(max(heap[a], heap[b])), 'depth_between': value}
               for (m, a, b), value in latent['between'].items()]
    if rng is not None:
        for rows in (nodes, edges, triples):
            rng.shuffle(rows)
    return nodes, edges, triples


class Reader:
    """Stand-in source with the adapter's two-phase interface: lazy, deterministic, counts every access,
    can be interrupted or altered. ``metadata`` touches no measured payload."""

    SOURCE_KIND = 'synthetic_fixture'
    #: Generated equivalents of the container hashes the historical readers perform for every image
    #: (catalogue resolve: sidecar and shard receipt; spatial read: verification record, sidecar, tables,
    #: packed store, part-atom container, graph receipt). Names, count and sizes are a stand-in so that nested
    #: hashing has a counted place in the cost design. The real count and bytes are NOT qualified.
    NESTED_HASHES = {'metadata': ('sidecar', 'shard_receipt'),
                     'graph': ('verification', 'sidecar', 'nodes', 'edges', 'relations', 'packed_store', 'part_atoms',
                               'graph_receipt'),
                     'region_sparse': ()}
    NESTED_BYTES = 4096

    def __init__(self, world):
        self.world, self.reads, self.metadata_reads, self.fail_after = world, [], [], None
        self.alter, self.alter_metadata, self.families_requested = {}, {}, set()
        self.accounting = {'nested_hash_calls': 0, 'nested_hash_bytes': 0, 'metadata_calls': 0,
                           'region_sparse_calls': 0, 'graph_calls': 0, 'binding_checks': 0,
                           'container_hash_bytes': 0, 'container_hash_files': 0}

    def _nested(self, path, image_uid):
        for name in self.NESTED_HASHES[path]:
            block = hashlib.sha256(f'{name}:{image_uid}'.encode()).digest() * (self.NESTED_BYTES // 32)
            hashlib.sha256(block).digest()
            self.accounting['nested_hash_calls'] += 1
            self.accounting['nested_hash_bytes'] += len(block)

    def source_operations(self, images):
        """What this stand-in does for ``images`` complete first reads, known before launch."""
        calls = sum(len(v) for v in self.NESTED_HASHES.values())
        return {'metadata_calls': images, 'region_sparse_calls': images, 'graph_calls': images,
                'nested_hash_calls': images * calls, 'nested_hash_bytes': images * calls * self.NESTED_BYTES,
                'container_hash_files': 0, 'container_hash_bytes': 0,
                'scope': 'generated equivalent; counts and bytes of the actual readers are unqualified'}

    def binding(self):
        self.accounting['binding_checks'] += 1
        return json.loads(json.dumps(self.world.binding))

    def latents(self, uid):
        meta = self.world.meta[uid]
        rng = np.random.default_rng(_seed(self.world.seed, 'image', uid))
        return {layer: layer_latent(rng, self.world.place_latent(meta, layer), parts=7 if meta['seven_parts'] else 8)
                for layer in LAYERS}

    def spatial(self, uid, labelling_seed=0, shuffle=False):
        nodes, edges, triples = [], [], []
        rng = np.random.default_rng(_seed('labels', uid, labelling_seed))
        for layer, latent in self.latents(uid).items():
            heap = rng.permutation(np.arange(7, 15))[:latent['parts']]
            for out, rows in zip((nodes, edges, triples), emit(latent, layer, heap, rng if shuffle else None)):
                out += rows
        return {'nodes': nodes, 'edges': edges, 'relations': triples}

    def cells(self, uid):
        """Retained 8x8 cells and the 33-grid support they imply (patch kept at >= 50 % covered area)."""
        cells = np.random.default_rng(_seed(self.world.seed, 'cells', uid)).random(64) < 0.6
        cells[:8] = True
        retained = OVERLAP[:, cells].sum(1) / OVERLAP.sum(1) >= 0.5
        return cells, retained

    def content(self, uid):
        world, meta = self.world, self.world.meta[uid]
        rng = np.random.default_rng(_seed(world.seed, 'content', uid))
        pool = np.random.default_rng(_seed(world.seed, 'pool', meta['city'], meta['place'])).choice(world.n_atoms, 12, False)
        indptr, indices, values = [0], [], []
        for cell in range(64):
            own = rng.random(5) < world.content_signal
            atoms = np.unique(np.where(own, rng.choice(pool, 5), rng.integers(0, world.n_atoms, 5)))
            indices += atoms.tolist()
            values += rng.gamma(2.0, 1.0, len(atoms)).tolist()
            indptr.append(len(indices))
        return {'indptr': np.array(indptr), 'indices': np.array(indices, dtype=np.uint16),
                'values': np.array(values, dtype=np.float16)}

    def metadata(self, image_uid):
        if image_uid not in self.world.meta:
            raise KeyError(image_uid)
        self.metadata_reads.append(image_uid)
        self.accounting['metadata_calls'] += 1
        self._nested('metadata', image_uid)
        meta = self.world.meta[image_uid]
        cells, _ = self.cells(image_uid)
        record = {**{k: meta[k] for k in ('image_uid', 'global_index', 'embedding_file', 'row_index_in_file', 'array_row')},
                  'status': 'ok', 'E_bits_hex': f'{sum(1 << int(c) for c in np.flatnonzero(cells)):016x}',
                  'support_patches': meta['support_patches'], 'identity_namespace': NAMESPACE}
        return self.alter_metadata[image_uid](record) if image_uid in self.alter_metadata else record

    def read(self, metadata, families):
        image_uid = metadata['image_uid']
        if self.fail_after is not None and len(self.reads) >= self.fail_after:
            raise RuntimeError('synthetic interruption')
        self.reads.append(image_uid)
        self.families_requested |= set(families)
        for family in families:
            self.accounting[f'{family}_calls'] += 1
            self._nested(family, image_uid)
        identity = {k: self.world.meta[image_uid][k] for k in ('image_uid', 'global_index', 'embedding_file',
                                                               'row_index_in_file', 'array_row')}
        record = {'region_sparse': {'status': 'available', 'arrays': self.content(image_uid)},
                  'graph': {'identity': identity, **self.spatial(image_uid),
                            'arrays': {'retained': {'values': self.cells(image_uid)[1].tolist()}}}}
        record = {family: record[family] for family in families}
        return self.alter[image_uid](record) if image_uid in self.alter else record


class World:
    def __init__(self, seed=0, places_per_city=90, n_folds=3, n_atoms=256, cities=('biel', 'zurich'),
                 signal=None, content_signal=0.25, controls_per_anchor=2, protected=6, strata=4):
        self.seed, self.n_atoms, self.content_signal = seed, n_atoms, content_signal
        self.signal = {layer: {**NO_SIGNAL, **(signal or {}).get(layer, {})} for layer in LAYERS}
        self.meta, images, triplets, index = {}, [], [], 0
        self.reader = Reader(self)
        for city in cities:
            rng = np.random.default_rng(_seed(seed, 'ledger', city))
            places = []
            for place in range(places_per_city + protected):
                unit = place // 2
                held = place >= places_per_city
                draws = rng.random(2)
                stratum = (('ns' if draws[0] < 0.5 else 'ew') if strata > 1 else 'any') + '|' + (
                    ('high' if draws[1] < 0.5 else 'low') if strata > 2 else 'any')
                uids = []
                for capture in range(2):
                    uid = _uid(seed, city, place, capture)
                    shard, local = divmod(index, 16)
                    row = {'image_uid': uid, 'global_index': 1000 + 3 * index,
                           'embedding_file': f'synthetic_{shard:04d}.pt', 'row_index_in_file': local,
                           'array_row': 15 - local, 'generation': GENERATION, 'city': city, 'source': f'provider_{capture}',
                           'role': 'protected_outer_test' if held else 'development', 'exposure': 'synthetic',
                           'place_id': f'{city}-place-{place}', 'capture_id': f'{city}-pass{capture}-unit{unit}',
                           'dependence_unit': f'{city}-unit-{unit}', 'fold': None if held else unit % n_folds,
                           'stratum': stratum, 'support_patches': int(self.reader.cells(uid)[1].sum())}
                    images.append(row)
                    self.meta[uid] = {**row, 'place': place, 'seven_parts': rng.random() < 0.1}
                    uids.append(uid)
                    index += 1
                if not held:
                    places.append((place, unit, unit % n_folds, stratum, uids))
            for place, unit, fold, stratum, (anchor, repeat) in places:
                candidates = [p for p in places if p[2] == fold and p[1] != unit and p[3] == stratum]
                for chosen in rng.permutation(len(candidates))[:controls_per_anchor]:
                    base, turn, patches = rng.uniform(0.2, 0.6), rng.uniform(0, 20), float(rng.integers(0, 60))
                    pair = lambda x, spread: {'anchor_repeat': float(x), 'anchor_control': float(x + rng.uniform(-spread, spread))}
                    triplets.append({
                        'triplet_id': f'{city}-t{len(triplets):05d}', 'anchor': anchor, 'repeat': repeat,
                        'control': candidates[chosen][4][1], 'city': city, 'fold': fold,
                        'matching': {'independent_acquisition': True, 'content_distance': pair(base, 0.02),
                                     'differences': {'orientation': pair(turn + 5, 2.0), 'support': pair(patches + 10, 4.0),
                                                     'capture': {'anchor_repeat': 'different', 'anchor_control': 'different'},
                                                     'source': {'anchor_repeat': 'different', 'anchor_control': 'different'}}}})
        self.header = {
            'schema': SCHEMA, 'contract_id': f'synthetic-{seed}', 'qualification_state': SYNTHETIC,
            'authority': {'owner': 'synthetic fixture'},
            'generation': GENERATION, 'identity_namespace': NAMESPACE, 'cities': list(cities),
            'protection_policy': {'id': 'synthetic-protection-policy', 'sha256': hashlib.sha256(b'synthetic policy').hexdigest()},
            'fold_scheme': {'id': 'synthetic-unit-folds', 'n_folds': n_folds,
                            'grouping_keys': ['dependence_unit', 'place_id', 'capture_id']},
            'pair_matching': {'id': 'synthetic-match',
                              'content_distance': {'metric': 'synthetic-distance', 'caliper': 0.05, 'balance_tolerance': 0.02},
                              'difference_tolerances': {'orientation': {'caliper': 5.0, 'balance_tolerance': 2.0},
                                                        'support': {'caliper': 10.0, 'balance_tolerance': 4.0}},
                              'evidence_sha256': hashlib.sha256(f'synthetic evidence {seed}'.encode()).hexdigest()},
            'reassignment': {'id': 'synthetic-strata', 'stratum_definition': 'orientation_bin|support_bin'},
            'images': images, 'triplets': triplets}
        self.binding = {'generation': GENERATION, 'synthetic': True, 'dictionary_size': n_atoms,
                        'catalogue_sha256': hashlib.sha256(f'synthetic catalogue {seed} {places_per_city}'.encode()).hexdigest(),
                        'dictionary_sha256': hashlib.sha256(f'synthetic dictionary {n_atoms}'.encode()).hexdigest(),
                        'families': ['region_sparse', 'graph'], 'reader_code': {'synthetic.py': 'bound with the city code'},
                        'signal': {str(k): v for k, v in self.signal.items()}, 'content_signal': content_signal}

    def source(self):
        return self.reader

    def approval(self, contract, roles=('development',), **changes):
        """Stand-in approval artifact for ``contract`` as (bytes, independently held digest). Not an authority."""
        allowed = sorted(u for u, r in contract.images.items() if r['role'] in roles)
        body = {'schema': APPROVAL_SCHEMA, 'authority': SYNTHETIC_AUTHORITY,
                'contract_content_sha256': contract.content_sha256, 'purpose': 'development_qualification',
                'allowed_roles': list(roles), 'allowed_uids_sha256': Approval.uid_digest(allowed),
                'allowed_uid_count': len(allowed), 'protection_policy': thaw(contract.header['protection_policy']),
                'source': {k: self.binding[k] for k in ('generation', 'catalogue_sha256', 'dictionary_sha256',
                                                        'dictionary_size')}}
        body.update(changes)
        data = json.dumps(body, sort_keys=True).encode()
        return data, hashlib.sha256(data).hexdigest()

    def admission(self, header=None, roles=('development',)):
        contract = Contract(self.header if header is None else header)
        return Approval(*self.approval(contract, roles)).admit(contract, self.reader.binding(), roles)

    def place_latent(self, meta, layer):
        """Place-level parameters shared by every capture of the place; neutral where no signal is planted."""
        u = np.random.default_rng(_seed(self.seed, 'place', meta['city'], meta['place'], layer)).random(5) - 0.5
        s, unit = self.signal[layer], lambda x: float(np.clip(0.5 + x, 0, 1))
        return {'touching': unit(s['attention_correspondence'] * u[0]),
                'cls_follows_area': unit(s['attention_correspondence'] * u[3]),
                'nonE': 0.15 + s['attention_marginal'] * 0.2 * u[1],
                'lower_nearer': unit(s['relation_correspondence'] * u[2]),
                'left_nearer': unit(s['relation_correspondence'] * u[4])}


def copy_header(header):
    """Deep copy for tests that corrupt a ledger."""
    return json.loads(json.dumps(header))


__all__ = ['World', 'Reader', 'emit', 'layer_latent', 'copy_header', 'GENERATION', 'UNKNOWN']
