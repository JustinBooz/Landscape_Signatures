"""External identity / population / pair / fold contract and its approval binding.

This module only *checks* a ledger that another owner supplies. It never
derives place, capture or dependence identities from row order, coordinates or
proximity, and it cannot approve real rows.

REAL ROWS ARE REFUSED. The shared C0 contract and its approval schema do not
exist yet, so ``c0_approved`` ledgers fail closed whatever they carry. The
binding mechanics (``Approval``) are complete and are exercised by a synthetic
stand-in authority, so that the eventual real approval needs a schema decision,
not new mechanics.

The schemas are PROPOSALS (``/1-proposed``). Field names state what the city
instrument needs from C0; they are not the shared contract.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from collections.abc import Mapping
from types import MappingProxyType

SCHEMA = 'landscape_qualification.city_contract/1-proposed'
APPROVAL_SCHEMA = 'landscape_qualification.city_approval/1-proposed'
NAMESPACE = 'national_native_global_index'
UNKNOWN = 'unknown'
SYNTHETIC = 'synthetic_fixture'
APPROVED = 'c0_approved'
SYNTHETIC_AUTHORITY = 'synthetic_stand_in'
#: Flipped only by a reviewed change once C0 defines the approval schema.
REAL_ROWS_ENABLED = False
DEVELOPMENT, EVALUATION = 'development', 'evaluation'
PROTECTED_ROLES = ('protected_outer_test', 'protected_local_extension')
ROLES = (DEVELOPMENT, EVALUATION, *PROTECTED_ROLES, 'excluded')
PURPOSES = ('development_qualification',)
IDENTITY_FIELDS = ('image_uid', 'global_index', 'embedding_file', 'row_index_in_file', 'array_row', 'generation')
IMAGE_FIELDS = (*IDENTITY_FIELDS, 'city', 'source', 'role', 'exposure', 'place_id', 'capture_id',
                'dependence_unit', 'fold', 'stratum', 'support_patches')
TRIPLET_FIELDS = ('triplet_id', 'anchor', 'repeat', 'control', 'city', 'fold', 'matching')
DEPENDENCE_FIELDS = ('place_id', 'capture_id', 'dependence_unit')
PAIRS = ('anchor_repeat', 'anchor_control')
#: Pairwise differences the ledger must state for both pairs of every triplet.
NUMERIC_DIFFERENCES = ('orientation', 'support')
CATEGORICAL_DIFFERENCES = ('capture', 'source')
SOURCE_FIELDS = ('generation', 'catalogue_sha256', 'dictionary_sha256', 'dictionary_size')
_UID = re.compile(r'[0-9a-f]{40}')
_SHA = re.compile(r'[0-9a-f]{64}')
_SHARD = re.compile(r'[A-Za-z0-9_.-]+\.pt')


class ContractError(ValueError):
    """The supplied ledger or approval is absent, unqualified, inconsistent or leaks."""


def thaw(value):
    if isinstance(value, (dict, MappingProxyType)):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(v) for v in value]
    return value


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


def canonical(value):
    return json.dumps(thaw(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _need(condition, message):
    if not condition:
        raise ContractError(message)


def _nonneg_int(value):
    return type(value) is int and value >= 0


def _known(value):
    return isinstance(value, str) and value != '' and value != UNKNOWN


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _table(header, name, base):
    """Inline list, or ``{"path", "sha256", "rows"}`` naming a hash-bound JSONL file."""
    spec = header.get(name)
    if isinstance(spec, list):
        return spec
    _need(isinstance(spec, dict) and {'path', 'sha256', 'rows'} <= spec.keys(),
          f'Contract table {name} is neither inline rows nor a bound JSONL file')
    _need(base is not None, f'Contract table {name} is file-bound but no base directory is known')
    path = Path(base) / spec['path']
    _need(path.is_file(), f'Contract table is absent: {path}')
    h, rows = hashlib.sha256(), []
    with path.open('rb') as handle:
        for line in handle:
            h.update(line)
            if line.strip():
                rows.append(json.loads(line))
    _need(h.hexdigest() == spec['sha256'], f'Contract table {name} differs from its recorded SHA-256')
    _need(len(rows) == spec['rows'], f'Contract table {name} row count differs from its header')
    return rows


class Contract:
    """A validated ledger, held as a private deep snapshot and exposed read-only.

    ``images`` maps image_uid to its row; ``triplets`` is ordered; ``usable``
    holds the triplets whose matching evidence is complete, ``unsupported`` the
    rest with a reason. ``content_sha256`` is the digest of everything except
    the ``authority`` envelope: it is what an approval must name.
    """

    def __init__(self, header, *, base=None):
        _need(isinstance(header, (dict, MappingProxyType)), 'Contract header must be an object')
        header = thaw(header)
        document = json.loads(canonical({**{k: v for k, v in header.items() if k not in ('images', 'triplets')},
                                         'images': _table(header, 'images', base),
                                         'triplets': _table(header, 'triplets', base)}))   # private deep copy
        self._validate(document)
        self._document = freeze(document)
        self._sha256 = digest(document)
        self._split()                                     # calipers and balance are judged at construction

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.is_file():
            raise ContractError(f'Contract is absent: {path}')
        return cls(json.loads(path.read_text()), base=path.parent)

    def __setattr__(self, name, value):
        if name.startswith('_') and not hasattr(self, '_sha256'):
            return object.__setattr__(self, name, value)
        raise AttributeError('A validated contract is immutable')

    # ------------------------------------------------------------------ validation
    def _validate(self, doc):
        _need(doc.get('schema') == SCHEMA, f"Unsupported contract schema: {doc.get('schema')!r}")
        state = doc.get('qualification_state')
        _need(state in (SYNTHETIC, APPROVED), f'Contract qualification_state {state!r} does not admit any rows')
        _need(state == SYNTHETIC or REAL_ROWS_ENABLED,
              'Real-row contracts are refused: the C0 approval schema is not defined')
        _need(_known(doc.get('generation')), 'Contract generation is unknown')
        _need(doc.get('identity_namespace') == NAMESPACE, 'Unsupported identity namespace')
        cities = doc.get('cities') or []
        _need(cities and len(set(cities)) == len(cities) and all(map(_known, cities)),
              'Contract must name its distinct cities')
        scheme = doc.get('fold_scheme') or {}
        _need(type(scheme.get('n_folds')) is int and scheme['n_folds'] >= 2, 'Fold scheme needs at least two folds')
        _need(sorted(scheme.get('grouping_keys') or []) == sorted(DEPENDENCE_FIELDS),
              'Fold grouping keys must be exactly place_id, capture_id and dependence_unit for this design')
        policy = doc.get('protection_policy') or {}
        _need(_known(policy.get('id')) and isinstance(policy.get('sha256'), str) and _SHA.fullmatch(policy['sha256']),
              'Contract must name the protection policy it was built under (id and SHA-256)')
        matching = doc.get('pair_matching') or {}
        content = matching.get('content_distance') or {}
        _need(_known(matching.get('id')) and _known(content.get('metric'))
              and _finite(content.get('caliper')) and content['caliper'] >= 0
              and _finite(content.get('balance_tolerance')) and content['balance_tolerance'] >= 0,
              'Pair matching must declare its content-distance metric, finite caliper and balance tolerance')
        tolerances = matching.get('difference_tolerances') or {}
        _need(set(tolerances) == set(NUMERIC_DIFFERENCES) and all(
            _finite((tolerances[k] or {}).get(x)) and tolerances[k][x] >= 0
            for k in NUMERIC_DIFFERENCES for x in ('caliper', 'balance_tolerance')),
              'Pair matching must declare finite calipers and balance tolerances for orientation and support')
        _need(isinstance(matching.get('evidence_sha256'), str) and _SHA.fullmatch(matching['evidence_sha256']),
              'Pair matching must bind its auditable evidence by SHA-256')
        reassignment = doc.get('reassignment') or {}
        _need(_known(reassignment.get('id')) and _known(reassignment.get('stratum_definition')),
              'Reassignment strata must be defined by the ledger')
        images = self._images(doc)
        self._purity(doc, images)
        self._triplets(doc, images)

    @staticmethod
    def _images(doc):
        _need(doc['images'], 'Contract has no image rows')
        out, seen = {}, {name: set() for name in ('global', 'local', 'compact')}
        n_folds = doc['fold_scheme']['n_folds']
        for row in doc['images']:
            _need(isinstance(row, dict) and set(row) == set(IMAGE_FIELDS),
                  f'Image row fields differ from the contract: {sorted(set(row) ^ set(IMAGE_FIELDS))}')
            uid = row['image_uid']
            _need(isinstance(uid, str) and _UID.fullmatch(uid), f'Unknown or malformed image_uid: {uid!r}')
            _need(uid not in out, f'Conflicting identity: duplicate image_uid {uid}')
            _need(_nonneg_int(row['global_index']) and _nonneg_int(row['row_index_in_file'])
                  and _nonneg_int(row['array_row']), f'Unknown row identity for {uid}')
            shard = row['embedding_file']
            _need(isinstance(shard, str) and _SHARD.fullmatch(shard), f'Unknown shard identity for {uid}')
            _need(row['generation'] == doc['generation'], f'Image {uid} belongs to another generation')
            for name, key in (('global', row['global_index']), ('local', (shard, row['row_index_in_file'])),
                              ('compact', (shard, row['array_row']))):
                _need(key not in seen[name], f'Conflicting identity: {name} row {key} is claimed twice')
                seen[name].add(key)
            _need(row['role'] in ROLES, f"Unknown population role {row['role']!r} for {uid}")
            _need(row['city'] in doc['cities'], f'Image {uid} names an undeclared city')
            for key in ('source', 'exposure', *DEPENDENCE_FIELDS):
                _need(isinstance(row[key], str) and row[key], f'{key} must be stated or the explicit "unknown": {uid}')
            _need(row['stratum'] is None or _known(row['stratum']), f'Stratum must be an identifier or null: {uid}')
            _need(row['support_patches'] is None or _nonneg_int(row['support_patches']),
                  f'support_patches must be a count or null: {uid}')
            fold = row['fold']
            if row['role'] in (DEVELOPMENT, EVALUATION):
                _need(fold is None or (type(fold) is int and 0 <= fold < n_folds), f'Fold out of range: {uid}')
                if fold is not None:
                    _need(all(_known(row[k]) for k in DEPENDENCE_FIELDS),
                          f'Image {uid} has a fold but unknown place/capture/dependence identity')
            else:
                _need(fold is None, f'Protected or excluded image {uid} must not carry a fold')
            out[uid] = row
        return out

    @staticmethod
    def _purity(doc, images):
        """Unconditional: no place, capture or dependence unit spans folds, cities or readable/closed roles,
        and every place belongs to exactly one dependence unit."""
        where, unit_of_place = {key: {} for key in DEPENDENCE_FIELDS}, {}
        for row in images.values():
            readable = row['role'] in (DEVELOPMENT, EVALUATION)
            for key in DEPENDENCE_FIELDS:
                if not _known(row[key]):
                    continue
                seen = where[key].setdefault(row[key], {'city': row['city'], 'folds': set(), 'readable': set(),
                                                        'roles': set()})
                _need(seen['city'] == row['city'], f'{key} {row[key]!r} spans two cities')
                seen['readable'].add(readable)
                seen['roles'].add(row['role'])
                if row['fold'] is not None:
                    seen['folds'].add(row['fold'])
            if _known(row['place_id']) and _known(row['dependence_unit']):
                unit = unit_of_place.setdefault(row['place_id'], row['dependence_unit'])
                _need(unit == row['dependence_unit'],
                      f"Incompatible identities: place {row['place_id']!r} lies in two dependence units")
        for key in DEPENDENCE_FIELDS:
            for value, seen in where[key].items():
                _need(len(seen['folds']) <= 1, f'Fold leakage: {key} {value!r} appears in folds {sorted(seen["folds"])}')
                _need(len(seen['readable']) == 1,
                      f'Protection leakage: {key} {value!r} is shared by readable and closed roles')

    @staticmethod
    def _triplets(doc, images):
        ids, members = set(), set()
        for row in doc['triplets']:
            _need(isinstance(row, dict) and set(row) == set(TRIPLET_FIELDS), 'Triplet fields differ from the contract')
            tid = row['triplet_id']
            _need(_known(tid) and tid not in ids, f'Duplicate or unknown triplet_id: {tid!r}')
            ids.add(tid)
            trio = tuple(row[k] for k in ('anchor', 'repeat', 'control'))
            for uid in trio:
                _need(uid in images, f'Triplet {tid} references an unknown image identity')
            _need(len(set(trio)) == 3 and trio not in members, f'Triplet {tid} repeats an image or another triplet')
            members.add(trio)
            a, r, c = (images[uid] for uid in trio)
            for image in (a, r, c):
                _need(image['role'] in (DEVELOPMENT, EVALUATION),
                      f'Triplet {tid} references a protected or excluded image')
                _need(image['city'] == row['city'], f'Triplet {tid} mixes cities')
                _need(all(_known(image[k]) for k in DEPENDENCE_FIELDS),
                      f'Triplet {tid} uses an image with unknown place/capture/dependence identity')
                _need(image['fold'] is not None and image['fold'] == row['fold'],
                      f'Fold leakage: triplet {tid} and its members disagree about the fold')
            _need(len({a['role'], r['role'], c['role']}) == 1, f'Triplet {tid} mixes population roles')
            _need(a['place_id'] == r['place_id'], f'Triplet {tid}: the repeat is not the anchor place')
            _need(a['capture_id'] != r['capture_id'], f'Triplet {tid}: the repeat is not a distinct capture')
            _need(c['place_id'] != a['place_id'] and c['dependence_unit'] != a['dependence_unit'],
                  f'Triplet {tid}: the control is not an independent other place')
            Contract._matching_shape(tid, row['matching'])

    @staticmethod
    def _matching_shape(tid, m):
        """Fields must exist; a value may be the explicit ``unknown``. Wrong types are errors."""
        _need(isinstance(m, dict) and set(m) == {'content_distance', 'differences', 'independent_acquisition'},
              f'Triplet {tid}: matching evidence fields differ from the contract')
        _need(m['independent_acquisition'] in (True, False, UNKNOWN),
              f'Triplet {tid}: independent_acquisition must be true, false or "unknown"')
        differences = m['differences']
        _need(isinstance(differences, dict)
              and set(differences) == set(NUMERIC_DIFFERENCES) | set(CATEGORICAL_DIFFERENCES),
              f'Triplet {tid}: pairwise differences must cover orientation, support, capture and source')
        for name, value in (('content_distance', m['content_distance']), *differences.items()):
            _need(isinstance(value, dict) and set(value) == set(PAIRS),
                  f'Triplet {tid}: {name} must be stated for anchor-repeat and anchor-control')
            for pair in PAIRS:
                x = value[pair]
                if name in CATEGORICAL_DIFFERENCES:
                    _need(x in ('same', 'different', UNKNOWN), f'Triplet {tid}: {name} relation is not stated')
                else:
                    _need(x == UNKNOWN or (_finite(x) and x >= 0), f'Triplet {tid}: {name} must be a finite magnitude')

    def _judge(self, row):
        """Reason a structurally valid triplet cannot support the endpoint, or None. Caliper breaches raise."""
        m, rules, tid = row['matching'], self.header['pair_matching'], row['triplet_id']
        if m['independent_acquisition'] is not True:
            return 'independent_acquisition_' + ('unknown' if m['independent_acquisition'] == UNKNOWN else 'not_qualified')
        for name in ('content_distance', *NUMERIC_DIFFERENCES, *CATEGORICAL_DIFFERENCES):
            value = m[name] if name == 'content_distance' else m['differences'][name]
            if UNKNOWN in (value[PAIRS[0]], value[PAIRS[1]]):
                return f'unknown_matching:{name}'
            if name in CATEGORICAL_DIFFERENCES:
                _need(value[PAIRS[0]] == value[PAIRS[1]],
                      f'Triplet {tid}: anchor-repeat and anchor-control differ in their {name} relation')
            else:
                caliper = (rules['content_distance'] if name == 'content_distance'
                           else rules['difference_tolerances'][name])['caliper']
                _need(abs(value[PAIRS[0]] - value[PAIRS[1]]) <= caliper,
                      f'Triplet {tid}: {name} difference between the two pairs exceeds the declared caliper')
        return None

    # ------------------------------------------------------------------ read-only views
    @property
    def header(self):
        return MappingProxyType({k: v for k, v in self._document.items() if k not in ('images', 'triplets')})

    @property
    def state(self):
        return self._document['qualification_state']

    @property
    def generation(self):
        return self._document['generation']

    @property
    def cities(self):
        return self._document['cities']

    @property
    def n_folds(self):
        return self._document['fold_scheme']['n_folds']

    @property
    def images(self):
        if not hasattr(self, '_by_uid'):
            object.__setattr__(self, '_by_uid', MappingProxyType({r['image_uid']: r for r in self._document['images']}))
        return self._by_uid

    @property
    def triplets(self):
        return self._document['triplets']

    def _split(self):
        if not hasattr(self, '_usable'):
            usable, unsupported = [], []
            for row in self.triplets:
                reason = self._judge(row)
                (unsupported.append(MappingProxyType({'triplet_id': row['triplet_id'], 'city': row['city'],
                                                      'reason': reason})) if reason else usable.append(row))
            balance = self._balance(usable)
            object.__setattr__(self, '_usable', (tuple(usable), tuple(unsupported), balance))
        return self._usable

    def _balance(self, usable):
        """Per city, the mean anchor-repeat minus anchor-control difference must lie inside the declared tolerance."""
        rules, out = self.header['pair_matching'], {}
        for city in self.cities:
            rows, entry = [t for t in usable if t['city'] == city], {}
            for name in ('content_distance', *NUMERIC_DIFFERENCES):
                tolerance = (rules['content_distance'] if name == 'content_distance'
                             else rules['difference_tolerances'][name])['balance_tolerance']
                gaps = [(t['matching'][name] if name == 'content_distance' else t['matching']['differences'][name])
                        for t in rows]
                mean = sum(g[PAIRS[0]] - g[PAIRS[1]] for g in gaps) / len(gaps) if gaps else None
                _need(mean is None or abs(mean) <= tolerance,
                      f'Pair balance of {name} in {city} ({mean}) is outside the declared tolerance {tolerance}')
                entry[name] = {'mean_repeat_minus_control': mean, 'tolerance': tolerance, 'triplets': len(rows)}
            out[city] = entry
        return out

    @property
    def usable(self):
        return self._split()[0]

    @property
    def unsupported(self):
        return self._split()[1]

    @property
    def balance(self):
        return thaw(self._split()[2])

    @property
    def content_sha256(self):
        return self.digests()[1]

    def digests(self):
        """(digest, content digest) after one revalidation of the snapshot."""
        self.revalidate()
        cached = self.__dict__.get('_content')
        if cached is None or cached[0] != self._sha256:
            cached = (self._sha256, digest({k: v for k, v in self._document.items() if k != 'authority'}))
            object.__setattr__(self, '_content', cached)
        return cached

    @property
    def digest(self):
        self.revalidate()
        return self._sha256

    def revalidate(self):
        """The snapshot must still be the validated content (defence against forced mutation)."""
        if digest(self._document) != self._sha256:
            raise ContractError('Contract content changed after validation')

    def population(self):
        """Per-city counts by role and by reason a row or triplet can never be evaluated."""
        out = {city: {'roles': {}, 'unknown_dependence_identity': 0, 'without_fold': 0, 'triplets_usable': 0,
                      'triplets_unsupported': {}} for city in self.cities}
        for row in self.images.values():
            entry = out[row['city']]
            entry['roles'][row['role']] = entry['roles'].get(row['role'], 0) + 1
            if row['role'] in (DEVELOPMENT, EVALUATION):
                entry['unknown_dependence_identity'] += not all(_known(row[k]) for k in DEPENDENCE_FIELDS)
                entry['without_fold'] += row['fold'] is None
        for row in self.usable:
            out[row['city']]['triplets_usable'] += 1
        for row in self.unsupported:
            reasons = out[row['city']]['triplets_unsupported']
            reasons[row['reason']] = reasons.get(row['reason'], 0) + 1
        return out


class Approval:
    """An external approval artifact, verified against an independently supplied digest.

    The artifact is a JSON document whose *bytes* must hash to ``expected_sha256``,
    a value the admitting party obtains out of band (never from the contract or
    from the artifact). Its body must name the exact contract content, purpose,
    readable roles, readable image set, protection policy and measured source.

    The verified bytes are kept. ``body`` and ``sha256`` are read-only views that are
    re-derived from those bytes on every use, so the body cannot drift from the artifact.
    This is a consistency check against mistakes and ordinary misuse, not a security
    boundary against code that deliberately rewrites private state.
    """
    __slots__ = ('_data', '_sha256', '_body')
    FIELDS = ('schema', 'authority', 'contract_content_sha256', 'purpose', 'allowed_roles', 'allowed_uids_sha256',
              'allowed_uid_count', 'protection_policy', 'source')

    def __init__(self, data, expected_sha256):
        _need(type(data) is bytes, 'An approval is verified from its stored bytes')
        _need(isinstance(expected_sha256, str) and _SHA.fullmatch(expected_sha256),
              'An independently supplied approval digest is required')
        sha256 = hashlib.sha256(data).hexdigest()
        _need(sha256 == expected_sha256, 'Approval artifact differs from the independently expected digest')
        body = json.loads(data)
        _need(isinstance(body, dict) and set(body) == set(self.FIELDS) and body['schema'] == APPROVAL_SCHEMA,
              'Unsupported approval artifact')
        _need(body['purpose'] in PURPOSES, f"Approval purpose {body['purpose']!r} is not one this instrument serves")
        _need(isinstance(body['allowed_roles'], list) and body['allowed_roles']
              and set(body['allowed_roles']) <= {DEVELOPMENT, EVALUATION}, 'Approval names no readable role')
        _need(isinstance(body['source'], dict) and set(body['source']) == set(SOURCE_FIELDS),
              'Approval must bind the measured source, catalogue and dictionary identities')
        for name, value in (('_data', data), ('_sha256', sha256), ('_body', freeze(body))):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('An approval is immutable')

    def __delattr__(self, name):
        raise AttributeError('An approval is immutable')

    def verify(self):
        """The body in use must still be the body of the verified bytes."""
        if (type(self._data) is not bytes or hashlib.sha256(self._data).hexdigest() != self._sha256
                or canonical(self._body) != canonical(json.loads(self._data))):
            raise ContractError('Approval body no longer corresponds to its verified artifact')
        return self

    @property
    def body(self):
        return self.verify()._body

    @property
    def sha256(self):
        return self.verify()._sha256

    @classmethod
    def load(cls, path, expected_sha256, max_bytes=1 << 20):
        path = Path(path)
        _need(path.is_file(), f'Approval artifact is absent: {path}')
        _need(path.stat().st_size <= max_bytes, 'Approval artifact exceeds its size bound')
        return cls(path.read_bytes(), expected_sha256)

    @staticmethod
    def uid_digest(uids):
        return digest(sorted(uids))

    def admit(self, contract, source_binding, roles):
        """Bind this approval to a contract, a source and the roles of one run."""
        return Admission(contract, self, source_binding, roles)


def _admit(contract, approval, source_binding, roles):
    """Every admission rule in one place. Returns (roles, readable image set, source snapshot)."""
    _need(isinstance(contract, Contract), 'An admission binds a validated Contract')
    _need(isinstance(approval, Approval), 'An admission binds a verified Approval')
    _need(isinstance(source_binding, Mapping), 'An admission binds the measured source identity')
    _need(isinstance(roles, (tuple, list)) and all(isinstance(r, str) for r in roles), 'Roles must be a list of names')
    _, content = contract.digests()                       # one revalidation of the contract snapshot
    body, roles = approval.body, tuple(roles)             # .body re-verifies the artifact bytes
    synthetic = contract.state == SYNTHETIC
    _need((body['authority'] == SYNTHETIC_AUTHORITY) == synthetic,
          'Synthetic stand-in approvals and real contracts cannot be combined')
    _need(synthetic or REAL_ROWS_ENABLED, 'Real-row operation is refused until C0 defines the approval schema')
    _need(body['purpose'] in PURPOSES, 'Approval purpose is not one this instrument serves')
    _need(body['contract_content_sha256'] == content, 'Approval was issued for different contract content')
    _need(thaw(body['protection_policy']) == thaw(contract.header['protection_policy']),
          'Approval and contract name different protection policies')
    _need(roles and len(set(roles)) == len(roles) and set(roles) <= set(body['allowed_roles']),
          'Requested roles exceed the approval')
    allowed = sorted(uid for uid, row in contract.images.items() if row['role'] in body['allowed_roles'])
    _need(len(allowed) == body['allowed_uid_count'] and Approval.uid_digest(allowed) == body['allowed_uids_sha256'],
          'Approved image set differs from the contract rows of the approved roles')
    for key in SOURCE_FIELDS:
        value = source_binding.get(key)
        _need(value is not None and type(value) is type(body['source'][key]) and value == body['source'][key],
              f'Source {key} is not the one this approval was issued for')
    _need(body['source']['generation'] == contract.generation, 'Approval and contract name different generations')
    # The classification is a strict boolean: a missing or non-boolean flag is not "synthetic".
    _need(type(source_binding.get('synthetic')) is bool and source_binding['synthetic'] is synthetic,
          'Synthetic fixtures and measured sources cannot be mixed')
    _need(synthetic or REAL_ROWS_ENABLED, 'Measured sources are refused while real rows are disabled')
    source = {**{key: source_binding[key] for key in SOURCE_FIELDS}, 'synthetic': synthetic}
    return roles, frozenset(uid for uid in allowed if contract.images[uid]['role'] in roles), source


class Admission:
    """What one run may read: a contract, the approval that covers it, the source, roles and the image set.

    Construction *is* validation: ``Admission(contract, approval, source_binding, roles)`` applies every rule
    of ``Approval.admit`` and derives the readable image set itself; an image set can never be supplied.
    ``verify`` repeats all of it and is called at every stream and run boundary.
    """
    __slots__ = ('_contract', '_approval', '_roles', '_uids', '_source', '_seal')

    def __init__(self, contract, approval, source_binding, roles):
        roles, uids, source = _admit(contract, approval, source_binding, roles)
        for name, value in (('_contract', contract), ('_approval', approval), ('_roles', roles), ('_uids', uids),
                            ('_source', freeze(source))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, '_seal', digest(self._binding()))

    def __setattr__(self, name, value):
        raise AttributeError('An admission is immutable')

    def __delattr__(self, name):
        raise AttributeError('An admission is immutable')

    contract = property(lambda self: self._contract)
    approval = property(lambda self: self._approval)
    roles = property(lambda self: self._roles)
    uids = property(lambda self: self._uids)
    source = property(lambda self: self._source)

    def _binding(self):
        whole, content = self._contract.digests()
        return {'contract_sha256': whole, 'contract_content_sha256': content,
                'approval_sha256': self._approval.sha256, 'purpose': self._approval.body['purpose'],
                'roles': list(self._roles), 'uids_sha256': Approval.uid_digest(self._uids),
                'uid_count': len(self._uids), 'source': thaw(self._source)}

    def verify(self, source_binding=None):
        """Re-apply every admission rule; with ``source_binding``, against the source actually in use."""
        roles, uids, source = _admit(self._contract, self._approval,
                                     self._source if source_binding is None else source_binding, self._roles)
        if (roles != self._roles or uids != self._uids or source != thaw(self._source)
                or digest(self._unchecked_binding()) != self._seal):
            raise ContractError('Admission no longer corresponds to its contract, approval, source and roles')
        return self

    def _unchecked_binding(self):
        """Binding from values that ``_admit`` has just rechecked in the same call."""
        return {'contract_sha256': self._contract._sha256, 'contract_content_sha256': self._contract._content[1],
                'approval_sha256': self._approval._sha256, 'purpose': self._approval._body['purpose'],
                'roles': list(self._roles), 'uids_sha256': Approval.uid_digest(self._uids),
                'uid_count': len(self._uids), 'source': thaw(self._source)}

    def binding(self):
        self.verify()
        return self._unchecked_binding()
