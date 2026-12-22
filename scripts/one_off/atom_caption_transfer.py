#!/usr/bin/env python3
"""Creator-held-out measured caption descriptions; no semantic admission.

Separate stages freeze metadata, nominate on discovery creators, and only then
evaluate exact nominated strings on validation creators. No full profile output
is needed. Input responses and the reusable block kernel remain unchanged.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import contextlib
import io
import time
import numpy as np
import pandas as pd
from scipy import sparse
import contrast_all_atom_caption_context as K

P = K.pilot
SPEC = K.REPO / 'v2/atom_caption_transfer_prereg.md'
OUT = P.ROOT / 'creator_transfer'
CACHE = P.ROOT / 'all_atom_responses'
SEED = 20260924
TOP = 10
FAMILIES = ('gemma4', 'molmo2')
ROUTES = ('mapillary_expansion', 'mapillary_sequence')
PILOT_ATOMS = np.array([1314, 2615, 2985, 3077, 2148, 3496, 13760, 31096], np.int64)
META = ['row_index', 'global_index', 'image_uid', 'physical_image_id', 'creator_id', 'sequence_id', 'source']
METRICS = ('mean_r', 'max_r', 'on_off_difference')


def split_id(creator):
    raw = f'atom-caption-transfer|{SEED}|{creator}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], 'little') & 1


def ident(path):
    return P.identity(Path(path))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    P.write_json(Path(path), value)


def parquet(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.parquet')
    data.to_parquet(temporary, index=False); temporary.replace(path)


def verify(path, expected_key=None, _ancestry=None):
    ancestry = set() if _ancestry is None else _ancestry
    canonical = str(Path(path).resolve())
    assert canonical not in ancestry, 'Receipt cycle'
    ancestry.add(canonical)
    rec = json.loads(Path(path).read_text())
    if expected_key is not None:
        assert rec['key'] == expected_key, f'Resume key drift: {path}'
    products = rec['products']
    values = products.values() if isinstance(products, dict) else products
    for item in values:
        assert ident(item['path']) == item, f'Completed product drift: {item["path"]}'
        if Path(item['path']).name.endswith('.complete.json'):
            verify(item['path'], _ancestry=ancestry)
    ancestry.remove(canonical)
    return rec


def fixed_inputs():
    protocol = json.loads(P.PROTOCOL.read_text())
    for item in protocol['inputs']:
        assert ident(item['path']) == item, 'Frozen caption pilot input drift'
    files = [SPEC, Path(__file__), Path(K.__file__), Path(P.__file__), P.PROTOCOL,
             CACHE / 'prepare.done.json', CACHE / 'selected_metadata.parquet']
    files += [Path(x['path']) for x in protocol['inputs']]
    return [ident(x) for x in files], protocol


def prepare_split():
    OUT.mkdir(parents=True, exist_ok=True)
    verify(CACHE / 'prepare.done.json')
    inputs, protocol = fixed_inputs()
    key = digest(inputs)
    done = OUT / 'split.complete.json'
    if done.exists():
        verify(done, key); print('Frozen split already complete', flush=True); return
    # Read metadata columns only; no atom response or caption terms enter the split.
    d = pd.read_parquet(CACHE / 'selected_metadata.parquet', columns=META)
    assert len(d) == 13374 and np.array_equal(d.row_index, np.arange(len(d)))
    assert d.global_index.is_monotonic_increasing and d.global_index.is_unique
    assert d.image_uid.is_unique and d.physical_image_id.is_unique
    assert d.creator_id.notna().all() and d.creator_id.astype(str).ne('').all()
    assert (d.groupby('sequence_id').creator_id.nunique() == 1).all()
    d['split'] = d.creator_id.astype(str).map(split_id).astype(np.int8)
    for col in ('creator_id', 'sequence_id', 'physical_image_id'):
        assert (d.groupby(col).split.nunique() == 1).all()
    cache = pd.read_parquet(protocol['inputs'][2]['path'], columns=['image_uid', 'model'])
    assert not cache.duplicated(['image_uid', 'model']).any()
    support = []
    for family in FAMILIES:
        present = d.image_uid.isin(cache.loc[cache.model == family, 'image_uid'])
        for route in ROUTES:
            for side in (0, 1):
                mask = d.source.eq(route) & d.split.eq(side)
                s = d.loc[mask & present]
                support.append(dict(family=family, route=route, split=side, images=len(s),
                    creators=s.creator_id.nunique(), sequences=s.sequence_id.nunique(),
                    missing_caption_images=int((mask & ~present).sum())))
    assignment = d[['creator_id', 'split']].drop_duplicates().sort_values('creator_id').reset_index(drop=True)
    parquet(OUT / 'rows.parquet', d)
    parquet(OUT / 'creator_assignment.parquet', assignment)
    write(OUT / 'support.json', dict(seed=SEED, discovery=0, validation=1, strata=support,
        scope='Metadata-only fixed split; no atom-term outcomes read. Caption-selected population.'))
    for item in inputs:
        assert ident(item['path']) == item
    write(done, dict(key=key, inputs=inputs, products=[ident(OUT / name) for name in
        ('rows.parquet', 'creator_assignment.parquet', 'support.json')]))
    print(json.dumps(dict(split_frozen=True, creators=len(assignment), strata=support)), flush=True)


def choose_terms(vocab, effects, term_images, limit=TOP, return_boundary_audit=False):
    """Discovery-only deterministic nomination; no held-out argument exists."""
    vocab = np.asarray(vocab, str)
    found, boundaries = {}, []
    for metric in METRICS:
        effect = np.asarray(effects[metric], np.float64)
        for sign in (1, -1):
            eligible = np.flatnonzero(np.isfinite(effect) & (sign * effect > 0) & (term_images > 0))
            truncated = len(eligible) > limit
            if truncated:
                strength = sign * effect[eligible]
                cutoff = np.partition(strength, -limit)[-limit]
                eligible = eligible[strength >= cutoff]
            order = np.lexsort((vocab[eligible], -sign * effect[eligible]))
            selected = eligible[order[:limit]]
            if truncated:
                tied = eligible[sign * effect[eligible] == cutoff]
                retained = selected[sign * effect[selected] == cutoff]
                boundaries.append(dict(metric=metric, sign=sign, cutoff_effect=float(sign * cutoff),
                    tied_terms_json=json.dumps(sorted(vocab[tied].tolist())),
                    retained_boundary_terms_json=json.dumps(sorted(vocab[retained].tolist()))))
            for rank, i in enumerate(selected, 1):
                found.setdefault(int(i), []).append(dict(metric=metric, sign=sign, rank=rank, effect=float(effect[i])))
    return (found, boundaries) if return_boundary_audit else found


def derive(block, p):
    C = p['ctx']['C']; vt = p['term_variance'][None, :]
    out = dict(on_off_difference=block['on_prevalence'] - block['off_prevalence'])
    for response in ('mean', 'max'):
        cov = block[response + '_covariance']; vy = block[response + '_response_variance'][:, None]
        out[response + '_r'] = P.correlation(cov, vy, vt, C)
        out[response + '_slope'] = np.divide(cov, vy, out=np.full_like(cov, np.nan), where=(vy > 0) & (C >= 2))
    return out


def take_terms(T, vocab, requested):
    requested = np.asarray(requested, str); vocab = np.asarray(vocab, str)
    source = np.searchsorted(vocab, requested)
    present = source < len(vocab)
    valid = np.flatnonzero(present)
    present[valid] = vocab[source[valid]] == requested[valid]
    dest = np.flatnonzero(present)
    z = T[:, source[present]].tocoo()
    return sparse.csr_matrix((z.data, (z.row, dest[z.col])), shape=(T.shape[0], len(requested))), present


def populations(raw, side):
    d = raw['data']; cache = raw['terms']; assignments = raw['split']
    for family in FAMILIES:
        fam = cache[cache.model == family].set_index('image_uid')
        present = d.image_uid.isin(fam.index).to_numpy()
        dd = d.loc[present].reset_index(drop=True)
        rows = np.flatnonzero(present)
        T, vocab = P.term_matrix(fam.reindex(dd.image_uid).terms)
        for route in ROUTES:
            keep = dd.source.eq(route).to_numpy() & (assignments[rows] == side)
            idx = rows[keep]; sub = d.iloc[idx]
            yield family, route, idx, T[keep], vocab, sub


def load_raw():
    split = verify(OUT / 'split.complete.json')
    current, _ = fixed_inputs()
    assert split['key'] == digest(current), 'Split preparation identity drift'
    d = pd.read_parquet(OUT / 'rows.parquet')
    raw = K.load_inputs(CACHE)
    for column in META:
        assert np.array_equal(d[column].to_numpy(), raw['data'][column].to_numpy()), column
    assert np.array_equal(d.split, d.creator_id.astype(str).map(split_id))
    raw['split'] = d.split.to_numpy()
    raw['transfer_key'] = digest([ident(SPEC), ident(__file__), ident(K.__file__), ident(P.__file__),
                                  ident(OUT / 'split.complete.json'), raw['pins']])
    return raw


def joint_support(p, maximum, j, columns):
    on = maximum[:, j] > 0
    z = p['T'][on][:, columns].tocoo()
    creators = p['ctx']['c'][on][z.row]; sequences = p['ctx']['q'][on][z.row]
    ones = np.ones(len(z.data), np.uint8)
    # Duplicates are irrelevant to getnnz after CSR coalescing; use float64 to
    # avoid uint8 wrap dropping a creator with exactly 256 repeated instances.
    a = sparse.coo_matrix((ones.astype(np.float64), (creators, z.col)), shape=(p['ctx']['C'], len(columns))).tocsr()
    b = sparse.coo_matrix((ones.astype(np.float64), (sequences, z.col)), shape=(p['ctx']['Q'], len(columns))).tocsr()
    return np.asarray(a.getnnz(axis=0)), np.asarray(b.getnnz(axis=0))


def row_statistics(block, derived, p, j, i):
    result = dict(images=p['T'].shape[0], creators=p['ctx']['C'], sequences=p['ctx']['Q'],
        term_images=int(p['term_images'][i]), term_creators=int(p['term_creators'][i]),
        term_on_images=int(block['term_on_images'][j, i]), term_off_images=int(p['term_images'][i] - block['term_on_images'][j, i]),
        term_variance=float(p['term_variance'][i]), on_prevalence=float(block['on_prevalence'][j, i]),
        off_prevalence=float(block['off_prevalence'][j, i]), on_off_difference=float(derived['on_off_difference'][j, i]))
    for name in ('on_off_eligible_creators', 'on_off_creators_without_both_arms', 'on_images', 'off_images',
                 'on_sequences', 'off_sequences', 'on_creators', 'off_creators'):
        result[name] = int(block[name][j])
    for response in ('mean', 'max'):
        for name in ('covariance',): result[response + '_' + name] = float(block[response + '_' + name][j, i])
        result[response + '_response_variance'] = float(block[response + '_response_variance'][j])
        for name in ('r', 'slope'): result[response + '_' + name] = float(derived[response + '_' + name][j, i])
        for name in ('response_varying_creators', 'constant_response_creators', 'active_creators'):
            result[response + '_' + name] = int(block[response + '_' + name][j])
    return result


def outcome(effect, value):
    if not np.isfinite(value): return 'unsupported'
    if value == 0: return 'zero'
    return 'same_sign' if effect * value > 0 else 'opposite_sign'


def atom_blocks(pilot, block_size):
    assert block_size > 0
    atoms = np.sort(PILOT_ATOMS) if pilot else np.arange(K.N_ATOMS)
    return [atoms[i:i + block_size] for i in range(0, len(atoms), block_size)]


def resume_part(path, key):
    if not path.exists(): return False
    verify(path, key); return True


def nominate(raw, pilot, block_size):
    started = time.perf_counter(); dest = OUT / ('pilot' if pilot else 'production') / 'nomination'
    dest.mkdir(parents=True, exist_ok=True)
    blocks = atom_blocks(pilot, block_size)
    key = digest([raw['transfer_key'], 'nomination', [a.tolist() for a in blocks], TOP])
    done = dest / 'complete.json'
    if resume_part(done, key): print('Nominations already frozen', flush=True); return
    products, count = [], 0
    for family, route, rows, T, vocab, sub in populations(raw, 0):
        p = K.prepare(T, P.context(sub.creator_id.to_numpy(), sub.sequence_id.to_numpy())) if len(sub) else None
        for bi, atoms in enumerate(blocks):
            path = dest / f'{family}__{route}__{bi:04d}.parquet'; receipt = path.with_suffix('.complete.json')
            part_key = digest([key, family, route, atoms.tolist()])
            if resume_part(receipt, part_key):
                count += json.loads(receipt.read_text())['candidates']; products.append(ident(receipt)); continue
            records, supports, boundary_records = [], [], []
            if p is not None:
                maximum = raw['matrices']['max'][:, atoms][rows].toarray()
                mean = raw['matrices']['mean'][:, atoms][rows].toarray()
                block = K.block_statistics(maximum, mean, p); derived = derive(block, p)
                for j, atom in enumerate(atoms):
                    chosen, boundary = choose_terms(vocab, {k: derived[k][j] for k in METRICS}, p['term_images'], return_boundary_audit=True)
                    boundary_records.extend(dict(atom=int(atom), family=family, route=route, **b) for b in boundary)
                    support = dict(atom=int(atom), family=family, route=route, images=len(rows),
                        creators=p['ctx']['C'], sequences=p['ctx']['Q'], nominated_terms=len(chosen),
                        terms_observed=int((p['term_images'] > 0).sum()),
                        varying_terms=int((p['term_variance'] > 0).sum()))
                    for name, values in block.items():
                        if values.ndim == 1:
                            support[name] = values[j].item()
                    supports.append(support)
                    columns = sorted(chosen)
                    jc, js = joint_support(p, maximum, j, columns)
                    for z, i in enumerate(columns):
                        stats = row_statistics(block, derived, p, j, i)
                        records.append(dict(atom=int(atom), term=str(vocab[i]), family=family, route=route,
                            roles_json=json.dumps(chosen[i], sort_keys=True), joint_creators=int(jc[z]), joint_sequences=int(js[z]), **stats))
            if p is None:
                supports = [dict(atom=int(a), family=family, route=route, images=0, creators=0, sequences=0,
                                 nominated_terms=0, terms_observed=0, varying_terms=0) for a in atoms]
            table = pd.DataFrame(records) if records else pd.DataFrame(columns=['atom', 'term', 'family', 'route', 'roles_json'])
            parquet(path, table)
            support_path = path.with_suffix('.support.parquet'); parquet(support_path, pd.DataFrame(supports))
            boundary_path = path.with_suffix('.boundary_ties.parquet')
            parquet(boundary_path, pd.DataFrame(boundary_records) if boundary_records else
                    pd.DataFrame(columns=['atom', 'family', 'route', 'metric', 'sign', 'cutoff_effect', 'tied_terms_json', 'retained_boundary_terms_json']))
            write(receipt, dict(key=part_key, atoms=atoms.tolist(), family=family, route=route,
                                candidates=len(table), products=[ident(path), ident(support_path), ident(boundary_path)]))
            products.append(ident(receipt)); count += len(table)
            if pilot or bi % 32 == 0: print(json.dumps(dict(stage='nomination', family=family, route=route, block=bi, candidates=len(table))), flush=True)
    write(done, dict(key=key, products=products, transfer_key=raw['transfer_key'], pilot=pilot,
        block_size=block_size, candidates=count, atoms=[int(a) for b in blocks for a in b],
        seconds=time.perf_counter() - started, scope='Discovery-only nomination frozen before validation calculation.'))
    print(json.dumps(dict(nominations_frozen=True, candidates=count, seconds=time.perf_counter() - started)), flush=True)


def validate(raw, pilot):
    started = time.perf_counter(); mode = OUT / ('pilot' if pilot else 'production')
    nr = mode / 'nomination/complete.json'; nomination = verify(nr)
    assert nomination['transfer_key'] == raw['transfer_key'], 'Nomination/input generation drift'
    dest = mode / 'validation'; dest.mkdir(parents=True, exist_ok=True)
    key = digest([raw['transfer_key'], 'validation', ident(nr)])
    if resume_part(dest / 'complete.json', key): print('Validation already complete', flush=True); return
    # Terms for the fixed validation rows can be cached; no nomination is changed.
    contexts = {(f, r): (idx, T, vocab, sub) for f, r, idx, T, vocab, sub in populations(raw, 1)}
    products, counters, total = [], {}, 0
    for entry in nomination['products']:
        part = verify(entry['path']); source = Path(part['products'][0]['path'])
        candidates = pd.read_parquet(source)
        for family in FAMILIES:
            target = dest / (source.stem + '__evaluate_' + family + '.parquet'); rp = target.with_suffix('.complete.json')
            pk = digest([key, ident(source), family])
            if resume_part(rp, pk):
                old = json.loads(rp.read_text()); total += old['candidate_rows']; products.append(ident(rp))
                for k, v in old['outcomes'].items(): counters[k] = counters.get(k, 0) + v
                continue
            records, counts = [], {}
            if len(candidates):
                route = part['route']; rows, T, vocab, sub = contexts[(family, route)]
                words = np.asarray(sorted(candidates.term.unique()), str)
                tt, lexical_present = take_terms(T, vocab, words)
                atoms = np.asarray(sorted(candidates.atom.unique()), np.int64)
                p = K.prepare(tt, P.context(sub.creator_id.to_numpy(), sub.sequence_id.to_numpy())) if len(sub) else None
                if p is not None:
                    maximum = raw['matrices']['max'][:, atoms][rows].toarray()
                    mean = raw['matrices']['mean'][:, atoms][rows].toarray()
                    block = K.block_statistics(maximum, mean, p); derived = derive(block, p)
                for j, atom in enumerate(atoms):
                    selected = candidates[candidates.atom == atom].sort_values('term')
                    columns = np.searchsorted(words, selected.term.to_numpy())
                    jc, js = joint_support(p, maximum, j, columns) if p is not None else (np.zeros(len(columns), int), np.zeros(len(columns), int))
                    for z, (_, c) in enumerate(selected.iterrows()):
                        i = columns[z]
                        stats = row_statistics(block, derived, p, j, i) if p is not None else dict(images=0, creators=0, sequences=0,
                            term_images=0, term_creators=0, term_on_images=0, term_off_images=0,
                            **{k: np.nan for k in METRICS})
                        outcomes = []
                        for role in json.loads(c.roles_json):
                            state = outcome(role['effect'], stats[role['metric']])
                            outcomes.append(dict(metric=role['metric'], discovery_sign=role['sign'], state=state))
                            label = '|'.join([c.family, route, family, role['metric'], str(role['sign']), state])
                            counts[label] = counts.get(label, 0) + 1
                        records.append(dict(atom=int(atom), term=c.term, nominating_family=c.family,
                            evaluation_family=family, route=route, roles_json=c.roles_json,
                            outcomes_json=json.dumps(outcomes, sort_keys=True), term_in_family_vocabulary=bool(lexical_present[i]),
                            term_seen_validation=bool(stats['term_images'] > 0), joint_creators=int(jc[z]), joint_sequences=int(js[z]), **stats))
            parquet(target, pd.DataFrame(records) if records else pd.DataFrame(columns=['atom', 'term', 'nominating_family', 'evaluation_family', 'route']))
            write(rp, dict(key=pk, candidate_rows=len(records), outcomes=counts, products=[ident(target)]))
            products.append(ident(rp)); total += len(records)
            for k, v in counts.items(): counters[k] = counters.get(k, 0) + v
    write(dest / 'complete.json', dict(key=key, products=products, nomination=ident(nr), candidate_rows=total,
        outcomes=counters, seconds=time.perf_counter() - started,
        scope='Held-out-creator exact measured-term transport; sign agreement is not semantic admission or regional attribution.'))
    print(json.dumps(dict(validation_complete=True, candidate_rows=total, seconds=time.perf_counter()-started)), flush=True)


def battery():
    global OUT, PILOT_ATOMS
    inherited = K.battery(); checks = []
    def yes(name, value):
        assert value, name; checks.append(name)
    creators = ['creator-' + str(i) for i in range(100)]
    a = {x: split_id(x) for x in creators}
    yes('creator assignment invariant to order and route/family reuse', a == {x: split_id(x) for x in creators[::-1]} and set(a.values()) == {0, 1})
    vocab = np.array(['a', 'b', 'c', 'd', 'e'])
    effects = {k: np.array([.5, .5, -.8, 0, np.nan]) for k in METRICS}
    one = choose_terms(vocab, effects, np.array([1, 2, 3, 4, 5]), 1)
    yes('lexicographic exact tie and positive/negative nomination', set(one) == {0, 2} and all(r['rank'] == 1 for rs in one.values() for r in rs))
    yes('absent discovery term cannot be nominated', set(choose_terms(vocab, effects, np.array([0, 2, 3, 4, 5]), 1)) == {1, 2})
    _, boundary = choose_terms(vocab, effects, np.ones(5), 1, True)
    yes('all cutoff ties retained in compact discovery audit',
        all(json.loads(b['tied_terms_json']) == ['a', 'b'] and json.loads(b['retained_boundary_terms_json']) == ['a'] for b in boundary))
    yes('failure and zero retained without semantic admission', [outcome(1, x) for x in [-1, 0, np.nan, 1]] == ['opposite_sign', 'zero', 'unsupported', 'same_sign'])
    t = sparse.csr_matrix([[1, 0], [0, 1]])
    z, known = take_terms(t, np.array(['a', 'c']), np.array(['a', 'b', 'c']))
    yes('unknown exact term becomes absent column without synonym repair', np.array_equal(z.toarray(), [[1, 0, 0], [0, 0, 1]]) and known.tolist() == [True, False, True])
    c = np.repeat(['a', 'b', 'c'], 4); s = np.tile(['q', 'q', 'r', 'r'], 3)
    y = np.tile([0., 1., 0., 1.], 3)[:, None]
    pp = K.prepare(sparse.csr_matrix(y), P.context(c, s))
    positive = derive(K.block_statistics(y, y, pp), pp)
    reverse = K.prepare(sparse.csr_matrix(1-y), P.context(c, s))
    negative = derive(K.block_statistics(y, y, reverse), reverse)
    yes('known repeated relation transports and reversed relation fails', positive['mean_r'][0, 0] == 1 and negative['mean_r'][0, 0] == -1)
    yes('dashboard co-occurring with scene term can pass context transfer', positive['on_off_difference'][0, 0] == 1)
    rng = np.random.default_rng(20260924); regions = rng.random((7, 64, 3))
    shuffled = np.stack([r[rng.permutation(64)] for r in regions])
    yes('regional location permutation preserves pooled mean and max despite lost attribution', np.allclose(regions.mean(1), shuffled.mean(1)) and np.array_equal(regions.max(1), shuffled.max(1)))
    jc, js = joint_support(pp, y, 0, [0])
    yes('joint creator and sequence support exact', jc.tolist() == [3] and js.tolist() == [6])
    # Execute the actual file/receipt stages on a tiny synthetic dictionary and
    # two routes. This is independent of production arrays and uses no images.
    saved_out, saved_atoms = OUT, PILOT_ATOMS
    try:
        with tempfile.TemporaryDirectory() as td:
            OUT = Path(td); PILOT_ATOMS = np.array([0, 1], np.int64)
            records, terms = [], []
            groups = [[x for x in creators if split_id(x) == side][:3] for side in (0, 1)]
            for route in ROUTES:
                for creator in groups[0] + groups[1]:
                    for k in range(4):
                        uid = str(len(records)); response = k % 2
                        records.append(dict(image_uid=uid, creator_id=creator,
                            sequence_id=route + creator, source=route, response=response))
                        for family in FAMILIES:
                            term = 'land' if response == (1 if family == 'gemma4' else 0) else 'other'
                            terms.append(dict(image_uid=uid, model=family, terms=[term]))
            d = pd.DataFrame(records); Y = np.c_[d.response, np.ones(len(d))].astype(float)
            raw = dict(data=d, terms=pd.DataFrame(terms), split=d.creator_id.map(split_id).to_numpy(),
                       matrices={'max': sparse.csc_matrix(Y), 'mean': sparse.csc_matrix(Y / 2)}, transfer_key='synthetic')
            with contextlib.redirect_stdout(io.StringIO()):
                nominate(raw, True, 2)
                nomination_id = ident(OUT / 'pilot/nomination/complete.json')
            def candidate_snapshot(root):
                receipt = verify(root / 'pilot/nomination/complete.json')
                return pd.concat([pd.read_parquet(verify(item['path'])['products'][0]['path']) for item in receipt['products']], ignore_index=True).sort_values(['family', 'route', 'atom', 'term']).reset_index(drop=True)
            original_candidates = candidate_snapshot(OUT)
            altered = dict(raw)
            yy = Y.copy(); yy[raw['split'] == 1] = 7
            mm = Y / 2; mm[raw['split'] == 1] = 7 / 3
            altered['matrices'] = {'max': sparse.csc_matrix(yy), 'mean': sparse.csc_matrix(mm)}
            changed_terms = raw['terms'].copy(deep=True)
            validation_uids = set(d.loc[raw['split'] == 1, 'image_uid'])
            change = changed_terms.image_uid.isin(validation_uids)
            changed_terms.loc[change, 'terms'] = pd.Series([['validation_only', 'new word']] * int(change.sum()), index=changed_terms.index[change])
            drop = changed_terms.index[change & changed_terms.model.eq('gemma4')][:2]
            altered['terms'] = changed_terms.drop(index=drop).reset_index(drop=True)
            altered['transfer_key'] = 'changed-validation-fixture'
            original_out = OUT; OUT = original_out / 'changed-validation'
            with contextlib.redirect_stdout(io.StringIO()): nominate(altered, True, 2)
            pd.testing.assert_frame_equal(original_candidates, candidate_snapshot(OUT), check_exact=True)
            yes('actual nomination pipeline ignores changed validation responses/captions/new vocabulary/missing captions', True)
            OUT = original_out
            with contextlib.redirect_stdout(io.StringIO()):
                validate(raw, True)
            receipt = verify(OUT / 'pilot/validation/complete.json')
            states = receipt['outcomes']
            yes('end-to-end same-family transport and opposite-family failure',
                all(int(v) > 0 for v in states.values()) and
                all(k.endswith('same_sign') if k.split('|')[0] == k.split('|')[2] else k.endswith('opposite_sign') for k in states))
            yes('validation cannot mutate the frozen nomination receipt', ident(OUT / 'pilot/nomination/complete.json') == nomination_id)
            support = pd.concat([pd.read_parquet(p) for p in (OUT / 'pilot/nomination').glob('*.support.parquet')])
            yes('constant un-nominated atom retains explicit split support',
                len(support[support.atom == 1]) == 4 and (support.loc[support.atom == 1, 'nominated_terms'] == 0).all())
            # Refuse a changed input generation even when validation checkpoints exist.
            bad = dict(raw, transfer_key='changed'); rejected = False
            try:
                with contextlib.redirect_stdout(io.StringIO()): validate(bad, True)
            except AssertionError: rejected = True
            yes('resumed validation refuses nomination/input generation drift', rejected)
            child = verify(receipt['products'][0]['path'])
            product = Path(child['products'][0]['path'])
            with product.open('ab') as f: f.write(b'corrupt fixture')
            rejected = False
            try:
                with contextlib.redirect_stdout(io.StringIO()): validate(raw, True)
            except AssertionError: rejected = True
            yes('completed validation recursively refuses altered table behind unchanged receipt', rejected)
    finally:
        OUT, PILOT_ATOMS = saved_out, saved_atoms
    return dict(status='PASS', inherited_kernel=inherited, transfer_checks=len(checks), tests=checks,
                inputs=[ident(SPEC), ident(__file__), ident(K.__file__), ident(P.__file__)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['certify', 'prepare', 'nominate', 'validate'])
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--block-size', type=int, default=64)
    args = parser.parse_args()
    if args.stage == 'certify':
        cert = battery(); write(OUT / 'certificate.json', cert)
        print(json.dumps(dict(status='PASS', transfer_checks=cert['transfer_checks'], kernel_comparisons=cert['inherited_kernel']['comparisons'])))
    elif args.stage == 'prepare':
        prepare_split()
    else:
        cert = json.loads((OUT / 'certificate.json').read_text())
        assert cert['status'] == 'PASS'
        for old in cert['inputs']: assert ident(old['path']) == old, 'Certification dependency drift'
        raw = load_raw()
        if args.stage == 'nominate': nominate(raw, args.pilot, args.block_size)
        else: validate(raw, args.pilot)
