#!/usr/bin/env python
"""Registered native 7B region arm. No peer input is permitted in discovery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
os.environ['PLACE_UNITS'] = 'partition'
sys.path[:0] = [str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition')]
import s44_content_regions as S
import s38_environment_axes as E
from interrogation import io
from units import Partition

ROOT = Path(io.out_dir('7b_v2')) / 'content_regions_native_P_20260922'
BASE = Path(io.out_dir('7b_v2')) / 'content_regions_P_fixedkey_20260922'
FRAME = '7B_NATIVE4096'
D = ROOT / FRAME
SPEC = REPO / 'v2/native_7b_region_discovery_prereg.md'


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n'); tmp.replace(path)


def fingerprint():
    paths = [Path(__file__), SPEC, REPO / 'v2/vitl_region_discovery_prereg.md', Path(S.__file__), Path(E.__file__), Path(io.__file__),
             REPO / 'v2/partition/units.py', REPO / 'v2/partition/partition.py',
             REPO / 'graph_pipeline/s49_persistence_stl.py',
             REPO / 'graph_pipeline/element_atlas/ea_common.py',
             REPO / 'graph_pipeline/element_atlas/ea02_fields.py',
             REPO / 'config/element_atlas_registration.yaml']
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def pin_inputs():
    Partition.load()
    units_marker = json.loads((REPO / 'v2/partition/UNITS_BATTERY_CERTIFIED.marker').read_text())
    assert units_marker['verdict'] == 'PASS'
    if not S.marker_valid():
        raise RuntimeError('s44 certification stale')
    mm = io.embeddings_mmap('7b_v2')
    assert mm.shape[1] == 4096
    mp = Path(mm.filename)
    paths = [mp, Path(io.manifest_path('7b_v2')),
             Path(io.out_dir('7b_v2')) / 'regional_atoms_P/units/frame_units.parquet',
             REPO / 'v2/partition/cells.parquet', REPO / 'v2/partition/frame_cell.npy',
             REPO / 'v2/partition/meta.json', BASE / 'run_inputs.json']
    paths += [BASE / fr / name for fr in ('F3', 'FD', 'RAW') for name in ('fields.npz', 'fields_meta.json', 'cell_layers.parquet')]
    paths += [BASE / 'persist.done.json']
    native_root = Path(io.out_dir('vitl_v2')) / 'content_regions_native_P_20260922'
    paths += [native_root / 'compare.done.json', native_root / 'VITL_NATIVE1024/cells.parquet']
    value = {'code': fingerprint(), 'inputs': {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}}
    dest = ROOT / 'run_inputs.json'
    if dest.exists() and json.loads(dest.read_text()) != value:
        raise RuntimeError('Inputs/code changed; refusing mixed-generation resume')
    if not dest.exists():
        save(dest, value)
    return value


def rotate(inp):
    """Full orthogonal change of basis; no truncation or whitening."""
    F = inp['F'].astype(np.float64)
    centered = F - F.mean(0)
    _, Q = np.linalg.eigh(centered.T @ centered)
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[0]), atol=1e-8)
    out = dict(inp, views={})
    for name in ('F', 'F_raw'):
        out[name] = (inp[name] @ Q).astype(np.float32)
    out['halves'] = {name: (mask, (arr @ Q).astype(np.float32)) for name, (mask, arr) in inp['halves'].items()}
    assert np.allclose(np.sum((F[1:] - F[:-1]) ** 2, axis=1),
                       np.sum((out['F'][1:] - out['F'][:-1]) ** 2, axis=1), rtol=2e-5, atol=1e-7)
    return out, Q


def discover(inp, **kwargs):
    if inp.get('views'):
        raise ValueError('Peer views are prohibited in 7B discovery')
    return S.analyse(inp, **kwargs)


def agreement(a, b):
    """Common-support Jaccard, with explicit target support coverage."""
    a, b = np.asarray(a), np.asarray(b)
    ids = np.unique(a[a >= 0]); rows = []
    common = (a >= 0) & (b >= 0)
    for r in ids:
        total = int((a == r).sum()); m = common & (a == r)
        best, br = np.nan, -1
        if m.any():
            peers, counts = np.unique(b[m], return_counts=True)
            vals = counts / np.array([m.sum() + ((b == p) & common).sum() - c for p, c in zip(peers, counts)])
            i = int(vals.argmax()); best, br = float(vals[i]), int(peers[i])
        rows.append({'region': int(r), 'jaccard': best, 'peer_region': br,
                     'support_fraction': float(m.sum() / total)})
    return rows


def smoke():
    rng = np.random.default_rng(71)
    cid = np.repeat(np.arange(12), 10); X = rng.normal(size=(120, 3))
    F = rng.normal(size=(120, 17)); ok = np.ones(120, bool)
    full = S._cell_field(F, cid, X, ok, 8)
    parts = [S._cell_field(F[:, j:j+5], cid, X, ok, 8) for j in range(0, 17, 5)]
    for ix in (2, 3):
        assert np.allclose(full[ix], np.concatenate([v[ix] for v in parts], axis=1), atol=2e-6)
    rotate({'F': F, 'F_raw': F + 1, 'halves': {'A': (ok, F)}, 'views': {}})
    x = agreement([0, 0, 1, 1], [2, -1, 3, 3])
    assert x[0]['jaccard'] == 1 and x[0]['support_fraction'] == .5 and x[1]['jaccard'] == 1
    try:
        discover({'views': {'peer': 1}})
    except ValueError:
        pass
    else:
        raise AssertionError('Discovery accepted a peer')
    days = S._parse_day(pd.Series(['2019-08-09 13:15:39', '2020-09-01T09:45:31Z', '2020-09']))
    assert days.iloc[:2].tolist() == ['2019-08-09', '2020-09-01'] and pd.isna(days.iloc[2])
    print('SMOKE PASS', flush=True)


def battery():
    smoke()
    original = S.analyse
    def independent(inp, **kw):
        return original(dict(inp, views={}), **kw)
    S.analyse = independent
    try:
        passed = S.run_battery(str(ROOT / 'battery/base'))
    finally:
        S.analyse = original
    if not passed:
        raise RuntimeError('No-peer planted/smooth/capture battery failed')
    sharper = total = 0
    for seed in range(100, 106):
        rng = np.random.default_rng(seed)
        gx, gy = np.meshgrid(np.arange(24), np.arange(20), indexing='ij')
        gx, gy = gx.ravel(), gy.ravel()
        pars = np.tile([3., .3, .7], (16, 1))
        latent = S.grf_draw(gx, gy, pars, rng)
        loading = rng.normal(size=(16, 4096)) / np.sqrt(16 * 4096)
        truth = latent @ loading
        def obs():
            return (truth + rng.normal(size=truth.shape) * .25 / np.sqrt(4096)).astype(np.float32)
        F = obs(); mask = np.ones(len(gx), bool)
        inp = {'gx': gx, 'gy': gy, 'F': F, 'F_raw': F.copy(), 'n_cell': np.full(len(gx), 30),
               'halves': {'A': (mask, obs()), 'B': (mask, obs())}, 'views': {}, 'layers': {}}
        inp, _ = rotate(inp)
        R, *_ = discover(inp, Ks=[6, 8, 12], n_null=30, seed=seed, log_every=30)
        sharper += int(R.sharper_than_smooth.sum()); total += len(R)
    save(ROOT / 'battery/native_width.json', {'n_sharper': sharper, 'n_total': total, 'pass': sharper / total <= .10})
    if sharper / total > .10:
        raise RuntimeError('Native-width smooth calibration failed')
    save(ROOT / 'CERTIFIED.json', {'verdict': 'PASS', 'fingerprint': fingerprint()})


def fields():
    from element_atlas import ea02_fields as EA02
    from element_atlas.ea_common import capture_design, load_registration
    D.mkdir(parents=True, exist_ok=True)
    fu = S._draw_rows()
    all_n = len(fu)
    fu = fu.copy().reset_index(drop=True)
    rows = fu.row.to_numpy(np.int64); cid = fu.cell.to_numpy(np.int64)
    seq, halves, n_dated = S._sequence_key(rows); fu['seq'] = seq
    reg = load_registration()
    X, design = capture_design(EA02.capture_factors('7b_v2', rows, reg), max_levels=int(reg['capture_factors']['max_levels']))
    scratch = D / 'selected_native.f32.npy'
    M = np.lib.format.open_memmap(scratch, mode='w+', dtype=np.float32, shape=(len(rows), 4096))
    for j in range(0, len(rows), 25000):
        M[j:j+25000] = io.load_rows('7b_v2', rows[j:j+25000])
    M.flush()
    # Separate checkpoints per coordinate block bound memory and allow interrupted fields to resume.
    bags = {v: [] for v in ('full', 'halfA', 'halfB')}
    for j in range(0, 4096, 32):
        chunk = D / f'block_{j:04d}.npz'
        if not chunk.exists():
            out = {}; F = np.asarray(M[:, j:j+32])
            for name, mask, minimum in [('full', np.ones(len(rows), bool), 8), ('halfA', halves == 0, 4), ('halfB', halves == 1, 4)]:
                cells, n, resid, raw, _ = S._cell_field(F, cid, X, mask, minimum)
                for key, value in [('cells', cells), ('n', n), ('resid', resid), ('raw', raw)]:
                    out[f'{name}__{key}'] = value
            tmp = chunk.with_suffix('.tmp.npz'); np.savez(tmp, **out); tmp.replace(chunk)
        with np.load(chunk) as z:
            for name in bags:
                bags[name].append({k: z[f'{name}__{k}'] for k in ('cells', 'n', 'resid', 'raw')})
        print(f'FIELD coordinates {j+32}/4096', flush=True)
    out = {}
    for name, chunks in bags.items():
        for c in chunks:
            assert np.array_equal(c['cells'], chunks[0]['cells']) and np.array_equal(c['n'], chunks[0]['n'])
        for key in ('cells', 'n'):
            out[f'{name}__{key}'] = chunks[0][key]
        for key in ('resid', 'raw'):
            out[f'{name}__{key}'] = np.concatenate([c[key] for c in chunks], axis=1)
    np.savez(D / 'fields.npz', **out)
    fu[['row','cell','block5','seq']].to_parquet(D / 'frame_draw.parquet', index=False)
    # Metadata labels belong to cells, not to the choice of backbone.
    lay = pd.read_parquet(BASE / 'FD/cell_layers.parquet')
    lay.to_parquet(D / 'cell_layers.parquet', index=False)
    save(D / 'fields_meta.json', {'representation': 'L2 native 7B CLS, all 4096 coordinates', 'n_drawn_before_presence': all_n,
         'n_drawn_present': len(rows), 'n_with_day': n_dated, 'n_keys': int(len(np.unique(seq))), 'design': design})
    del M
    scratch.unlink()  # only this arm's reproducible temporary matrix; retain final fields and blocks


def regions():
    z = np.load(D / 'fields.npz'); cells = z['full__cells']
    lay = pd.read_parquet(D / 'cell_layers.parquet').set_index('cell').reindex(cells)
    pos = pd.Series(np.arange(len(cells)), index=cells)
    halves = {}
    for h in ('A', 'B'):
        p = pos.reindex(z[f'half{h}__cells']); good = p.notna().to_numpy()
        mask = np.zeros(len(cells), bool); val = np.zeros((len(cells), 4096), np.float32)
        ids = p[good].to_numpy(np.int64); mask[ids] = True; val[ids] = z[f'half{h}__resid'][good]
        halves[h] = (mask, val)
    gx, gy = lay.gx.to_numpy(), lay.gy.to_numpy()
    inp = {'gx': gx, 'gy': gy, 'F': z['full__resid'], 'F_raw': z['full__raw'], 'n_cell': z['full__n'],
           'halves': halves, 'views': {}, 'layers': {}, 'units': S.make_units(cells, gx, gy)}
    inp, Q = rotate(inp); np.save(D / 'full_rotation.npy', Q)
    R, L, C, null, meta, idx = discover(inp, Ks=S.KS, n_null=200, seed=0)
    C['cell'] = cells[idx]; C['elev'] = lay.elev.to_numpy()[idx]
    fd = pd.read_parquet(D / 'frame_draw.parquet')
    ci = pd.Series(np.arange(len(C)), index=C.cell).reindex(fd.cell)
    ok = ci.notna().to_numpy(); fd = fd[ok]; ci = ci[ok].to_numpy(np.int64)
    extras = []
    for K in meta['rungs']:
        assigned = C[f'region_k{K}'].to_numpy()[ci]
        for r in range(K):
            keys = fd.seq.to_numpy()[assigned == r]
            top = np.unique(keys, return_counts=True)[1].max() / len(keys) if len(keys) else np.nan
            extras.append({'K': K, 'region': r, 'top_sequence_share': top})
    R = R.merge(pd.DataFrame(extras), on=['K', 'region'])
    R['single_drive'] = R.top_sequence_share > .5
    R.loc[R.single_drive, 'valid'] = False
    R = R.drop(columns=['cross_backbone_ok'])
    L = L.drop(columns=['n_cross_ok'])
    L['n_valid'] = R.groupby('K').valid.sum().reindex(L.K).to_numpy()
    L['frac_valid'] = L.n_valid / L.n_regions
    for i, row in L.iterrows():
        labels = C[f'region_k{int(row.K)}'].to_numpy()
        valid_ids = R[(R.K == row.K) & R.valid].region.to_numpy()
        L.loc[i, 'cells_valid_frac'] = np.isin(labels, valid_ids).mean()
    passing = L[L.frac_valid >= .5]
    meta.update(working_rung=int(passing.K.max()) if len(passing) else None, representation='native4096, full orthogonal rotation',
                cross_backbone_gate=False, evidence='7B-supported regions; agreement assessed separately')
    for name, df in [('regions', R), ('ladder', L), ('cells', C)]:
        df.to_parquet(D / f'{name}.parquet', index=False)
    np.savez(D / 'null_bc.npz', **{f'k{k}': v for k,v in null.items()})
    save(D / 'meta.json', meta)


def persist():
    import s49_persistence_stl as P
    S.out_root = lambda: str(ROOT)
    P.cmd_persist(SimpleNamespace(frames=FRAME))


def compare():
    target = pd.read_parquet(D / 'cells.parquet')
    records, metrics = [], []
    for frame, peer in [('FD','vitl_v2'), ('F3','aim_v2'), ('F3','vjepa2_v2')]:
        z = np.load(BASE / frame / 'fields.npz')
        ids = z[f'{peer}__cells']; F = z[f'{peer}__resid']; n = z[f'{peer}__n']
        lay = pd.read_parquet(BASE / frame / 'cell_layers.parquet').set_index('cell').reindex(ids)
        U = S.make_units(ids, lay.gx.to_numpy(), lay.gy.to_numpy()); A, _, _ = U.contiguity(S.DILATE)
        keep, _ = S.largest_component(A); U = U.subset(np.flatnonzero(keep))
        A, _, _ = U.contiguity(S.DILATE); A1, _, _ = U.contiguity(1)
        labs = S.ward_labels(S.smooth_field(F[keep], A1, n[keep]), A, S.KS, A1)
        peer_df = pd.DataFrame({'cell': ids[keep], **{f'region_k{k}':v for k,v in labs.items()}})
        peer_df.to_parquet(ROOT / f'peer_{peer}_{frame}.parquet', index=False)
        joined = peer_df.set_index('cell').reindex(target.cell)
        for K in S.KS:
            if f'region_k{K}' not in target: continue
            a = target[f'region_k{K}'].to_numpy(); best = {}
            for kp in labs:
                b = joined[f'region_k{kp}'].fillna(-1).to_numpy(np.int64)
                for row in agreement(a, b):
                    r = row['region']
                    if r not in best or (np.isfinite(row['jaccard']) and (not np.isfinite(best[r]['jaccard']) or row['jaccard'] > best[r]['jaccard'])):
                        best[r] = dict(row, peer_K=kp)
                if kp == K:
                    m = b >= 0; ari, ami = S.ari_ami(a[m], b[m])
                    metrics.append(dict(peer=peer, peer_frame=frame, K=K, common_cells=int(m.sum()), coverage=float(m.mean()), ARI=ari, AMI=ami))
            records.extend(dict(v, K=K, peer=peer, peer_frame=frame) for v in best.values())
    native_root = Path(io.out_dir('vitl_v2')) / 'content_regions_native_P_20260922'
    native = pd.read_parquet(native_root / 'VITL_NATIVE1024/cells.parquet').set_index('cell').reindex(target.cell)
    for K in S.KS:
        if f'region_k{K}' not in target: continue
        a = target[f'region_k{K}'].to_numpy(); best = {}
        for col in native.columns:
            if not col.startswith('region_k'): continue
            kp = int(col.removeprefix('region_k'))
            b = native[col].fillna(-1).to_numpy(np.int64)
            for row in agreement(a, b):
                ri = row['region']
                if ri not in best or (np.isfinite(row['jaccard']) and (not np.isfinite(best[ri]['jaccard']) or row['jaccard'] > best[ri]['jaccard'])):
                    best[ri] = dict(row, peer_K=kp)
            if kp == K:
                m = b >= 0; ari, ami = S.ari_ami(a[m], b[m])
                metrics.append(dict(peer='vitl_v2', peer_frame='NATIVE1024', K=K, common_cells=int(m.sum()), coverage=float(m.mean()), ARI=ari, AMI=ami))
        records.extend(dict(v, K=K, peer='vitl_v2', peer_frame='NATIVE1024') for v in best.values())
    pd.DataFrame(records).to_parquet(ROOT / 'agreement_regions.parquet', index=False)
    pd.DataFrame(metrics).to_parquet(ROOT / 'agreement_ladder.parquet', index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['smoke','preflight','battery','fields','regions','persist','compare'])
    a = ap.parse_args()
    if a.stage == 'smoke': smoke(); return
    ROOT.mkdir(parents=True, exist_ok=True)
    pin = pin_inputs()
    if a.stage == 'preflight': print(f'PREFLIGHT PASS {ROOT}'); return
    done = ROOT / f'{a.stage}.done.json'
    if done.exists():
        receipt = json.loads(done.read_text())
        if not all(Path(p).exists() and Path(p).stat().st_size == n for p,n in receipt['outputs'].items()):
            raise RuntimeError('Completed output missing/changed')
        print(f'SKIP {a.stage}'); return
    if a.stage != 'battery':
        cert = json.loads((ROOT / 'CERTIFIED.json').read_text())
        assert cert['verdict'] == 'PASS' and cert['fingerprint'] == fingerprint()
        stages = ['battery','fields','regions','persist','compare']
        assert (ROOT / f'{stages[stages.index(a.stage)-1]}.done.json').exists()
        baseline = json.loads((BASE / 'persist.done.json').read_text())
        assert baseline['outputs'] and all(Path(p).stat().st_size == n for p,n in baseline['outputs'].items())
    globals()[a.stage]()
    if pin_inputs() != pin: raise RuntimeError('Inputs changed during stage')
    paths = {'battery': [ROOT/'CERTIFIED.json'], 'fields': [D/'fields.npz',D/'frame_draw.parquet',D/'cell_layers.parquet',D/'fields_meta.json'],
             'regions':[D/f'{s}.parquet' for s in ['regions','ladder','cells']] + [D/'meta.json',D/'null_bc.npz',D/'full_rotation.npy'],
             'persist':list((ROOT/'persistence').rglob('*.parquet')) + [ROOT/'persistence/summary.json'],
             'compare':[ROOT/'agreement_regions.parquet',ROOT/'agreement_ladder.parquet']}
    save(done, {'fingerprint':fingerprint(), 'outputs':{str(p):p.stat().st_size for p in paths[a.stage]}})
    print(f'DONE {a.stage}', flush=True)


if __name__ == '__main__':
    main()
