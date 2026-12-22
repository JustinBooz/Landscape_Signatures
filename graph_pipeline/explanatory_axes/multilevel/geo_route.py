"""Import accepted geography fits before choosing a local numerical route.

Reuse the cloud fit's admitted features, exact problem identity and preserved
solver provenance. Only reviewed large-route revisions are eligible. Downloaded
head/loss identities are checked before use; copies get complete SHA256 receipts.
Small heads also receive the original fresh local residual check; larger heads
retain their recorded cloud verification, explicitly marked as deferred locally.
Without a reusable fit, dense jobs use geographic.head_fit. Unsupported large
jobs stay unsearched unless GEO_LARGE_LOCAL=1 explicitly enables local fitting.
"""
from __future__ import annotations
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import geo_heads as H
from . import geo_local_full as GLF
from .store import atomic_json, digest, fast_identity, same_identity, sha, require
from .geo_result_compat import compatible_identity, numerically_accepted

ADOPT_VERIFY_MAX_M = int(os.environ.get('GEO_ADOPT_VERIFY_MAX_M', '1024'))   # fresh local re-check of adopted fits up to this m
DEFAULT_RESULT_ROOTS = (
    '/media/jubooz/Data_1/cloud_axis_structure_20261006/fine_20261006',
    '/media/jubooz/Data_1/cloud_axis_structure_20261006/parallel_7yjvb4hzcgpldn/fine_20261006',
    '/home/jubooz/landscape_signatures/v2_data/mlaxes_h200_20261005/bench',
    '/home/jubooz/landscape_signatures/v2_data/mlaxes_h200_20261005/downloaded',
)


class LargeRouteUnavailable(Exception):
    """A fit that needs the large route has no recorded result and cannot run on this device."""


def log(msg):
    from .store import log as _log
    _log('geography', msg)


# ============================================================================================================ features
def feature_for_any(store, cache, length, directory, device, budget=None, reserve=None, check=None,
                    doublings=0, origin=None):
    """geographic.feature_for for registered lengths; geo_local_full.feature_for (D1 / D1+D2) for 8,192 m and finer."""
    from . import geographic as GEO
    from . import geo_multi_fit as MF
    MF.release_on_new_length(length)
    kind = GLF.construction(length)
    # Rebuilding on a different device changes whitening/centring rounding and
    # prevents exact fit-identity reuse. Load the accepted fit's saved features.
    saved = recorded_features(cache, length, directory, device, check) if not doublings and (origin is None or not any(origin)) else None
    if saved is not None:
        return saved
    from . import geo_cloud as cloud
    if cloud.enabled():
        return cloud.features(store, cache, length, directory, device, doublings, origin, check)
    if doublings or origin is not None:
        if budget is not None: GEO._precheck(budget, reserve)
        from . import geo_refinement as refinement
        return refinement.feature_for(cache, length, directory, device, doublings, origin, check)
    if kind == 'registered':
        return GEO.feature_for(store, cache, length, directory, device, budget=budget, reserve=reserve)
    if budget is not None:
        GEO._precheck(budget, reserve)
    head, rec = GLF.feature_for(cache, length, directory, device=device, construction_name=kind, log=log, check=check)
    return head, rec


# ============================================================================================================ results
def _base(identity):
    return {k: v for k, v in identity.items() if k != 'large_route'}


def reviewed_route(identity):
    """Only exact current or explicitly reviewed operational solver revisions."""
    from . import geo_large as LG, geo_rowkernel_fused as RK
    r = identity.get('large_route')
    if r is None:
        return True                         # dense solver is bound in the base
    if not isinstance(r, dict) or not r:
        return False
    if r.get('version') == 'coupled-large-1':
        from . import geo_multi_fit as MF
        expected = MF.code_identity()
        # Fused and eager rows have the same checked operator; preserve which ran.
        if r.get('row_kernel') not in (None, RK.identity()):
            return False
        expected['row_kernel'] = r.get('row_kernel')
        # These two support-library revisions passed the coupled CPU/H200
        # fixtures. Every other implementation and policy field must match.
        reviewed_large = {
            '2a0a3f0d407a1ad2a7b3023437bf1dac2f14c127669c1ad67300e7c49e7e3cb6',
            'e3be938107e56797df70b92ec119826d94351cf1fb7859e35f64b53e07f063a6',
            expected['large'],
        }
        if r.get('large') not in reviewed_large:
            return False
        if type(r.get('cap')) is not int or not 0 < r['cap'] <= H.STATS_CYCLES:
            return False
        if type(r.get('block_elems')) is not int or r['block_elems'] <= 0:
            return False
        expected.update(large=r['large'], cap=r['cap'], block_elems=r['block_elems'])
        return r == expected
    route = {'kronecker-G0': 'eigh', 'kronecker-eigh': 'eigh',
             'cholesky-shift': 'cholesky', 'schwarz': 'schwarz'}.get(r.get('preconditioner'))
    if route is None:
        return False
    try:
        expected = LG.route_identity(route=route, margin=r.get('margin'), b=r.get('supercell'),
                                     dtype=r.get('factor_dtype'), precision='mixed')
    except (TypeError, ValueError):
        return False
    expected['row_kernel'] = RK.identity()
    if 'bounded_cholesky' in r:
        from . import geo_cholesky_bounded as BC
        if route != 'cholesky' or r['bounded_cholesky'] != BC.MODULE_SHA:
            return False
        expected['bounded_cholesky'] = BC.MODULE_SHA
    return compatible_identity(identity, dict(_base(identity), large_route=expected))


def validated_result(source):
    """Read-only remap of a downloaded record; never trust existence or size alone."""
    source = Path(source)
    try:
        r = json.loads((source / 'result.json').read_text())
        if not numerically_accepted(r) or not reviewed_route(r['identity']):
            return None
        if not math.isfinite(float(r['G_all_known'])):
            return None
        for key, name in (('head', 'heads.pt'), ('losses', 'G.npy')):
            rec = dict(r['files'][key], path=str(source / name))
            if not (rec.get('sha256') or rec.get('sampled_sha256')) or not same_identity(rec):
                return None
        return r
    except (OSError, ValueError, TypeError, KeyError):
        return None


_INDEX = {}                                   # own-directory -> (built at, index); rebuilt after INDEX_TTL_S


INDEX_TTL_S = 60.0


def result_index(roots=None, own=None):
    """Recorded dense and large-route results under `roots` (and the screen's own fits directory), keyed by the digest of their base
    identity. Cached per screen directory for INDEX_TTL_S (tens of result.json files; cheap to rescan)."""
    key = (tuple(roots) if roots is not None else None, str(own))
    hit = _INDEX.get(key)
    if hit is not None and time.time() - hit[0] < INDEX_TTL_S:
        return hit[1]
    roots = list(roots if roots is not None else DEFAULT_RESULT_ROOTS)
    roots += [r for r in os.environ.get('GEO_LARGE_RESULT_ROOTS', '').split(':') if r]
    if own is not None:
        roots.append(str(own))
    index = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in root.rglob('result.json'):
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            ident = r.get('identity') or {}
            if not ident or 'training' not in ident:
                continue
            index.setdefault(digest(_base(ident)), []).append(p.parent)   # dense-route results (no large_route) included
    _INDEX[key] = (time.time(), index)
    return index


def find_result(index, identity):
    """The recorded result directory matching `identity`: a dense-route result on the base identity, a large-route result
    only under reviewed large-route implementations; else None."""
    for d in index.get(digest(_base(identity)), []):
        r = validated_result(d)
        if r is None:
            continue
        rid = r.get('identity') or {}
        if _base(rid) != _base(identity):
            continue
        return d
    return None


def recorded_features(cache, length, directory, device, check=None):
    """Reuse admitted features from a verified fit, bound to this exact cache."""
    from . import geographic as GEO, geo_local as GL
    expected = dict(cache=cache.meta['identity'], length=float(length), doublings=0,
                    origin=[0., 0.], factor=GL.lattice_factor()[0], code=sha(Path(GL.__file__)))
    kind = GLF.construction(length)
    if kind != 'registered':
        expected.update(construction=kind, construction_code=GLF.MODULE_SHA,
                        thresholds=dict(registered_above=GLF.REGISTERED_ABOVE, d1_above=GLF.D1_ABOVE))
    for dirs in result_index().values():
        for source in dirs:
            # Cheap metadata filtering before hashing head files of other lengths.
            try:
                r = json.loads((source / 'result.json').read_text())
                ident = r['identity']
                fs = ident['features']
                if ident['training'] != cache.meta['identity'] or len(fs) != 1 or fs[0]['length'] != float(length):
                    continue
                if ident['solver_code'] != H._CODE_SHA or ident['row_code'] != dict(H.ROW_CODE):
                    continue
                admission_path = source.parent.parent / 'features' / str(float(length)) / 'admission.json'
                admission = json.loads(admission_path.read_text())
                if admission['identity'] != expected or admission['final']['ok'] is not True:
                    continue
            except (OSError, KeyError, TypeError, ValueError):
                continue
            if validated_result(source) is None:
                continue
            if check is not None:
                check()
            heads, extra = GEO.load_head(source / 'heads.pt', device)
            require(extra.get('identity') == ident, 'Imported feature checkpoint identity differs from its result')
            require(len(heads.heads) == 1 and H.feature_identity(heads.heads[0]) == fs[0]['exact'],
                    'Imported feature tensors differ from the accepted fit identity')
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            # Save a receipt, not a newly constructed or silently re-bound admission.
            atomic_json(directory / 'features_adopted.json', dict(source=str(source),
                        admission=admission, exact=fs[0]['exact'], head=fast_identity(source / 'heads.pt')))
            return heads.heads[0], admission
    return None


def adopt(source, directory, store, state, training, features, lam, check=None, expected_identity=None):
    """Copy a recorded large-route result into the screen's fit directory and load it; fresh local re-check when affordable."""
    from . import geographic as GEO
    source, directory = Path(source), Path(directory)
    r = validated_result(source)
    require(r is not None, f'{source}: imported result is rejected, unreviewed or has changed artifacts')
    if expected_identity is not None:
        require(_base(r['identity']) == _base(expected_identity), 'Imported fit has a different problem identity')
    directory.mkdir(parents=True, exist_ok=True)
    bound_files = {}
    for f in ('result.json', 'heads.pt', 'G.npy'):
        src, dst = source / f, directory / f
        original = fast_identity(src)
        if src.resolve() != dst.resolve() and (not dst.exists() or sha(dst) != original['sha256']):
            tmp = dst.with_name(dst.name + '.importing')
            shutil.copy2(src, tmp)
            require(sha(tmp) == original['sha256'], f'{f}: import copy checksum mismatch')
            tmp.replace(dst)
        bound_files[f] = dict(source=original, local=dict(original, path=str(dst.resolve())))
    heads, extra = GEO.load_head(directory / 'heads.pt', state.device)
    require(extra.get('identity') == r['identity'], 'Imported head metadata differs from its result')
    require([H.feature_identity(h) for h in heads.heads] == [H.feature_identity(h) for h in features],
            'Imported head features differ from the requested fit')
    m = int(sum(int(h.m) for h in features))
    rec = dict(r, reused=True, adopted_from=str(source))
    if m <= ADOPT_VERIFY_MAX_M:
        rel = GEO.verify_fit(training, state, features, heads, lam, check=check)
        rec['reuse_check'] = dict(fresh_residual=float(rel), tol=H.L_TOL, where='local')
        if not rel <= H.L_TOL:
            raise RuntimeError(f'{directory.name}: adopted fit misses its fresh residual locally ({rel:.2e}); not adopted')
    else:
        v = r.get('verification') or {}
        rec['reuse_check'] = dict(where='deferred', reason=f'm = {m} > {ADOPT_VERIFY_MAX_M}: the streamed re-check is left to '
                                  'the device that fits it; adopted on the recorded fresh streamed verification',
                                  recorded_streamed_residual=v.get('streamed_residual'), recorded_tol=v.get('tol'))
    atomic_json(directory / 'adopted.json', dict(source=str(source), adopted=time.strftime('%Y-%m-%d %H:%M:%S'),
                        original_identity=r['identity'], requested_identity=expected_identity,
                        files=bound_files, reuse_check=rec['reuse_check']))
    log(f'{directory.name}: adopted the recorded large-route fit from {source} ({rec["reuse_check"]["where"]} check)')
    return heads, rec, np.load(directory / 'G.npy', mmap_mode='r')


# ============================================================================================================ fits
def fit_any(store, state, training, selection, features, ranks, lam, directory, initial=None, purpose='geo-output-rank-svd',
            budget=None, reserve=None, index=None):
    """geographic.head_fit, or the large route / an adopted large-route result, by geo_heads.dense_plan."""
    from . import geographic as GEO
    from . import geo_large as LG
    check = GEO._running(budget)
    identity = GEO.fit_identity(training, selection, features, ranks, lam, purpose, initial=initial)
    source = find_result(index if index is not None else result_index(own=Path(directory).parent), identity)
    if source is not None:
        return adopt(source, directory, store, state, training, features, lam, check=check, expected_identity=identity)
    from . import geo_cloud as cloud
    if cloud.enabled():
        return cloud.fit(store, state, training, selection, features, ranks, lam, directory,
                         initial=initial, purpose=purpose, check=check)
    problem = H.HeadProblem(training, state, list(features), chunk=2048, row_cache_bytes=0, check=check)   # no pass: the plan only
    plan = H.dense_plan(problem, list(ranks))
    del problem
    if plan['route'] == 'dense':
        return GEO.head_fit(store, state, training, selection, features, ranks, lam, directory, initial=initial,
                            purpose=purpose, budget=budget, reserve=reserve)
    reason = (f'{plan["unknowns"]} unknowns / {plan["features"]} features need the large route ({plan["bytes"] / 2 ** 30:.1f} GiB '
              f'dense estimate > {plan["limit_bytes"] / 2 ** 30:.0f} GiB); no recorded large-route result found')
    if os.environ.get('GEO_LARGE_LOCAL', '0') != '1':
        raise LargeRouteUnavailable(reason + '; set GEO_LARGE_LOCAL=1 to run it on this device (slow) or run it on the H200')
    if budget is not None:
        GEO._precheck(budget, reserve)
    if len(features) != 1 or initial is not None or any(r >= training.K for r in ranks):
        from . import geo_multi_fit as MF
        try:
            return MF.head_fit(state, training, selection, features, ranks, lam, directory,
                               initial=initial, purpose=purpose, check=check,
                               stats_root=Path(directory).parent.parent / 'large_statistics' / 'coupled')
        except MemoryError as error:
            raise LargeRouteUnavailable(reason + f'; combined resource admission: {error}') from error
    head = features[0]
    try:
        pl = LG.plan(head, training, None, list(ranks), state.device)
    except MemoryError as error:
        raise LargeRouteUnavailable(reason + f'; {error}')
    stats_root = Path(directory).parent.parent / 'large_statistics' / str(float(head.length))
    return LG.head_fit(state, training, selection, head, list(ranks), lam, directory, purpose=purpose, stats_root=stats_root,
                       g0_device=pl['g0_device'], check=check, route=pl['route'], margin=pl['schwarz_margin'],
                       schwarz_store=pl['schwarz_store'], schwarz_b=pl['schwarz_b'] or 1, operator=pl['operator'],
                       c_mode=pl['c_mode'], schwarz_dtype=pl['schwarz_dtype'] or 'float64', initial=initial)
