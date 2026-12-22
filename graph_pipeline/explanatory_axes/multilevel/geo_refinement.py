"""Registered landmark doubling for the admitted D1/D2 feature family.

Keeps the original construction module unchanged so completed screen features
and fits retain their exact identities.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch
from . import geo_local as L, geo_local_full as F
from .store import atomic_json, sha, require

MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def feature_for(cache, length, directory, device='cpu', doublings=0, origin=None, check=None):
    if int(doublings) != doublings or doublings < 0:
        raise ValueError('doublings must be a nonnegative integer')
    if not doublings:
        return F.feature_for(cache, length, directory, device=device, origin=origin, check=check)
    kind = F.construction(length)
    origin = (0., 0.) if origin is None else tuple(origin)
    factor, probes = L.lattice_factor()
    ident = dict(cache=cache.meta['identity'], length=float(length), doublings=int(doublings),
                 origin=list(origin), factor=factor, code=sha(Path(L.__file__)))
    if kind != 'registered':
        ident.update(construction=kind, construction_code=F.MODULE_SHA,
                     thresholds=dict(registered_above=F.REGISTERED_ABOVE, d1_above=F.D1_ABOVE),
                     refinement_code=MODULE_SHA)
    directory = Path(directory)
    manifest = directory/'admission.json'
    if manifest.exists():
        record = __import__('json').loads(manifest.read_text())
        if record['identity'] == ident:
            return L.LocalHead.load(directory/'features', device=device), record
    if check is not None: check()
    xy = np.asarray(cache.a['coords'])
    weight = np.asarray(cache.a['weight'])*np.asarray(cache.a['delta'])
    known = weight > 0
    panel = L.audit_panel(np.asarray(cache.a['capture'])[known], 'geo-fit-feature-audit')
    audit, aw = (xy[known], weight[known]) if 'D2' in kind else (xy[known][panel], weight[known][panel])
    if kind == 'registered':
        builder = L.LocalBuilder(xy[known], length, factor, L.LANDMARKS, L.POOL, origin, L.JITTER, device)
        _, admission = L.refine(builder, audit, aw)
    else:
        builder = F.FullPoolBuilder(xy[known], length, factor, L.LANDMARKS, origin, L.JITTER, device)
        admission = F.refine(builder, audit, aw, device=device)
    require(admission['admitted'], f'Geographic approximation incomplete at {length}: {admission["status"]}')
    for _ in range(int(doublings)):
        if check is not None: check()
        builder.grow(np.flatnonzero(~builder.exhausted()))
    head = builder.head()
    if kind == 'registered':
        head = head.fit_centring(torch.as_tensor(xy, dtype=torch.float64, device=device),
                                torch.as_tensor(weight, dtype=torch.float64, device=device))
        final = L.admission(head.omitted_variance(torch.as_tensor(audit)), aw)
    else:
        head = F.fit_centring(head, xy, weight)
        final = L.admission(F.omitted_variance(head, audit), aw)
    require(final['ok'], 'Refined head did not retain numerical admission')
    record = dict(identity=ident, admission=admission, final=final, localization=probes,
                  summary=head.summary(), all_training_coordinates=True, fit_captures=int(known.sum()),
                  audit_captures=len(aw), construction=kind)
    directory.mkdir(parents=True, exist_ok=True)
    head.save(directory/'features'); atomic_json(manifest, record)
    return head, record
