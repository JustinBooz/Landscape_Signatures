"""Dispatch-level binding of the provider request ledger (m2 review M2-A1) and authenticated migration of recorded request identities across code
versions (repair without re-execution).

Binding: one provider authorization (the Codex-issued provider manifest, by sha256) has exactly ONE request ledger. The binding is a registry record
WORK/provider_authorizations/<manifest sha256>.json, created once and explicitly (`register`, exclusive create), naming the authorized dispatch, the
canonical ledger path, the caps digest, the request-manifest digests and the ledger state registered. The ledger's truncation anchor lives beside the
binding in the registry (not beside the ledger), so removing the ledger and the files next to it is still detected. Every provider stage and the join obtain the ledger
ONLY through `ledger_for`: the binding must exist and agree with the recipe's `provider.ledger` pin and authorization identities, the ledger must be
undamaged and must extend the registered state. The CLI output root never selects a ledger, so another output root replays the same ledger (zero requests
for completed keys) and can never open a second budget. A recipe pinning another ledger for the same authorization, a missing or damaged ledger, or a
ledger that does not extend the registered state refuses. A new budget requires a new provider authorization and an explicit registration.

Migration: request identities (`deps`) recorded under an earlier code version are accepted READ-ONLY when the recipe declares that version's frozen
generation (path + source-manifest sha256) and the declared identity recomputes exactly from that generation's attested stage code identity (every code
file re-hashed against the manifest), the generation's own recipe (attested by the manifest) and an unchanged provider configuration. Migrated history is
closed: no attempt is ever reserved for a key holding migrated attempts. Stage records name the executing code (the frozen generation) separately from the
replaying code; nothing relabels an old request as executed by new code."""
import json, os
from pathlib import Path
from .common import WORK, digest, sha_file, load_json
from . import budget as BU

REGISTRY = WORK / 'provider_authorizations'
LEDGER_STAGES = ('provider_apple', 'provider_mapillary')


def request_deps(stage, code, provider_cfg):
    """The request identity bound into every reservation of a stage: executing code identity, provider config, request manifest, parser."""
    from . import apple_tiles as AT
    if stage == 'provider_apple': return digest(dict(code=code, config=digest(provider_cfg['apple']), requests=provider_cfg['apple']['requests_sha256'], parser=AT.PINNED_SHA))
    if stage == 'provider_mapillary': return digest(dict(code=code, config=digest(provider_cfg['mapillary']), requests=provider_cfg['mapillary']['requests_sha256']))
    raise ValueError(stage)


def binding(recipe):
    pv = recipe['provider']; pin = pv.get('ledger')
    if not pin or not pin.get('path') or not pin.get('registered_state'): raise RuntimeError('recipe pins no dispatch request ledger (provider.ledger path + registered state): refused (an output root never selects a ledger)')
    return dict(schema='provider-authorization-ledger-binding-v1', provider_manifest_sha256=pv['manifest_sha256'], dispatch=pv['dispatch'], ledger_path=str(Path(pin['path'])), caps_sha256=digest(pv['caps']),
                requests=dict(apple=pv['apple']['requests_sha256'], mapillary=pv['mapillary']['requests_sha256']), registered_state=dict(events=int(pin['registered_state']['events']), head=pin['registered_state']['head']))


def registry_file(recipe, registry=None): return Path(registry or REGISTRY) / f'{recipe["provider"]["manifest_sha256"]}.json'
def anchor_file(recipe, registry=None): return Path(registry or REGISTRY) / f'{recipe["provider"]["manifest_sha256"]}.anchor.json'


def register(recipe, log=print, registry=None):
    """Create the authorization's ledger binding once. The ledger at the pinned path must be undamaged and stand exactly at the pinned registered state
    (and, when pinned, have that file digest); an existing binding is accepted only when identical."""
    b = binding(recipe); f = registry_file(recipe, registry); pin = recipe['provider']['ledger']['registered_state']
    if f.exists():
        if load_json(f) != b: raise RuntimeError(f'authorization {b["provider_manifest_sha256"][:12]} is already bound to another ledger / dispatch / caps: refused (one budget per authorization)')
        log(f'ledger binding already registered: {f.name}'); return b
    p = Path(b['ledger_path']); af = anchor_file(recipe, registry)
    if int(pin['events']) > 0 and not p.exists(): raise RuntimeError(f'pinned ledger {p} is missing: refused')
    if af.exists(): raise RuntimeError(f'a registry anchor {af.name} exists without its binding: refused')
    with BU.Ledger(p) as L:   # its own (beside-ledger) anchor at registration
        if L.damage: raise RuntimeError(f'pinned ledger damaged ({L.damage}): refused')
        if L.state() != b['registered_state']: raise RuntimeError(f'pinned ledger stands at {L.state()} instead of the registered state {b["registered_state"]}: refused')
    if pin.get('sha256') and p.exists() and sha_file(p) != pin['sha256']: raise RuntimeError('pinned ledger file digest differs from the registered digest: refused')
    f.parent.mkdir(parents=True, exist_ok=True)
    for path, obj in ((af, b['registered_state']), (f, b)):   # anchor first: a binding never exists without its anchor
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644 if path == af else 0o444)
        with os.fdopen(fd, 'w') as fh: json.dump(obj, fh, indent=1, sort_keys=True); fh.flush(); os.fsync(fh.fileno())
    log(f'registered ledger binding {f.name} -> {p} at {b["registered_state"]}'); return b


def ledger_for(recipe, registry=None):
    """The one ledger of this authorization (an open, locked, undamaged BU.Ledger extending the registered state). Caller closes it."""
    b = binding(recipe); f = registry_file(recipe, registry)
    if not f.exists(): raise RuntimeError(f'no ledger binding is registered for provider authorization {b["provider_manifest_sha256"][:12]}: refused (register explicitly; a stage never opens a fresh budget)')
    reg = load_json(f)
    if reg != b: raise RuntimeError(f'recipe ledger pin / dispatch / caps / request identities differ from the registered binding {f.name}: refused (one budget per authorization)')
    af = anchor_file(recipe, registry)
    if not af.exists(): raise RuntimeError(f'the registry anchor of binding {f.name} is missing: refused')
    L = BU.Ledger(b['ledger_path'], anchor=af)
    try:
        if L.damage: raise RuntimeError(f'dispatch ledger damaged ({L.damage}): refused')
        if not L.has_prefix(b['registered_state']): raise RuntimeError('dispatch ledger does not extend its registered state (missing, truncated or replaced): refused')
    except BaseException: L.close(); raise
    return L


def stage_ledger_state(L): return dict(path=str(L.path), anchor=str(L.anchor), **L.state())


def verify_receipt_ledger(name, receipt):
    """A provider receipt must bind the dispatch ledger (path, event count, chain head) and that state must be a prefix of the current undamaged ledger
    (later appends, e.g. by the other provider, are legitimate)."""
    led = receipt.get('ledger') or {}
    if not {'path', 'anchor', 'events', 'head'} <= set(led): raise RuntimeError(f'{name}: receipt does not bind its request ledger (path, anchor, events, head): refused')
    if not Path(led['path']).exists() or not Path(led['anchor']).exists(): raise RuntimeError(f'{name}: its request ledger or anchor ({led["path"]}) is missing: refused')
    with BU.Ledger(led['path'], anchor=led['anchor']) as L:
        if L.damage: raise RuntimeError(f'{name}: its request ledger is damaged ({L.damage}): refused')
        if not L.has_prefix(led): raise RuntimeError(f'{name}: its recorded ledger state is not a prefix of the current ledger (changed history): refused')


def migrated_deps(recipe, stage):
    """{deps: provenance} of the earlier code versions the recipe declares, each authenticated against its frozen generation; refuses on any mismatch."""
    out = {}
    for m in recipe['provider'].get('migrations', []):
        G = Path(m['generation']); mp = G / 'source_manifest.json'
        if not mp.exists() or sha_file(mp) != m['source_manifest_sha256']: raise RuntimeError(f'migration source {G} does not have the declared source manifest digest: refused')
        man = load_json(mp); code = man['code'][stage]
        for k, h in code.items():
            rel = ('source/graph_pipeline/attention_lane/' + k) if k.startswith('metadata_intake/') else ('source/' + k)
            if man['files'].get(rel) != h or sha_file(G / rel) != h: raise RuntimeError(f'migration source {G.name}: code {k} differs from its manifest: refused')
        rrel = m['recipe']
        if man['files'].get(rrel) is None or sha_file(G / rrel) != man['files'][rrel]: raise RuntimeError(f'migration source {G.name}: recipe {rrel} not attested: refused')
        old = load_json(G / rrel)['provider']; cur = recipe['provider']; prov = 'apple' if stage == 'provider_apple' else 'mapillary'
        if old[prov] != cur[prov]: raise RuntimeError(f'migration from {G.name}: the {prov} provider configuration changed: refused (request identities would not be the same requests)')
        d = request_deps(stage, code, old)
        if d != m['deps'][stage]: raise RuntimeError(f'migration from {G.name}: declared {stage} request identity does not recompute from the frozen generation: refused')
        out[d] = dict(generation=str(G), source_manifest_sha256=m['source_manifest_sha256'], code=code, executed=m.get('executed'))
    return out
