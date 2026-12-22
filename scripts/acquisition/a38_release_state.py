"""What the released a38 pano_tranche2 run added to the live exposure history (Codex a37 release; derived from a33_release_state.py). Later record
suites accept ONLY this addition beyond the state the a37 recipes pin.

The addition: exactly ONE `register` event, of the a37 preflight's principal-qualification entry (pano_tranche2_*, 369 captures / 1,204 units), as
the only event after the state the a37 recipe pins. Before the release nothing is added. Anything else after the pin refuses."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

PIN = dict(events=13, head='535aafab7c3bb940d75f4ecb4e036377360d1a7c139e97b60a1f879171384bbf')
ENTRY = CO.BULK / 'a37_pano/pano_preflight2/entry.json'


def entry(): return CO.load_json(ENTRY)
def digest(): return EX.entry_digest(entry())


def released(H):
    """H loaded. False before the release; True when the only event after the pin is the exact reviewed registration; otherwise AssertionError."""
    if not H.has_prefix(PIN): raise AssertionError('the exposure history does not extend the a37 pin')
    later = H.events[PIN['events']:]
    if not later: return False
    if len(later) == 1 and later[0]['event'] == 'register' and EX.entry_digest(later[0]['entry']) == digest(): return True
    raise AssertionError('the exposure history moved beyond the reviewed a38 pano_tranche2 registration')


def without(H):
    """The live history state with the reviewed a38 registration (and nothing else) taken off: the pin after the release, the live state before."""
    return dict(PIN) if released(H) else H.state()


def without_entries(H):
    """The live entries with the reviewed a38 registration taken off."""
    es = [dict(e) for e in H.entries()]
    return es[:-1] if released(H) else es


def scratch_at_pin(tmp, cfg):
    """A scratch copy of the live history truncated to the a37 pin, for re-running a pre-release check whose frozen rule refuses the later
    registration. The pin's chain lines are copied byte-identical, with the entry files they name and anchors at the pin. The live chain must
    extend the pin by nothing, or by exactly the reviewed registration. Returns cfg with root / anchors replaced and its own `expected` kept;
    the copy reloads and validates at the pin."""
    import json, shutil
    H = EX.History(cfg['root'], cfg.get('anchors', ())); H.__enter__()
    try: H.load(); released(H); lines = H.chain.read_bytes().split(b'\n')[:PIN['events']]; evs = list(H.events[:PIN['events']]); edir = H.edir
    finally: H.__exit__()
    root = Path(tmp) / 'exposure_history_at_pin'; (root / 'entries').mkdir(parents=True); (root / 'chain.jsonl').write_bytes(b'\n'.join(lines) + b'\n')
    for ev in evs:
        if ev['event'] in ('import', 'register'): shutil.copy2(edir / f'{ev["name"]}.json', root / 'entries' / f'{ev["name"]}.json')
    anchor = Path(tmp) / 'exposure_history_at_pin_anchor.json'
    for a in (root / 'anchor.json', anchor): a.write_text(json.dumps(PIN))
    S = EX.History(root, [anchor]); S.__enter__()
    try:
        S.load()
        if S.state() != PIN: raise AssertionError('the scratch history is not at the pin')
    finally: S.__exit__()
    return dict(cfg, root=str(root), anchors=[str(anchor)])


def history_exact_before(cfg):
    """For suites that re-check a pre-release preflight / gate in memory against the live history: (entries, state) as an `history_exact` at the
    recipe's pin would return them before the release. The live history must be exactly the pin, or the pin plus the reviewed registration."""
    H = EX.History(cfg['root'], cfg.get('anchors', ())); H.__enter__()
    try:
        H.load(); exp = dict(events=int(cfg['expected']['events']), head=cfg['expected']['head'])
        if exp != PIN or without(H) != PIN: raise EX.HistoryRefused(f'exposure history is not at its pinned state ({H.state()}): refused (re-plan)')
        return without_entries(H), dict(PIN)
    finally: H.__exit__()
