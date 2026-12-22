"""Persistent exposure history of the a1 workflow (A1-C2 and its follow-up review). Pure bookkeeping; no pixels, no network.

History = one hash-chained, append-only event file `root/chain.jsonl` plus materialised entries `root/entries/<name>.json`, whose canonical digests are
carried by the chain. Continuity is held OUTSIDE the replaceable entry set:
  * every event names the previous line's sha256 (interior edits / deletions / reordering break the chain);
  * anchors {events, head}: one beside the chain and every declared external anchor (another disk); a chain shorter than, or diverging from, ANY anchor refuses;
  * every consumer recipe pins the history state it expects (`expected`: events + head); the history must extend it.
Missing required history refuses:
  * a chain without its anchors, anchors without their chain;
  * a referenced entry file that is missing or differs from its digest;
  * a chain that does not extend the pinned state.
Initialization is explicit and happens once: only when no chain, anchor or entry exists, only for a recipe that pins the genesis state and declares an
`initialize` block. The block may import preserved earlier exposure records, each authenticated against the stage record that wrote it (record digest
pinned, the record's receipt digest of its exposure output, and field equality). History is never recreated from a success claim.

Overlap is checked on DEPENDENCE UNITS, not capture strings. The units of a capture are:
  * capture:<id>;
  * component:<closure tag>:<final m6 dependence component> of the capture itself and of every closure capture within the link radius of its position
    (a new linked capture that is absent from the closure inherits the components it links to);
  * panel_group:<group> when a panel group is given.
The closure evidence (m6 manifest, captures digest, link radius) is persisted with each entry. A test whose units meet any unit of another test refuses,
unless it declares an authenticated REANALYSIS whose root entry is that test's root. An identical test recovers only with identical units.
Completed reuse calls `require_registered`, so a completed stage is never returned without its history."""
import fcntl, hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from . import common as CO

GENESIS = '0' * 64
SCHEMA = 'a1-exposure-history-v1'


class HistoryRefused(RuntimeError): pass


def _sha(b): return hashlib.sha256(b).hexdigest()
def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str).encode()
def entry_digest(entry): return _sha(canonical(entry))


class Closure:
    """Dependence units from an authenticated closure table (capture, final component, e, n) and a link radius (m)."""
    def __init__(self, captures, component, e, n, link_radius_m, tag):
        self.cap = dict(zip(map(str, captures), map(str, component))); self.xy = np.c_[np.asarray(e, float), np.asarray(n, float)]; self.comp = np.asarray(list(map(str, component)))
        self.tree = cKDTree(self.xy); self.r = float(link_radius_m); self.tag = str(tag)

    def units(self, capture, e=None, n=None, group=None):
        u = {f'capture:{capture}'}
        if capture in self.cap: u.add(f'component:{self.tag}:{self.cap[capture]}')
        if e is not None and n is not None and np.isfinite(e) and np.isfinite(n):
            u |= {f'component:{self.tag}:{self.comp[i]}' for i in self.tree.query_ball_point([float(e), float(n)], self.r)}
        elif capture not in self.cap: raise HistoryRefused(f'capture {capture} is outside the closure and has no finite position: its dependence units cannot be established: refused')
        if group is not None: u.add(f'panel_group:{group}')
        return u

    def units_of(self, M, capture_col='source_capture_group', e_col='camera_e', n_col='camera_n', group_col='group'):
        out = set()
        for c, g in M.groupby(capture_col):
            r = g.iloc[0]; out |= self.units(str(c), r.get(e_col), r.get(n_col), r.get(group_col) if group_col in g else None)
        return out

    def evidence(self): return dict(tag=self.tag, link_radius_m=self.r, captures=len(self.cap))


class History:
    def __init__(self, root, anchors=()):
        self.root = Path(root); self.chain = self.root / 'chain.jsonl'; self.edir = self.root / 'entries'; self.anchors = [self.root / 'anchor.json'] + [Path(a) for a in anchors]
        self.events, self.heads, self.head, self._lk = [], [], GENESIS, None

    # --------------------------------------------------------------------------------------------------- locking / loading
    def __enter__(self):   # the lock lives beside the root (never inside it), so locking never creates history
        self.root.parent.mkdir(parents=True, exist_ok=True); self._lk = open(self.root.parent / f'.{self.root.name}.lock', 'w'); fcntl.flock(self._lk, fcntl.LOCK_EX); return self

    def __exit__(self, *a):
        if self._lk: fcntl.flock(self._lk, fcntl.LOCK_UN); self._lk.close(); self._lk = None

    def exists(self): return self.chain.exists() or any(a.exists() for a in self.anchors) or (self.edir.exists() and any(self.edir.iterdir()))

    def load(self):
        """Validate chain, entry files and every anchor; refuse anything missing or diverging."""
        self.events, self.heads, self.head = [], [], GENESIS
        if not self.chain.exists(): raise HistoryRefused(f'exposure history chain {self.chain} is missing: refused (missing history never means unexposed)')
        raw = self.chain.read_bytes()
        if raw and not raw.endswith(b'\n'): raise HistoryRefused('exposure history has a torn final line: refused')
        for i, line in enumerate(raw.split(b'\n')[:-1] if raw else []):
            try: ev = json.loads(line)
            except ValueError: raise HistoryRefused(f'exposure history line {i + 1} is malformed: refused')
            if ev.get('prev') != self.head or ev.get('seq') != i + 1: raise HistoryRefused(f'exposure history chain broken at line {i + 1}: refused')
            if i == 0 and ev.get('event') != 'init': raise HistoryRefused('exposure history does not start with its initialization: refused')
            if i > 0 and ev.get('event') not in ('import', 'register'): raise HistoryRefused(f'exposure history line {i + 1}: unknown event: refused')
            if ev.get('event') in ('import', 'register'):
                f = self.edir / f'{ev["name"]}.json'
                if not f.exists(): raise HistoryRefused(f'exposure entry {f.name} named by the history is missing: refused')
                if _sha(f.read_bytes()) != ev['entry_sha256'] or entry_digest(ev['entry']) != ev['entry_sha256']: raise HistoryRefused(f'exposure entry {f.name} differs from its history digest: refused')
            self.events.append(ev); self.head = _sha(line); self.heads.append(self.head)
        for a in self.anchors:
            if not a.exists(): raise HistoryRefused(f'exposure history anchor {a} is missing: refused')
            st = json.loads(a.read_text())
            if not self.has_prefix(st): raise HistoryRefused(f'exposure history does not extend its anchor {a} ({st["events"]} events): truncated or replaced: refused')
        return self

    def state(self): return dict(events=len(self.events), head=self.head)
    def has_prefix(self, st):
        n = int(st['events']); return (n == 0 and st['head'] == GENESIS) or (0 < n <= len(self.heads) and self.heads[n - 1] == st['head'])

    def entries(self): return [ev['entry'] for ev in self.events if ev['event'] in ('import', 'register')]

    # --------------------------------------------------------------------------------------------------- writing
    def _fsync_dir(self, d):
        fd = os.open(d, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)

    def _write_anchors(self):
        for a in self.anchors:
            a.parent.mkdir(parents=True, exist_ok=True); tmp = a.with_name(a.name + '.tmp')
            with tmp.open('w') as f: json.dump(self.state(), f); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, a); self._fsync_dir(a.parent)

    def _append(self, ev, entry=None):
        if entry is not None:   # entry file first (exclusive); an unreferenced file carries no authority and an identical one is reused on retry
            self.edir.mkdir(parents=True, exist_ok=True); f = self.edir / f'{ev["name"]}.json'; data = canonical(entry)
            if f.exists():
                if f.read_bytes() != data: raise HistoryRefused(f'an unreferenced entry file {f.name} with other content exists: refused')
            else:
                fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
                with os.fdopen(fd, 'wb') as fh: fh.write(data); fh.flush(); os.fsync(fh.fileno())
                self._fsync_dir(self.edir)
        ev = dict(ev, seq=len(self.events) + 1, prev=self.head, at=CO.now()); line = json.dumps(ev, sort_keys=True, default=str).encode()
        fd = os.open(self.chain, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            if os.write(fd, line + b'\n') != len(line) + 1: raise HistoryRefused('short exposure history write: refused')
            os.fsync(fd)
        finally: os.close(fd)
        self.events.append(json.loads(line)); self.head = _sha(line); self.heads.append(self.head); self._write_anchors()

    def initialize(self, init):
        """Create the history once (nothing may exist yet); `init`: dict(authorization, statement, imports=[(name, entry, evidence)])."""
        if self.exists(): raise HistoryRefused('exposure history (chain, anchor or entries) already exists: initialization refused (never re-initialised)')
        self.root.mkdir(parents=True, exist_ok=True); self._write_anchors()   # genesis anchors first: a crash after the first append is 'chain ahead', never 'anchor missing'
        self._append(dict(event='init', schema=SCHEMA, authorization=init['authorization'], statement=init.get('statement', '')))
        for name, entry, evidence in init.get('imports', []): self._append(dict(event='import', name=name, entry=entry, entry_sha256=entry_digest(entry), evidence=evidence), entry)
        return self


def root_of(entries_by_name, name):
    seen = set()
    while name is not None and name not in seen:
        seen.add(name); e = entries_by_name.get(name)
        if e is None: raise HistoryRefused(f'reanalysis lineage names an entry {name} that is not in the history: refused')
        if e.get('reanalysis_of') is None: return name
        name = e['reanalysis_of']
    raise HistoryRefused('reanalysis lineage is cyclic: refused')


def overlap_check(H, entry):
    """Refuse when the entry's units meet another test's units, unless a declared reanalysis shares that test's root. Returns the overlapping names."""
    E = {e['name']: e for e in H.entries()}; units = set(entry['units']); hits = []
    root = root_of(E, entry['reanalysis_of']) if entry.get('reanalysis_of') else None
    for e in E.values():
        if e['test_identity'] == entry['test_identity']: continue
        ov = units & set(e['units'])
        if not ov: continue
        if entry['mode'] == 'reanalysis' and root is not None and root_of(E, e['name']) == root: hits.append(e['name']); continue
        kinds = sorted({u.split(':')[0] for u in ov})
        raise HistoryRefused(f'{len(ov)} dependence units ({", ".join(kinds)}) were exposed by another test ({e["name"]}): refused (a changed test cannot present observed components as fresh; declare an authenticated reanalysis)')
    return hits


def register(H, entry):
    """Register a test under the held lock (identical recovery returns the recorded entry; differing units refuse)."""
    for e in H.entries():
        if e['test_identity'] == entry['test_identity']:
            if set(e['units']) != set(entry['units']) or e['captures'] != entry['captures'] or e['mode'] != entry['mode']: raise HistoryRefused(f'test {entry["test_identity"][:16]} is registered with other captures / units / mode: refused')
            return e, 'recovered', []
    if entry.get('reanalysis_of') and entry['mode'] != 'reanalysis': raise HistoryRefused('a test naming a reanalysis lineage must be labelled reanalysis: refused')
    if entry['mode'] == 'reanalysis' and entry['new_pixel_reads']: raise HistoryRefused('a reanalysis cannot read new pixels: refused')
    hits = overlap_check(H, entry); H._append(dict(event='register', name=entry['name'], entry=entry, entry_sha256=entry_digest(entry)), entry); return entry, 'registered', hits


def require_registered(H, test_identity, units):
    """Completed reuse: the test must be in the validated history with exactly these units."""
    for e in H.entries():
        if e['test_identity'] == test_identity:
            if set(e['units']) != set(units): raise HistoryRefused('completed test is registered with other dependence units: refused')
            return e
    raise HistoryRefused(f'completed test {test_identity[:16]} is not in the validated exposure history: refused (a completed stage is never reused without its history)')


def open_history(cfg, initialize=None):
    """A locked, validated History extending the recipe-pinned state; initializes only on an explicit genesis declaration. Caller closes it."""
    H = History(cfg['root'], cfg.get('anchors', ())); H.__enter__()
    try:
        exp = cfg['expected']
        if not H.exists():
            if initialize is None or int(exp['events']) != 0 or exp['head'] != GENESIS: raise HistoryRefused(f'exposure history {H.root} is missing although required (pinned at {exp["events"]} events): refused')
            H.initialize(initialize)
        H.load()
        if not H.has_prefix(exp): raise HistoryRefused(f'exposure history does not extend the recipe-pinned state ({exp["events"]} events): refused')
        if initialize is not None and int(exp['events']) == 0:   # an initializing recipe is satisfied only by its own initialization
            want = [(n, entry_digest(e)) for n, e, _ in initialize.get('imports', [])]; got = [(ev['name'], ev['entry_sha256']) for ev in H.events if ev['event'] == 'import']
            if H.events[0].get('authorization') != initialize['authorization'] or got != want: raise HistoryRefused('the existing exposure history was initialized differently from this recipe: refused')
    except BaseException: H.__exit__(); raise
    return H
