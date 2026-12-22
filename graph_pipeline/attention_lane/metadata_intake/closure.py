"""Protection closure over the admitted population (handoff step 2). Nodes are the admitted d3 captures; observations (views) inherit their capture's
component. Links: capture identity (views of one capture), known duplicate component, inherited 5 m setting, inherited protected group, and the recovered
raw provider sequence. Each capture carries positive protection evidence when it is an admitted d3 capture with exactly one inherited role in
{train, val}. A connected component touching more than one inherited role, or holding any member without positive protection evidence, is quarantined
WHOLE for this intake; no member is relabelled or removed, and the accepted d3 records are not modified (the result is a separate table).

The initial conflicts are reported by source before the closure: provider sequences whose admitted members span both roles, and inherited settings /
groups / duplicate components that already span both roles in d3. The resulting quarantine is reported separately, with the part attributable to the
recovered sequence links (components quarantined only when those links are added)."""
import numpy as np, pandas as pd

ROLES = ('train', 'val')


class UF:
    def __init__(self, n): self.p = np.arange(n)
    def find(self, i):
        r = i
        while self.p[r] != r: r = self.p[r]
        while self.p[i] != r: self.p[i], i = r, self.p[i]
        return r
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[max(a, b)] = min(a, b)


def components(C, link_cols):
    """Union-find over captures (rows of C, in order) joined when they share a non-empty value in any link column. Returns the component root per row."""
    uf = UF(len(C))
    for col in link_cols:
        first = {}
        for i, v in enumerate(C[col].values):
            if v is None or (isinstance(v, float) and v != v) or v == '': continue
            if v in first: uf.union(i, first[v])
            else: first[v] = i
    return np.array([uf.find(i) for i in range(len(C))])


def initial_conflicts(C, link_cols):
    """Per link column: the link values whose captures carry more than one inherited role (before any transitive closure)."""
    out = {}
    for col in link_cols:
        sub = C[C[col].notna() & (C[col].astype(str) != '')]; n = sub.groupby(col).split.nunique(); bad = set(n[n > 1].index)
        out[col] = dict(values=int(len(bad)), captures=int(sub[col].isin(bad).sum()), conflicting_values=sorted(map(str, bad)))
    return out


def protect(C, link_cols, sequence_col='raw_sequence_group'):
    """C: one row per admitted capture with columns capture, split, n_splits, provider and the link columns. Returns (per-capture table, per-component
    table, record). The comparison closure without the sequence links attributes the quarantine to its source."""
    C = C.reset_index(drop=True).copy()
    C['positive_protection'] = C.split.isin(ROLES) & (C.n_splits == 1)
    def run(cols):
        root = components(C, cols); g = pd.DataFrame(dict(root=root, split=C.split.values, pos=C.positive_protection.values))
        roles = g.groupby('root').split.agg(lambda s: '|'.join(sorted(set(s)))); unprot = g.groupby('root').pos.agg(lambda s: int((~s).sum()))
        q = {r for r in roles.index if len(set(roles[r].split('|')) & set(ROLES)) > 1 or len(set(roles[r].split('|')) - set(ROLES)) > 0 or unprot[r] > 0}
        return root, roles, unprot, q
    root, roles, unprot, q = run(link_cols); root0, _, _, q0 = run([c for c in link_cols if c != sequence_col])
    C['component'] = [C.capture.values[r] for r in root]; C['component_roles'] = [roles[r] for r in root]; C['quarantined'] = np.isin(root, list(q))
    C['quarantined_without_sequence_links'] = np.isin(root0, list(q0)); C['quarantined_by_sequence_links'] = C.quarantined & ~C.quarantined_without_sequence_links
    C['quarantine_reason'] = ['' if not qq else '; '.join(w for w, c in (('component spans inherited train and validation roles', len(set(roles[r].split('|')) & set(ROLES)) > 1), ('component holds a member without positive protection evidence', unprot[r] > 0 or len(set(roles[r].split('|')) - set(ROLES)) > 0)) if c) for r, qq in zip(root, C.quarantined)]
    K = C.groupby('component').agg(captures=('capture', 'size'), roles=('component_roles', 'first'), quarantined=('quarantined', 'first'), quarantined_by_sequence_links=('quarantined_by_sequence_links', 'any'), providers=('provider', lambda s: '|'.join(sorted(set(s)))),
                                   sequences=(sequence_col, lambda s: int(s[s.notna() & (s.astype(str) != '')].nunique())), unprotected_members=('positive_protection', lambda s: int((~s).sum())), reason=('quarantine_reason', 'first')).reset_index()
    rec = dict(captures=int(len(C)), components=int(len(K)), largest_component=int(K.captures.max()) if len(K) else 0, quarantined_components=int(K.quarantined.sum()), quarantined_captures=int(C.quarantined.sum()),
               quarantined_captures_by_provider=C[C.quarantined].provider.value_counts().astype(int).to_dict(), quarantined_captures_by_role=C[C.quarantined].split.value_counts().astype(int).to_dict(),
               quarantined_without_sequence_links=dict(components=int(len(q0)), captures=int(C.quarantined_without_sequence_links.sum())), quarantined_by_sequence_links=dict(captures=int(C.quarantined_by_sequence_links.sum()), components=int(K.quarantined_by_sequence_links.sum())),
               captures_without_positive_protection=int((~C.positive_protection).sum()), links=list(link_cols))
    return C, K, rec
