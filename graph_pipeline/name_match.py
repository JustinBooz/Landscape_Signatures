"""name_match — the ONE containment rule for element names (research-standards review 2026-09-17, decision 3):
s37c (two-witness rule) and s37d (name precision) share it, so a name agrees with a term under exactly one definition.

Word-level containment: t matches u when t == u, or the word set of the shorter is a subset of the word set of the
longer (`wall` matches `concrete wall`; `road` does NOT match `railroad`; `art` does NOT match `apartment`).
"""


def words(t):
    return set(str(t).replace("’", "'").split())


def term_match(t, u):
    if t == u:
        return True
    tw, uw = words(t), words(u)
    return bool(tw) and bool(uw) and (tw <= uw or uw <= tw)


def contains(term_set, t):
    """True when some term in `term_set` matches `t` under the word-level rule."""
    if t in term_set:
        return True
    tw = words(t)
    if not tw:
        return False
    for u in term_set:
        uw = words(u)
        if uw and (tw <= uw or uw <= tw):
            return True
    return False


def agree(terms_a, terms_b):
    """Terms of `terms_a` that match at least one term of `terms_b` (order of `terms_a` kept)."""
    b = list(terms_b)
    return [t for t in terms_a if any(term_match(t, u) for u in b)]
