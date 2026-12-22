"""Guarded exact lookup in the 2026-09-30 acquisition ledger (protected-read follow-up of the a2 review). The only supported route for exploratory or
follow-up lookups of that table:
  * the provider-screen guarded reader: candidate-status rows only, an exact per-source (source, source_id) filter at the reader;
  * refusal of any returned row that is not an admitted candidate pair;
  * no read at all for an empty request.
A held / excluded / sealed row is never returned, printed or persisted. Never read the table with an unfiltered whole-table load."""
import pandas as pd
from . import provider_screen as PS


def lookup(path, pairs, reader=PS._read):
    """Candidate rows of exactly the requested (source, source_id) pairs; an id that exists only in a non-candidate row returns nothing."""
    keep = pd.DataFrame([dict(plan_id='lookup', source=str(s), source_id=str(i)) for s, i in pairs], columns=['plan_id', 'source', 'source_id'])
    return PS.legacy_payload(path, keep, reader)
