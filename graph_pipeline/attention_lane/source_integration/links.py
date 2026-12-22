"""Narrow, pure link helpers of the source-integration stage (M5-I3 repair). The accepted metadata_intake.join module is NOT imported: it pulls in the
provider dispatch / HTTP modules at import time, which the stage never executes. Its two consumed members are reproduced here verbatim in semantics:
LINK_COLS (join.LINK_COLS) and refresh_links (join.refresh_links: every returned Mapillary sequence identifier as a (capture, key) link; malformed /
null sequences never become links, judged by the accepted metadata_intake.mapillary_meta._ident). Equality with the accepted functions is tested on
the real rows (test_source_integration) and the m3 closure is reproduced exactly by every run (support.json invariants)."""
import json
import pandas as pd
from metadata_intake import mapillary_meta as MM

LINK_COLS = ['capture_component', 'setting', 'group', 'raw_sequence_group']


def refresh_links(T, R):
    """(capture, key) edges of every returned sequence identifier; malformed / null sequences never become edges."""
    cap = dict(zip(T.provider_id.astype(str), T.d3_capture)); rows = []
    for r in R.itertuples(index=False):
        v = json.loads(r.values).get('sequence')
        if MM._ident(v): rows.append(dict(capture=cap[str(r.provider_id)], key=f'seq:{v}', source='m2_refresh'))
    return pd.DataFrame(rows, columns=['capture', 'key', 'source'])
