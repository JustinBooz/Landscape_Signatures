"""Conservative development dependence closure and recomputed support (m5 handoff step 4).

Dependence links over the admitted d3 captures (roles never reassigned, d3 never modified):
  * the accepted links: capture identity, duplicate component, 5 m setting, protected group, and every recorded provider sequence (intake and m3
    refresh sources, metadata_intake.intake / join);
  * NEW recorded-contributor links: a capture joins the block of every contributor recorded for any of its views -- Mapillary creator_id (original
    census; positive organization_id merges its creators), the stable Flickr owner ACCOUNT ID (flickr_owner, never the display name), and the
    Wikimedia Commons artist ATTRIBUTION LABEL (a conservative attribution grouping, not a verified account or trip identity). Keys are provider
    namespaced; absent / zero / negative ids never link. Whole-contributor blocks: sequences or dates of one contributor are never split.
    The Mapillary-only closure (the reviewer's oracle scope) is reported separately from the closure with all recorded links.
Apple and Google record no contributor (Apple's 'creator' is the provider name) and no trip key. They get no contributor link; for SUPPORT counting
their conservative block is the whole provider (one block each), with provider x capture-day reported as a less conservative sensitivity only.
A sensitivity closure adding provider x capture-day links for Apple / Google is reported beside the primary one. No block is a verified or
independent campaign; the registered genuine-campaign requirement stays separate and unmet."""
import json
import numpy as np, pandas as pd
from metadata_intake import closure as CL, intake as IN

LINKS = ['capture_component', 'setting', 'group', 'raw_sequence_group']


def present(v):
    """A recorded identifier / label: a non-empty string (None, NaN, pd.NA, '' and sentinel words are missing). One rule for availability and links (M5-P7)."""
    return isinstance(v, str) and v.strip() != '' and v.strip().lower() not in ('none', 'null', 'nan', '<na>')


def _uf_canonical(K):
    """{capture: canonical key} over (capture, key) rows; captures sharing any key share a canonical key."""
    if not len(K): return {}
    keys = sorted(set(K.key)); kid = {k: i for i, k in enumerate(keys)}; uf = CL.UF(len(keys))
    for cap, g in K.groupby('capture'):
        ks = [kid[k] for k in g.key]
        for k in ks[1:]: uf.union(ks[0], k)
    return {cap: keys[uf.find(kid[g.key.iloc[0]])] for cap, g in K.groupby('capture')}


def contributor_links(V, census, flickr_owner_id, commons_attribution):
    """(capture, key) contributor rows from view-level recorded contributors; organization ids merge their creators."""
    rows = []; vcap = dict(zip(V.observation_id, V.source_capture_group))
    M = V[V.provider == 'mapillary'][['observation_id', 'provider_id', 'source_capture_group']].astype({'provider_id': str}).merge(census.astype({'id': str}), left_on='provider_id', right_on='id', how='left')
    for cap, c, o in zip(M.source_capture_group, M.creator_id, M.organization_id):
        if pd.notna(c) and int(c) > 0: rows.append(dict(capture=cap, key=f'mapillary_creator:{int(c)}', source='census creator_id'))
        if pd.notna(o) and int(o) > 0: rows.append(dict(capture=cap, key=f'mapillary_org:{int(o)}', source='census organization_id'))
    for oid, own in flickr_owner_id.items():
        if present(own): rows.append(dict(capture=vcap[oid], key=f'flickr_owner_id:{own}', source='ledger metadata_json flickr_owner (stable account id)'))
    for oid, art in commons_attribution.items():
        if present(art): rows.append(dict(capture=vcap[oid], key=f'commons_attribution_label:{art}', source='ledger metadata_json commons_artist (attribution label, not an account identity)'))
    return pd.DataFrame(rows, columns=['capture', 'key', 'source']).drop_duplicates(['capture', 'key'])


def closure(C, seq_links, contrib, extra_links=None):
    """(per-capture table, per-component table, record) of the closure with sequence + contributor (+ optional extra) links."""
    CC = IN.closure_table(C, seq_links); can = _uf_canonical(contrib); CC['contributor_block'] = CC.capture.map(can).astype(object)
    cols = LINKS + ['contributor_block']
    if extra_links is not None:
        CC['extra_block'] = CC.capture.map(_uf_canonical(extra_links)).astype(object); cols = cols + ['extra_block']
    Q, K, rec = CL.protect(CC, cols, sequence_col='contributor_block' if extra_links is None else 'extra_block')
    return Q, K, rec


def support_blocks(C, contrib):
    """Conservative support block per capture: contributor block when recorded, else the whole provider; sensitivity: contributor x day / provider x day."""
    can = _uf_canonical(contrib); day = C.campaign_key.astype(str)
    cons = [can.get(c) or f'provider:{p}' for c, p in zip(C.capture, C.provider)]
    sens = [f'{can[c]}|{d.split("|")[-1]}' if c in can else d for c, d in zip(C.capture, day)]   # campaign_key = provider|day (month for Google; capture|<id> when undated)
    return pd.DataFrame(dict(capture=C.capture.values, provider=C.provider.values, split=C.split.values, conservative_block=cons, sensitivity_block=sens, contributor_recorded=[c in can for c in C.capture]))


def protocol_support(Q, Bk, O, prot, minimums, uncertainty, query_state=None):
    """Per protocol: principal fit / eval pairs, those not touching the closure's quarantine, their settings and conservative / sensitivity blocks,
    and the residual gates against the unchanged minimums and uncertainty rule."""
    q = set(Q.capture[Q.quarantined]); blk = dict(zip(Bk.capture, Bk.conservative_block)); sbk = dict(zip(Bk.capture, Bk.sensitivity_block)); out = {}
    for p in ('represented', 'excluded_settings'):
        e = {}
        for k in ('principal_fit', 'principal_eval'):
            S = O[O.pair_id.isin(set(prot[p][k]))]; keep = S[~S.context.isin(q) & ~S.target.isin(q)]
            caps = set(keep.context) | set(keep.target); rq = [(query_state or {}).get(pid, 'no_query_record') for pid in keep.pair_id]
            e[k] = dict(pairs=int(len(S)), retained_pairs=int(len(keep)), settings=int(keep.setting.nunique()), retained_settings=sorted(int(x) for x in set(keep.setting)), conservative_blocks=sorted({blk[c] for c in caps if c in blk}), sensitivity_blocks=int(len({sbk[c] for c in caps if c in sbk})),
                        relative_query_states=pd.Series(rq, dtype=object).value_counts().astype(int).to_dict(), retained_query_states=rq)
        ev = e['principal_eval']; fi = e['principal_fit']
        e['gates'] = dict(fit_pairs=dict(have=fi['retained_pairs'], need=minimums['fit_pairs']), eval_settings=dict(have=ev['settings'], need=minimums['eval_settings']),
                          eval_conservative_blocks=dict(have=len(ev['conservative_blocks']), need=minimums['eval_campaigns'], note='conservative dependence blocks, not verified campaigns'),
                          inferential_settings=dict(have=ev['settings'], need=uncertainty['min_settings']), inferential_campaigns=dict(have=0, need=uncertainty['min_campaigns'], note='verified genuine campaigns: none recorded'))
        # M5-P1: metadata support, role compatibility and query availability are separate; none of them is experiment admission
        e['metadata_support_sufficient'] = bool(fi['retained_pairs'] >= minimums['fit_pairs'] and ev['settings'] >= minimums['eval_settings'] and len(ev['conservative_blocks']) >= minimums['eval_campaigns'])
        fs, es = fi['retained_settings'], ev['retained_settings']
        if p == 'represented': ok = bool(es) and set(es) <= set(fs); why = 'every retained evaluation setting is represented among the retained fitting settings' if ok else f'retained evaluation settings {sorted(set(es) - set(fs))} are absent from the retained fitting settings'
        else: ok = bool(es) and not (set(es) & set(fs)); why = 'retained evaluation settings are excluded from fitting' if ok else f'retained evaluation settings {sorted(set(es) & set(fs))} also occur in fitting'
        e['role_compatible'] = dict(ok=ok, reason=why if es else 'no retained evaluation setting')
        qs_all = [s for k in ('principal_fit', 'principal_eval') for s in e[k]['retained_query_states']]
        e['queries_supported'] = dict(ok=bool(qs_all) and all(str(s).startswith('relative_yaw_') for s in qs_all), retained_pairs=len(qs_all), supported=sum(str(s).startswith('relative_yaw_') for s in qs_all), validated=sum(s == 'relative_yaw_validated' for s in qs_all))
        e['experiment_admission'] = 'not derived: the accepted admission / split / item consumers were not run (metadata support, role compatibility and query availability only)'
        e['inferential_supported'] = False; out[p] = e
    return out
