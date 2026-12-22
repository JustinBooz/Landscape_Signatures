#!/usr/bin/env python3
# WITHDRAWN 2026-10-07 17:00 (user): not part of the deliverable; site selection is built afterwards on the delivered model. Kept only as a record of what was tried; do not run.
"""Candidate review for the 18 human-study sites (2026-10-07), from the executed neighborhood atlas of 2026-10-01.

No new fitting, scoring or selection quota: this page lays out EVERY axis nominee of the atlas (16 directions x low /
middle / high, 473 nominees over 450 parent panoramas) with its evidence, and marks a PROPOSED primary set and ranked
replacements under an explicit draft rule (site_selection_rule_draft_20261007.md) that the user has not yet approved.
Direction descriptions are the atlas's measured caption terms, verbatim (release_terms/image_level_summary). Field access,
scene persistence and photographic meaning are NOT certified here; the atlas's own review columns are shown as they are.
"""
import json, math, html
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001'
TERMS = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/release_terms/image_level_summary.parquet'
OUT = ROOT / 'outputs/human_study_20261001/site_selection_20261007'
# Draft rule (for approval): environmental directions, both poles; spacing; replacements.
PROPOSED_DIRECTIONS = [2, 4, 7, 10, 13, 21, 22, 24, 41]
EXCLUDED = {6: 'season terms (bare tree, early spring, wintry)', 8: 'source term leads (google street); pastoral/wheat',
            9: 'capture terms (tunnel-like effect, other car)', 16: 'season/ground terms (fallen brown leaf, dry leaf)'}
ALTERNATES = {1: 'street furniture (guardrail, awning) vs alpine; weaker high-pole support (0.58)',
              3: 'people/animal terms (shirt, hiker, cow); shares 41 % of extremes with d4',
              5: 'highways like d4; its low pole shares 47 % of centers with d7 low'}
SPACING_M = 5000.
REPLACEMENTS = 3


def term_list(v, k=6):
    if isinstance(v, (list, np.ndarray)):
        return [str(x) for x in list(v)[:k]]
    return [str(v)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sel = pd.read_parquet(ATLAS / 'anchor_selections.parquet')
    locs = {r['site_id']: r for r in json.load(open(ATLAS / 'locations.json'))}
    by_parent = {r['parent_key']: r for r in locs.values()}
    terms = pd.read_parquet(TERMS).set_index('direction')
    combos = pd.read_parquet(ATLAS / 'cross_axis_combinations.parquet')
    parents = pd.read_parquet(ATLAS / 'candidate_parents.parquet').set_index('parent_key')
    ax = sel[sel['purpose'] == 'axis'].copy()
    rows = []
    for r in ax.itertuples():
        L = by_parent.get(r.parent_key, {})
        p = parents.loc[r.parent_key] if r.parent_key in parents.index else None
        rows.append(dict(direction=int(r.direction), role=r.role, rank=int(r.rank), support=float(r.neighborhood_support),
                         anchor_score=float(r.anchor_score), parent_key=r.parent_key, site_id=L.get('site_id'),
                         municipality=L.get('municipality') or L.get('biogeographic_subregion') or (f"{L.get('lat'):.4f},{L.get('lon'):.4f}" if L.get('lat') else None),
                         biogeoregion=L.get('biogeoregion') or L.get('biogeographic_subregion'),
                         subregion=L.get('biogeographic_subregion'), source=L.get('source'), dates=','.join(L.get('dates') or []),
                         lat=L.get('lat'), lon=L.get('lon'), easting=L.get('easting'), northing=L.get('northing'),
                         scored_views=int(p['scored_view_count']) if p is not None else None,
                         nearest_other_candidate_m=L.get('nearest_other_candidate_m'),
                         other_bands=';'.join(f"d{a['direction']}:{a['role']}" for a in (L.get('assignments') or [])
                                              if not (a['direction'] == r.direction and a['role'] == r.role)),
                         field_access=L.get('field_access'), scene_persistence=L.get('scene_persistence'),
                         review_status=L.get('review_status'), visual_flags=';'.join(L.get('initial_visual_flags') or []) if isinstance(L.get('initial_visual_flags'), list) else L.get('initial_visual_flags'),
                         site_page=str(ATLAS / 'sites' / f"{L.get('site_id')}.html") if L.get('site_id') else None))
    cand = pd.DataFrame(rows).sort_values(['direction', 'role', 'rank'])
    cand.to_csv(OUT / 'candidates_all_axis_nominees.csv', index=False)
    # --- proposed primary set: for each proposed direction and pole, the best-supported nominee >= SPACING_M from every
    # already chosen primary (greedy over slots in descending support), then ranked replacements under the same spacing.
    slots = [(d, role) for d in PROPOSED_DIRECTIONS for role in ('low', 'high')]
    pool = {s: cand[(cand.direction == s[0]) & (cand.role == s[1])].sort_values(['support', 'rank'], ascending=[False, True]) for s in slots}
    chosen, used = {}, []
    order = sorted(slots, key=lambda s: -float(pool[s]['support'].max()) if len(pool[s]) else 0.)
    def far(row):
        return all(math.hypot(row.easting - e, row.northing - n) >= SPACING_M for e, n in used)
    for s in order:
        for row in pool[s].itertuples():
            if row.easting is None or not np.isfinite(row.easting):
                continue
            if far(row):
                chosen[s] = row; used.append((row.easting, row.northing)); break
    proposal = []
    for s in slots:
        prim = chosen.get(s)
        reps = [r for r in pool[s].itertuples() if prim is not None and r.site_id != prim.site_id and
                all(math.hypot(r.easting - e, r.northing - n) >= SPACING_M for e, n in used)][:REPLACEMENTS]
        t = terms.loc[s[0]]
        proposal.append(dict(direction=s[0], pole=s[1],
                             contrast_terms=term_list(t['positive_terms'] if s[1] == 'high' else t['negative_terms']),
                             primary=None if prim is None else dict(site_id=prim.site_id, municipality=prim.municipality,
                                 biogeoregion=prim.biogeoregion, source=prim.source, dates=prim.dates, support=prim.support,
                                 rank_in_panel=prim.rank, lat=prim.lat, lon=prim.lon, easting=prim.easting, northing=prim.northing,
                                 other_bands=prim.other_bands, site_page=prim.site_page),
                             replacements=[dict(site_id=r.site_id, municipality=r.municipality, support=r.support, rank_in_panel=r.rank,
                                                source=r.source, dates=r.dates, site_page=r.site_page) for r in reps]))
    json.dump(dict(status='PROPOSED, not frozen; draft rule awaiting the user', rule='site_selection_rule_draft_20261007.md',
                   atlas=str(ATLAS), selection_sha256=json.load(open(ATLAS / 'selection_complete.json'))['selection_sha256'],
                   proposed_directions=PROPOSED_DIRECTIONS, excluded=EXCLUDED, alternates=ALTERNATES, spacing_m=SPACING_M,
                   sites=proposal), open(OUT / 'proposal_18_sites.json', 'w'), indent=1)
    # --- HTML
    def esc(x): return html.escape('' if x is None or (isinstance(x, float) and not np.isfinite(x)) else str(x))
    css = ("body{font:14px/1.4 system-ui,sans-serif;margin:16px;color:#222;background:#fff}h1,h2{margin:18px 0 6px}"
           "table{border-collapse:collapse;margin:6px 0 14px}td,th{border:1px solid #ccc;padding:3px 6px;text-align:left;vertical-align:top}"
           "th{background:#f3f3f3}.p{background:#e6f4ea}.r{background:#fbfbe6}.x{color:#888}.small{font-size:12px}.terms{font-size:12px;color:#444}")
    h = [f"<!doctype html><meta charset=utf-8><title>18 sites: candidate review</title><style>{css}</style>",
         "<h1>Human study: 18-site candidate review (2026-10-07, PROPOSED, not frozen)</h1>",
         "<p>Source: executed neighborhood atlas 2026-10-01 (473 axis nominees over 16 reviewed directions; neighborhood-majority "
         "support at 100/250/500 m, exact camera-center neighborhoods). Direction descriptions are the atlas's measured caption terms, "
         "verbatim. Green = proposed primary (draft rule: 9 environmental directions &times; both poles, best support, &ge; 5 km apart); "
         "yellow = ranked replacements. Field access, scene persistence and photographic meaning are not certified. "
         "The multilevel release running tonight can re-rank or annotate, never silently replace, these nominees.</p>",
         "<h2>Proposed 18 (draft rule, awaiting approval)</h2><table><tr><th>#</th><th>direction &middot; pole</th><th>measured terms</th>"
         "<th>primary site</th><th>support</th><th>region</th><th>source &middot; dates</th><th>also qualifies</th><th>replacements (support)</th></tr>"]
    for i, s in enumerate(proposal, 1):
        p = s['primary'] or {}
        link = f"<a href='file://{esc(p.get('site_page'))}'>{esc(p.get('site_id'))}</a> {esc(p.get('municipality'))}" if p else '<span class=x>none within spacing</span>'
        reps = '; '.join(f"<a href='file://{esc(r['site_page'])}'>{esc(r['municipality'])}</a> ({r['support']:.2f})" for r in s['replacements'])
        h.append(f"<tr class=p><td>{i}</td><td>d{s['direction']} &middot; {s['pole']}</td><td class=terms>{esc(', '.join(s['contrast_terms']))}</td>"
                 f"<td>{link}</td><td>{p.get('support', float('nan')):.2f}</td><td>{esc(p.get('biogeoregion'))}</td><td class=small>{esc(p.get('source'))} &middot; {esc(p.get('dates'))}</td>"
                 f"<td class=small>{esc(p.get('other_bands'))}</td><td class=small>{reps}</td></tr>")
    h.append("</table><p class=small>Excluded directions and why: " + '; '.join(f"d{d}: {esc(w)}" for d, w in EXCLUDED.items()) +
             ". Alternates not proposed: " + '; '.join(f"d{d}: {esc(w)}" for d, w in ALTERNATES.items()) + ".</p>")
    h.append("<h2>All 16 directions, every nominee (nothing hidden)</h2>")
    for d, g in cand.groupby('direction'):
        t = terms.loc[d]
        h.append(f"<h3>d{d} <span class=terms>high: {esc(', '.join(term_list(t['positive_terms'])))} &nbsp;|&nbsp; low: {esc(', '.join(term_list(t['negative_terms'])))}</span></h3>")
        h.append("<table><tr><th>pole</th><th>rank</th><th>support</th><th>site</th><th>municipality</th><th>region</th><th>source</th><th>dates</th><th>views</th><th>nearest other cand. (m)</th><th>also qualifies</th><th>atlas review columns</th></tr>")
        prim_ids = {s['primary']['site_id'] for s in proposal if s['primary']}
        rep_ids = {r['site_id'] for s in proposal for r in s['replacements']}
        for r in g.itertuples():
            cls = 'p' if r.site_id in prim_ids and r.direction in PROPOSED_DIRECTIONS else ('r' if r.site_id in rep_ids and r.direction in PROPOSED_DIRECTIONS else '')
            h.append(f"<tr class='{cls}'><td>{r.role}</td><td>{r.rank}</td><td>{r.support:.2f}</td><td><a href='file://{esc(r.site_page)}'>{esc(r.site_id)}</a></td>"
                     f"<td>{esc(r.municipality)}</td><td>{esc(r.biogeoregion)}</td><td>{esc(r.source)}</td><td class=small>{esc(r.dates)}</td><td>{esc(r.scored_views)}</td>"
                     f"<td>{'' if r.nearest_other_candidate_m is None else f'{r.nearest_other_candidate_m:.0f}'}</td><td class=small>{esc(r.other_bands)}</td>"
                     f"<td class=small>{esc(r.field_access)} / {esc(r.scene_persistence)} / {esc(r.review_status)} / {esc(r.visual_flags)}</td></tr>")
        h.append("</table>")
    (OUT / 'index.html').write_text('\n'.join(h))
    n_prim = sum(1 for s in proposal if s['primary'])
    print(f'nominees {len(cand)}; proposed primaries {n_prim}/18; replacements {sum(len(s["replacements"]) for s in proposal)}')
    for i, s in enumerate(proposal, 1):
        p = s['primary'] or {}
        print(f"{i:>2} d{s['direction']:<2} {s['pole']:<4} {str(p.get('municipality')):<24} {p.get('biogeoregion') or '':<22} support {p.get('support', float('nan')):.2f} {p.get('source') or ''} {p.get('dates') or ''} | {' / '.join(s['contrast_terms'][:3])}")


if __name__ == '__main__':
    main()
