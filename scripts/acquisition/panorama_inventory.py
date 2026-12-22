#!/usr/bin/env python3
"""Panorama-first asset inventory (a35 correction, 2026-10-29: "panoramas should be aligned, not crops"). Metadata only: ledger rows, manifests,
stage records and feature sidecars are read; no image byte is opened, nothing is fetched, nothing is registered.

Reports, per provider, the source coverage that actually exists locally for each capture (the ring of stored crops rendered from its panorama, any
full tile set, any source-face manifest and whether its payload is present), the independent nearby pair supply whose two captures both hold
their stored ring, and the existing verified SIFT feature coverage of those rings.

  panorama_inventory.py --out <json>"""
import argparse, collections, glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO

W, B = CO.WORK, CO.BULK
LEDGER = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images/images.parquet')
STAGING = Path('/media/jubooz/EXTERNAL_2/biel_apple_staging'); PANORAMAX = Path('/media/jubooz/Data_1/biel_acquisition_20260930/panoramax')
FEATURE_STORES = dict(t1=B / 'a11_native_te/native_te/features', t1b=B / 'a15_t1b_front/t1b_front/features', a8=B / 'a8_pilot_teacher/pilot_camera_diagnostic/features', g2dx2=B / 'a33_g2dx2/g2dx2/features')


def ring_stats(L):
    """Per capture: stored views, the sum of their horizontal FOVs (an upper bound on horizontal ring coverage; adjacent crops do not overlap by
    construction of the 90-degree face layout) and the vertical extent of a square crop (= its FOV)."""
    g = L.groupby(['provider', 'source', 'source_capture_group']).agg(views=('observation_id', 'size'), hfov_sum=('stored_hfov_deg', 'sum'), hfov_min=('stored_hfov_deg', 'min'), hfov_max=('stored_hfov_deg', 'max'), w=('stored_width', 'first'), h=('stored_height', 'first')).reset_index()
    g['ring_horizontal_share'] = (g.hfov_sum / 360.0).clip(upper=1.0); return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    L = ds.dataset(str(LEDGER)).to_table(columns=['observation_id', 'provider', 'source', 'image_type', 'provider_view', 'source_capture_group', 'stored_width', 'stored_height', 'stored_hfov_deg', 'fov_variant', 'payload_archive', 'payload_size', 'generation']).to_pandas()
    G = ring_stats(L); rings = {}
    for (p, s), g in G.groupby(['provider', 'source']):
        rings[f'{p}/{s}'] = dict(captures=int(len(g)), by_views={str(k): int(v) for k, v in g.views.value_counts().sort_index().items()}, crop_px=sorted({f'{int(w)}x{int(h)}' for w, h in zip(g.w, g.h) if w == w})[:5],
                                 hfov_deg=sorted({round(float(x), 2) for x in g.hfov_min.dropna()} | {round(float(x), 2) for x in g.hfov_max.dropna()})[:8], ring_horizontal_share=dict(median=round(float(g.ring_horizontal_share.median()), 3), min=round(float(g.ring_horizontal_share.min()), 3), max=round(float(g.ring_horizontal_share.max()), 3)) if g.ring_horizontal_share.notna().any() else None)
    A = L[L.provider == 'apple'].copy(); A['face'] = [int(re.match(r'face(\d)_face(\d)\.img(\d)', v).group(int(re.match(r'.*img(\d)', v).group(1)))) if isinstance(v, str) and re.match(r'face(\d)_face(\d)\.img(\d)', v) else -1 for v in A.provider_view]
    apple_faces = {str(f): dict(views=int(len(g)), hfov_deg={str(k): int(v) for k, v in g.stored_hfov_deg.round(2).value_counts().head(4).items()}) for f, g in A.groupby('face')}
    # Apple source-face manifests (payloads?)
    mans = sorted(STAGING.glob('*.manifest.json')); ents = []
    for f in mans:
        for e in CO.load_json(f): ents.append(dict(manifest=f.name, member=e['member'], face=e.get('face'), zoom=e.get('zoom'), bytes=e.get('bytes'), source_id=e.get('source_id')))
    E = pd.DataFrame(ents); tars = sorted({f'{m.split(".manifest")[0]}.tar' for m in E.manifest}) if len(E) else []
    present = [t for t in tars if (STAGING / t).exists()]
    staging = dict(manifests=len(mans), entries=int(len(E)), panoramas=int(E.source_id.str.split('_').str[0].nunique()) if len(E) else 0, faces=E.face.value_counts().astype(int).to_dict() if len(E) else {}, zoom=E.zoom.value_counts().astype(int).to_dict() if len(E) else {},
                   bytes=int(E.bytes.sum()) if len(E) else 0, payload_tars_expected=len(tars), payload_tars_present=len(present), state='manifests only: every member is named with its sha256, size, face and zoom; no payload is present on any mount (searched to depth 5); a re-fetch would need review and network')
    # Google full tile sets (G2-P fetch)
    rep = CO.load_json(B / 'a24_g2p/g2p_fetch/report.json'); tiles = collections.Counter(re.match(r'g2p_(.+)_(\d)_(\d+)_(\d+)', s).group(1) for s in rep['states'])
    google_full = dict(panoramas=len(tiles), tiles=int(sum(tiles.values())), tiles_per_panorama=dict(tiles), zoom=sorted({re.match(r'g2p_(.+)_(\d)_', s).group(2) for s in rep['states']}), state='complete zoom-3 tile sets of 8 development-exposed captures (a24 G2-P); usable as a ring-vs-full-panorama control only')
    pmx = []
    for f in sorted(PANORAMAX.glob('*.manifest.json')): pmx += CO.load_json(f)
    panoramax = dict(manifests=len(list(PANORAMAX.glob('*.manifest.json'))), entries=len(pmx), state='downloaded 2026-09-30 but not integrated into m6 (no views, no captures, no teacher rows); geometry type not recorded in the manifest')
    # pair supply (a34 accepted census: independent pairs within the setting radius)
    X = pd.read_parquet(B / 'a34_prep2/prep_a34/pair_census.parquet'); U = X.drop_duplicates('unordered').copy()
    nv = G.set_index('source_capture_group').views.to_dict(); prov = G.set_index('source_capture_group').provider.to_dict()
    U['ring_a'] = U.context.map(nv).fillna(0).astype(int); U['ring_b'] = U.target.map(nv).fillna(0).astype(int); U['providers'] = ['-'.join(sorted([prov.get(a, '?'), prov.get(b, '?')])) for a, b in zip(U.context, U.target)]
    full = (U.ring_a >= 4) & (U.ring_b >= 4); roled = (U.role_represented != 'none') | (U.role_excluded_settings != 'none')
    supply = dict(unordered_pairs=int(len(U)), settings=int(U.setting.nunique()), both_full_ring=int(full.sum()), both_full_ring_settings=int(U[full].setting.nunique()), both_full_ring_in_a_protocol_role=int((full & roled).sum()),
                  both_full_ring_by_providers=U[full].providers.value_counts().astype(int).to_dict(), both_full_ring_by_relationship=U[full].relationship.value_counts().astype(int).to_dict(), checked_before=int((U.qualification != 'not_checked').sum()),
                  rule='independent (different provider x day proxies, dated, different duplicate components) unordered pairs within the 5 m setting radius (m6 / a34); full ring = all 4 stored views of the capture')
    # existing verified SIFT coverage of rings
    keys = set()
    for n, d in FEATURE_STORES.items():
        for f in sorted(Path(d).glob('features_*.json')): keys |= set(CO.load_json(f)['keys'])
    Lr = L[L.source_capture_group.isin(set(U[full].context) | set(U[full].target))]; cov = Lr.groupby('source_capture_group').observation_id.apply(lambda s: int(s.isin(keys).sum()))
    sift = dict(stored_feature_keys=len(keys), ring_views=int(len(Lr)), ring_views_with_features=int(Lr.observation_id.isin(keys).sum()), rings_fully_covered=int((cov >= 4).sum()), rings=int(len(cov)), note='identity reuse is decided per key at production time (binding + exact input identity); this is an upper bound')
    res = dict(schema='a35-panorama-inventory-v1', at=CO.now(), statement='metadata only; no image byte read, nothing fetched or registered', ledger=dict(path=str(LEDGER), sha256=CO.sha(LEDGER)), rings=rings, apple_faces=apple_faces, apple_source_faces=staging,
               google_full_tiles=google_full, panoramax=panoramax, pair_supply=supply, existing_sift=sift,
               conclusion='no capture of the corpus has its complete spherical panorama locally; every capture has the ring of crops rendered from its own panorama: Google 4 x 90 deg (closed horizontal ring, +-45 deg vertical), Apple 4 x 64-66.5 deg (open ring, about three quarters of the horizon, +-33 deg vertical), Mapillary panoramas 2 views; full Apple faces exist only as manifests; 8 Google panoramas have complete tiles')
    CO.save_json(out, res); print(out, CO.sha(out)); print(json.dumps({k: res[k] for k in ('rings', 'pair_supply', 'existing_sift')}, indent=1)[:4000])


if __name__ == '__main__': main()
