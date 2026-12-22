"""Manifest of the expanded Biel collection (contract §7; review 2026-10-02: "finish the full collection's eligibility, identity and
storage checks"). Header-scans the new generation's corpus-format tars (no image data read), one row per crop:
  source, source_id, view, tar, member, offset_data, size, eligible, exclusion_reason
Eligibility: `eligibility_exclusions.parquet` (by source and source_id), Apple captures outside 2021
(`apple_non2021_panoramas_excluded.txt`), Bing held (user 2026-10-01 13:07: cut unless the registered rating passes). Panoramax
is listed as pending its EXIF-applying render step. Counts are checked against `launch_counts_20261001.json`; duplicate
(source, source_id, view) rows are counted. Pixel identity (the CHW uint8 518 sha) is computed when the crops are decoded into
the crop cache; this step fixes WHICH crops enter it.
"""
import json, re, sys, tarfile, time
from pathlib import Path
import pandas as pd

R = Path('/home/jubooz/landscape_signatures'); A = R / 'v2_data/biel_acquisition_20260930'; G = Path('/media/jubooz/Data_1/biel_acquisition_20260930')
ROOTS = dict(apple=G / 'corrected_crops/apple/fov_capped', google=G / 'corrected_crops/google/fov90', flickr=G / 'corrected_crops/flickr', commons=G / 'corrected_crops/commons',   # flickr / commons: the selected national members (native/) and the newly packed tar beside it
             mapillary_expansion=G / 'expansion_crops/mapillary_expansion/native_corrected', bing=G / 'corrected_crops/bing/fov90')
# Google / Bing pairs are angles (0_180), Apple pairs are cube faces (face0_face2)
PANO = re.compile(r'^unified_(?P<id>.+)_(?P<pair>\d+_\d+|face\d+_face\d+)\.(?P<img>img[12])\.jpg$'); FLAT = re.compile(r'^(?P<id>[^/]+)\.img\.jpg$')


def scan(source, root, log):
    rows = []; tars = sorted(root.rglob('*.tar')) if root.exists() else []
    for i, tp in enumerate(tars):
        t0 = time.time(); n0 = len(rows)
        with tarfile.open(tp) as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith('.jpg'): continue
                nm = Path(m.name).name; a = PANO.match(nm) or FLAT.match(nm)
                if not a: continue
                d = a.groupdict(); rows.append((source, d['id'], f"{d['pair']}.{d['img']}" if 'pair' in d else 'img', str(tp.relative_to(G)), m.name, m.offset_data, m.size))
        log(f'{source}: {tp.name} {len(rows) - n0} crops, {time.time() - t0:.0f} s ({i + 1}/{len(tars)})')
        if len(rows) == n0: raise SystemExit(f'{source}: {tp.name} yielded no crop: the member pattern does not match this source (2026-10-02: Apple was silently empty)')
    if not tars: raise SystemExit(f'{source}: no tar under {root}')
    return rows


def main():
    log = lambda s: print(f"[collection-manifest {time.strftime('%m-%d %H:%M:%S')}] {s}", flush=True)
    rows = []
    for source, root in ROOTS.items(): rows += scan(source, root, log)
    df = pd.DataFrame(rows, columns=['source', 'source_id', 'view', 'tar', 'member', 'offset_data', 'size']); df['source_id'] = df.source_id.astype(str)
    ex = pd.read_parquet(A / 'eligibility_exclusions.parquet'); ex['source_id'] = ex.source_id.astype(str); reason = {(s, i): r for s, i, r in zip(ex.source, ex.source_id, ex.reason)}
    non2021 = set(l.strip() for l in (A / 'apple_non2021_panoramas_excluded.txt').read_text().split() if l.strip())
    def why(s, i):
        if s == 'apple' and i in non2021: return 'apple capture outside 2021 (user 2026-09-30 22:02)'
        return reason.get((s, i))
    df['exclusion_reason'] = [why(s, i) for s, i in zip(df.source, df.source_id)]; df['eligible'] = df.exclusion_reason.isna()
    dup = int(df.duplicated(['source', 'source_id', 'view']).sum()); df = df.drop_duplicates(['source', 'source_id', 'view'])
    out = A / 'collection_manifest.parquet'; df.to_parquet(out, index=False)
    exp = json.loads((A / 'launch_counts_20261001.json').read_text())['eligible_crops_by_source']
    counts = {s: dict(crops=int((df.source == s).sum()), eligible=int(((df.source == s) & df.eligible).sum()), sources_ids=int(df.loc[df.source == s, 'source_id'].nunique()), eligible_ids=int(df.loc[(df.source == s) & df.eligible, 'source_id'].nunique()), expected_eligible=exp.get(s)) for s in sorted(df.source.unique())}
    rec = dict(written=time.strftime('%Y-%m-%dT%H:%M:%S'), rows=int(len(df)), duplicate_rows_dropped=dup, by_source=counts, eligible_total=int(df.eligible.sum()), eligible_without_bing=int((df.eligible & (df.source != 'bing')).sum()),
               pending=dict(panoramax='184 crops await the EXIF-applying render step; not in this manifest', bing='held: every crop carries the hold reason until the registered usability rating is read (user 2026-10-01 13:07)'),
               mismatch={s: v for s, v in counts.items() if v['expected_eligible'] is not None and s != 'bing' and v['eligible'] != v['expected_eligible']})
    (A / 'collection_manifest_receipt.json').write_text(json.dumps(rec, indent=1)); log(json.dumps(rec)[:1500])


if __name__ == '__main__': main()
