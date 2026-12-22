"""Select the Biel Flickr / Commons photos that the NATIONAL packs already hold (processing parity: the same fetch-and-pack
output, copied verbatim) into the Biel generation. Two resumable stages:
  index : scan the header stream of every national tar once (no data reads), record tar + member for every candidate key
          -> <ACQ>/national_pack_index_<source>.parquet (+ scanned_tars_<source>.txt receipt per finalized tar)
  copy  : for each source tar (read once, sequential), extract <key>.img.jpg + <key>.meta.json verbatim into
          <PIX>/corrected_crops/<source>/native/corrected-<source>-sel-NNNNNN.tar (2,000 rows, tmp + rename, manifest json,
          sha256 per member) -> status parquet fetch_status_<source>_selected.parquet
Keys: flickr photo_id, commons pageid (member '<key>.img.jpg', as the pack scripts write). Candidates absent from every
national tar are recorded 'not_in_national_packs' (the pack unit fetches those that its ledger does not list).
Usage: select_packed_members.py --source flickr|commons --stage index|copy|all
"""
import argparse, hashlib, io, json, os, sys, tarfile, time
from pathlib import Path
import pandas as pd
R = Path('/home/jubooz/landscape_signatures'); ACQ = R / 'v2_data/biel_acquisition_20260930'; PIX = Path('/media/jubooz/Data_1/biel_acquisition_20260930')
NAT = {'flickr': R / 'v2_data/corrected_crops/flickr/native', 'commons': R / 'v2_data/corrected_crops/commons/native'}
KEYCOL = {'flickr': 'photo_id', 'commons': 'pageid'}; ROWS = 2000
def log(m): print(f'[select {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)

def candidates(source):
    L = pd.read_parquet(ACQ / 'ledger.parquet'); c = L[(L.source == source) & (L.status == 'candidate')]
    return set(c.source_id.astype(str))

def index(source):
    keys = candidates(source); ip = ACQ / f'national_pack_index_{source}.parquet'; rp = ACQ / f'scanned_tars_{source}.txt'
    rows = pd.read_parquet(ip).to_dict('records') if ip.exists() else []; scanned = set(rp.read_text().split()) if rp.exists() else set()
    tars = sorted(NAT[source].glob('*.tar')); log(f'{source}: {len(keys)} candidate keys; {len(tars)} national tars; {len(scanned)} scanned')
    for k, t in enumerate(tars):
        if t.name in scanned: continue
        found = 0
        with tarfile.open(t) as tf:
            for m in tf:
                key = m.name.split('.', 1)[0]
                if key in keys: rows.append(dict(key=key, tar=t.name, member=m.name, bytes=int(m.size))); found += 1
        scanned.add(t.name)
        if k % 50 == 0 or found:
            pd.DataFrame(rows).to_parquet(ip, index=False); rp.write_text('\n'.join(sorted(scanned)) + '\n')
            if k % 50 == 0: log(f'{source}: {len(scanned)}/{len(tars)} tars scanned; {len({r["key"] for r in rows})} keys located')
    pd.DataFrame(rows, columns=['key', 'tar', 'member', 'bytes']).to_parquet(ip, index=False); rp.write_text('\n'.join(sorted(scanned)) + '\n')
    df = pd.read_parquet(ip); log(f'{source}: index complete: {df.key.nunique()} of {len(keys)} candidates located in {df.tar.nunique()} tars; {len(keys) - df.key.nunique()} not in the national packs')
    return df

def copy(source):
    ip = ACQ / f'national_pack_index_{source}.parquet'; df = pd.read_parquet(ip); keys = candidates(source)
    out = PIX / f'corrected_crops/{source}/native'; out.mkdir(parents=True, exist_ok=True); sp = ACQ / f'fetch_status_{source}_selected.parquet'
    status = pd.read_parquet(sp) if sp.exists() else pd.DataFrame(columns=['source_id', 'status', 'sha256', 'bytes', 'shard', 'member', 'national_tar'])
    done = set(status[status.status == 'downloaded'].source_id.astype(str)); todo = df[~df.key.isin(done)]
    # keys already fetched by the Biel pack unit itself (its own tars in the same directory) are not copied twice
    own = set()
    for t in sorted(out.glob(f'corrected-{source}-0*.tar')):
        with tarfile.open(t) as tf: own |= {m.name.split('.', 1)[0] for m in tf}
    todo = todo[~todo.key.isin(own)]; log(f'{source}: {len(df.key.unique())} located, {len(done)} copied, {len(own)} fetched by the Biel pack, {todo.key.nunique()} to copy')
    idx = [int(p.name.split('-')[-1].split('.')[0]) for p in out.glob(f'corrected-{source}-sel-*.tar')] + [int(p.name.split('-')[-1].split('.')[0]) for p in out.glob(f'corrected-{source}-sel-*.manifest.json')]
    k = (max(idx) + 1) if idx else 0; tar = None; n = 0; manifest = []; new = []
    def close():
        nonlocal tar, n, manifest, k
        if tar is None: return
        tar.close(); (tmp.with_suffix('.manifest.json')).write_text(json.dumps(manifest)); os.replace(tmp, path); os.replace(tmp.with_suffix('.manifest.json'), path.with_suffix('.manifest.json'))
        for r in new: r['shard'] = path.name
        log(f'{source}: finalized {path.name} ({n} rows)'); k += 1; tar = None; n = 0; manifest = []
    for tname, g in todo.groupby('tar'):
        want = {}
        for r in g.itertuples(): want.setdefault(r.key, []).append(r.member)
        with tarfile.open(NAT[source] / tname) as tf:
            for m in tf:
                key = m.name.split('.', 1)[0]
                if key not in want: continue
                data = tf.extractfile(m).read()
                if tar is None: path = out / f'corrected-{source}-sel-{k:06d}.tar'; tmp = path.with_suffix('.tar.tmp'); tar = tarfile.open(tmp, 'w'); new = []
                ti = tarfile.TarInfo(m.name); ti.size = len(data); ti.mtime = m.mtime; tar.addfile(ti, io.BytesIO(data))
                sha = hashlib.sha256(data).hexdigest(); manifest.append(dict(member=m.name, bytes=len(data), sha256=sha, national_tar=tname, key=key))
                if m.name.endswith('.img.jpg'):
                    rec = dict(source_id=key, status='downloaded', sha256=sha, bytes=len(data), shard=None, member=m.name, national_tar=tname); new.append(rec); status = pd.concat([status, pd.DataFrame([rec])], ignore_index=True); n += 1
        if n >= ROWS: close(); status.to_parquet(sp, index=False)
    close()
    missing = sorted(keys - set(df.key) - own - set(status.source_id.astype(str)))
    status = pd.concat([status, pd.DataFrame([dict(source_id=k_, status='not_in_national_packs') for k_ in missing])], ignore_index=True) if missing else status
    status.to_parquet(sp, index=False); rec = dict(source=source, located=int(df.key.nunique()), copied=int((status.status == 'downloaded').sum()), fetched_by_biel_pack=len(own), not_in_national_packs=len(missing), written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    (ACQ / f'select_receipt_{source}.json').write_text(json.dumps(rec, indent=1)); log(json.dumps(rec))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True, choices=['flickr', 'commons']); ap.add_argument('--stage', default='all', choices=['index', 'copy', 'all']); a = ap.parse_args()
    if a.stage in ('index', 'all'): index(a.source)
    if a.stage in ('copy', 'all'): copy(a.source)
