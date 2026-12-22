#!/usr/bin/env python3
"""Freeze the deletion lists of the 2026-10-13 space cleanup (read-only; writes the list files only).

S1  the 10-11 audit's deletes that both checkers (readers, provenance) failed to refute, unchanged since, open by nothing,
    excluding S2
S2  the same, but on DISK_3 (the user is copying from it now) or an exFAT directory of >10,000 files (F27 wedge risk):
    run alone, later
P   row, batch and Gram caches of the paused local_extensions analysis (reused on resume; deleting costs recomputation only);
    the fits (local_models, release/local) are kept
Each line: path <TAB> bytes <TAB> newest mtime. The delete script refuses a path whose bytes or mtime differ from the list.
"""
import json, os
from pathlib import Path
OUT = Path('/home/jubooz/landscape_signatures/v2_data/logs/space_survey_20261013')


def stat(p):
    if os.path.isfile(p) and not os.path.islink(p):
        s = os.lstat(p); return s.st_blocks * 512, int(s.st_mtime)
    b = m = 0
    for a, _, fs in os.walk(p):
        for f in fs:
            s = os.lstat(os.path.join(a, f)); b += s.st_blocks * 512; m = max(m, int(s.st_mtime))
    return b, m


rows = json.load(open(OUT / 'candidates.json'))
safe = set(json.load(open(OUT / 'safe_paths.json')))
S1, S2 = [], []
for r in rows:
    if r['path'] not in safe or r['inside']: continue
    for p in r['expanded']:
        if not os.path.exists(p) or os.path.islink(p): continue
        big_dir = os.path.isdir(p) and sum(1 for _ in os.scandir(p)) > 10000
        exfat = p.startswith(('/media/jubooz/DISK_3', '/media/jubooz/EXTERNAL_3', '/media/jubooz/Data_1', '/media/jubooz/Data_2'))
        (S2 if p.startswith('/media/jubooz/DISK_3') or (big_dir and exfat) else S1).append(p)
P = ['/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_theta',
     '/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_grams',
     '/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_batches',
     '/media/jubooz/Data_1/mlaxes_local2048_cold_caches_20261013']
for name, ps in (('S1', S1), ('S2', S2), ('P', P)):
    lines = []
    for p in sorted(set(ps)):
        b, m = stat(p); lines.append(f'{p}\t{b}\t{m}')
    (OUT / f'delete_{name}.tsv').write_text('\n'.join(lines) + '\n')
    print(name, len(lines), 'paths', round(sum(int(l.split('\t')[1]) for l in lines) / 1e9, 1), 'GB')
