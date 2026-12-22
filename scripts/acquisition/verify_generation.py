#!/usr/bin/env python3
"""Verify a frozen acquisition generation, physical and bound files alike (a26 storage layout; content-preserving).
  * physical files: every `files` entry exists in the generation and has its digest;
  * bound files: every entry is byte-identical to the same path in its holder generation. The holder's source_manifest has the pinned
    digest and lists the same file digest. Layouts: `bound_to_a25` (a26, one holder) and `bound.holders` (a27 on, holder -> files).
Prints one JSON line; exit 1 on any mismatch.

  verify_generation.py generations/a26 [--expect-manifest SHA]"""
import argparse, hashlib, json, sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def verify(G, expect=None):
    G = Path(G); mp = G / 'source_manifest.json'; m = json.loads(mp.read_text()); out = dict(generation=str(G), source_manifest_sha256=sha(mp))
    if expect and out['source_manifest_sha256'] != expect: out['error'] = 'manifest digest differs from the expected one'; return out, False
    bad = [r for r, h in m['files'].items() if not (G / r).is_file() or sha(G / r) != h]; out.update(files=len(m['files']), physical_mismatched=bad)
    holders = ([m['bound_to_a25']] if m.get('bound_to_a25') else []) + list((m.get('bound') or {}).get('holders', {}).values()); bbad, nb = [], 0
    for b in holders:
        H = Path(b['generation']); hm = H / 'source_manifest.json'; nb += len(b['files'])
        if sha(hm) != b['source_manifest_sha256']: bbad.append(f'{H.name}: holder manifest digest differs'); continue
        hf = json.loads(hm.read_text())['files']
        bbad += [f'{H.name}:{r}' for r, h in b['files'].items() if hf.get(r) != h or not (H / r).is_file() or sha(H / r) != h]
    if holders: out.update(bound=nb, bound_holders=[b['generation'] for b in holders], bound_mismatched=bbad)
    return out, not bad and not bbad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('generation'); ap.add_argument('--expect-manifest'); a = ap.parse_args()
    out, ok = verify(a.generation, a.expect_manifest); out['ok'] = ok; print(json.dumps(out)); sys.exit(0 if ok else 1)
