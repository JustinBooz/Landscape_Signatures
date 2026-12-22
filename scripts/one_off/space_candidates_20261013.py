#!/usr/bin/env python3
"""Space reclaim candidates 2026-10-13 (user: "What I need more than anything is to reclaim some of that space"). Read-only.

Reuses the 2026-10-11 deletion audit (workflow journals wf_7c9297e7-bb4 and wf_d4a56a7b-d61: per-group auditor items with a
recommendation, plus 'readers' and 'provenance' verifiers that tried to refute each delete) and re-checks every delete /
ask_user item against the disk today: exists, current bytes, newest mtime (changed since the audit?), open by a process.
Writes v2_data/logs/space_survey_20261013/candidates.json and prints a table.
"""
import glob, json, os, re, sys, itertools
from pathlib import Path

WF = Path('/home/jubooz/.claude/projects/-home-jubooz-landscape-signatures/d49c7dfb-9ce0-44c4-9353-94f8bacc1e63/subagents/workflows')
OUT = Path('/home/jubooz/landscape_signatures/v2_data/logs/space_survey_20261013')
AUDIT_T = 1791727200  # 2026-10-11 16:00 CEST (date -d '2026-10-11 16:00' +%s), before the audit's first group finished


def last_results():
    res = {}
    for wf in ('wf_7c9297e7-bb4', 'wf_d4a56a7b-d61'):
        rs = [json.loads(l) for l in open(WF / wf / 'journal.jsonl')]
        lab = {r['key']: r.get('label') for r in rs if r.get('type') == 'started'}
        for r in rs:
            if r.get('type') == 'result' and r.get('key') in lab:
                res[lab[r['key']]] = r['result']
    return res


def brace(s):
    m = re.search(r'\{([^{}]*)\}', s)
    if not m: return [s]
    return [y for x in m.group(1).split(',') for y in brace(s[:m.start()] + x + s[m.end():])]


def expand(p):
    p = re.sub(r'\s*\([^)]*\)', '', p)                     # drop parenthetical remarks
    out = []
    for part in re.split(r'\s+\+\s+|\s+and\s+', p):
        part = part.strip().rstrip(',;')
        if not part: continue
        if not part.startswith('/'):
            part = '/home/jubooz/landscape_signatures/' + part
        for b in brace(part):
            g = glob.glob(b) if any(ch in b for ch in '*?[') else [b]
            out += g if g else [b]
    return out


def size_mtime(p):
    if os.path.islink(p) or not os.path.exists(p): return 0, 0
    if os.path.isfile(p):
        s = os.stat(p); return s.st_blocks * 512, s.st_mtime
    tot = mt = 0
    for root, dirs, files in os.walk(p):
        for f in files:
            try: s = os.lstat(os.path.join(root, f)); tot += s.st_blocks * 512; mt = max(mt, s.st_mtime)
            except OSError: pass
    return tot, mt


def open_paths():
    files = set()
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            for fd in os.listdir(f'/proc/{pid}/fd'):
                try: files.add(os.readlink(f'/proc/{pid}/fd/{fd}'))
                except OSError: pass
            for l in open(f'/proc/{pid}/maps'):
                x = l.split(None, 5)
                if len(x) == 6: files.add(x[5].strip())
        except OSError: pass
    return files


def main():
    res = last_results()
    # every verdict of every verifier run (a group's verifiers ran up to twice); a path counts as refuted if any run refuted it
    vlist = []
    for wf in ('wf_7c9297e7-bb4', 'wf_d4a56a7b-d61'):
        rs = [json.loads(l) for l in open(WF / wf / 'journal.jsonl')]
        lab = {r['key']: r.get('label') for r in rs if r.get('type') == 'started'}
        for r in rs:
            L = lab.get(r.get('key'), '')
            if r.get('type') == 'result' and L.split(':')[0] in ('readers', 'provenance') and isinstance(r['result'], dict):
                for v in r['result'].get('verdicts', []):
                    vlist.append((L.split(':')[0], v['path'], bool(v.get('refuted')), v.get('reason', '')[:600]))

    def match(a, b):
        a, b = a.strip(), b.strip()
        return a == b or (min(len(a), len(b)) >= 40 and (a.startswith(b) or b.startswith(a))) or a[:80] == b[:80]

    def verdict_for(path):
        out = {}
        for kind, vp, ref, why in vlist:
            if match(vp, path):
                prev = out.get(kind)
                out[kind] = (ref or (prev[0] if prev else False), why if ref or not prev else prev[1])
        return out
    items = []
    for lab, r in res.items():
        if lab.startswith('audit:') and isinstance(r, dict):
            for it in r['items']:
                if it['recommendation'] in ('delete', 'ask_user'): items.append(dict(it, group=lab[6:]))
    # one row per raw path (last group result wins); then drop rows whose every expanded path lies inside another row's path
    seen = {}
    for it in items: seen[it['path']] = it
    items = list(seen.values())
    openf = open_paths()
    rows = []
    for it in items:
        paths = expand(it['path'])
        v = verdict_for(it['path'])
        b = mt = 0; exists = []; opened = []
        for p in paths:
            s, m = size_mtime(p); b += s; mt = max(mt, m)
            if os.path.exists(p): exists.append(p)
            rp = os.path.realpath(p)
            if any(f == rp or f.startswith(rp + '/') for f in openf): opened.append(p)
        rows.append(dict(group=it['group'], recommendation=it['recommendation'], audit_gb=it['gb'], path=it['path'], expanded=paths,
                         exists=len(exists), n_paths=len(paths), bytes_now=b, changed_since_audit=bool(mt and mt > AUDIT_T),
                         open_now=opened, readers=v.get('readers'), provenance=v.get('provenance'),
                         what=it['what'][:300], reason=it['reason'][:500], regenerable=it['regenerable'][:300], lane_state=it['lane_state'][:300]))
    # nested rows: mark a row 'inside' if all its existing paths sit under another existing row's path
    tops = {p: r for r in rows for p in r['expanded'] if os.path.exists(p)}
    for r in rows:
        r['inside'] = None
        ex = [p for p in r['expanded'] if os.path.exists(p)]
        for q, rq in tops.items():
            if rq is not r and ex and all(p != q and p.startswith(q.rstrip('/') + '/') for p in ex):
                r['inside'] = q; break
    (OUT / 'candidates.json').write_text(json.dumps(rows, indent=1))
    for rec in ('delete', 'ask_user'):
        sel = sorted([r for r in rows if r['recommendation'] == rec and r['bytes_now'] > 0 and not r['inside']], key=lambda r: -r['bytes_now'])
        tot = sum(r['bytes_now'] for r in sel) / 1e9
        print(f'===== {rec}: {len(sel)} top-level rows still on disk, {tot:.0f} GB now')
        for r in sel:
            ver = ''.join('R' if (r[k] and r[k][0]) else ('v' if r[k] else '-') for k in ('readers', 'provenance'))
            print(f"{r['group']} {r['bytes_now']/1e9:7.1f} {ver} {'CHG' if r['changed_since_audit'] else '   '} {'OPEN' if r['open_now'] else '    '} {r['path'][:120]}")


if __name__ == '__main__':
    main()
