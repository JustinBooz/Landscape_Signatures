#!/usr/bin/env python
"""Mock of biel_field_jf.py for the joint-field driver failure-injection tests ONLY (never used by a real run; adapted from the accepted
generation's scripts/biel_field_sc/mock_cli_sc.py, which is bound and unchanged). Stages succeed by touching a marker per
(stage, args); MOCK_FAIL / MOCK_FLAKY / MOCK_DEADLINE / MOCK_STALL / MOCK_NOMARK (';'-separated fnmatch patterns over 'stage args') inject
failures, first-attempt failures, deadline stops, a silent first-attempt hang and success without an artefact; MOCK_EXPIRE moves the persisted
deadline into the past after the matching stage succeeds (a deadline that passes between two stages); pooled writes pooled/pooled.json;
verify-final checks pooled.json, the receipt file MOCK_RECEIPT_FILE and (without --mark) the final.done digests, and --mark writes them. plan prints MOCK_PLAN_FILE;
budget uses the real persisted budget; verify checks the markers of required lines."""
import fnmatch, hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
argv = sys.argv[1:]; stage = argv[0]; opts = {}; rest = []; i = 1
while i < len(argv):
    if argv[i] in ('--recipe', '--out', '--device', '--deadline-unix', '--hours', '--lane', '--view-source'): opts[argv[i]] = argv[i + 1]; i += 2
    elif argv[i] in ('--bounded-ok', '--mark'): opts[argv[i]] = True; i += 1
    else: rest.append(argv[i]); i += 1
out = Path(opts.get('--out', '.')); key = ' '.join([stage] + rest); mk = out / 'mock' / (hashlib.sha1(key.encode()).hexdigest() + '.ok')
def hit(var): return any(fnmatch.fnmatch(key, p) for p in os.environ.get(var, '').split(';') if p)
plan = [l.split() for l in Path(os.environ['MOCK_PLAN_FILE']).read_text().splitlines() if l.strip()]
if stage == 'plan': print(Path(os.environ['MOCK_PLAN_FILE']).read_text().strip()); sys.exit(0)
if stage == 'budget':
    from biel_field_ms_r3.release import budget
    print(json.dumps(budget(out, float(opts['--hours'])))); sys.exit(0)
if stage == 'verify':
    miss = [' '.join(l[2:]) for l in plan if l[0] == 'required' and not (out / 'mock' / (hashlib.sha1(' '.join(l[2:]).encode()).hexdigest() + '.ok')).exists()]
    (out / 'logs').mkdir(parents=True, exist_ok=True); (out / 'logs' / f"verify_{opts['--lane']}.json").write_text(json.dumps(dict(ok=not miss, missing_required=miss))); sys.exit(0 if not miss else 1)
if stage == 'verify-final':
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    pj = out / 'pooled' / 'pooled.json'; rc = Path(os.environ.get('MOCK_RECEIPT_FILE', str(out / 'receipt.json'))); fd = out / 'logs' / 'final.done'
    try: ok = json.loads(pj.read_text()).get('verdict') == 'mock' and rc.exists()
    except (FileNotFoundError, ValueError): ok = False
    if ok and '--mark' in opts: fd.write_text(json.dumps(dict(pooled_sha256=sha(pj), receipt_sha256=sha(rc))))
    if ok:
        try: mk = json.loads(fd.read_text()); ok = mk.get('pooled_sha256') == sha(pj) and mk.get('receipt_sha256') == sha(rc)
        except (FileNotFoundError, ValueError): ok = False
    with open(out / 'mock' / 'calls.log', 'a') as fh: fh.write(key + (' --mark' if '--mark' in opts else '') + f' -> {ok}\n')
    sys.exit(0 if ok else 1)
(out / 'mock').mkdir(parents=True, exist_ok=True)
with open(out / 'mock' / 'calls.log', 'a') as fh: fh.write(key + (f" [view-source {opts['--view-source']}]" if '--view-source' in opts else '') + '\n')
if hit('MOCK_STALL'):
    c = out / 'mock' / (hashlib.sha1(key.encode()).hexdigest() + '.stall'); n = int(c.read_text()) if c.exists() else 0; c.write_text(str(n + 1))
    if n == 0:
        import time; time.sleep(3600)
if hit('MOCK_DEADLINE'): sys.exit(3)
if hit('MOCK_FAIL'): sys.exit(1)
if hit('MOCK_FLAKY'):
    c = out / 'mock' / (hashlib.sha1(key.encode()).hexdigest() + '.attempts'); n = int(c.read_text()) if c.exists() else 0; c.write_text(str(n + 1))
    if n == 0: sys.exit(1)
if stage == 'inputs': (out / 'inputs').mkdir(parents=True, exist_ok=True); (out / 'inputs' / 'identity.json').write_text('{}')
if stage == 'pooled': (out / 'pooled').mkdir(parents=True, exist_ok=True); (out / 'pooled' / 'pooled.json').write_text(json.dumps(dict(verdict='mock')))
if hit('MOCK_NOMARK'): sys.exit(0)
mk.touch()
if hit('MOCK_EXPIRE'):
    import time; b = json.loads((out / 'budget.json').read_text()); b['deadline_unix'] = time.time() - 1; (out / 'budget.json').write_text(json.dumps(b))
sys.exit(0)
