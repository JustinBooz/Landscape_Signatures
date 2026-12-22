#!/usr/bin/env python
"""Mock of biel_field_ms_r2.py for the driver failure-injection tests ONLY (never used by a real run). Stages succeed by touching a marker
per (stage, args); MOCK_FAIL / MOCK_FLAKY / MOCK_DEADLINE (';'-separated fnmatch patterns over 'stage args') inject failures, first-attempt
failures and deadline stops. plan prints MOCK_PLAN_FILE; budget uses the real release.budget; verify checks the markers of required lines."""
import fnmatch, hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
argv = sys.argv[1:]; stage = argv[0]; opts = {}; rest = []; i = 1
while i < len(argv):
    if argv[i] in ('--recipe', '--out', '--device', '--deadline-unix', '--hours', '--lane'): opts[argv[i]] = argv[i + 1]; i += 2
    elif argv[i] == '--bounded-ok': i += 1
    else: rest.append(argv[i]); i += 1
out = Path(opts.get('--out', '.')); key = ' '.join([stage] + rest); mk = out / 'mock' / (hashlib.sha1(key.encode()).hexdigest() + '.ok')
def hit(var): return any(fnmatch.fnmatch(key, p) for p in os.environ.get(var, '').split(';') if p)
plan = [l.split() for l in Path(os.environ['MOCK_PLAN_FILE']).read_text().splitlines() if l.strip()]
if stage == 'plan': print(Path(os.environ['MOCK_PLAN_FILE']).read_text().strip()); sys.exit(0)
if stage == 'budget':
    from biel_field_ms_r2.release import budget
    print(json.dumps(budget(out, float(opts['--hours'])))); sys.exit(0)
if stage == 'verify':
    miss = [' '.join(l[2:]) for l in plan if l[0] == 'required' and not (out / 'mock' / (hashlib.sha1(' '.join(l[2:]).encode()).hexdigest() + '.ok')).exists()]
    (out / 'logs').mkdir(parents=True, exist_ok=True); (out / 'logs' / f"verify_{opts['--lane']}.json").write_text(json.dumps(dict(ok=not miss, missing_required=miss))); sys.exit(0 if not miss else 1)
(out / 'mock').mkdir(parents=True, exist_ok=True)
with open(out / 'mock' / 'calls.log', 'a') as fh: fh.write(key + '\n')
if hit('MOCK_STALL'):   # first attempt hangs silently (a stuck process); later attempts succeed
    c = out / 'mock' / (hashlib.sha1(key.encode()).hexdigest() + '.stall'); n = int(c.read_text()) if c.exists() else 0; c.write_text(str(n + 1))
    if n == 0:
        import time; time.sleep(3600)
if hit('MOCK_DEADLINE'): sys.exit(3)
if hit('MOCK_FAIL'): sys.exit(1)
if hit('MOCK_FLAKY'):
    c = out / 'mock' / (hashlib.sha1(key.encode()).hexdigest() + '.attempts'); n = int(c.read_text()) if c.exists() else 0; c.write_text(str(n + 1))
    if n == 0: sys.exit(1)
if stage == 'inputs': (out / 'inputs').mkdir(parents=True, exist_ok=True); (out / 'inputs' / 'identity.json').write_text('{}')
if hit('MOCK_NOMARK'): sys.exit(0)   # reports success without producing its artefact
mk.touch(); sys.exit(0)
