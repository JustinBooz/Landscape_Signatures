"""The Codex a28 probe (reviews/a28/probe.py), unchanged in substance, run against the a29 v2 executor and register: a completed scratch run, then
(1) a same-identity entry with wrong source provenance through check_entry, and (2) every register replica removed and the run repeated."""
import sys, pathlib, tempfile, socket, shutil, copy, json
repo = pathlib.Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(repo / 'scripts/acquisition')); sys.path.insert(0, str(repo / 'graph_pipeline/attention_lane'))
import test_g2d2_refresh_v2 as T2
T1 = T2.T1; socket.getaddrinfo = T1.never; T1.TR._REAL_CONNECT = T1.never; T1.TR._REAL_CREATE = T1.never
with tempfile.TemporaryDirectory(prefix='a29-probe-') as d:
    p = pathlib.Path(d); r, e, K, router, clock = T2._done(p); calls = len(router.calls)
    cfg = r['g2']['allocation']; _, state, entries = T2.DA2.peek(cfg); entry = entries[0]
    changed = copy.deepcopy(entry); changed['source'] = {'wrong': 'provenance'}
    try: T2.DA2.check_entry(entries, changed); provenance = 'recovered'
    except T2.DA2.AllocationRefused as ex: provenance = 'refused: ' + str(ex)[:160]
    shutil.rmtree(cfg['root'])
    for a in cfg['anchors']: pathlib.Path(a).unlink(missing_ok=True)
    try: T2._go(p, e, router, clock); outcome = 'accepted_completed_reuse'
    except Exception as ex: outcome = type(ex).__name__ + ': ' + str(ex)[:200]
    result = dict(code='a29 g2d2_refresh_v2 / dev_allocation_v2', outcome=outcome, requests_before=calls, requests_after=len(router.calls), allocation_after=T2.DA2.peek(cfg)[:2], changed_source_recovery=provenance)
    print(json.dumps(result, indent=1)); pathlib.Path(sys.argv[1]).write_text(json.dumps(result, indent=1))
