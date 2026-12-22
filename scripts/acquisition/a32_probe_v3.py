#!/usr/bin/env python3
"""The Codex a31 probe (reviews/a31/probe.py), re-run against the repaired executor g2_dev3 (a32). The probe's world and flow, with g2_dev3:
complete a synthetic G2-DX2 run, delete features_000.npz, call the completed run again. Records the outcome; offline, scratch only.

  a32_probe_v3.py --out a32_probe_v3.json"""
import argparse, json, socket, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
import test_g2_dev2 as T2, test_g2_dev3 as T3
from acquisition import common as CO


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = CO.WORK / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    def refuse(*x, **k): raise AssertionError('network forbidden')
    socket.getaddrinfo = refuse; socket.socket.connect = refuse
    with tempfile.TemporaryDirectory() as d:
        p = Path(d); ctx = T2._world(p, T2.CM.feature_binding()); calls, mcalls = [], []; ex, ep, over = T3._flow(p, ctx, calls, mcalls); r = T3._go(p, ex, ep, over)
        f = next((p / 'out' / T3.M3.S_RUN.name / 'features').glob('features_*.npz')); f.unlink(); t0 = T3._tree(p / 'out')
        try: r2 = T3._go(p, ex, ep, over); res = dict(accepted_missing_shard=r2 == r)
        except Exception as e: res = dict(accepted_missing_shard=False, refused=f'{type(e).__name__}: {e}')
        res.update(producer_calls=calls, matcher_calls_after=sum(mcalls), deleted=f.name, files_unchanged_by_refusal=T3._tree(p / 'out') == t0, executor='g2_dev3')
    CO.save_json(out, res); print(json.dumps(res))


if __name__ == '__main__': main()
