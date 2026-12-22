#!/usr/bin/env python3
"""Completed-reuse proof of the executed a38 pano_tranche2 run (Codex a37 release; derived from a33_reuse_evidence.py). Two independent re-runs of
the exact execution recipe against the completed run directory:
  1. in-process, with refusing counters on the producer, pano_align_v2.align, the depth store, tar / PIL opens and sockets; plus the full file
     tree of the run directory and the exposure history, taken before and after;
  2. under scripts/acquisition/run_guarded.py (no network, no tar / PIL / cv2 open, no protected corpus open), as a subprocess.
Both must return the identical run record; no counter may move; no file or history event may change.

  a38_reuse_evidence.py --out a38_reuse_evidence.json"""
import argparse, json, os, socket, subprocess, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, pano_tranche_v2 as PT, pano_align_v2 as PA

W, B = CO.WORK, CO.BULK; EXE = W / 'acquisition_recipe_a37_pano_execution.json'; OUT = B / 'a37_pano'; SD = OUT / PT.S_RUN.name; IM = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images'); ROOT = Path(__file__).resolve().parents[2]


def tree(d): return {str(p.relative_to(d)): (p.stat().st_size, CO.sha(p)) for p in sorted(Path(d).rglob('*')) if p.is_file()}


def state(r):
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); hs = H.state()
    finally: H.__exit__()
    return dict(history=hs, tree=tree(SD))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; r = CO.load_json(EXE); rec = CO.load_json(SD / f'{PT.S_RUN.name}.json'); calls = dict(producer=0, align=0, depth_store=0, tar=0, image=0, socket=0)
    def counter(k):
        def f(*x, **y): calls[k] += 1; raise AssertionError(f'{k} attempted on completed reuse')
        return f
    import PIL.Image as PI
    old = (CM.produce_features, PA.align, PT.depth_store, tarfile.open, PI.open, socket.getaddrinfo, socket.socket.connect)
    CM.produce_features, PA.align, PT.depth_store, tarfile.open, PI.open, socket.getaddrinfo, socket.socket.connect = counter('producer'), counter('align'), counter('depth_store'), counter('tar'), counter('image'), counter('socket'), counter('socket')
    logs = []; s0 = state(r)
    try: got = PT.run(r, CO.sha(EXE), OUT, log=logs.append)
    finally: CM.produce_features, PA.align, PT.depth_store, tarfile.open, PI.open, socket.getaddrinfo, socket.socket.connect = old
    s1 = state(r); inproc = dict(identical_record=got == rec, calls=calls, history_unchanged=s0['history'] == s1['history'], files_unchanged=s0['tree'] == s1['tree'], files=len(s0['tree']), log=logs)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'); s2 = state(r)
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(EXE), '--out', str(OUT), 'pano_tranche_v2'], capture_output=True, text=True, env=env, cwd=str(ROOT))
    s3 = state(r); guard = json.loads(q.stdout.strip().splitlines()[-1]) if q.returncode == 0 else None
    guarded = dict(rc=q.returncode, guard=guard, record_unchanged=CO.load_json(SD / f'{PT.S_RUN.name}.json') == rec, history_unchanged=s2['history'] == s3['history'], files_unchanged=s2['tree'] == s3['tree'], stderr_tail=q.stderr[-400:] if q.returncode else '')
    res = dict(schema='a38-reuse-evidence-v1', at=CO.now(), execution_recipe=dict(path=str(EXE), sha256=CO.sha(EXE)), run_record=dict(path=str(SD / f'{PT.S_RUN.name}.json'), sha256=CO.sha(SD / f'{PT.S_RUN.name}.json')), in_process=inproc, guarded=guarded)
    ok = inproc['identical_record'] and not any(calls.values()) and inproc['history_unchanged'] and inproc['files_unchanged'] and q.returncode == 0 and guard['refused_attempts'] == [] and guarded['record_unchanged'] and guarded['history_unchanged'] and guarded['files_unchanged']
    res['ok'] = bool(ok); CO.save_json(out, res); print(json.dumps(dict(ok=res['ok'], calls=calls, files=inproc['files'], guard=guard)))
    if not ok: raise SystemExit('completed reuse did not prove read-only identical reuse')


if __name__ == '__main__': main()
