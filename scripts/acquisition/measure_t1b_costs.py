#!/usr/bin/env python3
"""Resource evidence for the T1b adapter (a15), measured on SYNTHETIC crops only. No corpus pixel, no network, no GPU.

  * producer: the accepted bound producer (encounter_data.camera.produce_features in the pinned runtime) on N synthetic 518 x 518 crops, timed
    per view, with its peak RSS (the producer subprocess tree, from /usr/bin/time -v is unavailable: the child's ru_maxrss);
  * matching: the accepted matcher (match_pose, effective support) timed per pair on two pair kinds:
      - 'related': a crop against its own shifted / rescaled re-render, so ratio matching, RANSAC and recoverPose all run (the expensive path);
      - 'unrelated': two different crops (early exits);
    with the peak RSS of one matching worker;
  * the maximum per-pair time over both kinds is the forecast basis (never a threshold).

  measure_t1b_costs.py --out a15_t1b_cost_evidence.json [--views 64] [--pairs 120]"""
import argparse, io, json, os, resource, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO
from encounter_data import camera as CM


def crops(tmp, n, seed=7):
    """n base crops and n re-renders (each base shifted 9 px and rescaled 0.97: a nearby, overlapping view)."""
    from PIL import Image, ImageDraw
    tp = tmp / 'crops.tar'; ims = []
    for i in range(n):
        im = Image.new('RGB', (560, 560), (200, 200, 200)); d = ImageDraw.Draw(im); rng = np.random.default_rng(seed + i)
        for _ in range(400): x0, y0 = rng.integers(0, 540, 2); w, h = rng.integers(4, 30, 2); g = int(rng.integers(20, 235)); (d.rectangle if rng.random() < 0.5 else d.ellipse)((int(x0), int(y0), int(x0 + w), int(y0 + h)), fill=(g, int(rng.integers(20, 235)), g))
        for x in range(15 + 5 * i, 560, 37): d.line((x, 5, x, 555), fill=(20, 20, 20), width=2)
        ims.append(im.crop((0, 0, 518, 518))); ims.append(im.crop((9, 9, 543, 543)).resize((518, 518)))
    with tarfile.open(tp, 'w') as tf:
        for k, im in enumerate(ims):
            b = io.BytesIO(); im.save(b, 'JPEG', quality=92); data = b.getvalue(); ti = tarfile.TarInfo(f'x{k}.jpg'); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    with tarfile.open(tp) as tf: members = [(tf.getmember(f'x{k}.jpg').offset_data, tf.getmember(f'x{k}.jpg').size) for k in range(len(ims))]
    script = "import sys,hashlib,json; sys.path.insert(0,'scripts/cloud/biel'); from pixels import decode\nfor p,o,n in json.load(sys.stdin):\n f=open(p,'rb'); f.seek(o); a,w,h=decode(f.read(n)); print(hashlib.sha256(a.tobytes()).hexdigest())"
    cp = subprocess.run([CM.PINNED_PYTHON, '-c', script], input=json.dumps([(str(tp), o, s) for o, s in members]), text=True, capture_output=True, cwd=str(CO.SOURCE_ROOT), check=True)
    dg = cp.stdout.split()
    return [dict(key=f'syn{k:04d}', archive_path=str(tp), offset_data=int(o), size=int(s), expected_pixel_sha256=dg[k], fov_deg=66.5, face_name='front', pitch=0.0, roll=0.0) for k, (o, s) in enumerate(members)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--views', type=int, default=64); ap.add_argument('--pairs', type=int, default=120); a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else CO.WORK / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': sys.exit('refused: run with CUDA_VISIBLE_DEVICES= (CPU only)')
    with tempfile.TemporaryDirectory(prefix='t1b_cost_', dir=str(Path(os.environ.get('CLAUDE_JOB_DIR', '/tmp')) / 'tmp')) as td:
        td = Path(td); its = crops(td, a.views // 2)
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss; t0 = time.time(); _, prod = CM.produce_features(its, td / 'features', 4, lambda *x: None); t_prod = time.time() - t0
        child_rss_gib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20
        ids = {it['key']: CM.item_identity(it) for it in its}; F = CM.Features(td / 'features', set(ids), identities=ids, binding=CM.feature_binding())
        kp = [len(F[k][0]) for k in ids]; keys = sorted(ids); rel = [(keys[2 * i], keys[2 * i + 1]) for i in range(len(keys) // 2)]; unrel = [(keys[2 * i], keys[(2 * i + 4) % len(keys)]) for i in range(len(keys) // 2)]
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20; times = dict(related=[], unrelated=[]); oks = dict(related=0, unrelated=0)
        for kind, prs in (('related', rel), ('unrelated', unrel)):
            for j in range(a.pairs // 2):
                x, y = prs[j % len(prs)]; t1 = time.perf_counter(); m = CM.match_pose(F[x], F[y], 66.5, 66.5); times[kind].append(time.perf_counter() - t1); oks[kind] += int(m['ok'])
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        rec = dict(schema='a15-t1b-cost-evidence-v1', at=CO.now(), synthetic_only=True, corpus_pixels_read=0, network=0, gpu=0, host_cpus=os.cpu_count(),
                   producer=dict(views=len(its), workers=4, seconds=round(t_prod, 2), seconds_per_view=round(t_prod / len(its), 4), produced=prod['produced'], keypoints_median=int(np.median(kp)), keypoints_min=int(min(kp)), child_peak_rss_gib=round(child_rss_gib, 3), runtime=prod['runtime']),
                   matching={k: dict(pairs=len(v), ok=oks[k], seconds_median=round(float(np.median(v)), 4), seconds_p95=round(float(np.percentile(v, 95)), 4), seconds_max=round(float(max(v)), 4)) for k, v in times.items()},
                   match_seconds_per_pair_max=round(float(max(max(v) for v in times.values())), 4), match_peak_rss_gib_single_process=round(rss1, 3), driver_rss_gib_before_matching=round(rss0, 3),
                   statement='synthetic crops only (the T1 producer time on real crops, 0.0227 s / view, is the cross-check); matching forecasts use the maximum per-pair time of both kinds; forecasts, never thresholds')
    CO.save_json(out, rec); print(out, CO.sha(out)); print(json.dumps({k: rec[k] for k in ('producer', 'matching', 'match_seconds_per_pair_max', 'match_peak_rss_gib_single_process')}, default=str))


if __name__ == '__main__': main()
