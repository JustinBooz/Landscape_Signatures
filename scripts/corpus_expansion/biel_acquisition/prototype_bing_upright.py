"""Prototype: upright correction of Bing Streetside views from the recorded attitude (2026-10-01 distortion audit). Streetside
cubes are served un-levelled; the pass cuts the side faces directly, so the camera roll tilts the 0 and 180 degree views. Here:
cube (streetlevel ROW: front, right, back, left, top, bottom) -> equirectangular (equilib cube2equi 'horizon') -> the corpus
perspective sampler (Equi2Pers, fov 90, 518 px) with the panorama's roll and pitch as the rotation, both sign conventions tried;
the vertical-lean probe (known-answer checked) decides which convention levels the views."""
import math, sys
import numpy as np, pandas as pd
from streetlevel import streetside
from equilib import cube2equi, Equi2Pers, Equi2Equi
from PIL import Image, ImageDraw
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/archive_ingestion'); import reproject_fix as RF
sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/corpus_expansion/biel_acquisition'); import verify_tilt as V
O = '/home/jubooz/landscape_signatures/v2_data/biel_acquisition_20260930/distortion_audit'
YAWS = (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)


def main():
    a = pd.read_parquet(f'{O}/bing_attitude.parquet'); a['roll_deg'] = np.degrees(a.roll.astype(float)); a['pitch_deg'] = np.degrees(a.pitch.astype(float))
    city = np.hypot((a.lat - 47.137) * 111000, (a.lon - 7.246) * 75600) < 900
    c = pd.concat([a[city & (a.roll_deg.abs() > 5)].sort_values('roll_deg', key=abs, ascending=False).head(6), a[city & (a.roll_deg < -4)].head(3)])
    e2p = Equi2Pers(height=518, width=518, fov_x=90.0); res = []; keep = {}
    fmt = lambda t: ['n/a' if np.isnan(x) else f'{x:+.1f}' for x in t]
    for n, r in enumerate(c.itertuples()):
        p = streetside.find_panorama_by_id(int(r.id)); cube = streetside.get_panorama(p, zoom=min(2, p.max_zoom)); arr = np.transpose(np.asarray(cube.convert('RGB')), (2, 0, 1))
        equi = cube2equi(arr, cube_format='horizon', height=cube.height * 2, width=cube.height * 4)
        base_views = [np.asarray(RF.bing_side_face(cube, i, 90.0)) for i in range(4)]; out = dict(id=r.id, roll=r.roll_deg, pitch=r.pitch_deg, base=[V.vertical_tilt(v)[0] for v in base_views])
        for sr in (1, -1):
            for sp in (1, -1):
                level = Equi2Equi(height=equi.shape[1], width=equi.shape[2])(equi, rots={'roll': sr * float(r.roll), 'pitch': sp * float(r.pitch), 'yaw': 0.0})   # rotate the SPHERE (world frame) first
                views = [np.transpose(e2p(level, rots={'roll': 0.0, 'pitch': 0.0, 'yaw': y}), (1, 2, 0)).astype('uint8') for y in YAWS]                              # then cut views with yaw only
                out[(sr, sp)] = [V.vertical_tilt(v)[0] for v in views]
                if n == 0: keep[(sr, sp)] = views
        if n == 0: keep['base'] = base_views
        res.append(out); print(r.id, f'roll {r.roll_deg:+.1f} pitch {r.pitch_deg:+.1f}', 'as cropped', fmt(out['base']), '| (+roll,+pitch)', fmt(out[(1, 1)]), '| (-roll,-pitch)', fmt(out[(-1, -1)]), flush=True)
    for key in ('base', (1, 1), (1, -1), (-1, 1), (-1, -1)):
        f = np.array([o[key][i] for o in res for i in (0, 2) if not np.isnan(o[key][i])]); sd = np.array([o[key][i] for o in res for i in (1, 3) if not np.isnan(o[key][i])])
        print(key, 'front/back lean |median|', round(float(np.median(np.abs(f))), 2) if len(f) else None, 'n', len(f), '| side views |median|', round(float(np.median(np.abs(sd))), 2) if len(sd) else None, 'n', len(sd))
    S = 300; rows = (('as cropped by the pass', keep['base']), ('upright-corrected (+roll, +pitch)', keep[(1, 1)]), ('upright-corrected (-roll, -pitch)', keep[(-1, -1)]))
    W = Image.new('RGB', (4 * S, len(rows) * (S + 22)), (18, 18, 18)); dr = ImageDraw.Draw(W)
    for k, (lab, views) in enumerate(rows):
        dr.text((6, k * (S + 22) + 4), f'pano {c.iloc[0].id} roll {c.iloc[0].roll_deg:+.1f}: {lab}', fill=(235, 235, 235))
        for j, v in enumerate(views):
            im = Image.fromarray(v).resize((S, S)); d2 = ImageDraw.Draw(im)
            for x in range(30, S, 60): d2.line([(x, 0), (x, S)], fill=(255, 0, 0), width=1)
            W.paste(im, (j * S, k * (S + 22) + 22))
    W.save(f'{O}/bing_upright_correction_prototype.jpg', quality=92); print('sheet written')


if __name__ == '__main__': main()
