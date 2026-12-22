"""Distortion audit of the reprojected Biel panorama crops (user 2026-10-01: "ensure that none of the new images are distorted";
Bing first). The corpus's pixel-level distortion gate is weak (crop_qc AUROC 0.75; line-bow inert on photographs), so this
audit measures GEOMETRY directly and puts the crops in front of a reader:
  seam continuity   the four fov90 crops of a panorama are the side faces of a cube (Bing) or 90-degree perspective views at
                    yaws 0/90/180/270 (Google): the right edge of view i and the left edge of view i+1 are the SAME rays, so
                    their pixel columns must agree (row-profile correlation, mean absolute difference). Wrong face order,
                    a rotated / flipped face, a wrong field of view or a non-rectilinear projection all break it. Controls:
                    the same edges against the opposite view (must be low) and the reversed order (detects mirrored order).
  uprightness       share of crops whose top third is brighter than the bottom third (sky up), and the share of crops that
                    are near-uniform or mostly black (up / down faces, padding wedges).
  internal seams    strongest row / column discontinuity inside a crop relative to its neighbours (tile-stitch seams).
  qc flags          the pass's own flags (frac_black / near_uniform / border_black / magenta) recomputed per crop.
  contact sheets    random panoramas and the panoramas with the WORST seam continuity / most flags, four views per row.
Usage: verify_distortion.py --source bing|google [--n 400] [--tars 0]   (reads the fov90 tars by streaming)
"""
import argparse, io, json, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
REPO = Path('/home/jubooz/landscape_signatures'); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion'))
PIX = Path('/media/jubooz/Data_1/biel_acquisition_20260930'); OUT = REPO / 'v2_data/biel_acquisition_20260930/distortion_audit'
ORDER = [('0_180', 'img1'), ('90_270', 'img1'), ('0_180', 'img2'), ('90_270', 'img2')]   # headings 0, 90, 180, 270 (cube side faces 0, 1, 2, 3)
def log(m): print(f'[verify {time.strftime("%H:%M:%S")}] {m}', flush=True)


def edge_pair(a, b, w=3):
    """Right edge strip of a against left edge strip of b: row-profile correlation and mean abs difference (gray, 0..255)."""
    ra = a[:, -w:].mean(1); lb = b[:, :w].mean(1)
    if ra.std() < 1e-3 or lb.std() < 1e-3: return np.nan, float(np.abs(ra - lb).mean())
    return float(np.corrcoef(ra, lb)[0, 1]), float(np.abs(ra - lb).mean())


def internal_seam(g):
    """Strongest internal row/column step relative to the median step (a stitched-tile seam shows as an isolated large step)."""
    dc = np.abs(np.diff(g, axis=1)).mean(0); dr = np.abs(np.diff(g, axis=0)).mean(1); inner = slice(8, -8)
    return float(max(dc[inner].max() / (np.median(dc) + 1e-6), dr[inner].max() / (np.median(dr) + 1e-6)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--n', type=int, default=400); ap.add_argument('--root', default=None); ap.add_argument('--tag', default=''); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
    import reproject_fix as RF
    root = Path(a.root) if a.root else PIX / 'corrected_crops' / a.source; tars = sorted((root / 'fov90').glob('*.tar')); rng = np.random.default_rng(a.seed)
    st = None
    if (root / 'status').exists():
        fs = sorted((root / 'status').glob('status-*.parquet'))
        if fs: st = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    flagged = set(st[pd.to_numeric(st.qc_fail_imgs, errors='coerce').fillna(0) > 0].pano_id.astype(str)) if st is not None and 'qc_fail_imgs' in st else set()
    # pass 1: list panoramas per tar (streaming headers), then draw the sample: n random + up to n/2 flagged
    panos = {}
    for t in tars:
        with tarfile.open(t, 'r|') as tf:
            for m in tf:
                if m.name.endswith('.img1.jpg') and 'unified_' in m.name: pid = m.name.split('unified_', 1)[1].rsplit('_', 2)[0]; panos.setdefault(pid, t.name)
    allp = sorted(panos); log(f'{a.source}: {len(allp)} panoramas in {len(tars)} fov90 tars; flagged by the pass {len(flagged & set(allp))}')
    rand = set(rng.choice(allp, min(a.n, len(allp)), replace=False)); fl = sorted(flagged & set(allp)); flag_s = set(rng.choice(fl, min(a.n // 2, len(fl)), replace=False)) if fl else set(); want = rand | flag_s
    imgs = {}
    for t in tars:
        with tarfile.open(t, 'r|') as tf:
            for m in tf:
                if not m.name.endswith('.jpg') or 'unified_' not in m.name: continue
                pid = m.name.split('unified_', 1)[1].rsplit('_', 2)[0]
                if pid not in want: continue
                suf = '_'.join(m.name.split('unified_', 1)[1].rsplit('.', 2)[0].rsplit('_', 2)[1:]); tag = m.name.rsplit('.', 2)[1]
                imgs.setdefault(pid, {})[(suf, tag)] = np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB'))
    rows = []
    for pid, d in imgs.items():
        if not all(k in d for k in ORDER): rows.append(dict(pano_id=pid, complete=False)); continue
        V = [d[k] for k in ORDER]; G = [v.astype(np.float32).mean(2) for v in V]
        adj = [edge_pair(G[i], G[(i + 1) % 4]) for i in range(4)]; rev = [edge_pair(G[i], G[(i - 1) % 4]) for i in range(4)]; opp = [edge_pair(G[i], G[(i + 2) % 4]) for i in range(4)]
        flags = [RF.crop_qc_flags(v) for v in V]; up = [float(g[: g.shape[0] // 3].mean() > g[-g.shape[0] // 3:].mean()) for g in G]
        rows.append(dict(pano_id=pid, complete=True, random=pid in rand, pass_flagged=pid in flagged, seam_corr_min=float(np.nanmin([c for c, _ in adj])), seam_corr_mean=float(np.nanmean([c for c, _ in adj])), seam_mad_mean=float(np.mean([m for _, m in adj])), rev_corr_mean=float(np.nanmean([c for c, _ in rev])), opp_corr_mean=float(np.nanmean([c for c, _ in opp])), opp_mad_mean=float(np.mean([m for _, m in opp])),
                         sky_up_share=float(np.mean(up)), n_flagged=sum(1 for f in flags if f), flags=';'.join(sorted({x for f in flags for x in f})), black_frac_max=float(max((g < 10).mean() for g in G)), internal_seam_max=float(max(internal_seam(g) for g in G)), std_min=float(min(g.std() for g in G))))
    df = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); tagp = f'{a.source}{a.tag}'; df.to_parquet(OUT / f'{tagp}_seams.parquet', index=False)
    c = df[df.complete.astype(bool)].copy(); c['random'] = c['random'].astype(bool); c['pass_flagged'] = c['pass_flagged'].astype(bool); r = c[c['random']]   # 'flags' is a column name: never use attribute access (DataFrame.flags is pandas metadata)
    summ = dict(source=a.source, root=str(root), panoramas=len(allp), sampled_random=int(len(r)), sampled_flagged=int((c.pass_flagged & ~c.random).sum()), incomplete=int((~df.complete).sum()),
                random=dict(seam_corr_median=float(r.seam_corr_mean.median()), seam_corr_p05=float(r.seam_corr_mean.quantile(0.05)), seam_corr_min_p05=float(r.seam_corr_min.quantile(0.05)), seam_mad_median=float(r.seam_mad_mean.median()), reversed_order_corr_median=float(r.rev_corr_mean.median()), opposite_corr_median=float(r.opp_corr_mean.median()), opposite_mad_median=float(r.opp_mad_mean.median()), share_seam_corr_below_0p5=float((r.seam_corr_mean < 0.5).mean()), sky_up_share=float(r.sky_up_share.mean()), share_any_flag=float((r.n_flagged > 0).mean()), flags=r['flags'][r['flags'] != ''].value_counts().head(6).to_dict(), internal_seam_p95=float(r.internal_seam_max.quantile(0.95))),
                flagged=dict(n=int(c.pass_flagged.sum()), seam_corr_median=float(c[c.pass_flagged].seam_corr_mean.median()) if c.pass_flagged.any() else None, flags=c[c.pass_flagged]['flags'].value_counts().head(6).to_dict(), black_frac_max_median=float(c[c.pass_flagged].black_frac_max.median()) if c.pass_flagged.any() else None))
    (OUT / f'{tagp}_summary.json').write_text(json.dumps(summ, indent=1)); log(json.dumps(summ))
    # contact sheets: random, worst seam continuity, flagged
    def sheet(pids, name, cap):
        pids = list(pids)[:12]
        if not pids: return
        S = 259; W = Image.new('RGB', (4 * S, len(pids) * S), (20, 20, 20))
        for r_, pid in enumerate(pids):
            for k, key in enumerate(ORDER): W.paste(Image.fromarray(imgs[pid][key]).resize((S, S)), (k * S, r_ * S))
        W.save(OUT / f'{tagp}_{name}.jpg', quality=88); (OUT / f'{tagp}_{name}.txt').write_text(cap + '\n' + '\n'.join(f'{pid}: seam corr {c.set_index("pano_id").loc[pid].seam_corr_mean:.2f}, flags {c.set_index("pano_id").loc[pid]["flags"]}' for pid in pids))
    sheet(r.sample(min(12, len(r)), random_state=1).pano_id, 'sheet_random', 'random panoramas; columns = headings 0 / 90 / 180 / 270')
    sheet(r.sort_values('seam_corr_mean').pano_id, 'sheet_worst_seams', 'the 12 lowest seam-continuity panoramas of the random sample')
    sheet(c[c.pass_flagged].sort_values('black_frac_max', ascending=False).pano_id, 'sheet_flagged_darkest', 'pass-flagged panoramas, darkest first')
    sheet(c[c.pass_flagged].sample(min(12, int(c.pass_flagged.sum())), random_state=2).pano_id if c.pass_flagged.any() else [], 'sheet_flagged_random', 'pass-flagged panoramas, random')
    sheet(r.sort_values('internal_seam_max', ascending=False).pano_id, 'sheet_internal_seams', 'the 12 strongest internal row/column steps of the random sample')


if __name__ == '__main__': main()
