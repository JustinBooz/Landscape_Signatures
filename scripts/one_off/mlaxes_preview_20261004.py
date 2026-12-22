#!/usr/bin/env python3
"""Provisional global-axis preview of the multilevel candidate (user directive 2026-10-04 11:52). Claude, 2026-10-04.

PROVISIONAL: built before visual_fit, geography, calibration and the final test. It confirms nothing; axis IDs are neutral
and caption words are provisional associations. Calibration and test rows are never read; the formal naming stage is
not invoked; no stage receipt is written.

  freeze --card N  the tested production.freeze_axes() for the full candidate, through the checked reader of
                   mlaxes_stage_runner_20261003.py, at the batch layout production.run will use (512 views: its shared
                   provider ends at min(view_batch, run_resilient_trial bounds) = 512 after the H=4096 control), into
                   <out>/production/axes/<hash>/ so the formal visual_fit reuses the scene moments (freeze_axes resumes
                   from them when views and batch layout match). Requires the candidate trial converged with its
                   selection evaluation written.
  sample           training-only preview population (CPU): views of the 'fit' stream whose capture is drawn by a
                   keyed hash (rate 1/48), plus every fit view with a whole-view caption in the existing caption term
                   stores; manifest fields for image retrieval.
  score --card N   tested score.score_batch() scores of the sample in the frozen axes (checked reads), the example
                   selection rule below, and tested score.token_contributions() of every selected example on its axis.
  images           JPEGs of the selected examples through corpus_tars (the sanctioned reader), overlays (CPU).
  html             the preview page (CPU).

Example rule (fixed before any picture is looked at): for each of the leading N_AXES scene axes, over the hash sample,
capture-mass-weighted quantile bands low = [1 %, 3 %], middle = [49 %, 51 %], high = [97 %, 99 %] of the axis score;
inside a band, views ordered by a keyed hash of global_index, first N_PER_BAND with distinct captures. Extremes beyond
1 % / 99 % are excluded so that single outlier views do not stand for a pole; this is disclosed on the page.
"""
from __future__ import annotations
import argparse, hashlib, html as H, io, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP), str(R / 'scripts/one_off')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GEN = 'mlaxes_20261002'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
BASE = OUT / 'preview_global_axes_20261004'   # shared training sample
PV = BASE / 'candidate'                      # per-model outputs (set from --role)
ROLE = 'candidate'
SAMPLE_RATE, SAMPLE_KEY = 1 / 48, 'mlaxes-preview-20261004'
N_AXES, N_PER_BAND, K_STORE = 24, 6, 128
BANDS = dict(low=(0.01, 0.03), middle=(0.49, 0.51), high=(0.97, 0.99))
PREVIEW_BATCH = 512


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


def keyed_u(values, key):
    """Uniform [0,1) per value from blake2b(key:value): reproducible, independent of order and of the data."""
    out = np.empty(len(values), np.float64)
    for i, v in enumerate(values):
        out[i] = int.from_bytes(hashlib.blake2b(f'{key}:{int(v)}'.encode(), digest_size=8).digest(), 'big') / 2.0 ** 64
    return out


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def store_and_candidate():
    from explanatory_axes.multilevel import config as C, fit as F
    from explanatory_axes.multilevel.store import Store
    store = Store(C.generation(GEN))
    plan = json.loads((OUT / 'selection' / 'selection.json').read_text())['production_plan']
    cand = next(r for r in plan if r['role'] == ROLE and r['config']['stream'] == 'fit')
    cfg = F.TrialConfig.from_dict(cand['config'])
    return store, cfg


def axes_dir(store, cfg):
    return store.out / 'production' / 'axes' / cfg.hash()


def device_for(card):
    from explanatory_axes.multilevel import moments as MO
    args = SimpleNamespace(device='cuda', card=card, threads=8)
    MO.set_threads(args)
    return MO.device_of(args)


def candidate_ready(store, cfg):
    from explanatory_axes.multilevel import fit as F
    rec = F.trial_record(store, cfg)
    d = F.trial_dir(store, cfg)
    return bool(rec and rec.get('status') == 'converged' and (d / 'losses' / 'selection_summary.json').exists())


def install_checked_reader():
    import mlaxes_readahead_v2_20261003 as RA
    import mlaxes_stage_runner_20261003 as SR
    if not (RA.certified() and SR.certified()):
        raise SystemExit('read-ahead or stage-runner certification absent for the current module versions')
    SR.install()
    return RA, SR


# ------------------------------------------------------------------------------------------------------------ freeze
def cmd_freeze(a):
    from explanatory_axes.multilevel import fit as F, production as P
    RA, SR = install_checked_reader()
    store, cfg = store_and_candidate()
    if not candidate_ready(store, cfg):
        raise SystemExit(f'{ROLE} full fit not converged with its selection evaluation yet')
    device, devname = device_for(a.card)
    provider = F.StoreProvider(store, fit_batch=PREVIEW_BATCH, eval_batch=PREVIEW_BATCH)
    src = provider.source(cfg.stream, role='fit')
    assert int(src.info['batch_views']) == PREVIEW_BATCH, src.info
    repairs = OUT / 'orchestration' / 'readahead_repairs.log'
    n0 = sum(1 for _ in open(repairs)) if repairs.exists() else 0
    t0 = time.time()
    atomic_json(PV / 'freeze.json', dict(status='running', started=now(), trial=cfg.hash(), device=devname))
    rec = P.freeze_axes(store, cfg, device, provider, axes_dir(store, cfg))
    lines = open(repairs).read().splitlines()[n0:] if repairs.exists() else []
    atomic_json(PV / 'freeze.json', dict(status='complete', started=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0)),
                                         finished=now(), seconds=time.time() - t0, trial=cfg.hash(), device=devname,
                                         batch_views=PREVIEW_BATCH, record=rec, preview_module_sha256=MODULE_SHA256,
                                         runner_sha256=SR.MODULE_SHA256, readahead_sha256=RA.MODULE_SHA256,
                                         repairs_during=lines, reuse='production.run calls freeze_axes for this model '
                                         'with the same directory and 512-view layout; it resumes from scene_moments.pt'))
    print(f'[preview {now()}] axes frozen for {cfg.hash()[:12]} in {(time.time() - t0) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------------------------------------------------ sample
def caption_terms_for(store, fit_gi):
    """Whole-view caption terms of fit views from the existing caption term stores (naming.inventory, read-only)."""
    import pyarrow.parquet as pq
    from explanatory_axes.multilevel import naming as NM
    idx, _ = NM.inventory(store)
    idx = idx[idx.global_index.isin(fit_gi) & idx.association_eligible]     # the naming stage's own admission rule
    whole = idx.footprint.isna() | (idx.footprint.astype('float64') == float((1 << 64) - 1))
    idx = idx[whole]
    parts = []
    for cache, g in idx.groupby('cache'):
        t = pq.read_table(cache, columns=['image_uid', 'model', 'terms']).to_pandas()
        t = t[t.image_uid.isin(set(g.image_uid.astype(str)))]
        parts.append(t.merge(g[['image_uid', 'global_index', 'campaign']].drop_duplicates('image_uid'), on='image_uid'))
    terms = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['image_uid', 'model', 'terms',
                                                                                    'global_index', 'campaign'])
    terms['global_index'] = terms.global_index.astype(np.int64)
    return terms


def cmd_sample(a):
    import pyarrow.parquet as pq
    from explanatory_axes.multilevel import identity, config as C
    store, cfg = store_and_candidate()
    v = identity.load_views(store, 'fit', columns=['usable_bits', 'n_usable', 'capture_e', 'capture_n', 'source_code'])
    caps = np.unique(v.capture_id.to_numpy(np.int64))
    u = keyed_u(caps, SAMPLE_KEY)
    chosen = set(caps[u < SAMPLE_RATE].tolist())
    v['in_hash_sample'] = v.capture_id.isin(chosen)
    terms = caption_terms_for(store, set(v.global_index.tolist()))
    v['captioned'] = v.global_index.isin(set(terms.global_index.tolist()))
    s = v[v.in_hash_sample | v.captioned].copy()
    man = pq.read_table(C.INPUTS['manifest'], columns=['global_index', 'embedding_file', 'sample_key', 'image_type',
                                                        'image_uid', 'source', 'capture_date', 'lat', 'lon']).to_pandas()
    man = man[man.global_index.isin(set(s.global_index.tolist()))]
    s = s.merge(man, on='global_index', how='left', validate='one_to_one').sort_values('global_index')
    BASE.mkdir(parents=True, exist_ok=True)
    s.to_parquet(BASE / 'sample.parquet', index=False)
    terms.to_parquet(BASE / 'caption_terms.parquet', index=False)
    rec = dict(written=now(), fit_views=int(len(v)), fit_captures=int(len(caps)), hash_rate=SAMPLE_RATE, hash_key=SAMPLE_KEY,
               hash_sample_captures=int(len(chosen)), hash_sample_views=int(v.in_hash_sample.sum()),
               captioned_fit_views=int(v.captioned.sum()), caption_rows=int(len(terms)),
               caption_campaigns=sorted(terms.campaign.unique().tolist()) if len(terms) else [],
               sample_views=int(len(s)), population='training stream fit only (no selection, calibration or test rows)',
               preview_module_sha256=MODULE_SHA256)
    atomic_json(BASE / 'sample.json', rec)
    print(json.dumps(rec, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------------------ score
def load_instrument(store, cfg, device):
    import torch
    from explanatory_axes.multilevel import model as M
    d = axes_dir(store, cfg)
    state, _, ex = M.load_checkpoint(d / 'patch_state.pt', device=device)
    assert ex['trial_hash'] == cfg.hash()
    with np.load(d / 'axes.npz') as z:
        V = torch.as_tensor(z['scene_V'], dtype=torch.float64, device=device)
        mean = torch.as_tensor(z['scene_mean'], dtype=torch.float64, device=device)
        var = np.array(z['scene_variance']); pvar = np.array(z['patch_variance'])
    return state, V, mean, var, pvar


def wquantile(x, w, q):
    o = np.argsort(x, kind='stable'); c = np.cumsum(w[o]); c /= c[-1]
    return np.interp(q, c, x[o])


def select_examples(s, Z):
    """The fixed example rule (module docstring); returns rows (axis, band, global_index, rank_in_band)."""
    hs = s.in_hash_sample.to_numpy()
    w = s.omega.to_numpy(np.float64)
    hk = keyed_u(s.global_index.to_numpy(np.int64), SAMPLE_KEY + ':examples')
    rows, bands = [], {}
    for ax in range(N_AXES):
        z = Z[:, ax]
        for band, (q0, q1) in BANDS.items():
            lo, hi = wquantile(z[hs], w[hs], q0), wquantile(z[hs], w[hs], q1)
            bands[f'{ax}:{band}'] = (float(lo), float(hi))
            cand = np.flatnonzero(hs & (z >= lo) & (z <= hi))
            cand = cand[np.argsort(hk[cand], kind='stable')]
            seen = set()
            for i in cand:
                c = int(s.capture_id.iat[i])
                if c in seen:
                    continue
                seen.add(c)
                rows.append(dict(axis=ax, band=band, row=int(i), global_index=int(s.global_index.iat[i]),
                                 score=float(z[i]), rank=len(seen) - 1))
                if len(seen) >= N_PER_BAND:
                    break
    return pd.DataFrame(rows), bands


def cmd_score(a):
    import torch
    from explanatory_axes.multilevel import archive, score as SC
    RA, SR = install_checked_reader()
    store, cfg = store_and_candidate()
    device, devname = device_for(a.card)
    state, V, mean, var, pvar = load_instrument(store, cfg, device)
    s = pd.read_parquet(BASE / 'sample.parquet').sort_values('global_index').reset_index(drop=True)
    amap = archive.load_atom_map(store)
    om = s.omega.to_numpy(np.float64)
    t0 = time.time()
    Z = np.empty((len(s), K_STORE), np.float32); rank = np.empty(len(s), np.int32); k = 0
    for b in RA.readahead_batches(s, om, PREVIEW_BATCH, amap):
        z, d = SC.score_batch(b, state, V, mean)
        n = len(b.rows)
        assert np.array_equal(np.asarray(b.rows), s.global_index.to_numpy()[k:k + n])
        Z[k:k + n] = z[:, :K_STORE].float().cpu().numpy(); rank[k:k + n] = d['rank'].cpu().numpy(); k += n
    assert k == len(s)
    np.savez(PV / 'scores.npz', global_index=s.global_index.to_numpy(np.int64), Z=Z, rank=rank,
             scene_variance=var, patch_variance=pvar)
    ex, bands = select_examples(s, Z)
    # exact additive cell contributions of each example to its own axis (observed footprint held fixed)
    cells = np.full((len(ex), 64), np.nan); offsets = np.zeros(len(ex))
    for ax, g in ex.groupby('axis'):
        sub = s.iloc[g.row.to_numpy()].sort_values('global_index')
        order = {gi: j for j, gi in enumerate(sub.global_index.to_numpy())}
        for b in RA.readahead_batches(sub, sub.omega.to_numpy(np.float64), PREVIEW_BATCH, amap):
            tc = SC.token_contributions(b, state, V, mean, int(ax))
            for j, gi in enumerate(np.asarray(b.rows)):
                ii = g.index[g.global_index.to_numpy() == gi][0]
                cells[ex.index.get_loc(ii)] = tc['cells'][j]; offsets[ex.index.get_loc(ii)] = tc['offset']
    ex['offset'] = offsets
    ex.to_parquet(PV / 'examples.parquet', index=False)
    np.save(PV / 'example_cells.npy', cells)
    atomic_json(PV / 'score.json', dict(finished=now(), seconds=time.time() - t0, device=devname, views=int(len(s)),
                                       stored_axes=K_STORE, preview_axes=N_AXES, bands=bands, band_def=BANDS,
                                       per_band=N_PER_BAND, examples=int(len(ex)), preview_module_sha256=MODULE_SHA256,
                                       runner_sha256=SR.MODULE_SHA256, readahead_sha256=RA.MODULE_SHA256))
    print(f'[preview {now()}] scored {len(s)} views, {len(ex)} examples in {(time.time() - t0) / 60:.1f} min', flush=True)


# ------------------------------------------------------------------------------------------------------------ images
def square518(img):
    from s37c_region_crop_select import square518 as sq
    return sq(img)


def overlay(im, bits, cells=None, lim=1.0):
    """bits only: retained cells clear, masked cells dark hatched; with cells: diverging contribution shading."""
    from PIL import Image, ImageDraw
    base = square518(im.convert('RGB')).convert('RGBA'); layer = Image.new('RGBA', base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for c in range(64):
        r, col = divmod(c, 8); box = (round(col * 518 / 8), round(r * 518 / 8), round((col + 1) * 518 / 8),
                                      round((r + 1) * 518 / 8))
        if not (int(bits) >> c) & 1 or (cells is not None and not np.isfinite(cells[c])):
            d.rectangle(box, fill=(20, 20, 20, 205))
            for kk in range(0, 65, 16):
                d.line([(box[0], box[1] + kk), (box[0] + kk, box[1])], fill=(95, 95, 95, 220), width=2)
            continue
        if cells is not None:
            z = float(np.clip(cells[c] / lim, -1, 1))
            d.rectangle(box, fill=(230, 60, 30, int(30 + 160 * z)) if z > 0 else (30, 90, 230, int(30 + 160 * -z)),
                        outline=(255, 255, 255, 50))
    return Image.alpha_composite(base, layer).convert('RGB')


def cmd_images(a):
    from PIL import Image
    from corpus_tars import open_tar, member_name
    s = pd.read_parquet(BASE / 'sample.parquet').set_index('global_index')
    ex = pd.read_parquet(PV / 'examples.parquet'); cells = np.load(PV / 'example_cells.npy')
    img = PV / 'img'; img.mkdir(parents=True, exist_ok=True)
    rows = s.loc[ex.global_index.unique()].reset_index()
    from concurrent.futures import ThreadPoolExecutor

    def fetch(item):                              # one archive per task, sequential member scan, exact member names
        ef, g = item; want = {member_name(r): int(r.global_index) for r in g.itertuples()}; out = {}
        try:
            tf, path, status = open_tar(embedding_file=ef, stream=False)
            with tf:
                for m in tf:
                    if m.name in want:
                        out[want.pop(m.name)] = tf.extractfile(m).read()
                        if not want:
                            break
        except Exception as error:
            print(f'retrieval failed for {ef}: {error}', flush=True)
        return out
    got = {}
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(fetch, list(rows.groupby('embedding_file'))):
            got.update(part)
    lim = {ax: max(np.nanpercentile(np.abs(cells[ex.axis.to_numpy() == ax]), 98), 1e-12) for ax in ex.axis.unique()}
    receipts = []
    for j, r in ex.iterrows():
        gi = int(r.global_index); data = got.get(gi)
        if data is None:
            receipts.append(dict(global_index=gi, status='missing')); continue
        im = Image.open(io.BytesIO(data)); im.load()
        bits = int(s.at[gi, 'usable_bits'])
        tag = f'a{int(r.axis):02d}_{r.band}_{int(r["rank"])}'
        square518(im.convert('RGB')).resize((240, 240)).save(img / f'{tag}_photo.jpg', quality=86)
        overlay(im, bits).resize((240, 240)).save(img / f'{tag}_mask.jpg', quality=86)
        overlay(im, bits, cells[j], lim[int(r.axis)]).resize((240, 240)).save(img / f'{tag}_contrib.jpg', quality=86)
        receipts.append(dict(global_index=gi, status='ok', tag=tag, sha256=hashlib.sha256(data).hexdigest()))
    atomic_json(PV / 'images.json', dict(finished=now(), requested=int(len(ex)),
                                        retrieved=sum(r['status'] == 'ok' for r in receipts), receipts=receipts,
                                        contribution_scale='per axis: 98th percentile of |cell contribution| over its examples'))
    print(f'[preview {now()}] images: {sum(r["status"] == "ok" for r in receipts)}/{len(ex)}', flush=True)


# ------------------------------------------------------------------------------------------------------------ html
def term_associations(s, Z, terms, ax, top=12):
    """Training captioned views: terms over-represented among the highest vs lowest quintile of the axis score."""
    cap = s[s.captioned].reset_index()
    if not len(cap):
        return [], [], 0
    z = Z[cap['index'].to_numpy(), ax]
    q20, q80 = np.quantile(z, [0.2, 0.8])
    hi_gi, lo_gi = set(cap.global_index[z >= q80]), set(cap.global_index[z <= q20])
    t = terms[terms.global_index.isin(hi_gi | lo_gi)]
    per_view = {}                                  # a view counts once per term, however many captions it has
    for gi, tl in zip(t.global_index, t.terms):
        per_view.setdefault(int(gi), set()).update(map(str, tl))
    rows = [(w, gi in hi_gi) for gi, ws in per_view.items() for w in ws]
    if not rows:
        return [], [], len(cap)
    df = pd.DataFrame(rows, columns=['term', 'high'])
    n_hi, n_lo = max(len(hi_gi), 1), max(len(lo_gi), 1)
    g = df.groupby('term').high.agg(['sum', 'count'])
    g['hi'] = g['sum']; g['lo'] = g['count'] - g['sum']
    g = g[(g.hi + g.lo) >= 20]   # views
    g['lor'] = np.log((g.hi + 0.5) / (n_hi - g.hi + 0.5)) - np.log((g.lo + 0.5) / (n_lo - g.lo + 0.5))
    high = [(t_, int(r.hi), int(r.lo)) for t_, r in g.sort_values('lor', ascending=False).head(top).iterrows()]
    low = [(t_, int(r.hi), int(r.lo)) for t_, r in g.sort_values('lor').head(top).iterrows()]
    return high, low, len(cap)


def figures(s, Z, var, pvar):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = PV / 'fig'; fig.mkdir(exist_ok=True)
    f, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    share = var / var.sum()
    axs[0].semilogy(np.arange(1, len(var) + 1), share, lw=1); axs[0].set_xlabel('scene axis (variance order)')
    axs[0].set_ylabel('share of scene variance'); axs[0].set_title(f'all {len(var)} scene axes (training views)')
    axs[1].plot(np.arange(1, len(var) + 1), np.cumsum(share), lw=1); axs[1].set_xlabel('scene axis')
    axs[1].set_ylabel('cumulative share'); axs[1].axvline(N_AXES, color='grey', ls=':', lw=1)
    axs[1].set_title('cumulative; dotted line = axes shown below (display only)')
    f.tight_layout(); f.savefig(fig / 'spectrum.png', dpi=110); plt.close(f)
    import geopandas as gpd
    ch = gpd.read_file(R / 'geodata' / 'switzerland.geojson')
    hs = s.in_hash_sample.to_numpy()
    for ax in range(N_AXES):
        f, a_ = plt.subplots(figsize=(4.6, 3.0))
        ch.boundary.plot(ax=a_, color='#999', lw=0.6)
        z = Z[hs, ax]; lim = np.nanpercentile(np.abs(z), 98)
        a_.scatter(s.lon[hs], s.lat[hs], c=np.clip(z, -lim, lim), cmap='RdBu_r', s=0.3, alpha=0.6, linewidths=0)
        a_.set_axis_off(); a_.set_aspect(1 / np.cos(np.radians(46.8)))
        f.tight_layout(pad=0.1); f.savefig(fig / f'map_a{ax:02d}.png', dpi=110); plt.close(f)


def cmd_html(a):
    store, cfg = store_and_candidate()
    s = pd.read_parquet(BASE / 'sample.parquet').sort_values('global_index').reset_index(drop=True)
    z = np.load(PV / 'scores.npz'); Z, var, pvar = z['Z'], z['scene_variance'], z['patch_variance']
    assert np.array_equal(z['global_index'], s.global_index.to_numpy())
    ex = pd.read_parquet(PV / 'examples.parquet'); terms = pd.read_parquet(BASE / 'caption_terms.parquet')
    smp = json.loads((BASE / 'sample.json').read_text()); sc = json.loads((PV / 'score.json').read_text())
    fr = json.loads((PV / 'freeze.json').read_text())
    figures(s, Z, var, pvar)
    sidx = s.set_index('global_index')
    share = var / var.sum()
    e = lambda x: H.escape(str(x))
    body = [f"""<h1>Provisional global-axis preview</h1>
<p class="warn"><b>Provisional.</b> Built before <code>visual_fit</code>, geography, calibration and the final test. It
confirms nothing. Axis IDs are neutral; caption words are provisional associations measured in training captions, not
names. Calibration and test rows were not read. Preview completion is not scientific confirmation.</p>
<p>Model: {e(ROLE)} full fit <code>{e(cfg.hash()[:12])}</code> (H={cfg.H}, Q={cfg.Q}, α={cfg.alpha}), fitted on the training
stream <i>fit</i> ({smp['fit_views']:,} views, {smp['fit_captures']:,} captures, equal recorded-capture mass). Axes from the
tested <code>production.freeze_axes</code> over every training view (batch layout of the formal stage), all retained token
locations, checked reads; {fr['record']['scene_dimensions']} scene axes retained (the display of {N_AXES} below is a page
choice, not a dimensional cutoff). The 95.83 % figure of the selection is numerical projection retention of the atom
space; it is not landscape coverage by these axes.</p>
<p>Example population: training views of captures drawn by a keyed hash (rate 1/48: {smp['hash_sample_captures']:,}
captures, {smp['hash_sample_views']:,} views). Rule fixed before pictures were viewed: per axis, capture-mass-weighted score
bands low 1–3 %, middle 49–51 %, high 97–99 % of the hash sample; inside a band, views in keyed-hash order, first
{N_PER_BAND} with distinct captures. Each card: photograph (518-px centre square as the model sees it), retained cells
(masked cells hatched), and the exact additive contribution of each retained cell to this axis score with the observed
footprint held fixed (red raises, blue lowers; scale per axis = 98th percentile over its examples). Maps: the hash sample
coloured by axis score. Terms: whole-view training captions ({smp['captioned_fit_views']:,} captioned training views;
stores {e(', '.join(smp['caption_campaigns']))}); terms over-represented in the highest vs lowest score quintile
(log-odds, at least 20 views), verbatim; counts are captioned views in the high / low quintile.</p>
<img src="fig/spectrum.png" class="wide">"""]
    for ax in range(N_AXES):
        hi, lo, ncap = term_associations(s, Z, terms, ax)
        body.append(f'<h2>A{ax + 1:02d} <span class="sub">share of scene variance {share[ax] * 100:.2f} %</span></h2>'
                    f'<div class="row"><img src="fig/map_a{ax:02d}.png" class="map"><div class="terms">'
                    f'<b>high-score terms</b> ' + ', '.join(f'{e(t)} ({h}/{l})' for t, h, l in hi) +
                    f'<br><b>low-score terms</b> ' + ', '.join(f'{e(t)} ({h}/{l})' for t, h, l in lo) +
                    f'<br><span class="sub">provisional associations from {ncap:,} captioned training views</span></div></div>')
        for band in ('low', 'middle', 'high'):
            g = ex[(ex.axis == ax) & (ex.band == band)].sort_values('rank')
            body.append(f'<div class="band"><div class="bl">{band}</div>')
            for _, r in g.iterrows():
                gi = int(r.global_index); row = sidx.loc[gi]; tag = f'a{ax:02d}_{band}_{int(r["rank"])}'
                body.append(f'<div class="card"><img src="img/{tag}_photo.jpg"><img src="img/{tag}_mask.jpg">'
                            f'<img src="img/{tag}_contrib.jpg"><div class="cap">score {r.score:+.3f} · '
                            f'{int(row.n_usable)}/64 cells · {e(row.source)} · {e(str(row.capture_date)[:10])}</div></div>')
            body.append('</div>')
    css = """body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#222;background:#fafafa}h1{margin:0 0 8px}
h2{margin:28px 0 6px}.sub{color:#777;font-weight:normal;font-size:13px}.warn{background:#fff3cd;padding:8px 12px;
border-left:4px solid #e0a800}.wide{max-width:100%}.row{display:flex;gap:16px;align-items:flex-start}.map{width:340px}
.terms{font-size:13px;max-width:700px}.band{display:flex;gap:8px;overflow-x:auto;margin:6px 0;align-items:stretch}
.bl{writing-mode:vertical-rl;transform:rotate(180deg);color:#555;font-size:12px}.card{background:#fff;border:1px solid
#ddd;padding:4px;flex:0 0 auto}.card img{width:120px;height:120px;margin-right:2px}.cap{font-size:11px;color:#555;
max-width:370px}"""
    page = f'<!doctype html><html><head><meta charset="utf-8"><title>Global axis preview</title><style>{css}</style>' \
           f'</head><body>{"".join(body)}<p class="sub">generated {now()} · module {MODULE_SHA256[:12]}</p></body></html>'
    (PV / 'index.html').write_text(page)
    atomic_json(PV / 'preview.json', dict(written=now(), page=str(PV / 'index.html'), axes_shown=N_AXES, provisional=True,
                                         calibration_accessed=False, test_accessed=False, receipts_written=False))
    print(f'[preview {now()}] page {PV / "index.html"}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='mode', required=True)
    for m in ('freeze', 'score'):
        x = sp.add_parser(m); x.add_argument('--card', type=int, required=True); x.add_argument('--role', default='candidate')
    for m in ('images', 'html'):
        x = sp.add_parser(m); x.add_argument('--role', default='candidate')
    sp.add_parser('sample')
    a = ap.parse_args()
    if getattr(a, 'role', None):
        ROLE = a.role; PV = BASE / ROLE; PV.mkdir(parents=True, exist_ok=True)
    dict(freeze=cmd_freeze, sample=cmd_sample, score=cmd_score, images=cmd_images, html=cmd_html)[a.mode](a)
