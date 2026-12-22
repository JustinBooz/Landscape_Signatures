"""First, resumable Swiss conditional-geography fit and photographic review.

Uses the separately prepared, bound full-coordinate cohorts. Original outer
calibration/test features are never opened. Sampling, hidden width and mixture
counts are computational settings, not landscape categories or resolution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape, mapping
import torch

from scripts.one_off.plonk_localizability_density_20261012 import log_prob, scale_covariance, sample
from scripts.one_off.plonk_localizability_evaluate_20261012 import evaluate_conditioned

CENTER = np.array([2660000., 1190000.])
SCALE = 100000.
SEED = 20261012
ARCHIVE = Path('/media/jubooz/DISK_2/proxy_data/bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip')
MEMBER = 'ag-b-00.03-875-gg25/Historized boundaries G1 20250101/Country_G1_20250101_2056.geojson'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def native(x):
    if isinstance(x, dict):
        return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [native(v) for v in x]
    if isinstance(x, np.ndarray):
        return native(x.tolist())
    if isinstance(x, np.generic):
        return native(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(native(data), indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def rank_ids(values, salt):
    return np.array([int.from_bytes(hashlib.blake2b(
        f'{SEED}:{salt}:{int(v)}'.encode(), digest_size=8).digest(), 'little') for v in values], dtype=np.uint64)


def model_sha(model):
    """Bind inference caches to actual parameter/buffer bytes, not architecture."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode()); h.update(value.tobytes())
    return h.hexdigest()


def verify_prepared(out, prepared, names):
    """The small selected cohort can be rehashed without reading outer-test data."""
    for name in names:
        record = prepared['files'][name]
        path = out / name
        if path.resolve() != Path(record['path']).resolve():
            raise RuntimeError(f'Prepared file path differs: {name}')
        if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
            raise RuntimeError(f'Prepared file content changed: {name}')


def country(out):
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = z.read(MEMBER)
    obj = json.loads(raw)
    assert '2056' in str(obj.get('crs', {})), 'Require declared LV95 source'
    selected = [f for f in obj['features'] if f['properties'].get('CODE_ISO') == 'CH']
    if len(selected) != 1:
        raise RuntimeError('Country boundary source must contain exactly one CH feature')
    polygon = shapely.union_all([shape(f['geometry']) for f in selected])
    assert polygon.is_valid and not polygon.is_empty
    assert 41000 < polygon.area / 1e6 < 41500, 'Unexpected Swiss boundary area'
    rec = dict(archive=str(ARCHIVE), archive_sha256=sha(ARCHIVE), member=MEMBER,
               member_sha256=hashlib.sha256(raw).hexdigest(), area_km2=polygon.area / 1e6,
               bounds=polygon.bounds, crs='EPSG:2056', feature_selector='CODE_ISO == CH',
               selected_features=len(selected), source_features=len(obj['features']))
    write(out / 'SWISS_SUPPORT.json', rec)
    write(out / 'swiss_support.geojson', {'type': 'Feature', 'properties': rec, 'geometry': mapping(polygon)})
    shapely.prepare(polygon)
    return polygon, rec


def load_split(out, name, polygon):
    meta = pd.read_parquet(out / f'{name}.parquet')
    x = np.load(out / f'{name}.npy', mmap_mode='r')
    assert x.shape == (len(meta), 2112) and x.dtype == np.float32
    assert np.array_equal(meta.score_row.to_numpy(), np.arange(len(meta))), 'Score/metadata row binding differs'
    assert np.all(np.diff(meta.capture_id.to_numpy(np.int64)) > 0)
    rawxy = meta[['capture_e', 'capture_n']].to_numpy(np.float64)
    inside = shapely.intersects_xy(polygon, rawxy[:, 0], rawxy[:, 1])
    xy = ((rawxy - CENTER) / SCALE).astype(np.float32)
    return x, xy, meta, np.flatnonzero(inside)


def input_statistics(x, idx):
    if not len(idx):
        raise ValueError('No in-domain training captures')
    total = np.zeros(x.shape[1], np.float64)
    sq = 0.
    for a in range(0, len(idx), 4096):
        b = np.asarray(x[idx[a:a+4096]], dtype=np.float64)
        if not np.isfinite(b).all():
            raise ValueError('Nonfinite input coordinates')
        total += b.sum(0)
        sq += np.square(b).sum()
    mean = total / len(idx)
    rms = math.sqrt(max(0., sq / (len(idx) * x.shape[1]) - np.mean(mean**2)))
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError('Training profiles have no finite positive scalar RMS')
    return mean.astype(np.float32), rms


@torch.no_grad()
def params_for(model, kind, x, idx):
    if kind == 'prior':
        return model(len(idx))
    return model(torch.from_numpy(np.array(x[idx], dtype=np.float32)))


@torch.no_grad()
def prior_metrics(model, temperature, polygon, seed=SEED):
    p = scale_covariance(model(1), temperature)
    return evaluate_conditioned(p, None, polygon, CENTER, SCALE,
        torch.Generator().manual_seed(seed), pilot_samples=0,
        min_samples=131072, max_samples=131072, min_accepted=1024)


@torch.no_grad()
def score_nll_rows(model, kind, x, xy, idx, polygon, T=1., *, seed=SEED):
    """Fast national log-score selection: sample Z, evaluate density only at truth.

    No sample-cloud density evaluation, entropy, HPD calculation or distance
    curves. A prior has one shared 131,072-draw Z estimate; the conditional has
    an independent 128-draw pilot then 1,024–65,536 fresh draws per query.
    The pilot allocates more draws for low in-country mass. Failed normalizations stay
    missing and must disqualify a selection mean rather than be dropped.
    ``idx`` must be drawn from load_split's float64 national-admission indices.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if not len(idx):
        raise ValueError('Cannot evaluate an empty national cohort')
    model.eval()
    nll = np.full(len(idx), np.nan)
    inside = np.full(len(idx), np.nan)
    mass_se = np.full(len(idx), np.nan)
    status = np.full(len(idx), 'insufficient_polygon_samples', dtype='<U40')
    draw_counts = np.zeros(len(idx), dtype=np.int64)
    log_area = 2 * math.log(SCALE / 1000.)

    def masses(params, count, local_seed):
        draws = sample(params, count, generator=torch.Generator().manual_seed(local_seed))
        points = draws.detach().cpu().numpy().astype(np.float64) * SCALE + CENTER
        accepted = shapely.intersects_xy(polygon, points[..., 0], points[..., 1]).sum(axis=1)
        return accepted, accepted / count

    shared = None
    if kind == 'prior':
        counts, z = masses(scale_covariance(model(1), T), 131072, seed)
        shared = (int(counts[0]), float(z[0]))
    for a in range(0, len(idx), 32):
        ii = idx[a:a + 32]
        params = scale_covariance(params_for(model, kind, x, ii), T)
        raw = log_prob(params, torch.from_numpy(xy[ii])).detach().cpu().numpy().astype(np.float64)
        if shared is None:
            _, pilot = masses(params, 128, seed + a)
            # Wilson lower bound; pilot draws never enter the measurement.
            zz=1.959963984540054**2
            lower=(pilot+zz/256-1.959963984540054*np.sqrt(pilot*(1-pilot)/128+zz/(4*128**2)))/(1+zz/128)
            want=np.ceil(128/np.maximum(lower,1e-9))
            # Power-of-two groups bound working memory and retain vectorization.
            budgets=np.minimum(65536,np.maximum(1024,2**np.ceil(np.log2(want)))).astype(np.int64)
            accepted=np.zeros(len(ii),np.int64);z=np.zeros(len(ii),float)
            count=budgets
            for budget in np.unique(budgets):
                jj=np.flatnonzero(budgets==budget)
                sub=type(params)(logits=params.logits[jj],means=params.means[jj],scale_tril=params.scale_tril[jj])
                hits,mass=masses(sub,int(budget),seed+10000000+a+int(budget))
                accepted[jj]=hits;z[jj]=mass
            enough=accepted>=32
        else:
            count = 131072
            accepted = np.full(len(ii), shared[0])
            z = np.full(len(ii), shared[1])
            enough = accepted >= 1024
        chunk = slice(a, a + len(ii))
        inside[chunk] = z
        draw_counts[chunk] = count
        mass_se[chunk] = np.sqrt(z * (1 - z) / count)
        values = np.full(len(ii), np.nan)
        ok = enough & np.isfinite(raw)
        values[ok] = -raw[ok] + np.log(z[ok]) + log_area
        this_status = np.full(len(ii), 'insufficient_polygon_samples', dtype='<U40')
        this_status[ok] = 'ok'
        this_status[~np.isfinite(raw)] = 'nonfinite_density_at_truth'
        nll[chunk] = values
        status[chunk] = this_status
    return dict(nll_conditioned_km2=nll, inside_fraction=inside,
                inside_fraction_se=mass_se, status=status,
                normalization_scope='one shared prior Z; independent conditional Z estimates by query',
                normalization_samples=draw_counts,
                numerical_scope='Independent pilot allocation; 32 accepted draws minimum for an evaluable log-normalizer, with MC error retained. No image or scientific eligibility threshold.')


@torch.no_grad()
def score_rows(model, kind, x, xy, idx, polygon, temperature=1., *, precise=False, seed=SEED):
    """All returned scores use the same Swiss-conditioned density in km²."""
    idx = np.asarray(idx, dtype=np.int64)
    if not len(idx):
        raise ValueError('Cannot evaluate an empty national cohort')
    if kind == 'prior':
        ref = prior_metrics(model, temperature, polygon, seed)
        if ref['status'][0] != 'ok':
            raise RuntimeError('Prior conditioning failed')
        raw = []
        for a in range(0, len(idx), 512):
            ii = idx[a:a+512]
            p = scale_covariance(params_for(model, kind, x, ii), temperature)
            raw.extend(log_prob(p, torch.from_numpy(xy[ii])).numpy())
        nll = -np.asarray(raw) + 2 * math.log(SCALE / 1000.) + math.log(ref['inside_fraction'][0])
        return {'nll_conditioned_km2': nll,
                'inside_fraction': np.repeat(ref['inside_fraction'][0], len(idx)),
                'status': np.repeat('ok', len(idx)), 'prior_reference': ref}
    parts = []
    # Deterministic generators for the fixed batch layout make matching resumed
    # batches identical. Seeds are not invariant to changes in batch layout.
    for a in range(0, len(idx), 32):
        ii = idx[a:a+32]
        p = scale_covariance(params_for(model, kind, x, ii), temperature)
        parts.append(evaluate_conditioned(p, torch.from_numpy(xy[ii]), polygon, CENTER, SCALE,
            torch.Generator().manual_seed(seed + int(a)),
            pilot_samples=128 if precise else 0,
            min_samples=1024 if precise else 1024,
            max_samples=16384 if precise else 1024,
            min_accepted=512 if precise else 64,
            relative_z_error=.03))
    keys = [k for k, v in parts[0].items() if isinstance(v, np.ndarray) and v.ndim and len(v) == min(32, len(idx))]
    # Radius vector is metadata, never a row array (even in a five-row tail).
    keys = [k for k in keys if k != 'pair_distance_radii_km']
    if any(any(not isinstance(p.get(k), np.ndarray) or len(p[k]) != len(p['status']) for k in keys) for p in parts):
        raise RuntimeError('Evaluator row-array dimensions disagree')
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def evaluation_summary(metrics, meta, prior_nll):
    nll = np.asarray(metrics['nll_conditioned_km2'])
    statuses = np.asarray(metrics['status']).astype(str)
    good = (statuses == 'ok') & np.isfinite(nll) & np.isfinite(prior_nll)
    gain = np.asarray(prior_nll) - nll
    hpd = np.asarray(metrics['hpd_mass_at_truth'])
    good &= np.isfinite(hpd)
    if len(meta) != len(nll) or len(prior_nll) != len(nll):
        raise ValueError('Confirmation summary rows disagree')
    def summarise(mask, independent):
        ok = good & mask
        total = int(mask.sum()); failed = int((mask & ~good).sum())
        complete = total > 0 and failed == 0
        frame = pd.DataFrame({'g': meta.group_id.to_numpy()[ok], 'gain': gain[ok]})
        grouped = frame.groupby('g').gain.agg(['sum', 'count'])
        interval = None
        if complete and independent and len(grouped) > 1:
            rng = np.random.default_rng(SEED)
            sums, counts = grouped['sum'].to_numpy(), grouped['count'].to_numpy()
            means = []
            for _ in range(500):
                jj = rng.integers(len(sums), size=len(sums))
                means.append(sums[jj].sum() / counts[jj].sum())
            interval = np.quantile(means, [.025, .975]).tolist()
        subset = dict(captures=int(ok.sum()),
            mean_nll_km2=float(np.mean(nll[ok])) if ok.any() else None,
            prior_mean_nll_km2=float(np.mean(np.asarray(prior_nll)[ok])) if ok.any() else None,
            mean_density_gain_nats=float(np.mean(gain[ok])) if ok.any() else None,
            credible_region_coverage={str(q): float(np.mean(hpd[ok] <= q)) if ok.any() else None for q in [.5,.8,.9,.95]},
            median_effective_area_km2=float(np.median(metrics['effective_area_km2'][ok])) if ok.any() else None)
        status_counts = dict(zip(*np.unique(statuses[mask], return_counts=True)))
        return dict(captures=total, finite=int(ok.sum()), groups=int(meta.loc[mask, 'group_id'].nunique()),
            failed=failed, failure_fraction=failed / total if total else None,
            status_counts=status_counts, complete=complete,
            mean_nll_km2=subset['mean_nll_km2'] if complete else None,
            prior_mean_nll_km2=float(np.mean(np.asarray(prior_nll)[mask])) if total and np.isfinite(np.asarray(prior_nll)[mask]).all() else None,
            mean_density_gain_nats=subset['mean_density_gain_nats'] if complete else None,
            verified_group_bootstrap_gain_interval95=interval,
            credible_region_coverage=subset['credible_region_coverage'] if complete else {str(q): None for q in [.5,.8,.9,.95]},
            coverage_bounds_with_missing={str(q): [float(np.sum(hpd[ok] <= q) / total),
                float((np.sum(hpd[ok] <= q) + failed) / total)] if total else None for q in [.5,.8,.9,.95]},
            evaluable_subset_diagnostic=subset,
            subset_diagnostic_scope='These finite-subset values are not the full-cohort outcome when any prediction failed.',
            mean_outside_mass=float(np.mean(metrics['outside_fraction'][mask])) if total and np.isfinite(metrics['outside_fraction'][mask]).all() else None,
            median_effective_area_km2=subset['median_effective_area_km2'] if complete else None)
    verified = meta.independent_support_eligible.to_numpy(bool)
    return {'all_captures': summarise(np.ones(len(meta), bool), False),
            'verified_acquisition': summarise(verified, True),
            'by_source': {str(s): summarise(meta.source_code.to_numpy() == s,
                          bool(verified[meta.source_code.to_numpy() == s].all())) for s in sorted(meta.source_code.unique())},
            'uncertainty_scope': 'Bootstrap resamples verified acquisition groups, retaining capture-weighted estimand; no independent-acquisition interval for unverified sources. The image-free prior normalization has a separate common Monte Carlo error, not reduced by the query count.'}


@torch.no_grad()
def render_map(path, model, x, row, metrics, polygon, temperature, coordinate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    p = scale_covariance(model(torch.from_numpy(np.array(x[row:row+1]))), temperature)
    xmin,ymin,xmax,ymax=polygon.bounds
    # One-kilometre plotting raster only: scientific densities remain continuous.
    xx=np.arange(xmin, xmax+1000,1000); yy=np.arange(ymin,ymax+1000,1000)
    gx,gy=np.meshgrid(xx,yy); inside=shapely.intersects_xy(polygon,gx.ravel(),gy.ravel())
    grid=np.column_stack((gx.ravel()[inside],gy.ravel()[inside]))
    val=log_prob(p,torch.from_numpy(((grid-CENTER)/SCALE).astype(np.float32)),shared=True).numpy()[0]
    density=np.exp(val)/(SCALE/1000.)**2/float(metrics['inside_fraction'])
    z=np.full(gx.size,np.nan);z[inside]=density;z=z.reshape(gx.shape)
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#eee','axes.labelcolor':'#ccc','xtick.color':'#bbb','ytick.color':'#bbb'})
    fig,ax=plt.subplots(figsize=(8,5),facecolor='#080808');ax.set_facecolor('#080808')
    vmax=max(float(density.max()),1e-8)
    im=ax.imshow(z,origin='lower',extent=[xx[0]-500,xx[-1]+500,yy[0]-500,yy[-1]+500],
        cmap='magma',norm=LogNorm(vmin=vmax/1000,vmax=vmax),interpolation='nearest')
    for g in shapely.get_parts(polygon):
        c=np.array(g.exterior.coords);ax.plot(c[:,0],c[:,1],color='#999',lw=.5)
    ax.scatter(*coordinate,marker='+',s=100,c='cyan',linewidths=1.5,label='Recorded location')
    ax.set_aspect('equal');ax.set_axis_off();ax.legend(facecolor='#101010',labelcolor='white',loc='lower left',fontsize=9)
    cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.01);cb.set_label('Probability density per km²')
    ax.set_title('Plausible locations from the visual profile',color='white',fontsize=13)
    fig.tight_layout();fig.savefig(path,dpi=150,facecolor=fig.get_facecolor());plt.close(fig)


def run(out, threads):
    from scripts.one_off.plonk_localizability_train_20261012 import train_model
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    prepared=json.loads((out/'PREPARED.json').read_text())
    assert prepared['complete'] and prepared['axes']==2112
    assert prepared['original_calibration_and_test_scores_accessed'] is False
    verify_prepared(out, prepared, ['train.npy', 'train.parquet', 'tune.npy', 'tune.parquet', 'SELECTION.json'])
    polygon, boundary=country(out)
    tx,ty,tm,ti=load_split(out,'train',polygon)
    vx,vy,vm,vi=load_split(out,'tune',polygon)
    # The second whole-group partition is chosen without viewing the features.
    group_half=(rank_ids(vm.group_id,'architecture-temperature') % 2).astype(bool)
    architecture=vi[~group_half[vi]]; calibration=vi[group_half[vi]]
    if not len(architecture) or not len(calibration):
        raise RuntimeError('National architecture or temperature cohort is empty')
    assert not set(vm.iloc[architecture].group_id) & set(vm.iloc[calibration].group_id)
    mean,rms=input_statistics(tx,ti)
    config=dict(seed=SEED,threads=threads,max_epochs=30,patience=5,batch_size=1024,
        learning_rate=.001,weight_decay=1e-5,gradient_clip=10.,hidden_dims=(128,),min_scale=1e-5,initial_scale=.25,
        selection_metric='Swiss_conditioned_architecture_NLL_independent_pilot128_adaptive1024to65536')
    binding={'prepared_identity':prepared['identity_hash'],'prepared_sha256':sha(out/'PREPARED.json'),
        'support':boundary,'representation_axes':2112,
        'training_domain_indices_sha256':hashlib.sha256(ti.tobytes()).hexdigest(),
        'architecture_indices_sha256':hashlib.sha256(architecture.tobytes()).hexdigest(),
        'temperature_indices_sha256':hashlib.sha256(calibration.tobytes()).hexdigest(),
        'density_code_sha256':sha(Path(__file__).with_name('plonk_localizability_density_20261012.py')),
        'evaluator_code_sha256':sha(Path(__file__).with_name('plonk_localizability_evaluate_20261012.py')),
        'registration_at_fit_sha256':sha(ROOT/'v2/plonk_localizability_registration_20261012.md'),
        'selection_driver_sha256':sha(__file__),
        'preparation_registration_amendment':'Before fitting, epoch selection amended to conditioned Swiss NLL; prepared cohorts unchanged.'}
    write(out/'FIT_PLAN.json',dict(binding=binding,config=config,
        train_captures=len(ti),train_boundary_excluded=len(tm)-len(ti),
        architecture_captures=len(architecture),temperature_captures=len(calibration),
        tuning_boundary_excluded=len(vm)-len(vi),
        conditioned_selection_cap=1024,temperature_selection_cap=1024,
        confirmation='all 16384 prepared captures after boundary accounting, read after frozen choices',
        input_normalization={'scalar_rms':rms,'mean_sha256':hashlib.sha256(mean.tobytes()).hexdigest()}))
    select=architecture[np.argsort(rank_ids(vm.iloc[architecture].capture_id,'conditioned-selection'))[:1024]]
    calibrate=calibration[np.argsort(rank_ids(vm.iloc[calibration].capture_id,'temperature'))[:1024]]
    models={}; records={}; selection={}; choice={}
    for kind in ['prior','conditional']:
        models[kind]={};records[kind]={};selection[kind]=[]
        for k in [8,32,128]:
            torch.set_num_threads(threads)
            print(f'TRAIN {kind} components={k}',flush=True)
            def selection_callback(candidate):
                torch.set_num_threads(1)
                try:
                    values=score_nll_rows(candidate,kind,vx,vy,select,polygon,seed=SEED+1)
                    return float(np.mean(values['nll_conditioned_km2']))
                finally:
                    torch.set_num_threads(threads)
            model,record=train_model(out,kind,k,tx,ty,vx,vy,architecture,ti,mean,rms,binding,config,
                                     selection_callback=selection_callback)
            models[kind][k]=model;records[kind][k]=record
            torch.set_num_threads(1)
            metric=score_nll_rows(model,kind,vx,vy,select,polygon,seed=SEED+1)
            nll=metric['nll_conditioned_km2'];ok=np.isfinite(nll)
            selection[kind].append(dict(components=k,mean_nll=float(np.mean(nll)) if ok.all() else None,
                finite=int(ok.sum()),rows=len(select),min_inside_mass=float(np.min(metric['inside_fraction'])),
                mean_inside_mass=float(np.mean(metric['inside_fraction']))))
            write(out/'MODEL_SELECTION.json',{'records':records,'conditioned_candidates':selection})
        valid=[r for r in selection[kind] if r['mean_nll'] is not None]
        if not valid:raise RuntimeError(f'No evaluable {kind} model')
        choice[kind]={'components':min(valid,key=lambda r:r['mean_nll'])['components']}
    temperatures={}
    for kind in ['prior','conditional']:
        temperatures[kind]=[];model=models[kind][choice[kind]['components']]
        for t in [.25,.5,1.,2.,4.]:
            print(f'TEMPERATURE {kind} T={t}',flush=True)
            metric=score_nll_rows(model,kind,vx,vy,calibrate,polygon,t,seed=SEED+2)
            nll=metric['nll_conditioned_km2']
            temperatures[kind].append(dict(temperature=t,mean_nll=float(np.mean(nll)) if np.isfinite(nll).all() else None))
        valid=[r for r in temperatures[kind] if r['mean_nll'] is not None]
        if not valid:raise RuntimeError(f'No evaluable {kind} temperature')
        choice[kind]['temperature']=min(valid,key=lambda r:r['mean_nll'])['temperature']
    frozen={'choices':choice,'temperatures':temperatures,'conditioned_candidates':selection,
            'binding':binding,'driver_sha256':sha(__file__),
            'chosen_model_state_sha256':{kind:model_sha(models[kind][choice[kind]['components']]) for kind in choice},
            'confirmation_features_read':False,
            'qualification':'First-fit capacity and optimization budgets; counts are not a discovered number of landscape types.'}
    fpath=out/'FROZEN_CHOICES.json'
    if fpath.exists():
        old=json.loads(fpath.read_text())
        if old!=native(frozen):raise RuntimeError('Frozen selection mismatch; never retune after confirmation')
    else:write(fpath,frozen)
    print('CHOICES FROZEN; opening new-head confirmation cohort',flush=True)
    verify_prepared(out, prepared, ['confirmation.npy', 'confirmation.parquet'])
    cx,cy,cm,ci=load_split(out,'confirmation',polygon)
    if not len(ci):
        raise RuntimeError('No national confirmation captures')
    model=models['conditional'][choice['conditional']['components']]
    prior=models['prior'][choice['prior']['components']]
    ct=choice['conditional']['temperature'];pt=choice['prior']['temperature']
    (out/'checkpoints').mkdir(exist_ok=True)
    confparts=[]
    for a in range(0,len(ci),256):
        ids=ci[a:a+256];cache=out/'checkpoints'/f'confirmation_{a:06d}.npz'
        cache_receipt=cache.with_suffix('.json')
        cache_identity=dict(schema='conditioned-confirmation-cache-v1',
            frozen_choices_sha256=sha(fpath), start=a, rows=len(ids),
            score_rows_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            capture_ids_sha256=hashlib.sha256(cm.iloc[ids].capture_id.to_numpy(np.int64).tobytes()).hexdigest(),
            seed=SEED+100000+a, precise=True, inference_batch=32,
            density_code_sha256=binding['density_code_sha256'],
            evaluator_code_sha256=binding['evaluator_code_sha256'])
        if cache.exists() and cache_receipt.exists():
            receipt=json.loads(cache_receipt.read_text())
            if receipt['identity'] != native(cache_identity) or receipt['sha256'] != sha(cache):
                raise RuntimeError(f'Confirmation cache identity/content changed: {cache}')
            with np.load(cache,allow_pickle=False) as z:part={k:z[k] for k in z.files}
            if any(value.ndim == 0 or len(value) != len(ids) for value in part.values()):
                raise RuntimeError('Confirmation cache row dimensions disagree')
        else:
            print(f'CONFIRM {a}/{len(ci)}',flush=True)
            part=score_rows(model,'conditional',cx,cy,ids,polygon,ct,precise=True,seed=SEED+100000+a)
            part['status']=part['status'].astype(str)
            tmp=cache.with_suffix('.tmp.npz');np.savez_compressed(tmp,**part);os.replace(tmp,cache)
            write(cache_receipt,dict(identity=cache_identity,sha256=sha(cache)))
        confparts.append(part)
    conf={k:np.concatenate([r[k] for r in confparts]) for k in confparts[0]}
    baseline=score_rows(prior,'prior',cx,cy,ci,polygon,pt,seed=SEED+3)
    result=evaluation_summary(conf,cm.iloc[ci],baseline['nll_conditioned_km2'])
    frame=cm.iloc[ci][['capture_id','group_id','source_code','independent_support_eligible']].copy()
    for k,v in conf.items():
        if v.ndim==1:frame[k]=v
    frame['prior_nll_km2']=baseline['nll_conditioned_km2']
    frame.to_parquet(out/'confirmation_metrics.parquet',index=False)
    diagnostic_path=out/'confirmation_distribution_diagnostics.npz'
    tmp=diagnostic_path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,capture_id=cm.iloc[ci].capture_id.to_numpy(np.int64),
        pair_distance_radii_km=np.array([1.,5.,20.,50.,100.]),
        **{k:v for k,v in conf.items() if v.ndim > 1})
    os.replace(tmp,diagnostic_path)
    write(diagnostic_path.with_suffix('.json'),dict(path=str(diagnostic_path),sha256=sha(diagnostic_path),
        frozen_choices_sha256=sha(fpath),rows=len(ci),
        meaning='Per-capture separation curves and Monte Carlo intervals, with shared physical radii; no all-pairs matrix'))
    write(out/'CONFIRMATION.json',result)
    verify_prepared(out, prepared, ['gallery.npy', 'gallery.parquet', 'gallery.json'])
    gx,gy,gm,gi=load_split(out,'gallery',polygon)
    if not len(gi):
        raise RuntimeError('No national gallery captures')
    gallery=score_rows(model,'conditional',gx,gy,gi,polygon,ct,precise=True,seed=SEED+4)
    rows=[];(out/'maps').mkdir(exist_ok=True)
    for j,i in enumerate(gi):
        row={k:v[j] for k,v in gallery.items()}
        row.update(capture_id=int(gm.iloc[i].capture_id),source_code=int(gm.iloc[i].source_code),
            independent_support_eligible=bool(gm.iloc[i].independent_support_eligible),
            localizability_bits=-float(row['entropy_bits']),
            concentration_relative_uniform_bits=math.log2(boundary['area_km2'])-float(row['entropy_bits']))
        rows.append(row)
        if row['status']=='ok':
            render_map(out/'maps'/f'{row["capture_id"]}.png',model,gx,int(i),row,polygon,ct,
                       gm.iloc[i][['capture_e','capture_n']].to_numpy(float))
    write(out/'gallery_metrics.json',rows)
    summary=dict(status='First conditional-density fit complete; review, not a nationwide score replacement',
        representation='All 2,112 observed visual coordinates; no query location or source as input',
        model_choices=choice,training=records,selection=selection,temperature_comparison=temperatures,
        confirmation=result,prior_reference=baseline['prior_reference'],
        boundary=dict(**boundary,confirmation_excluded=len(cm)-len(ci),gallery_excluded=len(gm)-len(gi)),
        cohort=json.loads((out/'SELECTION.json').read_text()),
        scientific_scope='Swiss-relative localizability of observed capture profiles. Held-out registered group IDs in known sampled geography, conditional on the frozen visual representation; verified independent-acquisition results apply only to the eligible subset. Not proof of human uniqueness or temporal homogenization.',
        remaining='Larger training/capacity fits, prior standardization, spatial transfer and provider sensitivity before national replacement.',
        warning='A sharp prediction can be wrong. Consult held-out probability coverage and the known location shown on each map.',
        provenance={'frozen_choices_sha256':sha(fpath),'driver_sha256':sha(__file__)})
    write(out/'SUMMARY.json',summary)
    from scripts.one_off.plonk_localizability_report_20261012 import build_report
    report=build_report(out)
    print(f'COMPLETE {report}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('/media/jubooz/DISK_4/plonk_localizability_20261012'));parser.add_argument('--threads',type=int,default=12)
    args=parser.parse_args();run(args.out,args.threads)
