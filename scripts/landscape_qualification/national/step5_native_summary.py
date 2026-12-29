#!/usr/bin/env python3
"""Summarize the frozen Step 5 comparison; no model fitting or feature reads."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MODELS = ['M0', 'M1', 'M2', 'M3', 'M4']
NAMES = {'7b': 'DINOv3', 'aim': 'AIM', 'vjepa2': 'V-JEPA2'}
COMPARISONS = [('M3', 'M1'), ('M3', 'M2'), ('M4', 'M3'), ('M4', 'M1')]


def marginal_capture_skill(strata, dimension):
    """Pool already evaluated capture losses; these are not adjusted fits."""
    df = pd.DataFrame(strata)
    df['error_sum'] = df.equal_capture_mse * df.captures
    grouped = df.groupby(['bank','buffer_m',dimension,'model'],as_index=False).agg(
        error_sum=('error_sum','sum'),captures=('captures','sum'))
    grouped['mse'] = grouped.error_sum/grouped.captures
    wide = grouped.pivot(index=['bank','buffer_m',dimension,'captures'],columns='model',values='mse').reset_index()
    for model in MODELS[1:]:
        wide[model] = 100*(1-wide[model]/wide.M0)
    return wide.drop(columns='M0').to_dict(orient='records')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def summarize(root):
    pooled = []; paired = []; strata = []; bindings = {}; selections = []
    for bank in NAMES:
        error_path = root / f'{bank}.unit_errors.parquet'
        score_path = root / f'{bank}.scores.json'
        stratum_path = root / f'{bank}.stratum_errors.parquet'
        for p in (error_path, score_path, stratum_path, root / f'{bank}.complete.json'):
            bindings[p.name] = digest(p)
        df = pq.read_table(error_path).to_pandas()
        scores = json.loads(score_path.read_text())
        for value in scores.values():
            selections.extend(value['selections'])
        for buffer_m, all_rows in df.groupby('buffer_m'):
            for selection, rows in [('nested_selected', all_rows[all_rows.selected_by_inner])]:
                wide = rows.pivot(index=['unit_id','outer_fold','block_x','block_y'], columns='model', values='native_mse')
                if wide[MODELS].isna().any().any():
                    raise ValueError('selected model predictions do not share every evaluation unit')
                if wide.index.get_level_values('unit_id').duplicated().any():
                    raise ValueError('evaluation unit repeated across outer folds')
                baseline = float(wide.M0.mean())
                for model in MODELS:
                    per_fold = wide[model].groupby(level='outer_fold').mean()
                    base_fold = wide.M0.groupby(level='outer_fold').mean()
                    pooled.append(dict(bank=bank, buffer_m=int(buffer_m), selection=selection,
                        model=model, units=len(wide), folds=int(len(per_fold)), native_mse=float(wide[model].mean()),
                        skill_vs_m0=float(1-wide[model].mean()/baseline),
                        skill_by_fold={str(k):float(1-v/base_fold.loc[k]) for k,v in per_fold.items()}))
                for better, reference in COMPARISONS:
                    delta = wide[reference]-wide[better]
                    blocks = delta.groupby(level=['block_x','block_y']).mean()
                    paired.append(dict(bank=bank, buffer_m=int(buffer_m), comparison=f'{better}_vs_{reference}',
                        positive_means_first_model_better=True, units=len(delta), blocks=len(blocks),
                        mean_unit_loss_reduction=float(delta.mean()),
                        relative_loss_reduction=float(delta.mean()/wide[reference].mean()),
                        unit_fraction_improved=float((delta>0).mean()), block_fraction_improved=float((blocks>0).mean()),
                        equal_block_mean_reduction=float(blocks.mean()),
                        block_differences=[dict(block_x=int(x),block_y=int(y),loss_reduction=float(v)) for (x,y),v in blocks.items()]))
            for edf in (8,16,32):
                rr = all_rows[(all_rows.edf==edf)|(all_rows.model=='M0')]
                fixed = rr.pivot(index=['unit_id','outer_fold'], columns='model', values='native_mse')
                valid = fixed[MODELS].notna().all(axis=1)
                supported = fixed.loc[valid]
                for model in MODELS[1:]:
                    pooled.append(dict(bank=bank,buffer_m=int(buffer_m),selection='fixed_edf',edf=edf,model=model,
                        units=len(supported),folds=int(supported.index.get_level_values('outer_fold').nunique()),
                        status='complete' if valid.all() else ('partial' if valid.any() else 'not_in_common_supported_grid'),
                        native_mse=float(supported[model].mean()) if valid.any() else None,
                        skill_vs_m0=float(1-supported[model].mean()/supported.M0.mean()) if valid.any() else None))
        sd = pq.read_table(stratum_path).to_pandas()
        for (buffer_m, provider, season, model), g in sd.groupby(['buffer_m','provider','season','model'], dropna=False):
            strata.append(dict(bank=bank,buffer_m=int(buffer_m),provider=str(provider),season=str(season),model=model,
                units=int(g.unit_id.nunique()),captures=int(g.capture_count.sum()),
                equal_unit_stratum_mse=float(g.capture_native_mse.mean()),
                equal_capture_mse=float(np.average(g.capture_native_mse,weights=g.capture_count))))
    return dict(schema='step5_native_summary/1',scope='conditional blocked interpolation in original fit-track training territories',
        inference='unresolved; descriptive paired losses only, no confidence intervals or p-values',
        pooled=pooled,paired=paired,strata=strata,selections=selections,input_sha256=bindings,
        marginal_metric='percent reduction in capture-weighted native MSE against the same M0 predictions; no nuisance adjustment',
        provider_marginals=marginal_capture_skill(strata,'provider'),
        season_marginals=marginal_capture_skill(strata,'season'))


def figure(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = pd.DataFrame([r for r in summary['pooled'] if r['selection']=='nested_selected'])
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),sharey=True,layout='constrained')
    colors = ['#205b8d','#e28c2c','#569678']
    x = np.arange(4)
    for ax, buff in zip(axes,(2000,5000)):
        for j,(bank,name) in enumerate(NAMES.items()):
            r = rows[(rows.bank==bank)&(rows.buffer_m==buff)].set_index('model')
            ax.bar(x+(j-1)*0.25,[100*r.loc[m,'skill_vs_m0'] for m in MODELS[1:]],width=.24,label=name,color=colors[j])
        ax.axhline(0,color='#555555',linewidth=.7)
        ax.set_xticks(x,['Official\ntypes','Hard spatial\nregions','Smooth\nfield','Field +\ntypes'])
        ax.set_title(f'{buff//1000} km member-coordinate exclusion')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Reduction in error relative to training mean (%)')
    axes[1].legend(frameon=False,fontsize=9)
    fig.suptitle('Native visual prediction on geographically withheld units',fontsize=13)
    fig.savefig(path,dpi=170)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('compute',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    result=summarize(args.compute)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.output/'provider_diagnostics.json').write_text(json.dumps(result['provider_marginals'],indent=2)+'\n')
    (args.output/'season_diagnostics.json').write_text(json.dumps(result['season_marginals'],indent=2)+'\n')
    figure(result,args.output/'native_prediction.png')
    print(json.dumps({'pooled':[r for r in result['pooled'] if r['selection']=='nested_selected'],
        'paired':[{k:v for k,v in r.items() if k!='block_differences'} for r in result['paired']]},indent=2))


if __name__=='__main__':main()
