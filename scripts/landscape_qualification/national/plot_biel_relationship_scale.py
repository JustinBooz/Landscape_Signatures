"""One descriptive curve figure and metadata-selected spatial examples."""
from pathlib import Path
import json
import html

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from biel_relationship_scale import ROOT, PRIMARY

LABELS = ['Dense content', 'Sparse atom content', 'Dense positional K2 (unit)',
          'Sparse positional K2 (unit)', 'Attention mass, layer 12',
          'Attention positional K2, layer 12 (unit)', 'Within-face touch fraction',
          'Within-face ordered-depth fraction', 'Within-face directed-occlusion fraction']


def run(root=ROOT):
    out=root/'relationship_scale'
    for path in [out/'summary.parquet',out/'triplets.parquet',
                 root/'additive_map/map_geometry/map_network.json']:
        print(f'{path}: {path.stat().st_size} bytes')
    table=pd.read_parquet(out/'summary.parquet')
    fig,axes=plt.subplots(3,3,figsize=(15,12),layout='constrained')
    for ax,metric,label in zip(axes.flat,PRIMARY,LABELS):
        sub=table.loc[(table.metric==metric)&(table.sensitivity=='all')&table.supported]
        for kind,color in [('near_near','#aab2bb'),('far_far','#ddb16a')]:
            d=sub.loc[(sub.kind==kind)&(sub.stratum=='other_month')].sort_values('radius')
            ax.fill_between(d.radius,d.p10,d.p90,color=color,alpha=.3,label=kind.replace('_','–')+' reference 10–90%')
        for stratum,color,style,legend in [('other_month','#006b6b','-','Other-month main contrast'),
                                          ('same_month','#9b4775','--','Same-month sensitivity')]:
            d=sub.loc[(sub.kind=='near_far')&(sub.stratum==stratum)].sort_values('radius')
            ax.plot(d.radius,d['mean'],style+'o',color=color,lw=1.7,ms=4,label=legend)
        ax.axhline(0,color='#333333',lw=.8)
        ax.set_xscale('log',base=2);ax.set_xticks([50,100,200,400,800],['50','100','200','400','800'])
        ax.set_title(label,fontsize=11,loc='left');ax.grid(alpha=.18)
        ax.set_xlabel('Walking radius R (m)');ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
    fig.supylabel('Mean target contrast: distance to detour place − distance to near place',fontsize=11)
    fig.suptitle('Biel: relationships at matched straight-line distance\nPositive values mean the detour place differs more; scales are separate descriptions',fontsize=15)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=10)
    fig.savefig(out/'relationship_scales.png',dpi=150)
    fig.savefig(out/'relationship_scales.pdf')
    plt.close(fig)

    triplets=pd.read_parquet(out/'triplets.parquet')
    # Fixed acquisition-month breakdown and kernel magnitude decomposition;
    # these summarize the same frozen pairs and never trigger new selection.
    names=json.loads((out/'score_receipt.json').read_text())['metric_names']
    deltas=np.load(out/'triplet_deltas.npy',mmap_mode='r')
    main=triplets.kind.eq('near_far').to_numpy()
    month=pd.concat([triplets.loc[main,['radius','stratum','contributor_campaign','target']].reset_index(drop=True),
                     pd.DataFrame(deltas[main],columns=names)[PRIMARY]],axis=1)
    month_targets=month.groupby(['radius','stratum','contributor_campaign','target'])[PRIMARY].mean()
    month_targets.groupby(['radius','stratum','contributor_campaign']).agg(['mean','count']).to_parquet(out/'month_results.parquet')
    decomposition=[]
    for family in ('dense','sparse','attention.layer1'):
        prefix=family+'.K2.'
        sub=table.loc[(table.kind=='near_far')&(table.sensitivity=='all')&table.metric.str.startswith(prefix)]
        for (r,s),g in sub.groupby(['radius','stratum']):
            vals=dict(zip(g.metric,g['mean']))
            decomposition.append(dict(family=family,radius=int(r),stratum=s,
                raw_delta=vals[prefix+'distance'],unit_delta=vals[prefix+'unit_distance'],
                self_delta=vals[prefix+'self_right'],twice_cross_delta=vals[prefix+'twice_cross']))
    pd.DataFrame(decomposition).to_parquet(out/'K2_decomposition.parquet',index=False)
    examples=[]
    for r in (100,400,800):
        t=triplets.loc[(triplets.radius==r)&(triplets.kind=='near_far')&(triplets.stratum=='other_month')].sort_values(['target_parent','left_parent','right_parent'])
        if len(t):examples.append(t.iloc[len(t)//2].to_dict())
    obs=pd.read_parquet(out/'observations.parquet')
    geometry=json.loads((root/'additive_map/map_geometry/map_network.json').read_text())
    lines=geometry if isinstance(geometry,list) else geometry['lines']
    fig,axes=plt.subplots(1,max(1,len(examples)),figsize=(15,5),layout='constrained')
    for ax,example in zip(np.atleast_1d(axes),examples):
        rows=obs.iloc[[example['target'],example['left'],example['right']]]
        x0,x1=rows.x.min(),rows.x.max();y0,y1=rows.y.min(),rows.y.max()
        pad=max((x1-x0),(y1-y0),50)*.2
        for line in lines:
            xy=np.asarray(line)
            if xy.ndim!=2 or xy.shape[1]!=2:raise ValueError('Unexpected saved map geometry')
            if xy[:,0].max()<x0-pad or xy[:,0].min()>x1+pad or xy[:,1].max()<y0-pad or xy[:,1].min()>y1+pad:continue
            ax.plot(xy[:,0],xy[:,1],color='#b2bac2',lw=.6)
        target,left,right=rows.iloc[0],rows.iloc[1],rows.iloc[2]
        for row,color,name in [(left,'#007d7a','Near'),(right,'#bf5b27','Detour')]:
            ax.plot([target.x,row.x],[target.y,row.y],':',color=color,lw=1)
            ax.scatter(row.x,row.y,c=color,s=55,zorder=5)
            ax.annotate(name,(row.x,row.y),xytext=(6,6),textcoords='offset points',fontsize=9,color=color)
        ax.scatter(target.x,target.y,c='#111111',marker='*',s=110,zorder=6)
        ax.annotate('Observer',(target.x,target.y),xytext=(6,-13),textcoords='offset points',fontsize=9)
        ax.set_xlim(x0-pad,x1+pad);ax.set_ylim(y0-pad,y1+pad);ax.set_aspect('equal')
        ax.ticklabel_format(useOffset=False,style='plain');ax.tick_params(axis='x',labelrotation=30,labelsize=7);ax.tick_params(axis='y',labelsize=7)
        ax.set_title(f"R = {example['radius']} m\nStraight line {example['euclidean_left']:.1f} / {example['euclidean_right']:.1f} m\nNetwork {example['network_left']:.1f} / {example['network_right']:.1f} m",fontsize=10)
    fig.suptitle('Metadata-selected examples: same distance through space, different connection on foot\nGray: saved PUBLIC pedestrian edges. Dotted lines: straight-line links, not walking routes.',fontsize=13)
    fig.savefig(out/'relationship_examples.png',dpi=150);plt.close(fig)
    pd.DataFrame(examples).to_parquet(out/'examples.parquet',index=False)
    other=table.loc[table.metric.isin(PRIMARY)&(table.kind=='near_far')&(table.stratum=='other_month')&(table.sensitivity=='all')]
    rows=[]
    for metric,label in zip(PRIMARY,LABELS):
        cells=[]
        for r in [50,100,200,400,800]:
            d=other.loc[(other.metric==metric)&(other.radius==r)]
            if d.empty:cells.append('unsupported');continue
            a=d.iloc[0];cells.append(f"{a['mean']:.4g}<br><small>{a.targets} targets; {a.blocks_500} blocks</small>" if a.supported else 'unsupported')
        rows.append('<tr><th>'+html.escape(label)+'</th>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
    body='''<!doctype html><meta charset="utf-8"><title>Biel relationship scales</title>
    <style>body{font:17px/1.5 system-ui;max-width:1250px;margin:40px auto;padding:0 20px;color:#183138}h1{font-size:32px}img{width:100%}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;text-align:left;border-bottom:1px solid #d3dbdf}small{color:#647078}</style>
    <h1>How places relate across walking scales</h1>
    <p>The observer's local description remains intact. These comparisons ask whether another place reachable within R resembles it more than a place requiring over 2R of network travel, while matching straight-line distance and the contributors' recorded acquisition month.</p>
    <p>Primary comparisons use a different recorded month from the observer. Positive contrasts mean the detour place differs more. Results describe this Google panorama sample in Biel; they do not establish a causal effect, a perceptual resolution, independent repeat visits, or nationwide performance.</p>
    <img src="relationship_scales.png" alt="Nine separate descriptive relationship curves">
    <p>Shaded bands describe within-arm target contrasts (10th–90th percentiles). They are not confidence intervals or significance thresholds. Same-month results may include same-drive continuity. Shared places mean the target counts are not independent sample sizes.</p>
    <h2>Other-month contrasts</h2><table><thead><tr><th>Measurement</th><th>50 m</th><th>100 m</th><th>200 m</th><th>400 m</th><th>800 m</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table>
    <h2>Concrete spatial examples</h2><img src="relationship_examples.png" alt="Three mapped comparison triplets">
    <p>Examples were selected by the middle identifier-sorted triplet at each shown radius, without looking at feature outcomes. Street orientation is only a proxy: missing camera headings leave actual crop phase uncontrolled. Unknown paths and photograph quality remain limitations.</p>
    <p>All local representations and network contexts remain available. This diagnostic does not decide whether to retain them.</p>'''
    (out/'index.html').write_text(body)
    print('Wrote curves, spatial examples and standalone HTML.')


if __name__=='__main__':run()
