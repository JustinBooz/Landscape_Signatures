"""Export the stored September STL results without fitting or selecting a best result."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence/stl_types'
OUT = Path('/media/jubooz/Data_2/map_exports_20261130/quantitative_analysis')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract():
    tests = json.loads((SOURCE/'tests.json').read_text())
    sweep = json.loads((SOURCE/'sweep.json').read_text())
    assert sweep['complete'] and sweep['matched_K'] == len(tests['categories']) == 39
    rows = [{k: v[k] for k in ('store','level','level_value','K','cells','ami_area','ami_capture')}
            for v in sweep['matched'].values()]
    assert len(rows) == 26 and all(r['K'] == 39 for r in rows)
    q = tests['q2']
    assert np.isclose(q['chance_balanced_accuracy'], 1/39)
    assert np.allclose([min(r['ami_area'] for r in rows), max(r['ami_area'] for r in rows)],
                       sweep['matched_range_ami_area'])
    return {
        'instrument': '2026-09-27 sparse-atom visual instrument; not the October 2,112-axis map model',
        'sources': {n: {'path':str(SOURCE/n),'sha256':sha(SOURCE/n)}
                    for n in ('tests.json','sweep.json','sweep.parquet')},
        'prediction': {k:q[k] for k in ('category_prediction_balanced_accuracy',
                     'category_prediction_macro_f1','spatial_vote_balanced_accuracy','chance_balanced_accuracy')},
        'prediction_support': {'cells':tests['cells'],'blocks_10km':tests['blocks_10km'],
                               'directions':256,'folds':5,'categories':39},
        'matched_region_configurations': rows,
        'graph_partitions': sweep['graph_partitions'],
        'qualifications': [
            'Balanced accuracy is macro-average class recall, not overall classification accuracy.',
            'Spatial cross-validation holds out classifier-training blocks; the representation was already fitted.',
            'The category count comprises 38 STL types plus lake fill.',
            'Region/cluster AMI is descriptive chance-adjusted agreement, not held-out prediction.',
            'AMI zero is a random-label reference, not a spatially constrained null.',
            'No accuracy confidence interval or AMI confidence interval is available in these saved results.',
            'The 26 region points show parameter sensitivity; their range is not a confidence interval.',
            'Region AMI weights grid cells equally; the 1 km ladders use 23,991 cells and adaptive 500 m variants use 71,627–95,541 occupied cells.',
            'Graph partitions have different support; HDBSCAN retains only 56,379 labelled images.',
            'No STL labels entered the directions, regions or community fits; STL had earlier nominated review atoms.',
            'These measurements do not validate the newer October 2,112-axis maps.'
        ]}


def make_figure(data, dark=False):
    bg, fg, muted, grid = ('#101319','#f4f5f8','#b6bfcc','#343d4a') if dark else ('#ffffff','#17212f','#566373','#dce3eb')
    blue = '#75bfff' if dark else '#226dad'
    green = '#73d1b2' if dark else '#218a70'
    orange = '#f8bb78' if dark else '#bc6a2a'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none',
                         'axes.facecolor':bg,'figure.facecolor':bg,'text.color':fg,
                         'axes.labelcolor':fg,'xtick.color':muted,'ytick.color':fg,
                         'axes.edgecolor':grid,'savefig.facecolor':bg})
    fig = plt.figure(figsize=(18,9),dpi=400)
    fig.text(.045,.936,'Swiss Landscape Typology: correspondence and prediction',fontsize=24,weight='bold')
    fig.text(.045,.891,'Recorded results from the September 2026 visual instrument · 39 reference categories',fontsize=14,color=muted)
    axes = [fig.add_axes(rect) for rect in ((.055,.39,.265,.39),(.395,.39,.265,.39),(.735,.39,.23,.39))]
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=grid,linewidth=.7)

    ax = axes[0]
    ax.set_title('A   Predicting STL in held-out areas',loc='left',fontsize=14,weight='bold',pad=24)
    q = data['prediction']
    vals = [q['spatial_vote_balanced_accuracy'],q['category_prediction_balanced_accuracy'],q['chance_balanced_accuracy']]
    labels = ['Geographic neighbours','Visual representation','Chance (1/39)']
    for y,(value,label,c) in enumerate(zip(vals,labels,[muted,blue,grid])):
        ax.barh(y,value,height=.38,color=c)
        ax.text(0,y-.30,label,fontsize=11,color=fg)
        ax.text(value+.012,y,f'{100*value:.1f}%',va='center',fontsize=13,weight='bold')
    ax.set_ylim(2.6,-.6);ax.set_xlim(0,.60);ax.set_yticks([])
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xlabel('Balanced accuracy',labelpad=11)
    fig.text(.055,.29,'26.8% vs 2.6% chance: 10.4×',fontsize=15,weight='bold',color=blue)
    fig.text(.055,.245,'23,991 observed 1 km cells · 475 geographic blocks\n5-fold cross-validation with 10 km blocks\n256-direction nearest-centroid classifier',fontsize=10.5,linespacing=1.6,color=muted,va='top')

    ax=axes[1]
    ax.set_title('B   Geographic regions and STL',loc='left',fontsize=14,weight='bold',pad=24)
    families=[('ladder_256','256 directions · 1 km lattice',blue),('ladder_1024','1,024 directions · 1 km lattice',green),('adaptive_500m','Adaptive · 500 m lattice',orange)]
    for y,(key,label,c) in enumerate(families):
        rows=[r for r in data['matched_region_configurations'] if r['store']==key]
        v=np.array([r['ami_area'] for r in rows])
        ax.hlines(y,v.min(),v.max(),color=c,linewidth=2)
        ax.scatter(v,y+np.linspace(-.11,.11,len(v)),s=25,color=c,zorder=3,edgecolors=bg,linewidth=.5)
        ax.text(0,y-.31,label,fontsize=10.5)
        ax.text(0,y+.34,f'{v.min():.3f}–{v.max():.3f}',ha='left',va='center',fontsize=10,color=muted)
    ax.set_ylim(2.6,-.6);ax.set_xlim(-.012,.55);ax.set_yticks([])
    ax.axvline(0,color=muted,linestyle='--',linewidth=1)
    ax.set_xlabel('Adjusted mutual information (AMI)',labelpad=11)
    fig.text(.395,.29,'All 26 configurations: AMI 0.410–0.476',fontsize=14,weight='bold',color=green)
    fig.text(.395,.245,'39 regions matched to 39 STL categories\nDots show configurations; coverage differs by family\nRanges show sensitivity, not confidence intervals',fontsize=10.5,linespacing=1.6,color=muted,va='top')

    ax=axes[2]
    ax.set_title('C   Image clusters and STL',loc='left',fontsize=14,weight='bold',pad=24)
    for y,(row,label,c) in enumerate(zip(data['graph_partitions'],['Leiden · resolution 0.1','Leiden · resolution 1.0','HDBSCAN · leaf clusters'],[blue,green,orange])):
        value=row['ami_2M_sample']
        ax.barh(y,value,height=.34,color=c)
        ax.text(0,y-.37,label,fontsize=10.5)
        ax.text(value+.012,y,f'{value:.3f}',va='center',fontsize=12,weight='bold')
        ax.text(0,y+.38,f"{row['images']:,} images · {row['contexts']} groups",fontsize=9.5,color=muted)
    ax.set_ylim(2.65,-.7);ax.set_xlim(0,.55);ax.set_yticks([])
    ax.axvline(0,color=muted,linestyle='--',linewidth=1)
    ax.set_xlabel('Adjusted mutual information (AMI)',labelpad=11)
    fig.text(.735,.29,'Positive agreement; coverage differs',fontsize=13.5,weight='bold',color=orange)
    fig.text(.735,.245,'Leiden AMI uses a 2 million-image sample\nHDBSCAN covers 0.39% of STL-labelled images\nZero: expected agreement under random labels',fontsize=10.5,linespacing=1.6,color=muted,va='top')
    fig.text(.045,.097,'Prediction (A) and partition agreement (B–C) answer different questions. AMI is not a spatial-null test.',fontsize=11,color=fg)
    fig.text(.045,.058,'The October 2,112-axis model used for the exported maps is a different release; these are prior-instrument results.',fontsize=11,color=muted)
    style='dark' if dark else 'light'
    paths=[]
    for suffix in ('png','svg'):
        p=OUT/f'stl_evidence_september2026_{style}.{suffix}'
        fig.savefig(p,dpi=400);paths.append({'file':p.name,'sha256':sha(p),'pixels':[7200,3600] if suffix=='png' else None})
    plt.close(fig)
    return paths


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=extract()
    files=make_figure(data)+make_figure(data,True)
    data['exports']=files
    data['code_sha256']=sha(Path(__file__))
    (OUT/'STL_EVIDENCE.json').write_text(json.dumps(data,indent=2)+'\n')
    (OUT/'CAPTION.txt').write_text(
        'Swiss Landscape Typology: correspondence and prediction. Results from the 27 September 2026 sparse-atom visual instrument. '
        'A: nearest-centroid classification using 256 continuous visual directions achieves 26.75% balanced accuracy (macro-F1 0.180), '
        'versus 2.56% chance and 47.07% for a 16-neighbour geographic vote. Evaluation uses 23,991 observed 1 km cells with at least '
        '20 images, in 475 geographic 10 km blocks and five folds. Representation fitting was not repeated in each fold. '
        'B: all 26 saved geographic regionalizations at K=39 have adjusted mutual information 0.410–0.476 with STL; dots are '
        'parameter configurations and ranges are sensitivity ranges, not confidence intervals. Region AMI weights grid cells equally; '
        'the 1 km ladders use 23,991 cells and adaptive 500 m variants use 71,627–95,541 occupied cells. C: image-cluster AMI is 0.184 and '
        '0.225 for the two Leiden resolutions, and 0.433 for the much smaller HDBSCAN leaf subset. Leiden AMI is evaluated on '
        'a uniform 2 million-image sample without replacement; HDBSCAN uses its available 56,379 images (0.392% of 14,394,304 STL-covered images). '
        'Leiden covers 96.348% and 83.997% respectively. Different coverage prevents a simple ranking. '
        'AMI adjusts for random label assignment, not spatial autocorrelation. No stored classification confidence interval or '
        'spatial-null significance test is claimed. STL is a convergent reference, not ground truth; it comprises 38 types plus '
        'lake fill. No STL label entered the direction, region or community fit, although STL had earlier nominated review atoms. '
        'These are prior-instrument results and do not validate the October 2,112-axis maps exported alongside them. '
        'Exact values, original file hashes and all plotted configurations are retained in STL_EVIDENCE.json.\n')
    print(json.dumps({'complete':True,'output':str(OUT),'files':len(files)}))


if __name__=='__main__':
    main()
