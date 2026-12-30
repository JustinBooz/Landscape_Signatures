"""Render the finite Package B measurement result, without inference/error bars."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_B_20261230')


def main():
    raw = json.loads((EVIDENCE/'measurements/analysis_full.json').read_text())
    restored = json.loads((EVIDENCE/'measurements/analysis_transport.json').read_text())
    def original(name):
        r = next(r for r in raw['results'] if r['family_measure']==name and r['normalization']=='stored')
        return next(x for x in r['primary'] if x['target_roll_px']==528)
    def transported(name):
        return next(r['ratio_of_sums'] for r in restored['results'] if r['family_measure']==name and r['normalization']=='stored')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titleweight':'bold'})
    fig,axes = plt.subplots(1,2,figsize=(10.6,5.1),gridspec_kw={'width_ratios':[1,1.6]})
    colors = ['#3b6979','#bb682f']
    for ax,names,labels,title in [
        (axes[0],['H','Q'],['Content H','Configuration Q'],'National content / configuration'),
        (axes[1],['attention_'+str(l) for l in [6,12,18,24]],['Layer '+str(l) for l in [6,12,18,24]],'Spatial attention, by layer')]:
        x = np.arange(len(names)); width=.32
        a = [original(n)['ratio_of_sums'] for n in names]
        b = [transported(n) if n in ('H','Q') else original(n)['countertransport_ratio_of_sums'] for n in names]
        for offset,values,color,label in [(-width/2,a,colors[0],'Raw image coordinates'),
                                         (width/2,b,colors[1],'Known 180° coordinates restored')]:
            bars=ax.bar(x+offset,values,width,color=color,label=label)
            ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4,fontsize=10)
        ax.set_xticks(x,labels);ax.set_ylim(0,max(a+b)*1.24)
        ax.set_title(title,fontsize=11,pad=14)
        ax.set_axisbelow(True);ax.yaxis.grid(True,color='#e6e6e6',lw=.8)
    axes[0].set_ylabel('Squared change / between-place reference')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.52,.86),ncol=2,frameon=False)
    fig.suptitle('Changing the panorama’s seam changes the measurements',fontsize=15,x=.05,ha='left',y=.98)
    fig.text(.05,.915,'48 retained Google panoramas · 12 development quartets · one 180° seam shift',fontsize=10,color='#444444')
    fig.text(.05,.085,'Each measurement uses its own unregistered between-place reference; these are not error fractions or family rankings.',fontsize=9)
    fig.text(.05,.045,'H/Q: region codes are moved and the original model is re-scored. Attention: native patch positions are restored.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.19,top=.73,wspace=.28)
    out=ROOT/'v2/figures';out.mkdir(exist_ok=True)
    fig.savefig(out/'broadening_B_heading_20261230.png',dpi=180)
    svg = out/'broadening_B_heading_20261230.svg'
    fig.savefig(svg)
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    print(out/'broadening_B_heading_20261230.png')


if __name__=='__main__':
    main()
