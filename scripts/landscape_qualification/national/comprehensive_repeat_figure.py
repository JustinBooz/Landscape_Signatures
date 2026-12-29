import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/comprehensive_repeat_geometry_le10m_20261229_r2');g=json.loads((r/'geometry_results.json').read_text());a=json.loads((r/'signed_alignment.json').read_text());enc=['7b','aim','vjepa2'];names=['DINOv3-7B','AIM-7B','V-JEPA2'];colors=['#27647b','#d17b2d','#6c5287']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(12,8.8),gridspec_kw={'height_ratios':[1.15,1]});fig.subplots_adjust(left=.09,right=.96,top=.84,bottom=.17,wspace=.35,hspace=.53)
fig.suptitle('Do visual relationships recur across visits?',x=.09,y=.97,ha='left',fontsize=20,fontweight='bold')
fig.text(.09,.915,'335 repeat places, all offsets ≤10 m · 135 within-type contrasts · 3 acquisition components',fontsize=11)
fig.text(.09,.885,'Independent Fable replay: 101 checks passed. Descriptive cohort evidence; no new model fitted.',fontsize=10,color='#555555')
m=np.array([[g['primary'][f'{x}_A_to_{y}_B']['observed']['pooled']['value'] for y in enc] for x in enc]);ax=axs[0,0];ax.imshow(m,cmap='RdBu_r',vmin=-1,vmax=1)
for i in range(3):
 for j in range(3):ax.text(j,i,f'{m[i,j]:.3f}',ha='center',va='center',fontsize=13)
ax.set(xticks=range(3),yticks=range(3),xticklabels=names,yticklabels=names,xlabel='Visit B encoder',ylabel='Visit A encoder');ax.set_title('A. Repeated relationships among contrasts',loc='left',pad=14,fontweight='bold')
ax=axs[0,1]
for i,e in enumerate(enc):
 v=g['primary'][f'{e}_A_to_{e}_B'];n=v['conditional_null'];ax.plot([n['q025'],n['q975']],[i,i],color='#999999',lw=7,alpha=.5);ax.scatter(v['observed']['pooled']['value'],i,color=colors[i],s=70);ax.scatter(v['observed']['excluding_largest_component']['value'],i,color=colors[i],s=65,marker='x')
ax.axvline(0,color='#aaaaaa',lw=.8);ax.set(yticks=range(3),yticklabels=names,xlim=(-.15,.65),xlabel='Normalized relational correspondence');ax.invert_yaxis();ax.set_title('B. Conditional control and group sensitivity',loc='left',pad=14,fontweight='bold')
ax.text(0,-.31,'● all components   × largest excluded\nGrey: central 95% of 199 matched shuffles',transform=ax.transAxes,fontsize=9)
scales=['100_250m','250_500m','500_1000m','1000_2000m'];labels=['100–250\nn=126','250–500\nn=69','500–1,000\nn=49','1,000–2,000\nn=22'];ax=axs[1,0]
for e,n,c in zip(enc,names,colors):ax.plot(range(4),[a[s][e]['alignment'] for s in scales],marker='o',color=c,label=n)
ax.set(xticks=range(4),xticklabels=labels,ylim=(0,.6),ylabel='Signed contrast / contrast energy',xlabel='Separation between distinct places (metres)');ax.set_title('C. Repeat contrast across spatial scales',loc='left',pad=12,fontweight='bold');ax.legend(frameon=False,fontsize=8,loc='lower left')
ax=axs[1,1];bands=['<=2m','2-5m','5-10m']
for i,(e,n,c) in enumerate(zip(enc,names,colors)):ax.scatter(np.arange(3)+(i-1)*.13,[a['offset_bands_fixed135'][e][b]['alignment'] for b in bands],color=c,s=50)
ax.set(xticks=range(3),xticklabels=['≤2 m\nn=3','2–5 m\nn=37','5–10 m\nn=95'],ylim=(0,.6),ylabel='Signed contrast / contrast energy',xlabel='Maximum repeat offset in a contrast');ax.set_title('D. Closer-position sensitivity',loc='left',pad=12,fontweight='bold')
fig.text(.09,.04,'1,000 contrast-pair products are dependent, not 1,000 independent observations.\nScale panels reuse places. The closest-position stratum is too small for a firm conclusion.',fontsize=10,color='#444444')
for ext in ['png','svg']:fig.savefig(r/f'comprehensive_repeat.{ext}',dpi=180)
print('rendered')
