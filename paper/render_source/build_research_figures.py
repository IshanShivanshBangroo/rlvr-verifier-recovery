"""Render completed discovery figures from preserved audited CSVs only."""
from pathlib import Path
import csv, ast
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
rows=list(csv.DictReader((ROOT/'results/completed_t4_research/report/discovery_and_screen_contrasts.csv').open()))
rows=[r for r in rows if r['cohort']=='addition_contrasts_exploratory']
seeds=[1173,1271,1379]
def row(seed,contrast):return next(r for r in rows if int(r['seed'])==seed and r['contrast']==contrast)
out=ROOT/'paper/figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
fig,ax=plt.subplots(figsize=(9.5,4.5));x=np.arange(3);w=.24
for j,(label,contrast,field,color) in enumerate([
 ('Pre-fault','pre_fault_minus_faulty_at_discovery','left_correct','#78858f'),
 ('Clean at discovery','clean_minus_faulty_at_discovery','left_correct','#216b7b'),
 ('Faulty at discovery','clean_minus_faulty_at_discovery','right_correct','#ae5a35')]):
 vals=[100*int(row(s,contrast)[field])/2048 for s in seeds]
 bars=ax.bar(x+(j-1)*w,vals,w,label=label,color=color)
 ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=10)
ax.set_ylim(0,100);ax.set_ylabel('Strict addition accuracy (%)');ax.set_xticks(x,[str(s) for s in seeds]);ax.set_xlabel('Fixed training seed');ax.legend(loc='lower center',ncol=3,frameon=False)
fig.tight_layout();fig.savefig(out/'research_discovery_accuracy.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(9.5,4.5))
for j,(label,contrast,color) in enumerate([('Clean minus faulty','clean_minus_faulty_at_discovery','#216b7b'),('Pre-fault minus faulty','pre_fault_minus_faulty_at_discovery','#ae5a35')]):
 vals=[float(row(s,contrast)['difference_pp']) for s in seeds]
 bounds=np.array([ast.literal_eval(row(s,contrast)['exploratory_paired_question_95ci_pp']) for s in seeds])
 ax.errorbar(vals,x+(j-.5)*.16,xerr=[np.array(vals)-bounds[:,0],bounds[:,1]-vals],fmt='o',color=color,capsize=4,label=label)
ax.axvline(0,color='#929aa0',lw=1);ax.axvline(5,color='#9a4668',ls='--',label='Required discovery gap > 5 pp')
ax.set_yticks(x,[str(s) for s in seeds]);ax.set_ylabel('Fixed training seed');ax.set_xlabel('Difference in strict addition accuracy (percentage points)');ax.set_xlim(-3,6.5);ax.legend(loc='lower right',frameon=False,fontsize=9)
fig.tight_layout();fig.savefig(out/'research_discovery_gaps.png');plt.close(fig)

# Stack the three observed trajectories for legibility in the manuscript.
trajectory=list(csv.DictReader((ROOT/'results/completed_t4_research/report/accuracy_by_external_step.csv').open()))
fig,axes=plt.subplots(3,1,figsize=(8,9),sharex=True,sharey=True)
colors={'clean':'#3b8050','never_fixed':'#a64949','continue':'#236d9f','rollback':'#7a4e9d','random':'#b08028'}
for ax,seed in zip(axes,seeds):
 records={(r['branch'],int(r['external_step'])):(int(r['external_step']),100*float(r['strict_accuracy'])) for r in trajectory if int(r['seed'])==seed and r['task']=='decimal_addition' and r['evaluation_set']=='test'}
 for branch,steps,color,label,style in [('shared_clean',[0,5],'#444444','Shared clean prefix','-'),('shared_fault',[5,15,25,35],'#9d4927','Shared systematic fault','--')]:
  pts=[records[('initial',0)] if step==0 else records[('shared_clean',5)] if step==5 else records[(branch,step)] for step in steps]
  ax.plot(*zip(*pts),marker='o',markersize=3,color=color,label=label,ls=style)
 for branch,color in colors.items():
  pts=sorted(v for k,v in records.items() if k[0]==branch)
  ax.plot(*zip(*pts),marker='o',markersize=3,color=color,label=branch.replace('_',' '))
 pts=[records[('shared_fault',35)],records[('rollback',35)]]
 ax.plot(*zip(*pts),color=colors['rollback'],ls=':',label='Rollback restoration')
 ax.plot(*pts[1],marker='D',markersize=4,mfc='white',color=colors['rollback'])
 ax.axvline(5,color='#999999',ls=':',lw=.8);ax.axvline(35,color='#666666',ls='--',lw=.8)
 ax.set_title(f'Seed {seed}',loc='right',fontsize=12);ax.set_ylabel('Strict accuracy (%)');ax.set_xlim(0,66);ax.set_ylim(79.5,92.5);ax.grid(axis='y',alpha=.2)
axes[0].text(5,92.7,'Fault begins',fontsize=9,ha='center');axes[0].text(35,92.7,'Correction / restore',fontsize=9,ha='center')
axes[-1].set_xlabel('External round')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.tight_layout(rect=(0,.10,1,1));fig.savefig(out/'research_addition_trajectories.png');plt.close(fig)
