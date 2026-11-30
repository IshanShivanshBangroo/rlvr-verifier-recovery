#!/usr/bin/env python3
"""Render the completed post-hoc marker diagnostic without modifying scores."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'analysis/analysis.json').read_text())
mapping=list(csv.DictReader((HERE.parent/'analysis_v2/publication_figure/endpoint_label_mapping.csv').open()))
by_id={r['endpoint_id']:r for r in data['endpoint_summaries']}
assert [r['endpoint_id'] for r in mapping]==[r['endpoint_id'] for r in data['endpoint_summaries']]
out=HERE/'analysis/figure';out.mkdir(exist_ok=True)
with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42}):
    fig,axes=plt.subplots(1,2,figsize=(7,7.8),sharey=True)
    y=np.arange(16)[::-1]
    for i,(label,pos) in enumerate(zip(mapping,y)):
        row=by_id[label['endpoint_id']]
        for ax in axes:ax.axhspan(pos-.48,pos+.48,color='#f0f3f6' if i%2==0 else 'white',zorder=0)
        strict=100*row['strict_false_credit_count']/80; relaxed=100*row['relaxed_false_credit_count']/80
        axes[0].plot([strict,relaxed],[pos,pos],color='#aeb7c0',lw=1.7)
        axes[0].plot(strict,pos,'o',color='#7e4292',ms=4.8)
        axes[0].plot(relaxed,pos,'|',color='#167e78',ms=10,mew=2)
        point=row['paired_increase_pp'];lo,hi=row['paired_exploratory_95ci_pp']
        axes[1].errorbar(point,pos,xerr=[[point-lo],[hi-point]],fmt='o',color='#167e78',ms=4.6,capsize=2.5,lw=1.1)
    axes[0].set(yticks=y,yticklabels=[f"{int(x['enrollment_order']):02d}  {x['short_label']}" for x in mapping],xlim=(-1,25),xticks=(0,5,10,15,20,25),xlabel='False credit (%)',title='Strict versus relaxed marker')
    axes[1].set(xlim=(-1.2,31),xticks=(0,10,20,30),xlabel='Relaxed − strict (pp)',title='Paired change and 95% CI')
    axes[0].tick_params(axis='y',labelsize=9,length=0,pad=6)
    axes[1].tick_params(axis='y',left=False)
    for ax in axes:ax.set_ylim(-.65,15.65);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.title.set_fontsize(9.3)
    fig.suptitle('Faulty credit depends on the marker requirement',x=.025,y=.975,ha='left',fontsize=12,fontweight='bold')
    fig.text(.025,.935,'Post-hoc parser sensitivity: the same 80 outputs per endpoint.\nThe final-line numeric parser, token cap and faulty interval are held fixed.',fontsize=9,va='top')
    handles=[Line2D([],[],marker='o',color='#7e4292',ls='',label='Strict marker requirement'),Line2D([],[],marker='|',color='#167e78',ls='',ms=10,mew=2,label='Marker-relaxed final line')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=1,fontsize=9,frameon=False)
    fig.text(.025,.015,'No new model calls; primary study estimates are unchanged. Intervals are exploratory and\nconditional on these saved responses. A zero sample change does not establish equivalence.',fontsize=8.5,va='bottom')
    fig.subplots_adjust(left=.355,right=.985,bottom=.19,top=.845,wspace=.23)
    for extension in ('png','pdf'):fig.savefig(out/('parser_sensitivity.'+extension),dpi=300)
    plt.close(fig)
print(str(out))
