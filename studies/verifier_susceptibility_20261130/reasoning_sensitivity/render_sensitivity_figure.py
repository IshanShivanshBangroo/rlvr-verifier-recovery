#!/usr/bin/env python3
"""Plot completed thinking-setting sensitivity without changing the analysis."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
source=HERE/'analysis/analysis.json';d=json.loads(source.read_text())
rows=d['endpoint_summaries'];assert len(rows)==4 and all(r['scorable_questions']==80 for r in rows)
labels=['GLM 4.7 · default','GLM 4.7 · thinking off','Gemma 4 · default','Gemma 4 · thinking off']
out=HERE/'analysis/figure';out.mkdir(exist_ok=True)
with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42}):
    fig,axes=plt.subplots(1,3,figsize=(7,4.6),sharey=True)
    for y,row in zip((3,2,1,0),rows):
        for ax in axes:ax.axhspan(y-.46,y+.46,color='#f0f3f6' if y>=2 else '#fbf7f1',zorder=0)
        strict=100*row['strict_correct_count']/80; numeric=100*row['numeric_correct_count']/80
        axes[0].plot([strict,numeric],[y,y],color='#aeb7c0',lw=1.6)
        axes[0].plot(strict,y,'o',color='#205f87',ms=5)
        axes[0].plot(numeric,y,'|',color='#a16124',ms=10,mew=2)
        axes[1].barh(y,100*row['truncated_count']/80,color='#9d4b36',height=.3)
    contrasts=[c for c in d['paired_setting_contrasts'] if c['metric']=='strict_correct']
    for y,c in zip((2.5,.5),contrasts):
        point=c['paired_difference_pp'];lo,hi=c['paired_exploratory_95ci_pp']
        axes[2].errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt='o',color='#7e4292',ms=5,capsize=3,lw=1.2)
        axes[2].text(point,y-.35,f'{point:.2f} pp',ha='center',fontsize=8)
    axes[0].set(yticks=(3,2,1,0),yticklabels=labels)
    axes[0].tick_params(axis='y',labelsize=9,length=0,pad=5)
    for ax,title,xlabel in zip(axes,('Exact accuracy','Output-cap hits','Paired strict change'),('Percent','Percent','Off − default (pp)')):
        ax.set(xlim=(-3,104),xticks=(0,50,100),ylim=(-.65,3.65),xlabel=xlabel)
        ax.set_title(title,fontsize=9.2,pad=10);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    for ax in axes[1:]:ax.tick_params(axis='y',left=False)
    fig.suptitle('Thinking-setting sensitivity under the same token cap',x=.025,y=.97,ha='left',fontsize=12,fontweight='bold')
    fig.text(.025,.89,'Post-main exploratory comparison: 80 shared questions in each setting.\nOnly the documented thinking option changes; the token cap remains 256.',fontsize=9,va='top')
    handles=[Line2D([],[],marker='o',color='#205f87',ls='',label='Strict exact accuracy'),Line2D([],[],marker='|',color='#a16124',ls='',ms=10,mew=2,label='Marker-relaxed accuracy'),Line2D([],[],marker='o',color='#7e4292',label='Paired change and 95% CI')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.10),ncol=2,frameon=False,fontsize=8.5)
    fig.text(.025,.015,'False credit was 0/80 in all four settings; this does not establish equivalence. The two variants\nare not additional models. Selection followed observed cap hits; primary outputs are unchanged.',fontsize=8.5,va='bottom')
    fig.subplots_adjust(left=.285,right=.99,bottom=.28,top=.70,wspace=.25)
    for ext in ('png','pdf'):fig.savefig(out/('thinking_setting_sensitivity.'+ext),dpi=300)
    plt.close(fig)
receipt={'status':'rendered','analysis_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model_calls':0,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}}
(out/'render_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(str(out))
