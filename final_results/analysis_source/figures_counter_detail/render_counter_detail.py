"""Plot only existing audited 1.5B counter and parent data. No new inferential tests."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import json, csv, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.patches import Rectangle
import fitz
from PIL import Image

out=Path(__file__).resolve().parent
inp=out/'inputs'
hashes={'AUDIT_COMPLETE.json':'5a80eeffc31504d18bc44ced64ebba029f291bef8dcf8531b79b6b0f6d9aa54b',
'accuracy.csv':'8bdaab5e10e6a912b327b63db09bfd4b0e5e2cdf4f699ef48ba74c3a8ebf647c',
'contrasts.csv':'998dfaa95f98b12935649e1400e4a5f18b36e8be825543b723880e75a8ebc78b',
'per_history_contrasts.csv':'23a3141974921cc8d9776c6da5f086222b22e11893b657199b19db91eadd10df',
'parent_accuracy.csv':'59b09c2b4869b64351b6d5f1fa694385f44665f5cc99e53dddacbca5bac1ce1c'}
raw_hashes=['98c99cef16616323b45f61299bf63786b3ca2fd9af84fb1af68446c5b79cb0ef',
'824aa069fa20a2e3e3ec4b262c9af8e4c77a122b26935e0d849ed0ccc5d4141e',
'6b89d815682dce5115e8d52800ed7f45ae8f78a0def12a43b89e517a15d0f273',
'7c08fd98c80a51f251684e846a6aa108b7ec0c4a954eacd0aed476fc7aa1d7cf',
'2ae0320455b3a980e8da2867afe0d167a5d7d75b443266142e7e07d06dbfe5ed',
'c0fe9ea8c0aff517bedbe1610605762f11c3b533d6e528b0cf4fac136e66d6f6']
seeds=[21173,21271,21379]
arms=['keep','counter','reset']
conds=['faulty','clean']
ts=[0,10,20,30]
weights=np.array([1,2,2,1])/6
def check(cond,msg):
    if not cond:raise ValueError(msg)
def digest(p):return sha256(p.read_bytes()).hexdigest()
def table(fn):
    with (inp/fn).open(newline='') as f:return list(csv.DictReader(f))
def write(fn,rows):
    with (out/fn).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
def signed(v,d=2):return (f'{v:+.{d}f}' if v else f'{0:.{d}f}').replace('-','−')

def load(root):
    for k,h in hashes.items():check(digest(inp/k)==h,'Input changed '+k)
    aud=json.loads((inp/'AUDIT_COMPLETE.json').read_text())
    check(aud['status']=='passed_independent_counter_text_rescore_and_bootstrap_recomputation'
          and aud['error_count']==0 and aud['largest_numeric_difference_pp']==0,'Independent audit')
    keys={(seed,cond+'_'+arm,t) for seed in seeds for cond in conds for arm in arms for t in ts}
    def counts(fn):
        cc={}
        for r in table(fn):
            if r['task']!='decimal_addition' or r['branch']=='rewind_reset':continue
            k=(int(r['seed']),r['branch'],int(r['followup_round']))
            check(k not in cc and int(r['questions'])==512,'Duplicate or wrong unit')
            cc[k]=int(r['correct']);close(cc[k]*100/512,float(r['strict_accuracy_pct']))
        return cc
    cc=counts('accuracy.csv')
    check(set(cc)==keys,'Addition coverage')
    check(counts('parent_accuracy.csv')=={k:v for k,v in cc.items() if not k[1].endswith('_counter')},'Shared parent cells mismatch')
    if root:
        raw=defaultdict(dict)
        files=[root/k/f'seed_{s}'/'evaluation.jsonl' for k in ['counter','parent'] for s in seeds]
        for p,h in zip(files,raw_hashes):
            check(digest(p)==h,'Raw input changed '+str(p))
            with p.open() as f:
                for ln in f:
                    r=json.loads(ln)
                    if r['task']!='decimal_addition' or r['branch']=='rewind_reset':continue
                    k=r['seed'],r['branch'],r['followup_round']
                    check(type(r['strict_correct'])==bool and r['task_id'] not in raw[k],'Record invalid')
                    raw[k][r['task_id']]=r['strict_correct']
        check(set(raw)==keys,'Missing raw cells')
        for k in keys:
            check(len(raw[k])==512 and set(raw[k])==set(raw[21173,'clean_keep',0]),'Question set mismatch')
            check(sum(raw[k].values())==cc[k],'Accuracy mismatch')
            if k[-1]==0:check(raw[k]==raw[k[0],k[1].split('_')[0]+'_keep',0],'Baseline predictions mismatch')
    n={(c,a):np.array([[cc[s,c+'_'+a,t] for t in ts] for s in seeds]) for c in conds for a in arms}
    acc={k:v.sum(axis=0)*100/1536 for k,v in n.items()}
    numerator={part+'_'+c:n[c,a]-n[c,b] for c in conds for part,a,b in [('moment','reset','counter'),('counter','counter','keep')]}
    for part in ('moment','counter'):
        numerator[part+'_interaction']=numerator[part+'_faulty']-numerator[part+'_clean']
    effects={k:v*100/512 for k,v in numerator.items()}
    avg={k:v.mean(axis=0) for k,v in effects.items()}
    agg={(r['contrast'],r['summary']):r for r in table('contrasts.csv') if r['task']=='decimal_addition'}
    hist={(r['contrast'],r['summary'],int(r['seed'])):r for r in table('per_history_contrasts.csv') if r['task']=='decimal_addition'}
    for name,e in effects.items():
        for summary,x in [('baseline',e[:,0]),('endpoint',e[:,-1]),('time_averaged_accuracy',e@weights)]:
            rr=agg[name,summary]
            close(x.mean(),float(rr['difference_pp']))
            for s,v in zip(seeds,x):close(v,float(hist[name,summary,s]['difference_pp']))
            ref=next(r for r in aud['contrasts'] if (r['task'],r['contrast'],r['summary'])==('decimal_addition',name,summary))
            for fld in ['difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp']:close(ref[fld],float(rr[fld]))
    rows=[]
    for i,t in enumerate(ts):
        row={'round_after_correction':t,'weight':weights[i],'paired_questions':512,'fixed_histories':3,'predictions_per_arm':1536}
        for c in conds:
            for a in arms:
                row[c+'_'+a+'_correct']=n[c,a][:,i].sum()
                row[c+'_'+a+'_pct']=acc[c,a][i]
        for contrast in ['moment_faulty','moment_clean','moment_interaction']:
            row[contrast+'_net_count']=numerator[contrast][:,i].sum()
            row[contrast+'_pp']=avg[contrast][i]
            row[contrast+'_weighted_contribution_pp']=avg[contrast][i]*weights[i]
        rows.append(row)
    write('round_summary.csv',rows)
    write('history_summary.csv',[{'seed':s,'round':t,**{c+'_'+a+'_correct':v[j,i] for (c,a),v in n.items()},**{name+'_pp':v[j,i] for name,v in effects.items()}} for j,s in enumerate(seeds) for i,t in enumerate(ts)])
    intervals=[agg[n,sm] for sm in ['time_averaged_accuracy','endpoint'] for n in ['moment_faulty','moment_interaction']]
    write('plotted_intervals.csv',intervals)
    return acc,avg,intervals

def render(acc,avg,intervals):
    ink='#192B3D'; grey='#536372'; grid='#D9E0E5'; amber='#B84D0A'; blue='#0069A2';teal='#007667'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':ink,
        'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.left':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grid,'axes.linewidth':.7,
        'pdf.fonttype':42,'svg.fonttype':'none','xtick.major.size':0,'ytick.major.size':0})
    fig=plt.figure(figsize=(6.5,5.05),dpi=144)
    def title(x,y,txt):fig.text(x,y,txt,weight='bold',fontsize=9.35,va='top')
    def rule(y):fig.add_artist(Line2D([.01,.99],[y,y],lw=.7,color=grid,transform=fig.transFigure))
    styles=[('keep','Retain Adam',grey,'s','--',6.4,'white'),
            ('counter','Reset counters only',amber,'^',':',5.4,amber),
            ('reset','Reset counters and moments',blue,'o','-',4,blue)]
    title(.01,.985,'A   After faulty training')
    title(.525,.985,'B   After clean training')
    for j,c in enumerate(conds):
        ax=fig.add_axes([.075+j*.508,.585,.397,.29])
        ax.set_xlim(-1.3,31.3);ax.set_ylim(91,97.4);ax.set_xticks(ts)
        ax.set_yticks([91,93,95,97]);ax.grid(axis='y',color=grid,lw=.62);ax.set_axisbelow(True)
        ax.set_xlabel('Rounds after correction',labelpad=4);ax.set_ylabel('Accuracy (%)',labelpad=3)
        for a,lab,col,mark,ls,ms,fill in styles:ax.plot(ts,acc[c,a],lw=1.6,color=col,marker=mark,ms=ms,mec=col if a=='keep' else 'white',mew=1 if a=='keep' else .6,mfc=fill,ls=ls)
        if j:
            # Values expose near-overlaps on the common axis.
            ax.add_patch(Rectangle((.002,.04),.994,.56,transform=ax.transAxes,facecolor='white',edgecolor='none',zorder=2.55))
            for x,t in zip([.29,.495,.69,.895],ts):
                ax.text(x,.57,str(t),ha='center',va='center',fontsize=7.7,color=grey,weight='bold',transform=ax.transAxes)
            ax.text(.002,.57,'Round',fontsize=7.7,color=grey,weight='bold',va='center',transform=ax.transAxes)
            for k,(a,lab,col,mark,ls,ms,fill) in enumerate(styles):
                y=.426-.155*k
                ax.text(.002,y,['Retain','Counter','Full'][k],fontsize=7.6,color=col,va='center',transform=ax.transAxes)
                for x,v in zip([.29,.495,.69,.895],acc[c,a]):ax.text(x,y,f'{v:.2f}',ha='center',va='center',fontsize=7.6,color=col,transform=ax.transAxes)
    handles=[Line2D([],[],color=col,lw=1.5,ls=ls,marker=mark,ms=min(5,ms),mfc=fill,label=lab) for a,lab,col,mark,ls,ms,fill in styles]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.50,.913),ncol=3,frameon=False,fontsize=8.1,handletextpad=.5,columnspacing=1.8,handlelength=2,borderpad=0)
    rule(.48)
    title(.01,.46,'C   Full reset − counter reset')
    title(.49,.46,'D   Window average and endpoint')
    ax=fig.add_axes([.082,.115,.348,.249])
    ax.set_xlim(-2.5,32.5);ax.set_xticks(ts);ax.set_ylim(-.70,2.58);ax.set_yticks([0,1,2])
    ax.grid(axis='y',color=grid,lw=.6);ax.axhline(0,lw=.7,color=grey);ax.set_axisbelow(True)
    ax.set_xlabel('Rounds after correction',labelpad=4);ax.set_ylabel('Percentage points',labelpad=3)
    for j,(key,col,label,mark,ls) in enumerate([('moment_faulty',teal,'Faulty','o','-'),('moment_clean',grey,'Clean','s','--')]):
        ax.plot(ts,avg[key],color=col,lw=1.5,marker=mark,mfc=col if j==0 else 'white',ms=5 if j==0 else 4.3,mec=col,ls=ls,label=label)
        for x,y in zip(ts[1:],avg[key][1:]):
            if j==0 or x==20:ax.text(x,y+(.20 if j==0 else -.15),signed(y),ha='center',va='bottom' if j==0 else 'top',color=col,fontsize=7.8)
    ax.legend(loc='center',bbox_to_anchor=(.485,1.165),ncol=2,frameon=False,fontsize=8,handlelength=1.7,columnspacing=1.1,handletextpad=.4,borderpad=0)
    b=fig.add_axes([.653,.115,.168,.28])
    b.set_xlim(-.32,2.43);b.set_ylim(-.65,4.2);b.set_xticks([0,1,2]);b.set_yticks([])
    b.axvline(0,color=grey,lw=.7,ls='--')
    b.set_xlabel('Percentage points',fontsize=8.0,labelpad=4)
    for y,txt in [(4.06,'Window average'),(1.42,'Round 30')]:
        b.text(-.92,y,txt,color=grey,va='center',fontsize=7.9,weight='bold',transform=b.get_yaxis_transform())
    b.text(1.03,4.06,'Mean [95% CI]',fontsize=7.45,color=grey,weight='bold',transform=b.get_yaxis_transform(),va='center')
    for i,(row,y) in enumerate(zip(intervals,[3.22,2.32,.60,-.29])):
        v,low,high=[float(row[k]) for k in ('difference_pp','bootstrap_95_low_pp','bootstrap_95_high_pp')]
        col=teal if i%2==0 else ink
        b.hlines(y,low,high,color=col,lw=1.5)
        b.plot([low,high],[y,y],ls='',color=col,marker='|',ms=5)
        b.plot(v,y,mec='white',mew=.55,marker='D' if i==1 else 'o',ms=5.2,color=col)
        b.text(-.92,y,'Faulty' if i%2==0 else 'Interaction',ha='left',va='center',fontsize=7.9,color=col,weight='bold' if i==1 else 'normal',transform=b.get_yaxis_transform())
        b.text(1.04,y,signed(v)+'\n['+signed(low)+', '+signed(high)+']',va='center',ha='left',fontsize=7.3,linespacing=1.03,transform=b.get_yaxis_transform(),color=col)
    fig.text(.01,.012,'Interaction = (full − counter reset) after faulty training minus the same difference after clean training.',fontsize=7.65,va='bottom',color=grey)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    edge=[]
    for obj in fig.findobj(Text):
        if not obj.get_visible() or not obj.get_text(): continue
        rect=obj.get_window_extent(renderer)
        if rect.x0<0 or rect.x1>fig.bbox.width or rect.y0<0 or rect.y1>fig.bbox.height:edge.append([obj.get_text(),list(rect.bounds)])
    stem=out/'counter_detail_6p5in'
    for fmt in ['pdf','svg','png']:fig.savefig(stem.with_suffix('.'+fmt),dpi=300,facecolor='white')
    plt.close(fig)
    print('Bounds exceptions',edge)
    with fitz.open(stem.with_suffix('.pdf')) as doc:
        check(len(doc)==1 and abs(doc[0].rect.width-468)<1e-5,'Report width')
        doc[0].get_pixmap(dpi=140).save(out/'readability.png')
    check(not edge,'Adjust labels')
    return stem
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--raw-root',type=Path)
    args=ap.parse_args()
    series=load(args.raw_root)
    stem=render(*series)
    receipt={'inputs_sha256':hashes,'additional_raw_check':bool(args.raw_root),'raw_hashes_counter_then_parent_in_seed_order':raw_hashes if args.raw_root else [],'seeds':seeds,'paired_questions':512,'addition_cells':72,'shared_parent_cells_checked':48,'raw_addition_records_used_if_requested':36864,'verified_aggregate_addition_contrasts':18,'verified_per_history_addition_contrasts':54,'new_inferential_tests':0,'width_inches':6.5,'height_inches':5.05,'bounds_checked':True,'image_pixels':list(Image.open(stem.with_suffix('.png')).size),'outputs':{p.name:digest(p) for p in sorted(out.glob('*')) if p.is_file() and p.suffix in ['.png','.svg','.pdf','.csv','.py']}}
    (out/('raw_validation.json' if args.raw_root else 'validation.json')).write_text(json.dumps(receipt,indent=2)+'\n')
